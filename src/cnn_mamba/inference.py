"""Device and memory-aware batching shared by PyTorch inference commands."""

import argparse
import json
import os
import platform
import subprocess
import sys

import torch
import torch.utils.mkldnn


def _batch_size(value):
    if value == "auto":
        return value
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("batch size must be 'auto' or a positive integer") from error
    if size < 1:
        raise argparse.ArgumentTypeError("batch size must be positive")
    return size


def add_batch_arguments(parser, default=None):
    parser.add_argument(
        "--batch-size", type=_batch_size, default=default,
        help="Positive integer or auto. Default: auto on accelerators, 1 on CPU.",
    )
    parser.add_argument("--memory-fraction", type=float, default=0.5,
                        help="Fraction of hardware capacity used for auto batch sizing (default: 0.5).")
    parser.add_argument("--memory-gb", type=float,
                        help="Override hardware capacity in GiB, e.g. an HPC job's allocation.")
    parser.add_argument("--max-batch-size", type=int, default=32,
                        help="Upper bound for auto batch sizing (default: 32).")


def hardware_memory(device):
    """Read fixed device capacity; never inspect current memory usage."""
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).total_memory
    try:
        if sys.platform == "darwin":
            total = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True))
        else:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError, subprocess.CalledProcessError):
        return 0
    if device.type == "mps":
        total = min(total, torch.mps.recommended_max_memory())
    return total


def _prefer_onednn():
    override = os.environ.get("CNN_MAMBA_CPU_ONEDNN")
    if override is not None:
        return override == "1"
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return False
    try:
        info = open("/proc/cpuinfo").read()
    except OSError:
        return False
    return "AuthenticAMD" in info and "avx512f" in info


def prepare_inference_model(model, device, precision, compile_scan=False):
    """Device-specific inference setup shared by the scoring commands.

    On AMD CPUs with AVX-512, FP32 Linear/Conv layers run through oneDNN: torch's
    FP32 GEMM is MKL, which takes a generic path there (Ryzen 9 9950X projections:
    119 vs 237 GFLOP/s on one thread). On Intel MKL is faster (Xeon 6258R: 31 vs 51 ms
    per layer-direction), so it is kept. CNN_MAMBA_CPU_ONEDNN=1 or 0 overrides.
    """
    if compile_scan:
        model.enable_compiled_scan()
    if (device.type == "cpu" and precision == "fp32"
            and torch.backends.mkldnn.is_available() and _prefer_onednn()):
        model = torch.utils.mkldnn.to_mkldnn(model)
    return model


def configure_batch_size(args, model, window, device):
    """Choose a batch once from hardware capacity and model/window dimensions.

    The conservative estimate includes full-length projections, residuals and
    FP32 scan intermediates. Explicit sizes take priority. No runtime memory
    monitoring, trial forwards, or automatic retries are performed.
    """
    if not 0 < args.memory_fraction <= 1:
        raise ValueError("memory fraction must be in (0, 1]")
    if args.max_batch_size < 1:
        raise ValueError("max batch size must be positive")
    if args.memory_gb is not None and not args.memory_gb > 0:
        raise ValueError("memory capacity must be positive")
    if isinstance(args.batch_size, int):
        return args.batch_size
    if args.batch_size is None and device.type == "cpu":
        return 1
    d_model = model.embedding.embedding_dim
    d_state = max((getattr(layer, "d_state", 0) for layer in model.modules()), default=0)
    per_window = 4 * (window * (32 * d_model + 8 * d_state)
                      + 16 * d_model * d_state)
    memory = hardware_memory(device) if args.memory_gb is None else args.memory_gb * 1024**3
    capacity = max(1, int(memory * args.memory_fraction) // per_window)
    capacity = min(capacity, args.max_batch_size)
    return 1 << (capacity.bit_length() - 1)


def configure_threads(requested, device):
    """Apply explicit thread counts or a fixed default, respecting HPC settings."""
    if requested is not None:
        if requested < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(requested)
    elif not any(name in os.environ for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        limit = 4 if sys.platform == "darwin" else 8
        if device.type != "cpu":
            limit = 1
        if hasattr(os, "sched_getaffinity"):
            limit = min(limit, len(os.sched_getaffinity(0)))
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated is not None:
            limit = min(limit, int(allocated))
        torch.set_num_threads(max(1, min(limit, torch.get_num_threads())))
    return torch.get_num_threads()


def add_device_argument(parser, threads_default=None):
    parser.add_argument(
        "--device", default="auto",
        help="auto (CUDA/ROCm, then MPS, then CPU), cpu, mps, cuda, or cuda:N. "
             "All devices use pure PyTorch inference.",
    )
    parser.add_argument("--threads", type=int, default=threads_default,
                        help="CPU threads; overrides OMP/MKL settings. Defaults respect job allocation.")
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32',
                        help='BF16 projections/CNN with FP32 scan accumulation; scores can differ. Default: fp32.')
    parser.add_argument('--compile-scan', action='store_true',
                        help='Opt into torch.compile for CUDA scan operations. Adds initial compilation time; '
                             'scores can differ slightly. Default: eager PyTorch.')


def inference_precision(precision, device):
    """Explicit optional mixed precision; never switch dtype based on timing."""
    if precision not in {'fp32', 'bf16'}:
        raise ValueError(f'unsupported inference precision: {precision}')
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == 'bf16')


def completed_output(output_dir, precision, compile_scan=False):
    """Reuse completed scores only when precision and scan execution match."""
    if not (output_dir / '.complete.json').is_file():
        return False
    metadata = json.loads((output_dir / 'metadata.json').read_text())
    previous = metadata.get('precision', 'fp32')
    if previous != precision:
        raise ValueError(f'completed output uses precision {previous}, requested {precision}; '
                         'choose a different output directory')
    if metadata.get('compile_scan', False) != compile_scan:
        raise ValueError('completed output uses a different compile-scan setting; '
                         'choose a different output directory')
    return True


def resolve_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported inference device: {device}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA/ROCm is unavailable; use --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use --device cpu")
    return device
