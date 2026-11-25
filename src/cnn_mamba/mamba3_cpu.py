"""Optional C kernel for the Mamba3 layer body on CPU (see mamba3_cpu.c).

The kernel has no dependencies besides a C compiler and libm and is built on
first use; without a compiler the caller keeps the pure PyTorch path.
"""

import ctypes
import os
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("mamba3_cpu.c")
# The math flags let GCC vectorise exp/sin/cos through libmvec. They are used for
# compiling only: at link time GCC would switch the process to flush-to-zero.
_FLAGS = ["-O3", "-march=native", "-mprefer-vector-width=512", "-fno-math-errno",
          "-fno-trapping-math", "-ffinite-math-only", "-funsafe-math-optimizations"]


@lru_cache(maxsize=None)
def load_kernel(d_state, headdim):
    """Build and load the kernel for these dimensions; None if that is impossible."""
    if d_state % 8 or headdim % 16:
        return None
    compiler = os.environ.get("CC", "cc")
    flags = os.environ.get("CNN_MAMBA_CPU_CFLAGS")
    flags = _FLAGS if flags is None else flags.split()
    try:
        # Loaded libraries stay mapped after the private build directory is gone.
        with tempfile.TemporaryDirectory(prefix="cnn-mamba-cpu-") as build:
            obj, lib = f"{build}/k.o", f"{build}/k.so"
            subprocess.run([compiler, "-std=gnu11", *flags, f"-DN={d_state}", f"-DP={headdim}", "-fPIC",
                            "-c", str(_SOURCE), "-o", obj], check=True, capture_output=True, text=True)
            subprocess.run([compiler, "-shared", obj, "-o", lib, "-lm"],
                           check=True, capture_output=True, text=True)
            kernel = ctypes.CDLL(lib)
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(f"CPU kernel unavailable, using PyTorch: {getattr(error, 'stderr', None) or error}")
        return None
    kernel.depthwise_channels_last.restype = None
    kernel.depthwise_channels_last.argtypes = [ctypes.c_int64] * 4 + [ctypes.c_void_p] * 4
    kernel.mamba3_work.restype = ctypes.c_int64
    kernel.mamba3_work.argtypes = [ctypes.c_int64] * 3
    kernel.mamba3_tile.restype = None
    kernel.mamba3_tile.argtypes = ([ctypes.c_int64] * 5 + [ctypes.c_void_p] * 7
                                   + [ctypes.c_float] + [ctypes.c_void_p] * 5 + [ctypes.c_int64])
    return kernel


def depthwise(kernel, conv, x):
    """conv(x.transpose(1, 2)).transpose(1, 2) for a depthwise, same-padded Conv1d; None if unsuitable."""
    if type(conv) is not torch.nn.Conv1d:  # e.g. converted to oneDNN
        return None
    k, d = conv.kernel_size[0], conv.dilation[0]
    if (conv.groups != x.shape[-1] or conv.bias is None
            or conv.padding != (d * (k // 2),) or x.dtype != torch.float32
            or torch.is_autocast_enabled("cpu")):
        return None
    x, out = x.contiguous(), torch.empty_like(x)
    weight = conv.weight.reshape(x.shape[-1], k).t().contiguous()
    for b in range(x.shape[0]):
        kernel.depthwise_channels_last(x.shape[1], x.shape[2], k, d, x[b].data_ptr(), weight.data_ptr(),
                                       conv.bias.data_ptr(), out[b].data_ptr())
    return out


class KernelState:
    """Recurrent state of one layer over one batch of sequences."""

    def __init__(self, layer, batch):
        heads, n, p, angles = layer.nheads, layer.d_state, layer.headdim, layer.num_rope_angles
        self.state = torch.zeros(batch, heads, n, p)
        self.scale = torch.ones(batch, heads)
        self.theta = torch.zeros(batch, heads, angles, dtype=torch.float64)
        self.constants = [x.detach().float().contiguous() for x in (
            layer.C_bias.reshape(heads, n), layer.B_bias.reshape(heads, n), layer.D.reshape(heads),
            layer.dt_bias.reshape(heads), layer.B_norm.weight, layer.C_norm.weight)]
        self.layer, self.work, self.out, self.proj = layer, None, None, None

    def project(self, u):
        """in_proj into a reused buffer (plain FP32 Linear only), avoiding a fresh allocation per tile."""
        layer, linear = self.layer, self.layer.in_proj
        if type(linear) is not torch.nn.Linear or u.dtype != torch.float32 or torch.is_autocast_enabled("cpu"):
            return linear(u)
        if self.proj is None or self.proj.shape[:2] < u.shape[:2]:
            self.proj = torch.empty(u.shape[0], u.shape[1], linear.out_features)
        buffer = self.proj[:u.shape[0], :u.shape[1]]
        for b in range(u.shape[0]):
            torch.mm(u[b], linear.weight.t(), out=buffer[b])
        return buffer

    def advance(self, kernel, proj, owned, reverse=False):
        """Consume ``owned`` projected tokens (plus one lookahead token if present).

        With ``reverse`` the rows are scanned from the last to the first (lookahead first), and
        the output keeps input order.
        """
        layer, proj = self.layer, proj.float().contiguous()
        batch, total, width = proj.shape
        heads, angles = layer.nheads, layer.num_rope_angles
        if self.out is None or self.out.shape[1] < owned:
            self.out = torch.empty(batch, owned, layer.d_inner)
        out = self.out[:, :owned]
        size = kernel.mamba3_work(owned, heads, angles)
        if self.work is None or self.work.numel() < size:
            self.work = torch.empty(size)
        for b in range(batch):
            rows, stride = proj[b].data_ptr(), width
            target, out_stride = out[b].data_ptr(), layer.d_inner
            if reverse:
                rows, stride = rows + 4 * width * (total - 1), -width
                target, out_stride = target + 4 * layer.d_inner * (owned - 1), -layer.d_inner
            kernel.mamba3_tile(owned, total - owned, stride, heads, angles, rows,
                               *(x.data_ptr() for x in self.constants), layer.B_norm.eps,
                               self.state[b].data_ptr(), self.scale[b].data_ptr(), self.theta[b].data_ptr(),
                               self.work.data_ptr(), target, out_stride)
        return out
