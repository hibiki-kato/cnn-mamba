# CPU inference tuning

What this branch changes relative to running the portable PyTorch Mamba3 under
`torch.compile`, what each change gave, and what to retune on another CPU.

All throughput numbers are synchronized: P pinned processes x 1 thread, common timed interval after
every process has warmed up (35-60 s), same model (human 4.5 M parameters, 10 kb windows), FP32.
Machines: **node-a** = 2x Xeon Gold 6258R (Cascade Lake, 48 of 56 cores, AVX-512 + VNNI, no BF16/AMX);
**node-c** = 2x EPYC 7763 (Zen 3, 96 of 128 cores, AVX2). Throughput is windows per second; human
(chr1-22, X, Y, both strands, sites and frame in one forward, all-N windows reused) needs 1,176,044
windows, i.e. 32.7 windows/s for 10 h. Times are extrapolations without I/O.

Earlier multi-process numbers (Ryzen 9950X) had non-overlapping timing and are not used here. The
messages of commits 2def1da, 8c09a8a, 6cdfa21 and 7cd3e7c still state them.

## Result (node-a, 48x1)

| Setting | windows/s | human |
|---|---|---|
| portable eager (no compile) | 4.8 | 68 h |
| **torch.compile of the scan only** | **8.9, 9.0** | **36 h** |
| all PyTorch-side changes, kernel off | 10.4 | 31 h |
| **final: C kernel, gcc 16.2** | **33.15, 33.20, 33.17** | **9.8 h** |
| final, gcc 8.5 | 31.8 | 10.3 h |
| final, default malloc | 32.4 | 10.1 h |

The kernel is worth 3.2x on top of the other changes, all of them 3.7x over `torch.compile` alone.
node-c (an earlier kernel revision, gcc 16.2): 42.6 windows/s, 7.7 h. Compiling with `torch.compile`
is **not used** by the kernel path: nothing is left for it to fuse, and it has no warm-up (2 s vs 37 s).

## Changes, largest effect first

| # | Change | Where | Why | Own code / portability |
|---|---|---|---|---|
| 1 | Layer body in C: RMSNorm, softplus discretisation, rotation, recurrence, skip, SiLU gating | `mamba3_cpu.c`, `KernelState` in `mamba3_cpu.py` | The chunked PyTorch form allocates about 11.7 GB of temporaries per window. The recurrence keeps one 64x64 state per head (16 KB) | 239 lines C, no torch headers/OpenMP/intrinsics; GCC/clang vector extensions |
| 2 | Recurrence rewritten: one state read and one rank-1 update per token, decay as a scalar per head, 8 tokens per block | same | 4 instead of 8 flops per state element; each state load serves 8 tokens | part of 1 |
| 3 | Tiled layer: in_proj, body, out_proj on 128-256 tokens | `forward_kernel` | 930-wide projected activations stay in cache | PyTorch |
| 4 | Backward direction walked with negative strides; results accumulated with `addmm_` | `forward_kernel`, kernel `out_stride` | no 10 kb flips, concatenations or additions | small |
| 5 | Depthwise convolution channels-last in C; pointwise as GEMM; residuals in place | `depthwise_channels_last`, `_cnn` | no sequence transposes (16 sequence-sized copies per window) | about 20 lines C |
| 6 | Polynomial exp, sincos, dense discretisation loops | `mamba3_cpu.c` | libm calls per element | part of 1 |
| 7 | One forward for sites and frame; all-N windows evaluated once | `--site-output-dir`, `SiteWriter` | the two commands ran the same model twice | Python; exact equality tested |
| 8 | FP32 GEMM library by CPU: oneDNN on AMD AVX-512, MKL otherwise | `inference.py` | MKL 31 vs oneDNN 51 ms on Xeon; the reverse on Zen 5 | `CNN_MAMBA_CPU_ONEDNN=0/1` |
| 9 | Allocator keeps freed memory: `MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=<large>` | environment | page faults on large tensors; +2% | glibc only |
| 10 | Recent GCC for the kernel: `CC=...` | environment | +4% on Xeon, +1.5% on EPYC | any C11 compiler |

Steps 1-6 are only used with `CNN_MAMBA_CPU_KERNEL=1` (default off) and fall back to PyTorch without
a compiler. The unused earlier ideas (compiled CPU scan groups, sequential block recurrence) remain
for other devices and the fallback.

## Peaky parts, and how to relax them

* Explicit C instead of PyTorch ops (1, 2, 5): needed; everything else together gave 16% over compile.
* `-march=native` build on the machine that runs it. Do not ship the binary across CPU types.
* Math flags (`-ffinite-math-only`, `-funsafe-math-optimizations`) for compiling only, not linking, so
  denormals stay on. NaN/Inf are not expected in projections.
* Tile 128-256 tokens, 8-token block, 16-float vector registers: compile-time constants, tested only here.

## Tried and not used

| Idea | Outcome |
|---|---|
| Dynamic INT8 projections | 1.4x on the projections (22 vs 31 ms), about 3% end to end, changes outputs |
| BF16 autocast | not available on node-a; on Zen 5 it changes 0.07% of argmax calls |
| `torch.compile` of the whole model | 200-270 s compile, about 5% faster than scan only; autotune 4x4 exhausted RAM |
| 54 cores, SMT | not measured (48 cores chosen by the user). With the first kernel 24x2 gave 16.7 vs 23.6 for 48x1; T > 1 is not supported by the current kernel |
| Tiling the PyTorch scan | 0.46 -> 0.47 windows/s on one core |

## Accuracy

FP32 throughout. Kernel layer vs float64 reference recurrence: 2e-6 at scale 7 (PyTorch path 2e-6).
Full model vs PyTorch: max 3e-4 at logit scale 33, i.e. below the earlier compile-vs-eager 5e-4.
71 tests pass with the kernel on and off. Not yet done: argmax comparison on a real chromosome.

## Launch recipe (one window range or chromosome per process)

```bash
export CNN_MAMBA_CPU_KERNEL=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736
export CC=/path/to/recent/gcc                         # optional, gcc 16 used here
export CNN_MAMBA_CPU_CHUNKS_PER_GROUP=2               # 128-token tiles
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c <one core> python -m cnn_mamba.score_joint_frame_chromosome \
    --device cpu --threads 1 --batch-size 1 --site-output-dir <dir> ...
```

## Open

* **The scoring command is one chromosome per process.** chr1 alone (about 50 k windows per strand) would
  take about 20 h at 0.69 windows/s per process: 48 processes need window-range sharding before the
  10 h claim applies to a run. Not implemented.
* No run on a real chromosome with I/O yet; kernel path on Arm/Mac untested.

## Porting checklist

1. Check ISA (`lscpu`), L2/L3 and cores per socket. 2. Build with a recent GCC/clang; look for `__AVX512F__`
(16-float vectors) or AVX2 (8). 3. Compare `CNN_MAMBA_CPU_ONEDNN=0/1`. 4. Sweep
`CNN_MAMBA_CPU_CHUNKS_PER_GROUP` 1, 2, 4. 5. One pinned process per physical core; leave cores free for others.
6. Benchmark only with synchronized processes (`work/cases/cnn-mamba/20261123-cpu-compile/hpc/drive.py`).
