"""CPU inference path for the Mamba3 SISO scan: a per-token recurrence.

The chunked (SSD) form used on GPUs materialises chunk x chunk matrices and is
memory bound on CPUs. Here everything except the recurrence itself stays in
PyTorch; only the inner loop (state update + readout) is a small C++ kernel,
built on first use with torch.utils.cpp_extension.load_inline.

Recurrence (same as tests.test_torch_inference.recurrent_reference):
    S_t = exp(ADT_t) (S_{t-1} + beta_t K_{t-1} V_{t-1}^T) + gamma_t K_t V_t^T
    y_t = Q_t S_t
with Q, K already rotated and biased.
"""

import math
import os
from functools import lru_cache

import torch
from torch.nn import functional as F

_SOURCE = r"""
#include <torch/extension.h>

// q,k: (B, L, H, N); v: (B, L, H, P); decay, gamma, beta_decay: (B, L, H).
// Every (b, h) is an independent stream with one N x P state.
torch::Tensor recurrence(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor decay, torch::Tensor gamma,
                         torch::Tensor beta_decay) {
  const int64_t B = v.size(0), L = v.size(1), H = v.size(2), P = v.size(3), N = q.size(3);
  auto y = torch::empty_like(v);
  const float *qp = q.data_ptr<float>(), *kp = k.data_ptr<float>(),
              *vp = v.data_ptr<float>(), *dp = decay.data_ptr<float>(),
              *gp = gamma.data_ptr<float>(), *bp = beta_decay.data_ptr<float>();
  float *yp = y.data_ptr<float>();
  #pragma omp parallel for collapse(2) schedule(static)
  for (int64_t b = 0; b < B; ++b)
  for (int64_t h = 0; h < H; ++h) {
    std::vector<float> state(N * P, 0.0f), kv_prev(N, 0.0f), v_prev(P, 0.0f);
    float *st = state.data();
    for (int64_t t = 0; t < L; ++t) {
      const int64_t i = (b * L + t) * H + h;
      const float *qt = qp + i * N, *kt = kp + i * N, *vt = vp + i * P;
      const float a = dp[i], g = gp[i], bd = bp[i];
      float *yt = yp + i * P;
      for (int64_t p = 0; p < P; ++p) yt[p] = 0.0f;
      for (int64_t n = 0; n < N; ++n) {
        float *row = st + n * P;
        const float gk = g * kt[n], bk = bd * kv_prev[n], qn = qt[n];
        const float *vprev = v_prev.data();
        #pragma omp simd
        for (int64_t p = 0; p < P; ++p) {
          const float value = a * row[p] + gk * vt[p] + bk * vprev[p];
          row[p] = value;
          yt[p] += qn * value;
        }
      }
      for (int64_t n = 0; n < N; ++n) kv_prev[n] = kt[n];
      for (int64_t p = 0; p < P; ++p) v_prev[p] = vt[p];
    }
  }
  return y;
}
"""


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline(
        name="cnn_mamba_cpu_recurrence",
        cpp_sources=_SOURCE,
        functions=["recurrence"],
        extra_cflags=["-O3", os.environ.get("CNN_MAMBA_CPU_ARCH", "-march=native"), "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )


@torch.library.custom_op("cnn_mamba::cpu_recurrence", mutates_args=())
def _recurrence(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor,
                gamma: torch.Tensor, beta_decay: torch.Tensor) -> torch.Tensor:
    return _extension().recurrence(q, k, v, decay, gamma, beta_decay)


@_recurrence.register_fake
def _(q, k, v, decay, gamma, beta_decay):
    return torch.empty_like(v)


def _rotate(x, theta):
    size = 2 * theta.shape[-1]
    pairs = x[..., :size].reshape(*x.shape[:-1], -1, 2)
    even, odd = pairs.unbind(-1)
    cos, sin = theta.cos(), theta.sin()
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
    return torch.cat((rotated.flatten(-2), x[..., size:]), -1)


def siso_scan_recurrent(q, k, v, adt, dt, trap, angles, q_bias, k_bias, skip, z):
    """Drop-in for mamba3_torch.siso_scan on CPU (inference only)."""
    batch, length, heads, width = v.shape
    dt, adt = dt.float(), adt.float()
    trap = trap.float().sigmoid()
    increments = angles.float().tanh()
    if increments.ndim == 3:
        increments = increments.unsqueeze(2)
    # Cumulative rotation angle in float64, wrapped like the chunked path.
    theta = (increments.double() * math.pi * dt.double().unsqueeze(-1)).cumsum(1)
    theta = theta.remainder(2 * math.pi).float()
    qr = _rotate(q.float() + q_bias.float(), theta)
    kr = _rotate(k.float() + k_bias.float(), theta)
    decay = adt.exp()
    gamma = dt * trap
    beta_decay = decay * dt * (1 - trap)

    y = _recurrence(qr.contiguous(), kr.contiguous(), v.float().contiguous(),
                    decay.contiguous(), gamma.contiguous(), beta_decay.contiguous())
    out = (y + skip.float()[None, None, :, None] * v.float()) * F.silu(z.float())
    return out.to(v.dtype)


@lru_cache(maxsize=1)
def compiled_siso_scan_recurrent():
    """Fuse the surrounding elementwise work; the kernel is an opaque custom op."""
    return torch.compile(siso_scan_recurrent, fullgraph=True, dynamic=False)
