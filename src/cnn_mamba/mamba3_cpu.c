/* Mamba3 SISO layer body for CPU inference: everything between in_proj and out_proj.
 *
 * With T_t = S_t + beta_{t+1} k_t v_t' the trapezoidal recurrence of mamba3_torch becomes
 *     y_t = a_t q_t T_{t-1} + gamma_t (q_t.k_t) v_t,   T_t = a_t T_{t-1} + (gamma_t + beta_{t+1}) k_t v_t'.
 * T = c R keeps the decay in one scalar c per head, so a token costs one read (q R) and one
 * rank-1 update of R; BLOCK tokens are read and written together.
 * N (d_state, multiple of 8) and P (headdim) are compile-time constants.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef BLOCK
#define BLOCK 8
#endif
#define TWO_PI 6.283185307179586476925286766559

/* exp for |x| < 87 by the Cephes polynomial (relative error about 1e-7); inlines and vectorises,
 * unlike a libm call per element. */
static inline float fast_exp(float x) {
  x = x < -87.0f ? -87.0f : (x > 87.0f ? 87.0f : x);
  const float n = floorf(x * 1.44269504088896341f + 0.5f);
  float r = x - n * 0.693359375f;
  r -= n * -2.12194440e-4f;
  float y = 1.9875691500e-4f;
  y = y * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  y = y * r * r + r + 1.0f;
  union { int32_t i; float f; } scale = {((int32_t)n + 127) << 23};
  return y * scale.f;
}

/* sin and cos for 0 <= x < 2 pi: reduce to |r| <= pi/4 (two-part pi/2), Cephes polynomials */
static inline void fast_sincos(float x, float *sn, float *cs) {
  const float n = floorf(x * 0.636619772367581343f + 0.5f);
  const float r = (x - n * 1.5707963705062866f) + n * 4.371139e-8f, z = r * r;
  const float s = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * r + r;
  const float c = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z
                  - 0.5f * z + 1.0f;
  const int q = (int)n & 3;
  const float a = q & 1 ? c : s, b = q & 1 ? s : c;
  *sn = q & 2 ? -a : a;
  *cs = (q == 1 || q == 2) ? -b : b;
}

/* Portable vector extension (GCC and clang): explicit registers instead of relying on the
 * auto-vectoriser, whose quality varies a lot between compiler versions. */
#ifdef __AVX512F__
#define VL 16
#define ROWS 2 /* rows held in registers at once */
#else
#define VL 8
#define ROWS 1
#endif
typedef float vf __attribute__((vector_size(VL * 4), aligned(4), may_alias));
#define COLS (P / VL)
#define VEC(x) (*(vf *)(x))
#define CVEC(x) (*(const vf *)(x))

/* y[b] += q[b] R for b < m (rows up to the next multiple of ROWS must be valid) */
static void read_state(int m, float q[BLOCK][N], const float *restrict R, float y[BLOCK][P]) {
  for (int b = 0; b < m; b += ROWS) {
    vf acc[ROWS][COLS] = {{{0}}};
    for (int n = 0; n < N; ++n)
      for (int i = 0; i < ROWS; ++i) {
        const float c = q[b + i][n];
        for (int j = 0; j < COLS; ++j) acc[i][j] += c * CVEC(R + n * P + j * VL);
      }
    for (int i = 0; i < ROWS; ++i)
      for (int j = 0; j < COLS; ++j) VEC(y[b + i] + j * VL) += acc[i][j];
  }
}

/* R += sum_b k[b]' v[b] (all BLOCK rows; unused ones are zero) */
static void update_state(float k[BLOCK][N], const float *const v[BLOCK], float *restrict R) {
  for (int n = 0; n < N; n += ROWS) {
    vf r[ROWS][COLS];
    for (int i = 0; i < ROWS; ++i)
      for (int j = 0; j < COLS; ++j) r[i][j] = CVEC(R + (n + i) * P + j * VL);
    for (int b = 0; b < BLOCK; ++b)
      for (int j = 0; j < COLS; ++j) {
        const vf x = CVEC(v[b] + j * VL);
        for (int i = 0; i < ROWS; ++i) r[i][j] += k[b][n + i] * x;
      }
    for (int i = 0; i < ROWS; ++i)
      for (int j = 0; j < COLS; ++j) VEC(R + (n + i) * P + j * VL) = r[i][j];
  }
}

static float dot(const float *restrict x, const float *restrict y) {
  vf acc = {0};
  for (int n = 0; n + VL <= N; n += VL) acc += CVEC(x + n) * CVEC(y + n);
  float s = 0;
  for (int i = 0; i < VL; ++i) s += acc[i];
  for (int n = N / VL * VL; n < N; ++n) s += x[n] * y[n];
  return s;
}

/* x[n] *= norm, with RMSNorm over N values and learned weight */
static void rms_norm(const float *restrict x, const float *restrict w, float eps, float *restrict out) {
  const float scale = 1.0f / sqrtf(dot(x, x) / N + eps);
  for (int n = 0; n < N; ++n) out[n] = x[n] * scale * w[n];
}

static void rotate(float *restrict x, const float *restrict cs, const float *restrict sn, int A) {
  for (int a = 0; a < A; ++a) {
    const float e = x[2 * a], o = x[2 * a + 1];
    x[2 * a] = e * cs[a] - o * sn[a];
    x[2 * a + 1] = e * sn[a] + o * cs[a];
  }
}

/* proj: (L + next) rows W floats apart (W < 0 walks them backwards, as out_stride does for out) [z, v, b, c, dt, a, trap, angles]; work: at least mamba3_work() floats.
 * R: H x N x P, scale: H, theta: H x A carry the state; out: L x (H P). */
int64_t mamba3_work(int64_t L, int64_t H, int64_t A) { return (L + 1) * (2 * N + 4 * H + A); }

void mamba3_tile(int64_t L, int64_t next, int64_t W, int64_t H, int64_t A, const float *restrict proj,
                 const float *c_bias, const float *b_bias, const float *skip, const float *dt_bias,
                 const float *b_weight, const float *c_weight, float eps, float *R, float *scale,
                 double *theta, float *restrict work, float *out, int64_t out_stride) {
  const int64_t inner = H * P, at_b = 2 * inner, at_c = at_b + N, at_dt = at_c + N, total = L + next;
  float *k = work, *q = k + (L + 1) * N, *dt = q + (L + 1) * N, *decay = dt + (L + 1) * H,
        *gamma = decay + (L + 1) * H, *beta = gamma + (L + 1) * H, *turn = beta + (L + 1) * H;
  for (int64_t t = 0; t < total; ++t) {
    const float *row = proj + t * W, *d = row + at_dt;
    rms_norm(row + at_b, b_weight, eps, k + t * N);
    rms_norm(row + at_c, c_weight, eps, q + t * N);
    for (int64_t h = 0; h < H; ++h) {
      dt[t * H + h] = d[h] + dt_bias[h];
      decay[t * H + h] = d[H + h];
      gamma[t * H + h] = d[2 * H + h];
    }
    for (int64_t a = 0; a < A; ++a) turn[t * A + a] = d[3 * H + a];
  }
  /* Long dense loops: softplus(x) = log(1 + exp(x)) in double keeps small steps accurate. */
#pragma GCC ivdep
  for (int64_t i = 0; i < total * H; ++i) {
    const double step = log(1.0 + exp((double)dt[i]));
    double rate = -log(1.0 + exp((double)decay[i]));
    rate = rate < -1e-4 ? rate : -1e-4;
    const double trap = 1.0 / (1.0 + exp(-(double)gamma[i]));
    dt[i] = (float)step;
    decay[i] = (float)exp(rate * step);
    gamma[i] = (float)(step * trap);
    beta[i] = (float)(step * (1.0 - trap));
  }
#pragma GCC ivdep
  for (int64_t i = 0; i < total * A; ++i) { /* tanh(x) * pi */
    const float e = fast_exp(-2.0f * turn[i]);
    turn[i] = (float)(TWO_PI / 2) * ((1.0f - e) / (1.0f + e));
  }
  if (!next) memset(beta + L * H, 0, sizeof(float) * H);

  for (int64_t h = 0; h < H; ++h) {
    float *restrict Rh = R + h * N * P, c = scale[h];
    double *restrict th = theta + h * A;
    float qb[BLOCK][N], kb[BLOCK][N], y[BLOCK][P], angle[N], cs[N], sn[N], own[BLOCK], rd[BLOCK], up[BLOCK];
    static const float zero[P];
    const float *vb[BLOCK];
    int64_t t = 0;
    while (t < L) {
      int m = 0;
      for (; m < BLOCK && t + m < L; ++m) {
        const int64_t i = t + m;
        const float a = decay[i * H + h];
        if (c * a < 1e-15f) { /* fold the decay into R before c underflows */
          if (m) break;
          const float f = c * a;
          for (int j = 0; j < N * P; ++j) Rh[j] *= f;
          c = rd[m] = 1.0f;
        } else {
          c = rd[m] = c * a;
        }
        up[m] = (gamma[i * H + h] + beta[(i + 1) * H + h]) / c;
        vb[m] = proj + i * W + inner + h * P;
        for (int64_t j = 0; j < A; ++j) {
          th[j] += (double)turn[i * A + j] * (double)dt[i * H + h];
          th[j] -= TWO_PI * floor(th[j] * (1.0 / TWO_PI));
          angle[j] = (float)th[j];
        }
#pragma GCC ivdep
        for (int64_t j = 0; j < A; ++j) fast_sincos(angle[j], &sn[j], &cs[j]);
        for (int n = 0; n < N; ++n) qb[m][n] = q[i * N + n] + c_bias[h * N + n];
        for (int n = 0; n < N; ++n) kb[m][n] = k[i * N + n] + b_bias[h * N + n];
        rotate(qb[m], cs, sn, (int)A);
        rotate(kb[m], cs, sn, (int)A);
        own[m] = gamma[i * H + h] * dot(qb[m], kb[m]);
        for (int n = 0; n < N; ++n) qb[m][n] *= rd[m];
        for (int n = 0; n < N; ++n) kb[m][n] *= up[m];
      }
      for (int b = m; b < BLOCK; ++b) memset(qb[b], 0, sizeof(qb[b]));
      memset(y, 0, sizeof(y));
      read_state(m, qb, Rh, y);
      for (int b = 0; b < m; ++b) {
        const float *restrict v = vb[b];
        const float direct = own[b] + skip[h];
        vf acc[COLS];
        for (int j = 0; j < COLS; ++j) acc[j] = CVEC(y[b] + j * VL) + direct * CVEC(v + j * VL);
        for (int s = 0; s < b; ++s) {
          const float w = dot(qb[b], kb[s]);
          for (int j = 0; j < COLS; ++j) acc[j] += w * CVEC(vb[s] + j * VL);
        }
        for (int j = 0; j < COLS; ++j) VEC(y[b] + j * VL) = acc[j];
        const float *restrict z = proj + (t + b) * W + h * P;
        float *restrict o = out + (t + b) * out_stride + h * P;
#pragma GCC ivdep
        for (int p = 0; p < P; ++p) o[p] = y[b][p] * (z[p] / (1.0f + fast_exp(-z[p])));
      }
      for (int b = m; b < BLOCK; ++b) {
        memset(kb[b], 0, sizeof(kb[b]));
        vb[b] = zero;
      }
      update_state(kb, vb, Rh);
      t += m;
    }
    scale[h] = c;
  }
}

/* Depthwise 1-D convolution with zero padding on (length, channels) rows, w: kernel x channels.
 * Avoids transposing the sequence for a channels-first convolution. */
void depthwise_channels_last(int64_t L, int64_t C, int64_t K, int64_t dilation, const float *restrict x,
                             const float *restrict w, const float *restrict bias, float *restrict out) {
  const int64_t pad = dilation * (K / 2);
  for (int64_t t = 0; t < L; ++t) {
    float *restrict o = out + t * C;
    memcpy(o, bias, sizeof(float) * C);
    for (int64_t k = 0; k < K; ++k) {
      const int64_t source = t - pad + k * dilation;
      if (source < 0 || source >= L) continue;
      const float *restrict a = x + source * C, *restrict b = w + k * C;
#pragma GCC ivdep
      for (int64_t c = 0; c < C; ++c) o[c] += a[c] * b[c];
    }
  }
}
