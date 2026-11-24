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

#define BLOCK 8
#define TWO_PI 6.283185307179586476925286766559

static void read_state(int m, float q[BLOCK][N], const float *restrict R, float y[BLOCK][P]) {
  for (int n = 0; n < N; n += 8)
    for (int b = 0; b < m; ++b) {
      const float *restrict c = q[b] + n, *restrict r = R + n * P;
      float *restrict out = y[b];
#pragma GCC ivdep
      for (int p = 0; p < P; ++p)
        out[p] += c[0] * r[p] + c[1] * r[P + p] + c[2] * r[2 * P + p] + c[3] * r[3 * P + p] +
                  c[4] * r[4 * P + p] + c[5] * r[5 * P + p] + c[6] * r[6 * P + p] + c[7] * r[7 * P + p];
    }
}

static void update_state(float k[BLOCK][N], const float *const v[BLOCK], float *restrict R) {
  const float *restrict v0 = v[0], *restrict v1 = v[1], *restrict v2 = v[2], *restrict v3 = v[3],
              *restrict v4 = v[4], *restrict v5 = v[5], *restrict v6 = v[6], *restrict v7 = v[7];
  for (int n = 0; n < N; ++n) {
    float *restrict r = R + n * P;
    const float k0 = k[0][n], k1 = k[1][n], k2 = k[2][n], k3 = k[3][n], k4 = k[4][n], k5 = k[5][n],
                k6 = k[6][n], k7 = k[7][n];
#pragma GCC ivdep
    for (int p = 0; p < P; ++p)
      r[p] += k0 * v0[p] + k1 * v1[p] + k2 * v2[p] + k3 * v3[p] + k4 * v4[p] + k5 * v5[p] + k6 * v6[p] + k7 * v7[p];
  }
}

static float dot(const float *restrict x, const float *restrict y) {
  float s = 0;
  for (int n = 0; n < N; ++n) s += x[n] * y[n];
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

/* proj: (L + next) x W rows [z, v, b, c, dt, a, trap, angles]; work: at least mamba3_work() floats.
 * R: H x N x P, c: H, theta: H x A carry the state; out: L x (H P). */
int64_t mamba3_work(int64_t L, int64_t H, int64_t A) { return (L + 1) * (2 * N + 4 * H + A); }

void mamba3_tile(int64_t L, int64_t next, int64_t W, int64_t H, int64_t A, const float *restrict proj,
                 const float *c_bias, const float *b_bias, const float *skip, const float *dt_bias,
                 const float *b_weight, const float *c_weight, float eps, float *R, float *scale,
                 double *theta, float *restrict work, float *restrict out) {
  const int64_t inner = H * P, at_b = 2 * inner, at_c = at_b + N, at_dt = at_c + N, total = L + next;
  float *k = work, *q = k + (L + 1) * N, *dt = q + (L + 1) * N, *decay = dt + (L + 1) * H,
        *gamma = decay + (L + 1) * H, *beta = gamma + (L + 1) * H, *turn = beta + (L + 1) * H;
  for (int64_t t = 0; t < total; ++t) {
    const float *row = proj + t * W, *d = row + at_dt;
    rms_norm(row + at_b, b_weight, eps, k + t * N);
    rms_norm(row + at_c, c_weight, eps, q + t * N);
#pragma GCC ivdep
    for (int64_t h = 0; h < H; ++h) {
      const double step = log(1.0 + exp((double)(d[h] + dt_bias[h])));
      double rate = -log(1.0 + exp((double)d[H + h]));
      rate = rate < -1e-4 ? rate : -1e-4;
      const double trap = 1.0 / (1.0 + exp(-(double)d[2 * H + h]));
      dt[t * H + h] = (float)step;
      decay[t * H + h] = (float)exp(rate * step);
      gamma[t * H + h] = (float)(step * trap);
      beta[t * H + h] = (float)(step * (1.0 - trap));
    }
#pragma GCC ivdep
    for (int64_t a = 0; a < A; ++a) { /* tanh(x) * pi */
      const float e = expf(-2.0f * row[at_dt + 3 * H + a]);
      turn[t * A + a] = (float)(TWO_PI / 2) * ((1.0f - e) / (1.0f + e));
    }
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
        for (int64_t j = 0; j < A; ++j) cs[j] = cosf(angle[j]);
#pragma GCC ivdep
        for (int64_t j = 0; j < A; ++j) sn[j] = sinf(angle[j]);
        for (int n = 0; n < N; ++n) qb[m][n] = q[i * N + n] + c_bias[h * N + n];
        for (int n = 0; n < N; ++n) kb[m][n] = k[i * N + n] + b_bias[h * N + n];
        rotate(qb[m], cs, sn, (int)A);
        rotate(kb[m], cs, sn, (int)A);
        own[m] = gamma[i * H + h] * dot(qb[m], kb[m]);
        for (int n = 0; n < N; ++n) qb[m][n] *= rd[m];
        for (int n = 0; n < N; ++n) kb[m][n] *= up[m];
      }
      memset(y, 0, sizeof(y));
      read_state(m, qb, Rh, y);
      for (int b = 0; b < m; ++b) {
        const float *restrict v = vb[b];
        const float direct = own[b] + skip[h];
        for (int p = 0; p < P; ++p) y[b][p] += direct * v[p];
        for (int s = 0; s < b; ++s) {
          const float w = dot(qb[b], kb[s]), *restrict vs = vb[s];
          for (int p = 0; p < P; ++p) y[b][p] += w * vs[p];
        }
        const float *restrict z = proj + (t + b) * W + h * P;
        float *restrict o = out + (t + b) * inner + h * P;
#pragma GCC ivdep
        for (int p = 0; p < P; ++p) o[p] = y[b][p] * (z[p] / (1.0f + expf(-z[p])));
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
