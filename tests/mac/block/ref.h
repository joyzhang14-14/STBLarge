// CPU references of the block module, written from the official implementation
// (~/models/DeepSeek-V4.1-Flash-1214/inference/model.py and kernel.py):
//   Block.hc_mixes / kernel.hc_split_sinkhorn, Block.hc_pre, Block.hc_post, RMSNorm, Gate.forward, Expert.forward,
//   kernel.act_quant (block 32, ue8m0 scales), kernel.fp8_gemm, MoE.forward's sum, ParallelHead.
// Two kinds: FP64 ("what the math is", for the dot products and the nonlinear functions) and FP32 mirrors of the elementwise
// steps with the official BF16 rounding points (torch's order of operations), which the kernels must match bit for bit.
#pragma once
#include <math.h>

#include <algorithm>
#include <vector>

#include "util.h"

// ---- mHC ----
// Block.hc_mixes + hc_split_sinkhorn in FP64. x [hc*dim] (one position), fn [mix][hc*dim].
inline void ref_hc_mixes(const float *x, const float *fn, const float *scale, const float *base, int hc, int dim, int iters,
                         double norm_eps, double hc_eps, double *pre, double *post, double *comb) {
    const int n = hc * dim, mix = (2 + hc) * hc;
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const double rs = 1.0 / sqrt(ss / n + norm_eps);
    std::vector<double> m(mix);
    for (int r = 0; r < mix; r++) {
        double a = 0;
        for (int i = 0; i < n; i++) a += (double)fn[(size_t)r * n + i] * x[i];
        m[r] = a * rs;
    }
    for (int j = 0; j < hc; j++) {
        pre[j] = 1 / (1 + exp(-(m[j] * scale[0] + base[j]))) + hc_eps;
        post[j] = 2 / (1 + exp(-(m[j + hc] * scale[1] + base[j + hc])));
    }
    std::vector<double> c(hc * hc);
    for (int j = 0; j < hc; j++) {
        double mx = -INFINITY;
        for (int k = 0; k < hc; k++) c[j * hc + k] = m[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k], mx = std::max(mx, c[j * hc + k]);
        double s = 0;
        for (int k = 0; k < hc; k++) c[j * hc + k] = exp(c[j * hc + k] - mx), s += c[j * hc + k];
        for (int k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + hc_eps;
    }
    auto colnorm = [&] {
        for (int k = 0; k < hc; k++) {
            double s = 0;
            for (int j = 0; j < hc; j++) s += c[j * hc + k];
            for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
        }
    };
    colnorm();
    for (int it = 0; it < iters - 1; it++) {
        for (int j = 0; j < hc; j++) {
            double s = 0;
            for (int k = 0; k < hc; k++) s += c[j * hc + k];
            for (int k = 0; k < hc; k++) c[j * hc + k] /= s + hc_eps;
        }
        colnorm();
    }
    for (int i = 0; i < hc * hc; i++) comb[i] = c[i];
}

// Block.hc_pre: t[d] = bf16(sum_j pre[j] * x[j][d]) (FP32 products, added in j order: torch's sum over 4)
inline void ref_hc_pre(const float *x, const float *pre, int hc, int dim, float *t) {
    for (int d = 0; d < dim; d++) {
        volatile float s = pre[0] * x[d];
        for (int j = 1; j < hc; j++) {
            volatile float p = pre[j] * x[(size_t)j * dim + d];
            s = s + p;
        }
        t[d] = bf16r_h(s);
    }
}
// RMSNorm: bf16(w * (x * rsqrt(mean(x^2) + eps))) with the mean in FP64 and rsqrt rounded once to FP32
inline void ref_rms_norm(const float *x, const uint16_t *w, int dim, double eps, float *out) {
    double ss = 0;
    for (int d = 0; d < dim; d++) ss += (double)x[d] * x[d];
    const float r = (float)(1.0 / sqrt(ss / dim + eps));
    for (int d = 0; d < dim; d++) {
        volatile float a = x[d] * r;
        out[d] = bf16r_h(bf16_val(w[d]) * a);
    }
}
// Block.hc_post: out[j][d] = bf16(post[j] * y[d] + sum_i comb[i][j] * res[i][d]) (i sum first, in order)
inline void ref_hc_post(const float *y, const float *res, const float *post, const float *comb, int hc, int dim, float *out) {
    for (int j = 0; j < hc; j++)
        for (int d = 0; d < dim; d++) {
            volatile float s = comb[0 * hc + j] * res[d];
            for (int i = 1; i < hc; i++) {
                volatile float p = comb[i * hc + j] * res[(size_t)i * dim + d];
                s = s + p;
            }
            volatile float a = post[j] * y[d];
            out[(size_t)j * dim + d] = bf16r_h(a + s);
        }
}
// MoE.forward's y: fp32 zeros, += each routed output in ascending expert id, += shared, to BF16
inline void ref_moe_sum(const float *routed, const int *ids, int K, const float *shared, int dim, float *y) {
    std::vector<int> ord(K);
    for (int s = 0; s < K; s++) ord[s] = s;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    for (int d = 0; d < dim; d++) {
        float v = 0.f;
        for (int s = 0; s < K; s++) v += routed[(size_t)ord[s] * dim + d];
        y[d] = bf16r_h(v + shared[d]);
    }
}

// ---- dot products ----
// y = W . x in FP64 and sum |W_i x_i| (the scale of the FP32 rounding error) for a BF16 row
inline void ref_dot_bf16(const uint16_t *w, const float *x, int k, double *y, double *mag) {
    double a = 0, m = 0;
    for (int i = 0; i < k; i++) {
        const double p = (double)bf16_val(w[i]) * x[i];
        a += p, m += fabs(p);
    }
    *y = a, *mag = m;
}
// FP32 rounding allowance: |computed - exact| <= gamma(m) * sum |w_i x_i|, m roundings per product at most
inline double gamma_m(double m) { return m * 0x1p-24 / (1 - m * 0x1p-24); }

// Gate.forward's scores: sqrt(softplus(x . w)) (torch softplus, threshold 20) in FP64
inline double ref_sqrt_softplus(double v) { return sqrt(v > 20 ? v : log1p(exp(v))); }

// ---- FP8 ----
// act_quant(x, 32, ue8m0) and back (the official kernel's FP32 arithmetic), count % 32 == 0
inline void ref_act_quant(const float *x, int count, float *xq) {
    for (int b = 0; b < count / 32; b++) {
        float amax = 0.f;
        for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(x[b * 32 + i]));
        amax = std::max(amax, 1e-4f);
        const float t = amax * (1.0f / 448.0f);
        const uint32_t bb = fbits(t);
        const int e = (int)((bb >> 23) & 0xff) - 127 + ((bb & 0x7fffffu) != 0);
        const float s = ldexpf(1.f, e);
        for (int i = 0; i < 32; i++) xq[b * 32 + i] = e4m3_round_h(std::min(std::max(x[b * 32 + i] / s, -448.f), 448.f)) * s;
    }
}
// fp8_gemm on dequantized activations: y = sum_b (sum_i xq_i w_i) * sw[b] in FP64, and sum |.| of the products
inline void ref_dot_fp8(const uint8_t *w, const uint8_t *srow, const float *xq, int k, double *y, double *mag) {
    double a = 0, m = 0;
    for (int i = 0; i < k; i++) {
        const double p = (double)e4m3_val(w[i]) * e8m0_val(srow[i / 32]) * xq[i];
        a += p, m += fabs(p);
    }
    *y = a, *mag = m;
}
// Expert.forward's x before w2 (shared expert): bf16(silu(min(g, lim)) * clamp(u, -lim, lim)), silu = g / (1 + exp(-g))
inline float ref_swiglu(float g, float u, float lim) {
    u = std::min(std::max(u, -lim), lim);
    g = std::min(g, lim);
    volatile float e = expf(-g);
    volatile float d = 1.f + e;
    volatile float si = g / d;
    return bf16r_h(si * u);
}
