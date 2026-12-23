// split_engine.py: stbl/kernels.cu lines 1034-1267, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/hc_mhc.cuh"

namespace {

__global__ void k_hc_dot(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    x += (size_t)blockIdx.y * n;
    float *part_out = g_hc_part + blockIdx.y * 65;
    __shared__ float part[8];
    const int m = blockIdx.x, lane = threadIdx.x & 31;
    if (m < mix) {
        if (threadIdx.x >= 32) return;
        float a = 0.f;
#pragma unroll 16
        for (int i = lane; i < n; i += 32) a += fn[(size_t)m * n + i] * x[i];  // unrolled: the loads go out together
        a = warp_sum(a);
        if (lane == 0) part_out[m] = a;
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = warp_sum(s);
    if (lane == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
        part_out[mix] = t;
    }
}

template <int NP>
__global__ void __launch_bounds__(256) k_hc_dot_pos(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    __shared__ HcSmem<NP> sm;
    hc_dot_block<NP>(sm, x, fn, n, mix, blockIdx.x);
}

// generic: deepseek
// stbl_lens_pre: rows 0 .. hc - 1 of fn (row hc: the sum of squares) dotted with each position's x, block (c, r) over column
// chunk c of kLensCh, into g_lens_part[position][r][c].
constexpr int kLensCh = 32;
// generic: deepseek
__device__ float g_lens_part[8 * 5 * kLensCh];
// generic: deepseek
__global__ void __launch_bounds__(256) k_lens_dot(const float *x, const float *fn, int n, int hc, int np) {
    pdl_wait();
    const int r = blockIdx.y, len = n / kLensCh, c0 = blockIdx.x * len, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float *f = fn + (size_t)r * n;
    float a[8] = {};
    for (int i = c0 + threadIdx.x; i < c0 + len; i += blockDim.x) {
        const float w = r < hc ? f[i] : 0.f;
#pragma unroll
        for (int p = 0; p < 8; p++)
            if (p < np) {
                const float v = x[(size_t)p * n + i];
                a[p] = fmaf(r < hc ? w : v, v, a[p]);
            }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int p = 0; p < 8; p++) {
        const float s = warp_sum(a[p]);
        if (lane == 0) part[warp][p] = s;
    }
    __syncthreads();
    if ((int)threadIdx.x < np) {
        float t = 0.f;
        for (int w = 0; w < 8; w++) t += part[w][threadIdx.x];
        g_lens_part[(threadIdx.x * 5 + r) * kLensCh + blockIdx.x] = t;
    }
}
// generic: deepseek
__global__ void k_lens_pre(float *pre, const float *scale, const float *base, int n, int hc, int np, float norm_eps,
                           float hc_eps) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t >= np * hc) return;
    const int p = t / hc, k = t % hc;
    const float *d = g_lens_part + (size_t)(p * 5 + k) * kLensCh, *q = g_lens_part + (size_t)(p * 5 + hc) * kLensCh;
    float a = 0.f, s = 0.f;
    for (int c = 0; c < kLensCh; c++) a += d[c], s += q[c];
    const float sq = rsqrtf(s / n + norm_eps);
    pre[p * hc + k] = 1.f / (1.f + expf(-(a * sq * scale[0] + base[k]))) + hc_eps;
}

__global__ void k_hc_mixes(float *pre, float *post, float *comb, const float *scale, const float *base, int hc,
                           int dim, int iters, float norm_eps, float hc_eps) {
    pdl_wait();
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x <= mix) mixes[threadIdx.x] = g_hc_part[blockIdx.x * 65 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;  // one warp from here
    hc_sinkhorn_warp<0>(pre, post, comb, mixes, scale, base, hc, dim, iters, norm_eps, hc_eps);
}

// hc_pre: out[d] = bf16(sum_j pre[j] * x[j][d]). Like torch: each product rounded, summed in j order
// (no FMA contraction), so the result matches the reference bit for bit.
__global__ void k_hc_pre(float *out, const float *x, const float *pre, int hc, int dim) {
    pdl_wait();
    out += (size_t)blockIdx.y * dim, x += (size_t)blockIdx.y * hc * dim, pre += blockIdx.y * hc;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float s = 0.f;
    for (int j = 0; j < hc; j++) s = __fadd_rn(s, hc_product_rn(pre[j], x[(size_t)j * dim + d]));
    out[d] = bf16r(s);
}

// hc_post: out[j][d] = bf16(post[j] * x[d] + sum_i comb[i][j] * res[i][d]), rounded step by step like
// torch (see hc_pre).
__global__ void k_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb,
                          int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    out += p * hc * dim, x += p * dim, res += p * hc * dim, post += p * hc, comb += p * hc * hc;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    const int j = i / dim, d = i % dim;
    float s = 0.f;
    for (int a = 0; a < hc; a++) s = __fadd_rn(s, hc_product_rn(comb[a * hc + j], res[(size_t)a * dim + d]));
    out[i] = bf16r(__fadd_rn(hc_product_rn(post[j], x[d]), s));
}

}  // namespace

extern "C" {

// n_pos <= 8 positions, each [hc][dim] in x, [hc] / [hc][hc] in pre, post, comb (bit for bit as one at a time).
void stbl_hc_mixes_n(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                     const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;  // mix <= 64
    if (!kernels_old() && n % 4 == 0 && !(((uintptr_t)x | (uintptr_t)fn) & 15))
        switch (n_pos) {
#define HCP(c) case c: launch(k_hc_dot_pos<c>, mix + c, 256, 0, st, x, fn, n, mix); break;
            HCP(1) HCP(2) HCP(3) HCP(4) HCP(5) HCP(6) HCP(7) HCP(8)
#undef HCP
        }
    else
        launch(k_hc_dot, dim3(mix + 1, n_pos), 256, 0, st, x, fn, n, mix);
    launch(k_hc_mixes, n_pos, 96, 0, st, pre, post, comb, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
int stbl_lens_pre(float *pre, const float *x, const float *fn, const float *scale, const float *base, int hc, int dim,
                  float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim;
    if (hc > 4 || n_pos < 1 || n_pos > 8 || n % kLensCh) return 0;
    launch(k_lens_dot, dim3(kLensCh, hc + 1), 256, 0, st, x, fn, n, hc, n_pos);
    launch(k_lens_pre, 1, 32, 0, st, pre, scale, base, n, hc, n_pos, norm_eps, hc_eps);
    return 1;
}
void stbl_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                   const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, cudaStream_t st) {
    stbl_hc_mixes_n(pre, post, comb, x, fn, scale, base, hc, dim, iters, norm_eps, hc_eps, 1, st);
}
void stbl_hc_pre_n(float *out, const float *x, const float *pre, int hc, int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_pre, dim3(GRID(dim, 256), n_pos), 256, 0, st, out, x, pre, hc, dim);
}
void stbl_hc_pre(float *out, const float *x, const float *pre, int hc, int dim, cudaStream_t st) {
    stbl_hc_pre_n(out, x, pre, hc, dim, 1, st);
}
void stbl_hc_post_n(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                    int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_post, dim3(GRID(hc * dim, 256), n_pos), 256, 0, st, out, x, res, post, comb, hc, dim);
}
void stbl_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                  int dim, cudaStream_t st) {
    stbl_hc_post_n(out, x, res, post, comb, hc, dim, 1, st);
}

}  // extern "C"
