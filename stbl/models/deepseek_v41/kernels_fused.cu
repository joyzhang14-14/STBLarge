// split_engine.py: stbl/kernels.cu lines 2520-2786, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/gemv_fp8_block.cuh"
#include "ops/gemv_n.cuh"
#include "ops/hc_mhc.cuh"
#include "ops/swiglu.cuh"

// ---- fused small kernels (STBL_FUSE) -----------------------------------------------------------------
// Each one does in one launch what a sequence of the kernels above does, with the same arithmetic per value (same
// expressions, same per-thread sum order, same reductions), so the results are bit for bit those of the sequence.

// act_quant_fp8 of one value per lane, the 32 lanes of the warp holding one aligned 32-value block (k_act_quant_fp8).
__device__ __forceinline__ float quant8_warp(float v) {
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    return bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}

// fp4_act_quant with E8M0 scales over the warp's 32 values (k_act_quant_fp4, block 32, e4m3_scale 0).
__device__ __forceinline__ float quant4_warp(float v) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    a = fmaxf(a, 6.f * exp2f(-126.f));
    const float s = pow2_ceil(a * (1.0f / 6.0f));
    return bf16r(fp4_round(fminf(fmaxf(v / s, -6.f), 6.f)) * s);
}

// RoPE of the lane's value at column d of a `width`-wide head row (last `rope` columns rotated, adjacent pairs in adjacent
// lanes), cs = the position's (cos, sin) pairs; as k_rope.
__device__ __forceinline__ float rope_lane(float v, int d, int width, int rope, const float *cs, int inverse) {
    const float o = __shfl_xor_sync(0xffffffffu, v, 1);
    if (d < width - rope) return v;
    const int p = (d - (width - rope)) / 2;
    const float c = cs[2 * p], s = inverse ? -cs[2 * p + 1] : cs[2 * p + 1];
    // k_rope's contractions spelled out (the compiler picks other ones here): fma(a, s, b c) and fma(a, c, -(b s))
    if (d & 1) {
        const float a = o, b = v;
        return bf16r(fmaf(a, s, __fmul_rn(b, c)));
    }
    const float a = v, b = o;
    return bf16r(fmaf(a, c, -__fmul_rn(b, s)));
}

// k_rms_norm on PER values per thread already in v[] (thread t: i = t + 256 k), 256 threads: returns r.
template <int PER>
__device__ __forceinline__ float norm_r(const float (&v)[PER], int dim, float eps) {
    __shared__ float part[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) s += v[k] * v[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    return rsqrtf(part[0] / dim + eps);
}

// hc_pre (t0 = bf16(sum_j pre[j] x[j])) then RMSNorm (out) and, if q, act_quant_fp8 of out into q. One block of 256 per
// position (blockIdx.x), dim <= 256 PER, dim % 256 == 0.
template <int PER, int HC>
__device__ __forceinline__ void hc_pre_norm_block(int p, float *out, float *q, float *t0, const float *x, const float *pre,
                                                  const float *weight, int hc, int dim, float eps) {
    out += (size_t)p * dim, t0 += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int d = threadIdx.x + 256 * k;
        v[k] = 0.f;
        if (d < dim) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < HC; j++) s = __fadd_rn(s, hc_product_rn(pre[j], x[(size_t)j * dim + d]));
            v[k] = bf16r(s);
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) t0[threadIdx.x + 256 * k] = v[k];
    float wt[PER];  // the weights in flight during the reduction
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = norm_r<PER>(v, dim, eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            const float o = bf16r(wt[k] * (v[k] * r));
            out[i] = o;
            if (q) q[i] = quant8_warp(o);
        }
    }
}

template <int PER, int HC>
__global__ void __launch_bounds__(256) k_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre,
                                                     const float *weight, int hc, int dim, float eps) {
    pdl_wait();
    hc_pre_norm_block<PER, HC>(blockIdx.x, out, q, t0, x, pre, weight, hc, dim, eps);
}

// STBL_HC_FUSE: k_hc_dot_pos<NP> + k_hc_mixes + k_hc_pre_norm<PER, 4> in one launch, each value computed by the same code
// as there. Blocks 0 .. mix + NP - 1: k_hc_dot_pos's blocks;
// the last of them to finish runs the Sinkhorn of position p in warp p from g_hc_part (k_hc_mixes). Blocks mix + NP + p:
// hc_pre_norm of position p, from pre_in (written before this launch; it reads none of this launch's outputs).
__device__ unsigned g_hc_done;  // k_hc_fused's dot blocks finished; the last one sets it back to 0

// k_hc_fused's dot block b < 24 + NP (hc 4), then the Sinkhorn in the last one to finish (counted in *done, reset by it)
template <int NP>
__device__ __forceinline__ void hc_dot_sinkhorn(HcSmem<NP> &sm, unsigned *done, float *pre, float *post, float *comb,
                                                const float *scale, const float *base, int iters, float hc_eps, float eps,
                                                const float *x, const float *fn, int dim, int b) {
    constexpr int HC = 4, mix = (2 + HC) * HC;
    const int n = HC * dim;
    hc_dot_block<NP>(sm, x, fn, n, mix, b);
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == mix + NP - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float mixes[NP][65];
    const int w = threadIdx.x / 32;
    if (threadIdx.x == 0) *done = 0;
    if (w >= NP) return;
    for (int i = threadIdx.x & 31; i <= mix; i += 32) mixes[w][i] = __ldcg(g_hc_part + w * 65 + i);
    __syncwarp();
    hc_sinkhorn_warp<HC>(pre + w * HC, post + w * HC, comb + w * HC * HC, mixes[w], scale, base, HC, dim, iters, eps, hc_eps);
}

template <int NP, int PER>
__global__ void __launch_bounds__(256) k_hc_fused(float *pre, float *post, float *comb, const float *scale, const float *base,
                                                  int iters, float hc_eps, float *out, float *q, float *t0, const float *pre_in,
                                                  const float *weight, float eps, const float *x, const float *fn, int dim) {
    constexpr int HC = 4, mix = (2 + HC) * HC;
    const int b = blockIdx.x;
    pdl_wait();
    if (b >= mix + NP) {
        hc_pre_norm_block<PER, HC>(b - mix - NP, out, q, t0, x, pre_in, weight, HC, dim, eps);
        return;
    }
    __shared__ HcSmem<NP> sm;
    hc_dot_sinkhorn<NP>(sm, &g_hc_done, pre, post, comb, scale, base, iters, hc_eps, eps, x, fn, dim, b);
}

// STBL_HC_RIDE: k_hc_fused's dot + Sinkhorn blocks (b < 24 + NC, numbered as there) in front of a GEMV's blocks, in one
// grid of 256-thread blocks; each block runs its own code (the GEMV blocks numbered from 0 as in their own launch), the two
// sharing the kernel's shared memory. The hc blocks wait for the previous kernel (they read x) and let the next one launch
// only by exiting, after their writes.
__device__ unsigned g_hc_ride_done;  // the hc blocks of a ride launch finished; the last one sets it back to 0
template <int NC>
union RideSmem {
    CvSmem<NC> g;
    HcSmem<NC> h;
};
template <int NP>
__device__ __forceinline__ void hc_ride_block(HcSmem<NP> &sm, const StblHcRide &r) {
#ifndef STBL_HIP  // no programmatic dependent launch on HIP: plain launches serialize (ops/common.cuh pdl_wait)
    cudaGridDependencySynchronize();
#endif
    hc_dot_sinkhorn<NP>(sm, &g_hc_ride_done, r.pre, r.post, r.comb, r.scale, r.base, r.iters, r.hc_eps, r.eps, r.x, r.fn, r.dim,
                        blockIdx.x);
}
// one column: the residency of k_gemv_fp8 / k_gemv_fp8_m kept (the hc blocks' registers spill instead)
__global__ void __launch_bounds__(256, 5) k_gemv_fp8_hc(StblHcRide r, float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                              int round_out) {
    __shared__ HcSmem<1> sm;
    if (blockIdx.x < 25) return hc_ride_block<1>(sm, r);
    gemv_fp8(y, w, scale, x, rows, k, round_out, blockIdx.x - 25);
}
__global__ void __launch_bounds__(256, 6) k_gemv_fp8_m_hc(StblHcRide r, GemvM g, const float *x, int k) {
    __shared__ HcSmem<1> sm;
    if (blockIdx.x < 25) return hc_ride_block<1>(sm, r);
    const GemvSel m = gm_pick(g, blockIdx.x - 25);
    gemv_fp8(m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_hc(StblHcRide r, float *y, const uint8_t *w, const uint8_t *scale,
                                                           const float *x, int rows, int k, int round_out) {
    __shared__ RideSmem<NC> sm;
    if (blockIdx.x < 24 + NC) return hc_ride_block<NC>(sm.h, r);
    gemv_fp8_cv<NC>(sm.g, y, w, scale, x, rows, k, round_out, blockIdx.x - (24 + NC));
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_m_hc(StblHcRide r, GemvM g, const float *x, int k) {
    __shared__ RideSmem<NC> sm;
    if (blockIdx.x < 24 + NC) return hc_ride_block<NC>(sm.h, r);
    const GemvSel m = gm_pick(g, blockIdx.x - (24 + NC));
    gemv_fp8_cv<NC>(sm.g, m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}

// RMSNorm of row blockIdx.x (out), then: q != null: act_quant_fp8 of out into q; cs != null: RoPE of out's last `rope`
// columns (one head of width dim) at position (pos0 ? *pos0 : 0) + blockIdx.x of the table cs, then act_quant_fp8 in place.
template <int PER>
__global__ void __launch_bounds__(256) k_norm_q(float *out, float *q, const float *x, const float *weight, int dim, float eps,
                                                const float *cs, const int *pos0, int rope) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, x += (size_t)p * dim;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        v[k] = i < dim ? x[i] : 0.f;
    }
    float wt[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = norm_r<PER>(v, dim, eps);
    if (cs) cs += ((pos0 ? (size_t)*pos0 : 0) + p) * rope;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            float o = bf16r(wt[k] * (v[k] * r));
            if (cs) {
                o = quant8_warp(rope_lane(o, i, dim, rope, cs, 0));
                out[i] = o;
            } else {
                out[i] = o;
                if (q) q[i] = quant8_warp(o);
            }
        }
    }
}

// RoPE (k_rope: last `rope` of each `width` columns, position (pos0 ? *pos0 : 0) + blockIdx.y of the table cs; rows of
// position y at x + y xstride, heads * width values) then in place act_quant: fp4 = 0 FP8 (k_act_quant_fp8), 1 FP4 with
// E8M0 scales per 32 (k_act_quant_fp4), -1 none (the RoPE alone, for tests). width % 32 == 0.
__global__ void k_rope_quant(float *x, size_t xstride, const float *cs, const int *pos0, int heads, int width, int rope,
                             int inverse, int fp4) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * width) return;  // whole warps: heads * width % 32 == 0
    x += blockIdx.y * xstride;
    cs += ((pos0 ? (size_t)*pos0 : 0) + blockIdx.y) * rope;
    const float v = rope_lane(x[i], i % width, width, rope, cs, inverse);
    x[i] = fp4 < 0 ? v : fp4 ? quant4_warp(v) : quant8_warp(v);
}

// launches k2 / k5 / k20 by dim / 256 (the k_hc_pre_norm / k_norm_q instances); 0 when none fits
template <class K2, class K5, class K20>
static int per_launch(int dim, K2 k2, K5 k5, K20 k20) {
    if (dim % 256) return 0;
    switch (dim / 256) {
        case 2: k2(); return 1;
        case 5: k5(); return 1;
        case 20: k20(); return 1;
    }
    return 0;
}

// k_swiglu then act_quant_fp8 of the outputs (segments of n % 32 == 0 values) into q (may be g or u's segment space of
// out); out (if given) also gets the unquantized values.
__global__ void k_swiglu_q(float *out, float *q, const float *g, const float *u, Weights weights, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;  // whole warps: n % 32 == 0
    const float weight = weights.w[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    g += at, u += at, q += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    const float o = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
    if (out) out[at + i] = o;
    q[i] = quant8_warp(o);
}

extern "C" {

// STBL_HC_RIDE
int stbl_hc_ride_ok(int hc, int dim, const float *x, const float *fn, int n) {
    return !kernels_old() && hc == 4 && dim == 20 * 256 && n >= 1 && n <= 8 && !(((uintptr_t)x | (uintptr_t)fn) & 15);
}
static bool ride_ok(const StblHcRide *r, int n) {
    return stbl_hc_ride_ok(r->hc, r->dim, r->x, r->fn, n) && (n == 1 || !kernels_old(2));
}
int stbl_gemv_fp8_n_hc(const StblHcRide *r, float *y, const void *w, const void *scale, const float *x, int rows, int k,
                       int round_out, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25 + GRID(rows, 8), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
#define FP8C(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c + GRID(rows, 16), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
        FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
    }
    return 1;
}
int stbl_gemv_multi_hc(const StblHcRide *r, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                       const int *round_out, const float *x, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || !ride_ok(r, n)) return 0;
    const int per = n > 1 ? 16 : 8;  // rows per block, as in stbl_gemv_multi
    GemvM g = {};
    for (int i = 0; i < nm; i++) {
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = (const uint8_t *)s[i];
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    switch (n) {
        case 1: launch(k_gemv_fp8_m_hc, 25 + nb, 256, 0, st, *r, g, x, k); break;
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m_hc<c>, 24 + c + nb, 256, 0, st, *r, g, x, k); break;
        FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
    }
    return 1;
}
int stbl_hc_ride_alone(const StblHcRide *r, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
#define HA(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
        HA(2) HA(3) HA(4) HA(5) HA(6) HA(7) HA(8)
#undef HA
    }
    return 1;
}

// ---- fused small kernels (STBL_FUSE); each returns 0 (nothing queued) when the shape is not covered ----
int stbl_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim,
                     float eps, int n, cudaStream_t st) {
#define HPN(P) [&] { launch(k_hc_pre_norm<P, 4>, n, 256, 0, st, out, q, t0, x, pre, weight, hc, dim, eps); }
    if (hc != 4) return 0;
    return per_launch(dim, HPN(2), HPN(5), HPN(20));
#undef HPN
}
// stbl_hc_mixes_n (norm_eps = eps) then stbl_hc_pre_norm(out, q, t0, x, pre_in, weight, ...) in one launch (k_hc_fused)
int stbl_hc_fused(float *pre, float *post, float *comb, float *out, float *q, float *t0, const float *x, const float *fn,
                  const float *scale, const float *base, const float *pre_in, const float *weight, int hc, int dim, int iters,
                  float eps, float hc_eps, int n, cudaStream_t st) {
    if (kernels_old() || hc != 4 || dim != 20 * 256 || n < 1 || n > 8 || (((uintptr_t)x | (uintptr_t)fn) & 15)) return 0;
    switch (n) {
#define HF(c) case c: launch(k_hc_fused<c, 20>, 24 + 2 * c, 256, 0, st, pre, post, comb, scale, base, iters, hc_eps, out, q, t0, pre_in, weight, eps, x, fn, dim); break;
        HF(1) HF(2) HF(3) HF(4) HF(5) HF(6) HF(7) HF(8)
#undef HF
    }
    return 1;
}
int stbl_norm_q(float *out, float *q, const float *x, const float *weight, int rows, int dim, float eps, const float *cs,
                const int *pos0, int rope, cudaStream_t st) {
#define NQ(P) [&] { launch(k_norm_q<P>, rows, 256, 0, st, out, q, x, weight, dim, eps, cs, pos0, rope); }
    return per_launch(dim, NQ(2), NQ(5), NQ(20));
#undef NQ
}
int stbl_rope_quant_n(float *x, size_t xstride, const float *cs, const int *pos0, int n, int heads, int width, int rope,
                      int inverse, int fp4, cudaStream_t st) {
    if (width % 32 || rope % 2 || rope > width) return 0;
    launch(k_rope_quant, dim3(GRID(heads * width, 256), n), 256, 0, st, x, xstride, cs, pos0, heads, width, rope, inverse, fp4);
    return 1;
}
int stbl_swiglu_q_batch(float *out, float *q, const float *g, const float *u, const float *weights, int count, float limit,
                        int n, cudaStream_t st) {
    if (n % 32) return 0;
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu_q, dim3(GRID(n, 256), count), 256, 0, st, out, q, g, u, ws, limit, n);
    return 1;
}

}  // extern "C"
