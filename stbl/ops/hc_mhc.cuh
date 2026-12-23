// ops/hc_mhc.cuh: what other compile units use of ops/hc_mhc.cu (S10): mHC's dot blocks and Sinkhorn
// (models/deepseek_v41/kernels_fused.cu; each compile unit has its own g_hc_part, written and read within one launch or
// by the kernels of one unit).
#pragma once
#include "ops/common.cuh"

namespace {

// Preserve the BF16 model's separate FP32 roundings. HIP Clang can contract
// __fadd_rn(sum, __fmul_rn(a, b)) into v_fmac_f32 even for explicit intrinsics.
__device__ __forceinline__ float hc_product_rn(float a, float b) {
    float product = __fmul_rn(a, b);
#if defined(STBL_HIP) && defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(product));  // register-only barrier, no memory or wave synchronization
#endif
    return product;
}

// Hyper-connection mixes: mixes[m] = (hc_fn[m] . x) * rsqrt(mean(x^2) + eps) over the flattened
// hc*dim stream, then the official hc_split_sinkhorn. One block of 256 threads.
// The mix dot products, one block per row (its first warp: lane-strided sums, then the warp tree), and
// as row `mix` the sum of squares (256 threads, warp sums added in order): the order of the validated
// single-block kernel, spread over mix + 1 blocks. One result buffer: the engine runs one stream.
__device__ float g_hc_part[8 * 65];  // [position][row]; blockIdx.y / blockIdx.x of the kernels below

// k_hc_dot's sums with fn read once for all positions and the loads spread over the whole block: block m < mix takes row m
// of fn for the NP positions, the row and the positions' x passing through shared memory kHcChunk values at a time (every
// thread keeping the next chunks in flight in registers) while warp p adds position p's products (each lane its values
// i = lane + 32t, in order, as before); block mix + p is position p's sum of squares, as before. Needs n % 4 == 0 and
// 16-byte aligned fn and x.
constexpr int kHcChunk = 1024;

// block b of k_hc_dot_pos (also block b of k_hc_fused); its shared memory comes from the kernel (HcSmem)
template <int NP>
struct HcSmem {
    float4 sf[kHcChunk / 4], sx[NP][kHcChunk / 4];
    float part[8];
};
template <int NP>
__device__ __forceinline__ void hc_dot_block(HcSmem<NP> &sm, const float *x, const float *fn, int n, int mix, int b) {
    constexpr int A = 12 / (1 + NP) > 2 ? 12 / (1 + NP) : 2;  // chunks in flight
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (b >= mix) {
        const int p = b - mix;
        auto &part = sm.part;
        x += (size_t)p * n;
        float s = 0.f;
#pragma unroll 40
        for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
        s = warp_sum(s);
        if (lane == 0) part[warp] = s;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.f;
            for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
            g_hc_part[p * 65 + mix] = t;
        }
        return;
    }
    const int m = b;
    auto &sf = sm.sf;
    auto &sx = sm.sx;
    const float4 *f4 = (const float4 *)(fn + (size_t)m * n), *x4 = (const float4 *)x;
    const int n4 = n / 4;
    float4 rf[A], rx[A][NP];
    auto load = [&](int d, int c4) {
        const int i = c4 + threadIdx.x;  // kHcChunk / 4 == blockDim.x: one float4 of each per thread
        if (i < n4) {
            rf[d] = f4[i];
#pragma unroll
            for (int p = 0; p < NP; p++) rx[d][p] = x4[(size_t)p * n4 + i];
        }
    };
#pragma unroll
    for (int d = 0; d < A; d++) load(d, d * kHcChunk / 4);
    float a = 0.f;
    for (int c0 = 0; c0 < n; c0 += A * kHcChunk) {
#pragma unroll
        for (int d = 0; d < A; d++) {
            const int cc = c0 + d * kHcChunk;
            if (cc >= n) break;
            __syncthreads();
            sf[threadIdx.x] = rf[d];
#pragma unroll
            for (int p = 0; p < NP; p++) sx[p][threadIdx.x] = rx[d][p];
            __syncthreads();
            load(d, (cc + A * kHcChunk) / 4);
            if (warp < NP) {
                const float *pf = (const float *)sf, *px = (const float *)sx[warp];
                const int cnt = min(kHcChunk, n - cc);
#pragma unroll 16
                for (int i = lane; i < cnt; i += 32) a = fmaf(pf[i], px[i], a);
            }
        }
    }
    if (warp < NP) {
        a = warp_sum(a);
        if (lane == 0) g_hc_part[warp * 65 + m] = a;
    }
}

// k_hc_mixes's arithmetic for one position by one warp from mixes (its dot products and sum of squares): lane j * hc + k
// holds comb[j][k] and gathers its row or column by shuffles, adding in index order like the serial loops of the
// reference. HC: hc known at compile time (0: hc_rt), so the shuffles of a sum go out together.
template <int HC>
__device__ __forceinline__ void hc_sinkhorn_warp(float *pre, float *post, float *comb, const float *mixes, const float *scale,
                                                 const float *base, int hc_rt, int dim, int iters, float norm_eps, float hc_eps) {
    const int hc = HC ? HC : hc_rt, n = hc * dim, mix = (2 + hc) * hc;
    const int lane = threadIdx.x & 31, j = lane / hc, k = lane % hc;
    const float sq = rsqrtf(mixes[mix] / n + norm_eps);
    if (lane < hc) {
        pre[lane] = 1.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane] * sq, scale[0]), base[lane]))) + hc_eps;
        post[lane] = 2.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane + hc] * sq, scale[1]), base[lane + hc])));
    }
    const bool on = lane < hc * hc;
    float c = on ? __fadd_rn(__fmul_rn(mixes[2 * hc + lane] * sq, scale[2]), base[2 * hc + lane]) : 0.f;
    float mx = -INFINITY;
    for (int q = 0; q < hc; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, j * hc + q));
    c = expf(c - mx);
    float sum = 0.f;
    for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
    c = c / sum + hc_eps;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.f;
            for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
            c /= sum + hc_eps;
        }
        sum = 0.f;
        for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, q * hc + k);
        c /= sum + hc_eps;
    }
    if (on) comb[lane] = c;
}

}  // namespace
