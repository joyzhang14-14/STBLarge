// split_engine.py: stbl/kernels.cu lines 540-920, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/gemv_n.cuh"
#include "ops/gemv_fp8_block.cuh"
#include "ops/gemv_bf16.cuh"
#include "ops/expert_cols.cuh"
#include "core/head_rows.h"

namespace {

template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv(float *y, const uint8_t *w, const uint8_t *scale, const float *x,
                                                        int rows, int k, int round_out) {
    __shared__ CvSmem<NC> sm;
    gemv_fp8_cv<NC>(sm, y, w, scale, x, rows, k, round_out, blockIdx.x);
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_m(GemvM g, const float *x, int k) {
    __shared__ CvSmem<NC> sm;
    const GemvSel m = gm_pick(g);
    gemv_fp8_cv<NC>(sm, m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}

// The block's 8 rows share each 32-block chunk of the n inputs, staged in shared memory (each 32-value
// block padded to 36 floats so the lanes' 16-byte reads do not collide in a bank); the weights stream
// past the L1.
template <int NC>
__global__ void k_gemv_fp8_n(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                             int round_out) {
    pdl_wait();
    __shared__ __align__(16) float xs[NC][32 * 36];
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const bool live = r < rows;
    const uint8_t *wr = w + (size_t)min(r, rows - 1) * k;
    const uint8_t *sr = scale + (size_t)(min(r, rows - 1) / 32) * (k / 32);
    const int nblk = k / 32;
    float acc[NC] = {};
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0);
        __syncthreads();
        for (int i = threadIdx.x; i < NC * nb * 8; i += blockDim.x) {  // float4 units
            const int c = i / (nb * 8), j = i % (nb * 8), blk = j / 8, q = j % 8;
            *(float4 *)&xs[c][blk * 36 + q * 4] = *(const float4 *)(x + (size_t)c * k + (size_t)(kb0 + blk) * 32 + q * 4);
        }
        __syncthreads();
        float bs[NC] = {};
        if (live && lane < nb) {
            const int kb = kb0 + lane;
            const uint4 *wp = (const uint4 *)(wr + (size_t)kb * 32);
            const uint4 w0 = __ldcs(wp), w1 = __ldcs(wp + 1);
            const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float wf[32];
#pragma unroll
            for (int q = 0; q < 8; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) wf[q * 4 + b] = e4m3_value((wv[q] >> (8 * b)) & 0xff);
            const float s = e8m0(sr[kb]);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xb = &xs[c][lane * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                bs[c] = p[0] * s;
            }
        }
        for (int b = 0; b < nb; b++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] = __fadd_rn(acc[c], __shfl_sync(0xffffffffu, bs[c], b));
    }
    if (live && lane == 0)
#pragma unroll
        for (int c = 0; c < NC; c++) y[(size_t)c * rows + r] = round_out ? bf16r(acc[c]) : acc[c];
}

// bf16 (group_rows as in k_gemv_bf16; column c reads x + c * xs) and f32 weights, several columns.
template <typename W>
__global__ void k_gemv_wide_n(float *y, const W *w, const float *x, size_t xs, int rows, int k, int round_out,
                              int group_rows, int n) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const W *wr = w + (size_t)r * k;
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc[kCols] = {};
    if constexpr (sizeof(W) == 2) {
        // BF16 rows (k % 8 == 0, 16-byte aligned): the warp stages 1024 values at a time with 16-byte loads,
        // the next chunk loaded ahead into registers; each lane then takes its values i = lane + 32t from
        // shared memory in the same order as the strided loop
        __shared__ uint4 stage[8][128];
        const uint4 *src = (const uint4 *)wr;
        const int words = k / 8, warp = threadIdx.x / 32;
        uint4 next[4];
        auto load = [&](int w0) {
#pragma unroll
            for (int t = 0; t < 4; t++)
                if (w0 + lane + 32 * t < words) next[t] = __ldcs(src + w0 + lane + 32 * t);
        };
        load(0);
        for (int w0 = 0; w0 < words; w0 += 128) {
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 4; t++)
                if (w0 + lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
            if (w0 + 128 < words) load(w0 + 128);
            __syncwarp();
            const W *sb = (const W *)stage[warp];
            const int base = w0 * 8, cnt = min(1024, k - base);
#pragma unroll 8
            for (int i = lane; i < cnt; i += 32) {
                const float wv = to_f32(sb[i]);
#pragma unroll
                for (int c = 0; c < kCols; c++)
                    if (c < n) acc[c] += x[(size_t)c * xs + base + i] * wv;
            }
        }
    } else {
#pragma unroll 8
        for (int i = lane; i < k; i += 32) {  // unrolled: the loads go out together, the additions keep their order
            const float wv = to_f32(wr[i]);
#pragma unroll
            for (int c = 0; c < kCols; c++)
                if (c < n) acc[c] += x[(size_t)c * xs + i] * wv;
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) {
        if (c >= n) break;
        const float a = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// FP8 rows (e4m3 with an e8m0 scale per 32 x 32 block, the model's FP8 layout) in the strided order of the
// BF16 path of k_gemv_wide_n: every value e4m3 * 2^s is exact in BF16, so this gives bit for bit what that
// kernel gives on the BF16 copy, reading half the bytes. 2048 values per warp staged at a time (16-byte loads,
// the next chunk loaded ahead into registers). Needs k % 2048 == 0 or k % 16 == 0 with 16-byte aligned rows.
__global__ void k_gemv_fp8w_n(float *y, const uint8_t *w, const uint8_t *scale, const float *x, size_t xs, int rows,
                              int k, int round_out, int group_rows, int n) {
    pdl_wait();
    __shared__ float lut[256];  // e4m3 byte -> value
    lut[threadIdx.x] = e4m3_value((uint8_t)threadIdx.x);
    __syncthreads();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (r >= rows) return;
    const uint8_t *wr = w + (size_t)r * k, *sr = scale + (size_t)(r / 32) * (k / 32);
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc[kCols] = {};
    __shared__ uint4 stage[8][128];
    const uint4 *src = (const uint4 *)wr;
    const int words = k / 16;
    uint4 next[4];
    auto load = [&](int w0) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (w0 + lane + 32 * t < words) next[t] = __ldcs(src + w0 + lane + 32 * t);
    };
    load(0);
    for (int w0 = 0; w0 < words; w0 += 128) {
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (w0 + lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
        if (w0 + 128 < words) load(w0 + 128);
        __syncwarp();
        const uint8_t *sb = (const uint8_t *)stage[warp];
        const int base = w0 * 16, cnt = min(2048, k - base);
#pragma unroll 8
        for (int i = lane; i < cnt; i += 32) {
            const float wv = lut[sb[i]] * e8m0(sr[(base + i) / 32]);
#pragma unroll
            for (int c = 0; c < kCols; c++)
                if (c < n) acc[c] += x[(size_t)c * xs + base + i] * wv;
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) {
        if (c >= n) break;
        const float a = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// k_gemv_wide_n's BF16 arithmetic (and k_gemv_fp8w_n's, the same on the exact values) with fewer instructions per value.
// Lane l of those kernels adds x[i] * w[i] for i = l, l + 32, ... by FMA, then the warp's xor-butterfly. Here a warp takes
// 4 rows and thread j of a row's 8 does the sums of lanes 4j .. 4j + 3: its weights of one 32-value block in 4 bytes (FP8:
// e4m3 pairs converted by the hardware, times the e8m0 tile scale, exact) or 8 (BF16), one float4 of x per column, and the
// butterfly by shuffles across the 8 threads (xor 16, 8, 4), then inside the thread (xor 2, 1). The warp loads kWvT blocks
// of its rows at a time with 16-byte loads (whole lines; the next blocks ahead into registers) and passes them through
// shared memory to the threads' words. Every product and addition is the one of the strided kernels. Needs rows % 4 == 0,
// k % (32 * kWvT) == 0, xs % 4 == 0 and 16-byte aligned w, scale and x.
constexpr int kWvT = 16;

__device__ __forceinline__ void e4m3x4(uint32_t v, float s, float f[4]) {  // the 4 values times s, as lut[byte] * e8m0
#ifdef STBL_HIP  // no fp8x2 cvt intrinsic: decode the bytes directly (exact, same values and order)
    f[0] = e4m3_value((uint8_t)(v & 0xffu)) * s;
    f[1] = e4m3_value((uint8_t)((v >> 8) & 0xffu)) * s;
    f[2] = e4m3_value((uint8_t)((v >> 16) & 0xffu)) * s;
    f[3] = e4m3_value((uint8_t)((v >> 24) & 0xffu)) * s;
#else
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3)));
    f[0] = lo.x * s, f[1] = lo.y * s, f[2] = hi.x * s, f[3] = hi.y * s;
#endif
}

template <typename W>
constexpr int wv_smem(int threads) {  // dynamic shared memory of a launch: per warp [row][thread][block][word]
    return threads / 32 * 4 * 8 * (kWvT * (int)sizeof(W) + 4) * 4;
}

template <int NC, typename W>  // W: uint8_t (FP8 with scales) or __nv_bfloat16
__device__ __forceinline__ void gemv_wv(float *y, const W *w, const uint8_t *scale, const float *x, size_t xs, int rows, int k,
                                        int round_out, int group_rows, int bx) {
    constexpr int WT = sizeof(W);              // words per thread per block
    constexpr int T = kWvT, P = T * WT + 4;     // words per thread column in shared memory (no bank conflicts)
    constexpr int NL = T * 32 * WT / 512;       // 16-byte loads per lane per row per stage
    extern __shared__ __align__(16) uint32_t wv_sm[];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (bx * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const uint8_t *w0 = (const uint8_t *)(w + (size_t)rw * k);
    const uint8_t *sr = scale + (size_t)(rw / 32) * (k / 32);  // FP8: the 4 rows share their 32-row scale tile
    const float *xr = x + (group_rows > 0 ? (size_t)(r / group_rows) * k : 0) + 4 * j;
    uint32_t *sw = wv_sm + threadIdx.x / 32 * 4 * 8 * P;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint4 nx[4][NL];
    auto load = [&](int t0) {
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++)
                nx[q][i] = __ldcs((const uint4 *)(w0 + ((size_t)q * k + t0 * 32) * WT) + lane + 32 * i);
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    for (int t0 = 0; t0 < k / 32; t0 += T) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++) {  // the lane's 16 bytes: block (lane + 32i) * 16 / (32 WT), from thread 4 (lane % (2 WT)) / WT
                const int b = (lane + 32 * i) / (2 * WT), j0 = 4 * (lane % (2 * WT)) / WT;
                uint32_t *d = sw + (q * 8 + j0) * P + b * WT;
                if constexpr (WT == 1) {
                    d[0] = nx[q][i].x, d[P] = nx[q][i].y, d[2 * P] = nx[q][i].z, d[3 * P] = nx[q][i].w;
                } else {
                    *(uint2 *)d = make_uint2(nx[q][i].x, nx[q][i].y), *(uint2 *)(d + P) = make_uint2(nx[q][i].z, nx[q][i].w);
                }
            }
        __syncwarp();
        if (t0 + T < k / 32) load(t0 + T);
#pragma unroll 2
        for (int u = 0; u < T; u += 4 / WT) {  // 16 bytes of the thread's column: 4 / WT blocks
            const uint4 wq = *(const uint4 *)(col + u * WT);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
            uint32_t sv = 0;
            if constexpr (WT == 1) sv = *(const uint32_t *)(sr + t0 + u);
#pragma unroll
            for (int e = 0; e < 4 / WT; e++) {
                float wf[4];
                if constexpr (WT == 1) {
                    e4m3x4(wv[e], e8m0((uint8_t)(sv >> (8 * e))), wf);
                } else {
                    wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                    wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
                }
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(const float4 *)(xr + (size_t)c * xs + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] = acc[c][e];
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);  // lane xor 16
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);  // xor 8
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}
template <int NC, typename W>
__global__ void __launch_bounds__(256, 2) k_gemv_wv(float *y, const W *w, const uint8_t *scale, const float *x,
                                                         size_t xs, int rows, int k, int round_out, int group_rows) {
    gemv_wv<NC, W>(y, w, scale, x, xs, rows, k, round_out, group_rows, blockIdx.x);
}
template <int NC, typename W>
__global__ void __launch_bounds__(256, 2) k_gemv_wv_m(GemvM g, const float *x, size_t xs, int k) {
    const GemvSel m = gm_pick(g);
    gemv_wv<NC, W>(m.y, (const W *)m.w, m.s, x, xs, m.rows, k, m.round_out, 0, m.bx);
}
__global__ void k_gemv_fp8_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_fp8(m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}
__global__ void k_gemv_bf16_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_bf16(m.y, (const __nv_bfloat16 *)m.w, x, m.rows, k, m.round_out, 0, m.bx);
}

}  // namespace

// k_gemv_wv for n columns (4 rows per warp; 64-thread blocks for small matrices, so that every SM gets rows).
static bool wv_ok(const void *w, const void *s, const float *x, size_t xs, int rows, int k, int n) {
    return !kernels_old() && !(((uintptr_t)w | (uintptr_t)s | (uintptr_t)x) & 15) && k % (32 * kWvT) == 0 && rows % 4 == 0 &&
           xs % 4 == 0 && n >= 1 && n <= kCols;
}
template <typename W>
static void gemv_wv(float *y, const W *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int round_out,
                    int group_rows, int n, cudaStream_t st) {
    const int threads = rows >= 4096 ? 256 : 64, smem = wv_smem<W>(threads);
    switch (n) {
#define WV(c) case c: launch(k_gemv_wv<c, W>, GRID(rows, threads / 8), threads, smem, st, y, w, s, x, xs, rows, k, round_out, group_rows); break;
        WV(1) WV(2) WV(3) WV(4) WV(5) WV(6) WV(7) WV(8)
#undef WV
    }
}

extern "C" {

void stbl_gemv_fp8_n(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out, int n,
                     cudaStream_t st) {
    if (n == 1) return stbl_gemv_fp8(y, w, scale, x, rows, k, round_out, st);
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    if (!kernels_old(2)) {
        switch (n) {
#define FP8C(c) case c: launch(k_gemv_fp8_cv<c>, GRID(rows, 16), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
            FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
        }
        return;
    }
    switch (n) {
#define FP8N(c) case c: launch(k_gemv_fp8_n<c>, GRID(rows, 8), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
        FP8N(2) FP8N(3) FP8N(4) FP8N(5) FP8N(6) FP8N(7) FP8N(8)
#undef FP8N
    }
}
void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows,
                      int n, cudaStream_t st) {
    if (stbl_hb_gemv(y, w, x, xs, rows, k, round_out, group_rows, n, st)) return;  // the BF16 output head (ops/head_bf16.cu)
    if (stbl_hr_gemv(y, w, x, xs, rows, k, round_out, group_rows, n, st)) return;  // STBL_HEAD_ROWS: the head from the drive (core/head_rows.cpp)
    if (n == 1) return stbl_gemv_bf16(y, w, x, rows, k, round_out, group_rows, st);
    if (wv_ok(w, nullptr, x, xs, rows, k, n))
        return gemv_wv(y, (const __nv_bfloat16 *)w, nullptr, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_wide_n<__nv_bfloat16>, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, xs, rows, k, round_out, group_rows, n);
}
int stbl_gemv_multi(int fp8, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                    const int *round_out, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || n < 1 || n > kCols) return 0;
    const bool wv = !fp8 && n > 1;
    const int threads = wv ? (rows[0] >= 4096 ? 256 : 64) : 256;
    const int per = wv ? threads / 8 : fp8 && n > 1 ? 16 : 8;  // rows per block, as in the single-matrix launch
    if (fp8 && n > 1 && kernels_old(2)) return 0;
    GemvM g = {};
    g.b0[0] = 0;
    for (int i = 0; i < nm; i++) {
        if (wv && (!wv_ok(w[i], nullptr, x, xs, rows[i], k, n) || (rows[i] >= 4096 ? 256 : 64) != threads)) return 0;
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = fp8 ? (const uint8_t *)s[i] : nullptr;
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    if (fp8 && n == 1) {
        launch(k_gemv_fp8_m, nb, 256, 0, st, g, x, k);
    } else if (fp8) {
        switch (n) {
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m<c>, nb, 256, 0, st, g, x, k); break;
            FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
        }
    } else if (n == 1) {
        launch(k_gemv_bf16_m, nb, 256, 0, st, g, x, k);
    } else {
        const int smem = wv_smem<__nv_bfloat16>(threads);
        switch (n) {
#define WVM(c) case c: launch(k_gemv_wv_m<c, __nv_bfloat16>, nb, threads, smem, st, g, x, xs, k); break;
            WVM(2) WVM(3) WVM(4) WVM(5) WVM(6) WVM(7) WVM(8)
#undef WVM
        }
    }
    return 1;
}
void stbl_gemv_f32_n(float *y, const float *w, const float *x, int rows, int k, int round_out, int n, cudaStream_t st) {
    if (n == 1) return stbl_gemv_f32(y, w, x, rows, k, round_out, st);
    launch(k_gemv_wide_n<float>, GRID(rows, 8), 256, 0, st, y, w, x, (size_t)k, rows, k, round_out, 0, n);
}
void stbl_gemv_fp8w_n(float *y, const void *w, const void *scale, const float *x, size_t xs, int rows, int k,
                      int round_out, int group_rows, int n, cudaStream_t st) {
    if (wv_ok(w, scale, x, xs, rows, k, n))
        return gemv_wv(y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_fp8w_n, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out,
                                                 group_rows, n);
}

}  // extern "C"
