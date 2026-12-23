// split_engine.py: stbl/kernels.cu lines 241-539, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/expert_cols.cuh"

namespace {

// The block sums go through shared memory and lane c adds column c's in block order (the same additions
// as the one-column kernel's shuffle loop, without every lane repeating them for every column). The
// staged inputs take dynamic shared memory sized for the launch's widest matrix.
__global__ void k_gemv_mxfp4_c(MxCols b, int rows, int k) {
    pdl_wait();
    __shared__ uint2 stage[8][68];
    __shared__ float fp4[16];
    __shared__ float ps[8][kCols][33];  // each warp's block sums by column, padded so lanes hit distinct banks
    extern __shared__ __align__(16) float xs[];  // [ncol][32 * 36]: the columns' current chunk, blocks padded to 36
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const int e = blockIdx.y, ncol = b.n[e];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    const bool live = r < rows;
    const int nblk = k / 32;
    const uint8_t *wr = b.w[e] + (size_t)min(r, rows - 1) * nblk * 17;
    const uint8_t *sb = (const uint8_t *)stage[warp];
    float acc = 0.f;  // lane c < ncol: column c
    uint2 next[3];  // the next chunk's words of this lane (a chunk has at most 68 words), loaded a chunk ahead
    auto load = [&](int kb0) {
        const uint2 *src = (const uint2 *)(wr + (size_t)kb0 * 17);
        const int words = min(32, nblk - kb0) * 17 / 8;
#pragma unroll
        for (int t = 0; t < 3; t++)
            if (lane + 32 * t < words) next[t] = __ldcs(src + lane + 32 * t);
    };
    load(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0), words = nb * 17 / 8;
        __syncthreads();
        for (int i = threadIdx.x; i < ncol * nb * 8; i += blockDim.x) {  // float4 units
            const int c = i / (nb * 8), j = i % (nb * 8), blk = j / 8, q = j % 8;
            *(float4 *)&xs[c * 32 * 36 + blk * 36 + q * 4] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + blk) * 32 + q * 4);
        }
#pragma unroll
        for (int t = 0; t < 3; t++)
            if (lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
        if (kb0 + 32 < nblk) load(kb0 + 32);
        __syncthreads();
        if (live && lane < nb) {
            const uint8_t *blk = sb + lane * 17;
            float wf[32];
#pragma unroll
            for (int q = 0; q < 16; q++) {
                const uint8_t v = blk[1 + q];
                wf[q] = fp4[v & 15], wf[16 + q] = fp4[v >> 4];
            }
            const float s = e8m0(blk[0]);
#pragma unroll
            for (int c = 0; c < kCols; c++) {
                if (c >= ncol) break;
                const float *xb = &xs[c * 32 * 36 + lane * 36];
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
                ps[warp][c][lane] = p[0] * s;
            }
        }
        __syncwarp();
        if (live && lane < ncol) {
            const float *q = ps[warp][lane];
#pragma unroll 8
            for (int bb = 0; bb < nb; bb++) acc = __fadd_rn(acc, q[bb]);
        }
    }
    if (live && lane < ncol) b.y[e][lane][r] = bf16r(acc);
}

// Bytes o .. o + 19 of the 32 bytes {a, b} (o < 16) as 5 words.
__device__ __forceinline__ void mx_cut(const uint4 &a, const uint4 &b, int o, uint32_t y[5]) {
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t t[6], u[5];
#pragma unroll
    for (int i = 0; i < 6; i++) t[i] = (o & 8) ? v[i + 2] : v[i];
#pragma unroll
    for (int i = 0; i < 5; i++) u[i] = (o & 4) ? t[i + 1] : t[i];
    const int sh = (o & 3) * 8;
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = __funnelshift_r(u[i], u[i + 1], sh);
    y[4] = u[4] >> sh;
}

// k_gemv_mxfp4_c with the weights read as whole lines straight into registers. The warp's lanes form G groups of
// 32 / G: group g takes rows rb + g R .. rb + g R + R - 1, lane i of a group block i of each chunk of 32 / G blocks of
// them. A lane loads the two aligned 16-byte words holding its block's 17 bytes (a group's loads cover its chunk
// contiguously; the weights skip shared memory) and cuts the block out with funnel shifts. The groups read the same
// inputs from shared memory, each read serving the lane's R rows, and the block's 8 warps share each staged input
// chunk over 8 G R rows; with R = 1 the next input chunk is loaded ahead into registers like the weights. Products,
// trees and block sums in block order are those of k_gemv_mxfp4_c. Needs 16-byte aligned w and matrices of a multiple
// of 16 bytes (so that the aligned loads stay inside them).
// S: the checkpoint's layout instead, as read from it: codes w [rows][k / 2] (byte i of a block holds value 2i in its low
// nibble, 2i + 1 in its high one; 16-byte aligned) and E8M0 scales s [rows][k / 32]. A lane loads its block's 16 code
// bytes with one aligned 16-byte load and its scale byte; the decoded values, and so every product and addition, are the
// same as from the 17-byte blocks that stbl_mxfp4_pack makes of them.
// A8 (with S): codes at 8 bytes past a 16-byte boundary (an expert computed where it was read, STBL_NURSERY): each lane loads
// the aligned 16 bytes that start 8 before its block and takes the block's last 8 from the next lane (a group's last lane loads them).
// F (STBL_MX_FMA): the tree's first level as p[i] = fma(x[i + 16], w[i + 16], x[i] w[i]), the same additions in the same
// order: a product of an E2M1 value and an input of at most 22 significant bits (the engine's are FP8-quantized) is exact,
// so fusing it into its addition rounds as the separate product and addition do.
// SM (with S, not A8; STBL_MX_SSM): the block's scales (its 8 G R rows x k / 32 bytes, contiguous) come into shared memory at
// the start by 16-byte loads of the whole tile instead of a byte load per lane and block; the same bytes, so the same
// arithmetic. Needs rows a multiple of 8 G R and the scales 16-byte aligned with 8 G R k / 32 a multiple of 16 (mx_cv checks).
// Dynamic shared memory: [the scales, rounded up to 16][the input chunks]. Not cp.async.bulk: the first launch of a kernel
// using it makes the driver take about 1.1 GiB of memory, out of the expert cache's headroom (scalesm ssm5 / ssm6, 2026-11-16). (On host NUMA memory, which the GPU's L2 does not keep,
// the byte loads cost 12-23%; on device memory this is 2-6% faster as well: hostnuma, 2026-11-16.)
template <int G, int R, bool S = false, bool A8 = false, bool F = false, bool SM = false>
__global__ void __launch_bounds__(256, R == 1 ? 3 : 2) k_gemv_mxfp4_cv(MxCols b, int rows, int k) {
    constexpr int NB = 32 / G, NA = (G * R * kCols + 31) / 32, XQ = R == 1 ? kCols * NB * 8 / 256 : 0;
    __shared__ float fp4[16];
    __shared__ float ps[8][R * kCols][33];  // the block sums by row and column, lane-indexed, padded against bank conflicts
    extern __shared__ __align__(16) float xs[];  // [ncol][NB * 36]: the columns' current chunk, blocks padded to 36
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const int e = blockIdx.y, ncol = b.n[e];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / NB, li = lane % NB;
    const int rb = (blockIdx.x * 8 + warp) * G * R;
    const int nblk = k / 32;
    static_assert(!SM || (S && !A8), "SM: the checkpoint layout, aligned codes");
    uint8_t *const sct = (uint8_t *)xs;  // SM: the block's scales [8 G R][nblk]
    float *const xsb = SM ? (float *)(sct + (8 * G * R * nblk + 15) / 16 * 16) : xs;
    const uint8_t *row[R], *srow[R];
#pragma unroll
    for (int r = 0; r < R; r++) {  // the lane's block of chunk 0; rows past the end repeat the last one
        const size_t rr = (size_t)min(rb + g * R + r, rows - 1);
        if constexpr (S) row[r] = b.w[e] + rr * nblk * 16 + 16 * li, srow[r] = b.s[e] + rr * nblk + li;
        else row[r] = b.w[e] + rr * nblk * 17 + 17 * li;
    }
    uint4 nx[R][2] = {};
    int no[R] = {};
    uint8_t ns[R] = {};  // S: the scale bytes
    auto load = [&](int kb0) {
        if constexpr (S && A8) {  // the aligned 16 bytes from 8 before the block; its last 8 bytes come from the next lane's load
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint4 *q = (const uint4 *)(row[r] - 8 + (size_t)kb0 * 16);
                const bool on = li < nblk - kb0, last = li == NB - 1 || li == nblk - kb0 - 1;
                uint4 a = {};
                if (on) a = __ldg(q);  // cached: the line it shares with the next chunk is read again soon
                uint32_t hx = __shfl_down_sync(0xffffffffu, a.x, 1), hy = __shfl_down_sync(0xffffffffu, a.y, 1);
                if (on && last) {
                    const uint2 t = __ldg((const uint2 *)(q + 1));
                    hx = t.x, hy = t.y;
                }
                if (on) nx[r][0] = make_uint4(a.z, a.w, hx, hy), ns[r] = __ldcs(srow[r] + kb0);
            }
            return;
        }
        if (li < nblk - kb0)
#pragma unroll
            for (int r = 0; r < R; r++) {
                if constexpr (S) {
                    nx[r][0] = __ldcs((const uint4 *)(row[r] + (size_t)kb0 * 16));
                    if constexpr (!SM) ns[r] = __ldcs(srow[r] + kb0);
                } else {
                    const uintptr_t a = (uintptr_t)(row[r] + (size_t)kb0 * 17);
                    const uint4 *p = (const uint4 *)(a & ~(uintptr_t)15);
                    no[r] = (int)(a & 15);
                    nx[r][0] = __ldcs(p), nx[r][1] = __ldcs(p + 1);
                }
            }
    };
    float4 xn[XQ > 0 ? XQ : 1];
    auto xload = [&](int kb0) {  // R = 1: this thread's float4 of input chunk kb0 / NB
        const int nb = min(NB, nblk - kb0);
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < ncol * nb * 8) xn[t] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
        }
    };
    float acc[NA] = {};  // lane l + 32 a = (g R + r) ncol + c < G R ncol: row rb + g R + r, column c
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    if constexpr (SM) {  // the block's scales (weights too), while the codes of chunk 0 are in flight
        const uint4 *sg = (const uint4 *)(b.s[e] + (size_t)blockIdx.x * 8 * G * R * nblk);
        for (int i = threadIdx.x; i < 8 * G * R * nblk / 16; i += blockDim.x) ((uint4 *)sct)[i] = __ldcs(sg + i);
    }
    pdl_wait();
    xload(0);
    if constexpr (SM) __syncthreads();
    for (int kb0 = 0; kb0 < nblk; kb0 += NB) {
        const int nb = min(NB, nblk - kb0);
        uint32_t cw[R][5];  // the lane's block of each row from its first byte: scale, then the 16 code bytes (S: the
                            // code bytes, then the scale)
#pragma unroll
        for (int r = 0; r < R; r++) {
            if constexpr (SM) {
                cw[r][0] = nx[r][0].x, cw[r][1] = nx[r][0].y, cw[r][2] = nx[r][0].z, cw[r][3] = nx[r][0].w;
                cw[r][4] = li < nb ? sct[((warp * G + g) * R + r) * nblk + kb0 + li] : 0;
            } else if constexpr (S) {
                cw[r][0] = nx[r][0].x, cw[r][1] = nx[r][0].y, cw[r][2] = nx[r][0].z, cw[r][3] = nx[r][0].w, cw[r][4] = ns[r];
            } else {
                mx_cut(nx[r][0], nx[r][1], no[r], cw[r]);
            }
        }
        if (kb0 + NB < nblk) load(kb0 + NB);
        __syncthreads();
        if constexpr (R == 1) {
#pragma unroll
            for (int t = 0; t < XQ; t++) {
                const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
                if (i < ncol * nb * 8) *(float4 *)&xsb[(c * NB + j / 8) * 36 + j % 8 * 4] = xn[t];
            }
            if (kb0 + NB < nblk) xload(kb0 + NB);
        } else {
            for (int i = threadIdx.x; i < ncol * nb * 8; i += blockDim.x) {  // float4 units
                const int c = i / (nb * 8), j = i % (nb * 8);
                *(float4 *)&xsb[(c * NB + j / 8) * 36 + j % 8 * 4] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
            }
        }
        __syncthreads();
        if (li < nb) {
            float wf[R][32], s[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    if constexpr (S) {
#pragma unroll
                        for (int j = 0; j < 4; j++) {  // code byte 4t + j: values 8t + 2j, 8t + 2j + 1
                            const uint32_t c = (cw[r][t] >> (8 * j)) & 0xff;
                            wf[r][8 * t + 2 * j] = fp4[c & 15], wf[r][8 * t + 2 * j + 1] = fp4[c >> 4];
                        }
                    } else {
                        const uint32_t v = __funnelshift_r(cw[r][t], cw[r][t + 1], 8);  // code bytes 4t .. 4t + 3
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint32_t c = (v >> (8 * j)) & 0xff;
                            wf[r][4 * t + j] = fp4[c & 15], wf[r][16 + 4 * t + j] = fp4[c >> 4];
                        }
                    }
                }
                s[r] = e8m0((uint8_t)(S ? cw[r][4] : cw[r][0]));
            }
#pragma unroll
            for (int c = 0; c < kCols; c++) {
                if (c >= ncol) break;
                const float *xb = &xsb[(c * NB + li) * 36];
                float xv[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    xv[q * 4] = xq.x, xv[q * 4 + 1] = xq.y, xv[q * 4 + 2] = xq.z, xv[q * 4 + 3] = xq.w;
                }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float p[32];
                    if constexpr (F) {
#pragma unroll
                        for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i + 16], wf[r][i + 16], __fmul_rn(xv[i], wf[r][i]));
                    } else {
#pragma unroll
                        for (int i = 0; i < 32; i++) p[i] = __fmul_rn(xv[i], wf[r][i]);
                    }
#pragma unroll
                    for (int h = F ? 8 : 16; h > 0; h >>= 1)
#pragma unroll
                        for (int i = 0; i < h; i++) p[i] = __fadd_rn(p[i], p[i + h]);
                    ps[warp][r * kCols + c][lane] = p[0] * s[r];
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int a = 0; a < NA; a++) {
            const int l = lane + 32 * a, gg = l / (R * ncol), rc = l % (R * ncol);
            if (l < G * R * ncol) {
                const float *q = &ps[warp][rc / ncol * kCols + rc % ncol][gg * NB];
#pragma unroll 8
                for (int bb = 0; bb < nb; bb++) acc[a] = __fadd_rn(acc[a], q[bb]);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < NA; a++) {
        const int l = lane + 32 * a, gg = l / (R * ncol), rc = l % (R * ncol), r = rb + gg * R + rc / ncol;
        if (l < G * R * ncol && r < rows) b.y[e][rc % ncol][r] = bf16r(acc[a]);
    }
}

}  // namespace

// STBL_MX_FMA (default 1; 0: off): k_gemv_mxfp4_cv<..., F = true> (the same outputs for inputs of at most 22 significant bits).
static bool mx_fma() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_FMA");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}

// STBL_MX_SSM (default 1; 0: off): k_gemv_mxfp4_cv<..., SM = true> where it applies (the same outputs).
static bool mx_ssm() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_SSM");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}
constexpr int kSsmMax = 16384;  // SM: the largest scale tile (8 G R x k / 32 bytes) taken

// k_gemv_mxfp4_cv with G groups of R rows per warp (dynamic shared memory: the widest matrix's input chunks; SM: the
// block's scales before them).
template <int G, int R, bool S = false, bool A8 = false, bool F = false, bool SM = false>
static void mx_cv_f(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    const int extra = SM ? (8 * G * R * (k / 32) + 15) / 16 * 16 : 0;
#ifndef STBL_HIP
    // CUDA opt-in only: on HIP the worst-case scale tile plus static LDS can exceed
    // the per-block limit even when the actual launch fits. Let HIP check the launch.
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kCols * 32 / G * 36 * (int)sizeof(float) + (SM ? kSsmMax : 0));
        attr = true;
    }
#endif
    launch(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, dim3(GRID(rows, 8 * G * R), n), 256, widest * 32 / G * 36 * (int)sizeof(float) + extra, st, b,
           rows, k);
}
template <int G, int R, bool S = false, bool A8 = false>
static void mx_cv(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    if constexpr (S && !A8) {
        const int tile = 8 * G * R * (k / 32);
        bool ok = mx_ssm() && rows % (8 * G * R) == 0 && tile % 16 == 0 && tile <= kSsmMax;
        for (int j = 0; ok && j < n; j++) ok = !((uintptr_t)b.s[j] & 15);
        if (ok) {
            if (mx_fma()) return mx_cv_f<G, R, S, A8, true, true>(b, n, rows, k, widest, st);
            return mx_cv_f<G, R, S, A8, false, true>(b, n, rows, k, widest, st);
        }
    }
    if (mx_fma()) return mx_cv_f<G, R, S, A8, true>(b, n, rows, k, widest, st);
    mx_cv_f<G, R, S, A8, false>(b, n, rows, k, widest, st);
}

extern "C" {

void stbl_gemv_mxfp4_cols(const void *const *w, const int *ncol, const float *const *x, float *const *y, int n,
                          int rows, int k, cudaStream_t st) {
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    bool cv = !kernels_old(2) && (size_t)rows * (k / 32) * 17 % 16 == 0;
    for (int j = 0; j < n; j++) cv = cv && !((uintptr_t)w[j] & 15);
    if (cv) {  // the fastest grouping by shape and columns per matrix (bench_kern.py)
        if (k / 32 % 32 ? sum >= 4 * n : sum > 4 * n) return mx_cv<4, 1>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0 && sum <= 2 * n) return mx_cv<1, 2>(b, n, rows, k, widest, st);
        return mx_cv<2, 1>(b, n, rows, k, widest, st);
    }
    const int smem = widest * 32 * 36 * (int)sizeof(float);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_c, cudaFuncAttributeMaxDynamicSharedMemorySize, kCols * 32 * 36 * (int)sizeof(float));
        attr = true;
    }
    launch(k_gemv_mxfp4_c, dim3(GRID(rows, 8), n), 256, smem, st, b, rows, k);
}
void stbl_gemv_mxfp4_cols_split(const void *const *w, const void *const *s, const int *ncol, const float *const *x,
                                float *const *y, int n, int rows, int k, cudaStream_t st) {
    if (n == 1 && ncol[0] == 1 && stbl_qw_q4_take(w[0], s[0], x[0], y[0], rows, k, st)) return;  // Qwen4Exp's STBL_QW_HEAD_PIPE
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.s[j] = (const uint8_t *)s[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    static const int force = [] {  // STBL_MX_G=41 / 21 / 12 (A/B): always that grouping (G, R); 2 (default): the mx3 table
        const char *e = getenv("STBL_MX_G");  // below; 0: the table after it
        return e && e[0] ? atoi(e) : 2;
    }();
    bool a16 = true;  // codes 16-byte aligned (else the 8-byte loads: experts in STBL_NURSERY slots)
    for (int j = 0; j < n; j++) a16 = a16 && !((uintptr_t)w[j] & 15);
    if (!a16) {
        if (k / 32 % 32 == 0) {
            if (sum <= 2 * n) return mx_cv<1, 2, true, true>(b, n, rows, k, widest, st);
            return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        }
        if (sum > n) return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        return mx_cv<2, 1, true, true>(b, n, rows, k, widest, st);
    }
    if (force == 41) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    if (force == 21) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
    if (force == 12) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
    if (force == 2 && (n > 1 || k / 32 % 32)) {  // STBL_MX_G=2: bench_mxbw disp2 (mx3) for the expert launches (not the draft
                                                 // head's one matrix); 2 groups of 2 rows from 6 columns per matrix
        if (sum >= 6 * n) return mx_cv<2, 2, true>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0) {
            if (sum > 2 * n || (n <= 2 && sum == 2 * n)) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
            return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        }
        if (2 * sum <= 3 * n || (sum <= 2 * n && n <= 4)) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    // the fastest grouping by shape and columns per matrix (mx2 scan, bench_split_g.py): chunks of 32 blocks (gate / up)
    // two rows per lane up to 2 columns per matrix, else 4 groups; otherwise (down) 4 groups once any matrix has 2 columns
    if (k / 32 % 32 == 0) {
        if (sum <= 2 * n) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    if (sum > n) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
}

}  // extern "C"
