// STBL_QW_F11_MERGE / STBL_QW_F11_XS (the BF16 checkpoint's resident F11 W blocks, k % 512 == 0): ops/gemv_f11.cu's W kernel
// (k_gemv_f11w) with what each warp reads, decodes, multiplies and adds unchanged (the same 4 rows a warp, the same chains, the
// same butterfly), so each output is bit for bit stbl_gemv_f11's, and two changes around it:
//   up to kZmMax matrices of the same x and k in one launch: the blocks of the matrix with the fewest rows first, then the next;
//   a block takes its matrix by its index; the block size is k_gemv_f11w's for the largest of them (256 threads from 4096 rows,
//   else 64);
//   XS: 128 threads a block, the columns' activations of a stage copied once a block into shared memory (a float4 a thread a
//   column, two block barriers a stage, as the K kernel's segments do), the multiply-adds reading them there.
// The kernel probe also instantiates D2 (the weights read two stages ahead), MODE 1 (read and decode, no multiply-add) and 2
// (read only), and TS (4 timestamps a block); the engine's entry takes none of them. A compile unit.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "ops/common.cuh"

namespace {

constexpr int kZmExcW = 256;            // gemv_f11.cu kF11ExcW: a warp's exception words in shared memory
constexpr int kZmT = 16;                // gemv_f11.cu kF11T: 32-value blocks a stage
constexpr int kZmP = kZmT * 2 + 4;      // k_gemv_f11w's P
constexpr int kZmMax = 4;

struct ZmMats {
    const uint8_t *d[kZmMax];
    const f11::RecW *rec[kZmMax];
    const uint8_t *esc[kZmMax];
    float *y[kZmMax];
    int rows[kZmMax];
    int b0[kZmMax + 1];  // the first block of each matrix; b0[cnt] .. : the grid
    int cnt;
    unsigned long long *ts;  // TS: 4 stamps a block (entry, first read issued, the wait returned, the first stage decoded)
    uint32_t *sink;          // MODE 1 / 2: keeps the reads
};

__device__ __forceinline__ uint32_t *zm_smem() {
    extern __shared__ __align__(16) uint32_t zm_sm[];
    return zm_sm;
}

__device__ __forceinline__ unsigned long long zm_clock() {
#ifdef STBL_HIP
    return (unsigned long long)clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// gemv_f11.cu f11_stage, f11_ew, f11_c12 (copies)
__device__ __forceinline__ void zm_stage(uint32_t *sw, const uint8_t *esc, uint32_t s0, uint32_t s1, int lane, const uint32_t *&ep,
                                         uint32_t &off) {
    const uint32_t s0a = s0 & ~3u, words = (s1 - s0a) / 4 + 2;
    const uint32_t *g = reinterpret_cast<const uint32_t *>(esc + s0a);
    if (words <= (uint32_t)kZmExcW) {
        for (uint32_t i = lane; i < words; i += 32) sw[i] = __ldg(g + i);
        __syncwarp();
        ep = sw, off = s0a;
    } else {
        ep = reinterpret_cast<const uint32_t *>(esc), off = 0;
    }
}

__device__ __forceinline__ void zm_ew(const uint32_t *ep, uint32_t off, uint32_t cur, uint32_t &e0, uint32_t &e1) {
    const uint32_t i = (cur - off) >> 2;
    e0 = ep[i], e1 = ep[i + 1];
}

template <int N>
__device__ __forceinline__ uint32_t zm_c12(const uint32_t (&w)[N], int b) {
    const int i = b / 32, s = b % 32;
    return (s <= 20 ? w[i] >> s : f11::fsr(w[i], w[i + 1], s)) & 0xfffu;
}

template <int NC, bool XS, bool D2, int MODE, bool TS>
__global__ void __launch_bounds__(XS ? 128 : 256, XS ? 4 : 2) kq_f11w_m(const __grid_constant__ ZmMats M, const float *x, size_t xs, int k,
                                                                       int round_out) {
    static_assert(!(XS && MODE), "the measurement modes leave the stage before its barriers");
    constexpr int T = kZmT, P = kZmP;
    uint32_t *sm = zm_smem();
    const int warps = blockDim.x / 32, wi = threadIdx.x / 32;
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    int mi = 0;
#pragma unroll
    for (int i = 1; i < kZmMax; i++) mi += i < M.cnt && (int)blockIdx.x >= M.b0[i];
    const int rows = M.rows[mi];
    const int rb = (((int)blockIdx.x - M.b0[mi]) * warps + wi) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const int ns = k / (32 * T);
    const uint8_t *d0 = M.d[mi] + (size_t)(rw / 4) * ns * f11::kStageBytesW;
    const f11::RecW *rec = M.rec[mi];
    const float *xr = x + 4 * j;
    uint32_t *sw = sm + wi * 4 * 8 * P;
    uint32_t *se = sm + warps * 4 * 8 * P + wi * kZmExcW;
    float4 *xt = reinterpret_cast<float4 *>(sm + warps * (4 * 8 * P + kZmExcW));  // XS: [NC][128], a stage's activations
    const uint32_t *col = sw + (g * 8 + j) * P;
    if (TS && threadIdx.x == 0) M.ts[4 * blockIdx.x] = zm_clock();
    uint32_t base4[4], cur[4], tot3 = 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {  // the lane's first exception in row q: the row's start plus the counts of the lanes before it
        const f11::RecW &R = rec[rw + q];
        const uint32_t c = R.cnt[lane];
        uint32_t incl = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        base4[q] = R.base * 0x01010101u, cur[q] = R.start + incl - c;
        if (q == 3) tot3 = R.start + (uint32_t)__shfl_sync(0xffffffffu, (int)incl, 31);
    }
    uint4 ra[4], rb4[4], ca4, cb4;
    uint2 ca2, cb2;
    auto load = [&](int s, uint4(&nr)[4], uint4 &nc4, uint2 &nc2) {
        const uint8_t *p = d0 + (size_t)s * f11::kStageBytesW;
#pragma unroll
        for (int q = 0; q < 4; q++) nr[q] = __ldcs((const uint4 *)(p + 512 * q) + lane);
        nc4 = __ldcs((const uint4 *)(p + 2048) + lane);
        nc2 = __ldcs((const uint2 *)(p + 2560) + lane);
    };
    float acc[NC][4] = {};
    uint32_t sink = 0;
    load(0, ra, ca4, ca2);  // weights only: before the previous kernel completes (STBL_PDL)
    if (D2 && ns > 1) load(1, rb4, cb4, cb2);
    if (TS && threadIdx.x == 0) M.ts[4 * blockIdx.x + 1] = zm_clock();
    pdl_wait();
    if (TS && threadIdx.x == 0) M.ts[4 * blockIdx.x + 2] = zm_clock();
    const uint32_t *ep;
    uint32_t off;
    zm_stage(se, M.esc[mi], rec[rw].start, tot3, lane, ep, off);
    auto stage = [&](int s, uint4(&nr)[4], uint4 &nc4, uint2 &nc2) {
        __syncwarp();
        const uint32_t cw[6] = {nc4.x, nc4.y, nc4.z, nc4.w, nc2.x, nc2.y};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t rv[4] = {nr[q].x, nr[q].y, nr[q].z, nr[q].w};
#pragma unroll
            for (int i = 0; i < 2; i++) {  // gemv_wv's store of the lane's 16-byte load i: block (lane + 32 i) / 4, thread 2 (lane % 4)
                uint32_t wd[4];
#pragma unroll
                for (int h = 0; h < 2; h++) {  // values t = 4 (2 i + h) .. + 3
                    const int gq = 2 * i + h;
                    if (MODE == 2) {
                        wd[2 * h] = rv[gq], wd[2 * h + 1] = cw[(q + gq) % 6];
                        continue;
                    }
                    uint32_t e0, e1;
                    zm_ew(ep, off, cur[q], e0, e1);
                    f11::dec4(rv[gq], zm_c12(cw, 48 * q + 12 * gq), base4[q], e0, e1, cur[q], wd[2 * h], wd[2 * h + 1]);
                }
                if (MODE) {
                    sink ^= wd[0] ^ wd[1] ^ wd[2] ^ wd[3];
                    continue;
                }
                const int b = (lane + 32 * i) / 4, j0 = 2 * (lane % 4);
                uint32_t *d = sw + (q * 8 + j0) * P + b * 2;
                *(uint2 *)d = make_uint2(wd[0], wd[1]), *(uint2 *)(d + P) = make_uint2(wd[2], wd[3]);
            }
        }
        __syncwarp();
        const int nx = D2 ? s + 2 : s + 1;
        if (nx < ns) load(nx, nr, nc4, nc2);
        if (TS && s == 0 && threadIdx.x == 0) M.ts[4 * blockIdx.x + 3] = zm_clock();
        if (MODE) return;
        const int t0 = s * T;
        if (XS) {  // the stage's activations: a float4 a thread a column (blockDim 128 = a stage's 512 values)
            if (s) __syncthreads();  // every reader of the previous stage's tile is done
#pragma unroll
            for (int c = 0; c < NC; c++) xt[128 * c + threadIdx.x] = *(const float4 *)(x + (size_t)c * xs + (size_t)s * 512 + 4 * threadIdx.x);
            __syncthreads();
        }
#pragma unroll 2
        for (int u = 0; u < T; u += 2) {  // gemv_wv's loop for W = BF16, word for word
            const uint4 wq = *(const uint4 *)(col + u * 2);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float wf[4];
                wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = XS ? xt[128 * c + (u + e) * 8 + j] : *(const float4 *)(xr + (size_t)c * xs + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    };
    if (!D2) {
        for (int s = 0; s < ns; s++) stage(s, ra, ca4, ca2);
    } else {
        for (int s = 0; s < ns; s += 2) {
            stage(s, ra, ca4, ca2);
            if (s + 1 < ns) stage(s + 1, rb4, cb4, cb2);
        }
    }
    if (MODE) {
        if (sink == 0x9e3779b9u) M.sink[blockIdx.x] = sink;
        return;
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
        if (j == 0 && rb < rows) M.y[mi][(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// The matrices into M, fewest rows first (a stable order); the grid, or 0 when one of them is not taken.
int zm_fill(ZmMats &M, float *const *y, const void *const *blk, const int *rows, int cnt, int k, const float *x, size_t xs, int n, int threads) {
    if (cnt < 1 || cnt > kZmMax || n < 1 || n > 8 || xs % 4 || ((uintptr_t)x & 15)) return 0;
    int ord[kZmMax];
    for (int i = 0; i < cnt; i++) ord[i] = i;
    std::stable_sort(ord, ord + cnt, [&](int a, int b) { return rows[a] < rows[b]; });
    M = ZmMats{};
    M.cnt = cnt;
    int b = 0;
    for (int t = 0; t < cnt; t++) {
        const int i = ord[t];
        if (!f11::shape_w(rows[i], k) || ((uintptr_t)blk[i] & 15) || !y[i]) return 0;
        const uint8_t *d = (const uint8_t *)blk[i];
        M.d[t] = d;
        M.rec[t] = (const f11::RecW *)(d + f11::dense_bytes_w(rows[i], k));
        M.esc[t] = d + f11::dense_bytes_w(rows[i], k) + (size_t)rows[i] * f11::kRecW;
        M.y[t] = y[i], M.rows[t] = rows[i], M.b0[t] = b;
        b += GRID(rows[i], threads / 8);
    }
    for (int t = cnt; t <= kZmMax; t++) M.b0[t] = b;
    return b;
}

size_t zm_smem_bytes(int threads, int n, bool xsm) {
    return (size_t)(threads / 32) * (4 * 8 * kZmP + kZmExcW) * 4 + (xsm ? (size_t)n * 128 * 16 : 0);
}

template <bool XS, bool D2, int MODE, bool TS>
void zm_launch(const ZmMats &M, int grid, int threads, size_t smem, const float *x, size_t xs, int k, int ro, int n, cudaStream_t st) {
    switch (n) {
#define ZM_N(c) case c: launch(kq_f11w_m<c, XS, D2, MODE, TS>, grid, threads, smem, st, M, x, xs, k, ro); break;
        ZM_N(1) ZM_N(2) ZM_N(3) ZM_N(4) ZM_N(5) ZM_N(6) ZM_N(7) ZM_N(8)
#undef ZM_N
    }
}

std::atomic<int> g_zm_said{0};  // bit 0: the first launch of several matrices noted, bit 1: the first XS launch

}  // namespace

extern "C" {

int stbl_qw_f11w_m(float *const *y, const void *const *blk, const int *rows, int cnt, int k, const float *x, size_t xs, int round_out, int n,
                   int xsm, cudaStream_t st) {
    int top = 0;
    for (int i = 0; i < cnt && i < kZmMax; i++) top = std::max(top, rows[i]);
    const int threads = xsm ? 128 : top >= 4096 ? 256 : 64;
    ZmMats M;
    const int grid = zm_fill(M, y, blk, rows, cnt, k, x, xs, n, threads);
    if (!grid) return 0;
    if (cnt > 1 && !(g_zm_said.fetch_or(1) & 1)) {
        std::string rs;
        for (int t = 0; t < cnt; t++) rs += (t ? " " : "") + std::to_string(M.rows[t]);
        fprintf(stderr, "stbl: STBL_QW_F11_MERGE: %d F11 matrices of one input in one launch (rows %s, k %d; first at n %d, %d threads a block)\n",
                cnt, rs.c_str(), k, n, threads);
    }
    if (xsm && !(g_zm_said.fetch_or(2) & 2))
        fprintf(stderr, "stbl: STBL_QW_F11_XS: the F11 W kernel with a stage's x in shared memory, 128 threads a block (first at rows %d, k %d, n %d)\n",
                top, k, n);
    const size_t smem = zm_smem_bytes(threads, n, xsm);
    if (xsm) zm_launch<true, false, 0, false>(M, grid, threads, smem, x, xs, k, round_out, n, st);
    else zm_launch<false, false, 0, false>(M, grid, threads, smem, x, xs, k, round_out, n, st);
    return 1;
}

}  // extern "C"
