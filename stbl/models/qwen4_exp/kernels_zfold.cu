// Qwen3.8-Flash-Next's official BF16 checkpoint: launches that the decode's layer folds together or launches another way, every
// output bit for bit the separate launches' (kq_bf16.h):
//   STBL_QW_SHGU: the shared expert's gate and up (two F11 W blocks of the same shape and x) in one launch of ops/gemv_f11.cu's W
//     kernel (k_gemv_f11w): blocks 0 .. B - 1 run the gate's rows as that kernel's blocks do, blocks B .. 2 B - 1 the up's.
//   STBL_QW_UPMIX: the Gated Residual's up (its F11 K block, 4 streams of dim rows) with the mix after it (kernels_hc.cu kq_hc_mix) in
//     one launch: ops/gemv_f11.cu's K kernel (f11_dot) with its four warps taking the same 4 columns of the four streams (warp w rows
//     w dim + 4 b .. + 3 of block b, each warp's 4 consecutive rows read as before), then after one block barrier the block forms
//     the mix of those 4 columns from the rows it just wrote, as kq_hc_mix does (and block 0 the inject coefficients).
//   STBL_QW_MIX_PLAIN: kq_hc_mix (a copy, the same source) launched as a plain stream launch, not a programmatic dependent one: it
//     starts once the launch before it is complete.
// A compile unit of its own (linked after the others).
#include <stdint.h>  // core/f11_format.h has no includes of its own: its includer brings these (as ops/gemv_f11.cu does)
#include <string.h>

#include <algorithm>
#include <vector>

#include "core/f11_format.h"
#include "models/qwen4_exp/kq_bf16.h"
#include "models/qwen4_exp/kq_dense_dev.cuh"

namespace {

constexpr int kZfExcW = 256;  // gemv_f11.cu kF11ExcW
constexpr int kZfT = 16;      // gemv_f11.cu kF11T

// ---------------------------------------------------------------- gemv_f11.cu's helpers, as they are there
__device__ __forceinline__ void zf_stage(uint32_t *sw, const uint8_t *esc, uint32_t s0, uint32_t s1, int lane, const uint32_t *&ep,
                                         uint32_t &off) {
    const uint32_t s0a = s0 & ~3u, words = (s1 - s0a) / 4 + 2;
    const uint32_t *g = reinterpret_cast<const uint32_t *>(esc + s0a);
    if (words <= (uint32_t)kZfExcW) {
        for (uint32_t i = lane; i < words; i += 32) sw[i] = __ldg(g + i);
        __syncwarp();
        ep = sw, off = s0a;
    } else {
        ep = reinterpret_cast<const uint32_t *>(esc), off = 0;
    }
}

__device__ __forceinline__ void zf_ew(const uint32_t *ep, uint32_t off, uint32_t cur, uint32_t &e0, uint32_t &e1) {
    const uint32_t i = (cur - off) >> 2;
    e0 = ep[i], e1 = ep[i + 1];
}

template <int N>
__device__ __forceinline__ uint32_t zf_c12(const uint32_t (&w)[N], int b) {
    const int i = b / 32, s = b % 32;
    return (s <= 20 ? w[i] >> s : f11::fsr(w[i], w[i + 1], s)) & 0xfffu;
}

// ---------------------------------------------------------------- STBL_QW_SHGU: gemv_f11.cu's W kernel on two matrices
struct ZfPair {
    float *y[2];
    const uint8_t *dense[2];
    const f11::RecW *rec[2];
    const uint8_t *esc[2];
    int blocks;  // blocks a matrix
};

template <int NC>
__global__ void __launch_bounds__(256, 2) kq_f11w_pair(const __grid_constant__ ZfPair pr, const float *x, size_t xs, int rows, int k,
                                                       int round_out) {
    extern __shared__ __align__(16) uint32_t zw_sm[];
    const int mi = blockIdx.x >= (unsigned)pr.blocks, bx = blockIdx.x - mi * pr.blocks;
    float *y = pr.y[mi];
    const uint8_t *dense = pr.dense[mi], *esc = pr.esc[mi];
    const f11::RecW *rec = pr.rec[mi];
    // from here k_gemv_f11w's body (IL false) with bx in place of blockIdx.x
    constexpr int T = kZfT, P = T * 2 + 4;
    uint32_t *sm = zw_sm;
    const int warps = blockDim.x / 32, wi = threadIdx.x / 32;
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (bx * warps + wi) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;
    const int ns = k / (32 * T);
    const uint8_t *d0 = dense + (size_t)(rw / 4) * ns * f11::kStageBytesW;
    const float *xr = x + 4 * j;
    uint32_t *sw = sm + wi * 4 * 8 * P;
    uint32_t *se = sm + warps * 4 * 8 * P + wi * kZfExcW;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint32_t base4[4], cur[4], tot3 = 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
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
    uint4 nr[4], nc4;
    uint2 nc2;
    auto load = [&](int s) {
        const uint8_t *p = d0 + (size_t)s * f11::kStageBytesW;
#pragma unroll
        for (int q = 0; q < 4; q++) nr[q] = __ldcs((const uint4 *)(p + 512 * q) + lane);
        nc4 = __ldcs((const uint4 *)(p + 2048) + lane);
        nc2 = __ldcs((const uint2 *)(p + 2560) + lane);
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    const uint32_t *ep;
    uint32_t off;
    zf_stage(se, esc, rec[rw].start, tot3, lane, ep, off);
    for (int s = 0; s < ns; s++) {
        __syncwarp();
        const uint32_t cw[6] = {nc4.x, nc4.y, nc4.z, nc4.w, nc2.x, nc2.y};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t rv[4] = {nr[q].x, nr[q].y, nr[q].z, nr[q].w};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                uint32_t wd[4];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int gq = 2 * i + h;
                    uint32_t e0, e1;
                    zf_ew(ep, off, cur[q], e0, e1);
                    f11::dec4(rv[gq], zf_c12(cw, 48 * q + 12 * gq), base4[q], e0, e1, cur[q], wd[2 * h], wd[2 * h + 1]);
                }
                const int b = (lane + 32 * i) / 4, j0 = 2 * (lane % 4);
                uint32_t *d = sw + (q * 8 + j0) * P + b * 2;
                *(uint2 *)d = make_uint2(wd[0], wd[1]), *(uint2 *)(d + P) = make_uint2(wd[2], wd[3]);
            }
        }
        __syncwarp();
        if (s + 1 < ns) load(s + 1);
        const int t0 = s * T;
#pragma unroll 2
        for (int u = 0; u < T; u += 2) {
            const uint4 wq = *(const uint4 *)(col + u * 2);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float wf[4];
                wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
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
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// ---------------------------------------------------------------- kernels_hc.cu's kq_hc_mix: one inject coefficient
template <int M>
__device__ __forceinline__ float zf_inj1(float l) {
    return M == kVllm ? l : __fmul_rn(2.f, bf16r(sig_torch(bf16r(__fmul_rn(l, 0.25f)))));
}

// STBL_QW_MIX_PLAIN: kq_hc_mix's body, the same source (kDim: the hidden size's instance, as kq_hc_mix's)
template <int M, int kDim>
__global__ void kq_hc_mix_p(float *x, float *inj, const float *N, const float *G, const float *injl) {
    pdl_wait();
    const int j = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (inj && blockIdx.x == 0 && threadIdx.x < kHc) {
        const float l = injl[j * kHc + threadIdx.x];
        inj[j * kHc + threadIdx.x] = M == kVllm ? l : __fmul_rn(2.f, bf16r(sig_torch(bf16r(__fmul_rn(l, 0.25f)))));
    }
    if (c >= kDim) return;
    float tot = 0.f;
#pragma unroll
    for (int s = 0; s < kHc; s++) {
        const size_t at = ((size_t)j * kHc + s) * kDim + c;
        const float g = bf16r(M == kVllm ? sig_triton(G[at]) : sig_torch(G[at]));
        tot = __fadd_rn(tot, bf16r(__fmul_rn(g, N[at])));
    }
    x[(size_t)j * kDim + c] = bf16r(__fmul_rn(tot, 0.25f));
}

// ---------------------------------------------------------------- STBL_QW_UPMIX: gemv_f11.cu's K kernel + the mix
struct ZfUp {
    const uint8_t *w;
    const float *x;  // the activations a [n][k] (xs floats a row)
    size_t xs;
    float *G;        // [n][rows]
    float *mx;       // the mix's output x [n][kDim]
    float *inj;      // null: no inject coefficients at this site
    const float *N, *injl;
};

// f11_dot for NC columns with rb = w (rows / 4) + 4 blockIdx.x (rows == kHc kDim), then the mix of columns 4 blockIdx.x .. + 3
template <int M, int NC, int kDim>
__device__ __forceinline__ void zf_updot(const ZfUp &b, const uint8_t *esc, int rows, int k, int ro, float4 *tile, uint32_t *se_all) {
    __shared__ float zf_g[NC][kHc][4];  // this block's G: column c, stream s, column 4 blockIdx.x + q
    const int lane = threadIdx.x & 31, j = threadIdx.x & 7, wi = threadIdx.x / 32;
    const int rb = wi * (rows / kHc) + 4 * blockIdx.x;
    const int r = rb + (lane >> 3);
    const int segs = k / 512, t = k % 512, nb = t / 32;
    const uint64_t rowb = (uint64_t)segs * f11::kSegBytesK + (t ? (uint64_t)t + 8ull * (((3 * t + 63) / 64 + 7) / 8 * 8) : 0);
    const uint8_t *w = b.w;
    const uint4 *row4 = reinterpret_cast<const uint4 *>(w + rowb * r);
    const uint4 rec = __ldcs(reinterpret_cast<const uint4 *>(w + rowb * rows) + r);
    struct Seg {
        uint4 raw[4], c4;
        uint2 c2;
    };
    auto seg = [&](int s) {
        const uint4 *p = row4 + s * (f11::kSegBytesK / 16);
        const uint8_t *cb = reinterpret_cast<const uint8_t *>(p) + 512 + 24 * j;
        const int odd = j & 1;
        Seg v;
#pragma unroll
        for (int g = 0; g < 4; g++) v.raw[g] = __ldcs(p + g * 8 + j);
        v.c4 = __ldcs(reinterpret_cast<const uint4 *>(cb + 8 * odd));
        v.c2 = __ldcs(reinterpret_cast<const uint2 *>(cb + 16 - 16 * odd));
        return v;
    };
    Seg cur_s = {};
    if (segs) cur_s = seg(0);
    uint32_t traw[12] = {}, tpw[3] = {}, tc[6] = {};
    const int g4 = nb / 4, p = nb % 4;
    if (t) {
        const uint8_t *t0 = w + rowb * r + (uint64_t)segs * f11::kSegBytesK;
#pragma unroll
        for (int g = 0; g < 3; g++)
            if (g < g4) {
                const uint4 v = __ldcs(reinterpret_cast<const uint4 *>(t0 + 128 * g + 16 * j));
                traw[4 * g] = v.x, traw[4 * g + 1] = v.y, traw[4 * g + 2] = v.z, traw[4 * g + 3] = v.w;
            }
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (i < p) tpw[i] = __ldcs(reinterpret_cast<const unsigned *>(t0 + 128 * g4 + 4 * p * j + 4 * i));
        const int cb = ((3 * t + 63) / 64 + 7) / 8 * 8;
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (8 * i < cb) {
                const uint2 v = __ldcs(reinterpret_cast<const uint2 *>(t0 + t + cb * j + 8 * i));
                tc[2 * i] = v.x, tc[2 * i + 1] = v.y;
            }
    }
    pdl_wait();  // weights only before it (STBL_PDL)

    const uint32_t base4 = (rec.y & 255u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;
    const uint32_t s0 = (uint32_t)__shfl_sync(0xffffffffu, (int)rec.x, 0);
    const uint32_t s1 = (uint32_t)__shfl_sync(0xffffffffu, (int)(rec.x + (rec.w & 0xffffu)), 24);
    const uint32_t *ep;
    uint32_t off;
    zf_stage(se_all + wi * kZfExcW, esc, s0, s1, lane, ep, off);

    float acc[NC][4] = {};
    auto fma4 = [&](int i, uint32_t ab, uint32_t cd) {
        const float w0 = __uint_as_float(ab << 16), w1 = __uint_as_float(ab & 0xffff0000u);
        const float w2 = __uint_as_float(cd << 16), w3 = __uint_as_float(cd & 0xffff0000u);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 a = tile[128 * c + i];
            acc[c][0] = __fmaf_rn(a.x, w0, acc[c][0]);
            acc[c][1] = __fmaf_rn(a.y, w1, acc[c][1]);
            acc[c][2] = __fmaf_rn(a.z, w2, acc[c][2]);
            acc[c][3] = __fmaf_rn(a.w, w3, acc[c][3]);
        }
    };
#pragma unroll 1
    for (int s = 0; s < segs; ++s) {
        const Seg v = cur_s;
        if (s + 1 < segs) cur_s = seg(s + 1);
        if (s) __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c) tile[128 * c + threadIdx.x] = reinterpret_cast<const float4 *>(b.x + c * b.xs)[128 * s + threadIdx.x];
        __syncthreads();
        const int odd = j & 1;
        const uint32_t cw[6] = {odd ? v.c2.x : v.c4.x, odd ? v.c2.y : v.c4.y, odd ? v.c4.x : v.c4.z,
                                odd ? v.c4.y : v.c4.w, odd ? v.c4.z : v.c2.x, odd ? v.c4.w : v.c2.y};
#pragma unroll
        for (int bb = 0; bb < 16; ++bb) {
            const uint4 &rr = v.raw[bb / 4];
            const uint32_t raw = (bb & 3) == 0 ? rr.x : (bb & 3) == 1 ? rr.y : (bb & 3) == 2 ? rr.z : rr.w;
            uint32_t e0, e1, ab, cd;
            zf_ew(ep, off, cursor, e0, e1);
            f11::dec4(raw, zf_c12(cw, 12 * bb), base4, e0, e1, cursor, ab, cd);
            fma4(8 * bb + j, ab, cd);
        }
    }
    if (t) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if ((int)threadIdx.x < 8 * nb) tile[128 * c + threadIdx.x] = reinterpret_cast<const float4 *>(b.x + c * b.xs)[128 * segs + threadIdx.x];
        __syncthreads();
#pragma unroll
        for (int bb = 0; bb < 15; ++bb)
            if (bb < nb) {
                const int pi = bb - 4 * g4;
                const uint32_t raw = bb < 4 * g4 ? traw[bb < 12 ? bb : 0] : pi == 0 ? tpw[0] : pi == 1 ? tpw[1] : tpw[2];
                uint32_t e0, e1, ab, cd;
                zf_ew(ep, off, cursor, e0, e1);
                f11::dec4(raw, zf_c12(tc, 12 * bb), base4, e0, e1, cursor, ab, cd);
                fma4(8 * bb + j, ab, cd);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float &v = acc[c][m];
#pragma unroll
            for (int dd = 4; dd; dd /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, dd));  // lane xor 16, 8, 4
        }
        const float out = __fadd_rn(__fadd_rn(acc[c][0], acc[c][2]), __fadd_rn(acc[c][1], acc[c][3]));  // xor 2, then xor 1
        const float yv = ro ? bf16r(out) : out;
        if (!j) b.G[(size_t)c * rows + r] = yv, zf_g[c][wi][lane >> 3] = yv;
    }
    __syncthreads();
    // the mix of this block's 4 columns: thread (c, q) as kq_hc_mix's thread of column 4 blockIdx.x + q, position c (G from the
    // values just written, the same bits); block 0 also the inject coefficients, as kq_hc_mix's block 0
    const int tt = threadIdx.x;
    if (tt < 4 * NC) {
        const int c = tt / 4, q = tt % 4, col = 4 * blockIdx.x + q;
        float tot = 0.f;
#pragma unroll
        for (int s = 0; s < kHc; s++) {
            const size_t at = ((size_t)c * kHc + s) * kDim + col;
            const float gv = zf_g[c][s][q];
            const float g = bf16r(M == kVllm ? sig_triton(gv) : sig_torch(gv));
            tot = __fadd_rn(tot, bf16r(__fmul_rn(g, b.N[at])));
        }
        b.mx[(size_t)c * kDim + col] = bf16r(__fmul_rn(tot, 0.25f));
    } else if (b.inj && blockIdx.x == 0 && tt >= 64 && tt < 64 + kHc * NC) {
        const int i = tt - 64;  // position i / kHc, stream i % kHc
        b.inj[i] = zf_inj1<M>(b.injl[i]);
    }
}

template <int M, int NC, int kDim>
__global__ __launch_bounds__(128) void kq_f11k_upmix(const __grid_constant__ ZfUp b, const uint8_t *esc, int rows, int k, int ro) {
    extern __shared__ __align__(16) uint32_t zk_sm[];
    uint32_t *se = zk_sm;
    float4 *tile = reinterpret_cast<float4 *>(zk_sm + 4 * kZfExcW);
    zf_updot<M, NC, kDim>(b, esc, rows, k, ro, tile, se);
}

}  // namespace

extern "C" {

int stbl_qw_f11w_pair(float *y0, float *y1, const void *blk0, const void *blk1, int rows, int k, const float *x, size_t xs, int round_out,
                      int n, cudaStream_t st) {
    if (n < 1 || n > 8 || !f11::is_w(k) || !f11::shape_ok(rows, k) || rows >= 4096 || xs % 4 ||
        (((uintptr_t)blk0 | (uintptr_t)blk1 | (uintptr_t)x) & 15))
        return 0;
    ZfPair pr = {};
    const void *bl[2] = {blk0, blk1};
    float *yy[2] = {y0, y1};
    for (int i = 0; i < 2; i++) {
        const uint8_t *d = (const uint8_t *)bl[i];
        pr.y[i] = yy[i], pr.dense[i] = d, pr.rec[i] = (const f11::RecW *)(d + f11::dense_bytes_w(rows, k));
        pr.esc[i] = d + f11::dense_bytes(rows, k) + (size_t)rows * f11::rec_bytes(k);
    }
    const int threads = 64, smem = threads / 32 * (4 * 8 * (kZfT * 2 + 4) + kZfExcW) * 4;  // gemv_f11.cu's for rows < 4096
    pr.blocks = GRID(rows, threads / 8);
    switch (n) {
#define ZFW(c) case c: launch(kq_f11w_pair<c>, dim3(2 * pr.blocks), threads, smem, st, pr, x, xs, rows, k, round_out); break;
        ZFW(1) ZFW(2) ZFW(3) ZFW(4) ZFW(5) ZFW(6) ZFW(7) ZFW(8)
#undef ZFW
    }
    return 1;
}

int stbl_qw_f11k_upmix(float *G, const void *blk, int rows, int k, const float *a, size_t xs, int round_out, int n, float *x, float *inj,
                       const float *N, const float *injl, int dim, int mode, cudaStream_t st) {
    if (n < 1 || n > 8 || rows != kHc * dim || f11::is_w(k) || !f11::shape_k(rows, k) || xs % 4 || (((uintptr_t)blk | (uintptr_t)a) & 15)) return 0;
    const uint8_t *bb = (const uint8_t *)blk, *esc = bb + f11::dense_bytes(rows, k) + (size_t)rows * f11::rec_bytes(k);
    if ((uintptr_t)esc & 3) return 0;
    if (mode != kHf) kq_vllm_only(dim, "stbl_qw_f11k_upmix");
    const ZfUp b = {bb, a, xs, G, x, inj, N, injl};
    const dim3 grid(rows / 16);
    const size_t smem = 4 * kZfExcW * 4 + 2048 * (size_t)n;
#define ZFK(c)                                                                                                        \
    case c:                                                                                                           \
        if (mode == kHf) KQ_DIM(dim, launch(kq_f11k_upmix<kHf, c, D>, grid, 128, smem, st, b, esc, rows, k, round_out)); \
        else launch(kq_f11k_upmix<kVllm, c, kVllmDim>, grid, 128, smem, st, b, esc, rows, k, round_out);              \
        break;
    switch (n) {
        ZFK(1) ZFK(2) ZFK(3) ZFK(4) ZFK(5) ZFK(6) ZFK(7) ZFK(8)
    }
#undef ZFK
    return 1;
}

void stbl_qw_hc_mix_plain(float *x, float *inj, const float *N, const float *G, const float *injl, int n, int dim, int mode,
                          cudaStream_t st) {
    if (n <= 0) return;
#ifdef STBL_HIP  // plain launch: HIP has no cudaLaunchKernelEx attribute form here (no attributes were set)
    if (mode == kHf) KQ_DIM(dim, kq_hc_mix_p<kHf, D><<<dim3(GRID(dim, 256), n), 256, 0, st>>>(x, inj, N, G, injl));
    else kq_vllm_only(dim, "stbl_qw_hc_mix_plain"), kq_hc_mix_p<kVllm, kVllmDim><<<dim3(GRID(dim, 256), n), 256, 0, st>>>(x, inj, N, G, injl);
    cudaError_t e = cudaGetLastError();
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(GRID(dim, 256), n), cfg.blockDim = dim3(256), cfg.stream = st;  // no attributes: a plain stream launch
    cudaError_t e = cudaSuccess;
    if (mode == kHf) KQ_DIM(dim, e = cudaLaunchKernelEx(&cfg, kq_hc_mix_p<kHf, D>, x, inj, N, G, injl));
    else kq_vllm_only(dim, "stbl_qw_hc_mix_plain"), e = cudaLaunchKernelEx(&cfg, kq_hc_mix_p<kVllm, kVllmDim>, x, inj, N, G, injl);
#endif
    if (e != cudaSuccess) throw std::runtime_error(std::string("stbl_qw_hc_mix_plain: launch failed: ") + cudaGetErrorName(e));
}

}  // extern "C"
