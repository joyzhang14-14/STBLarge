// stbl/mac/linear/linear.metal: the matrix-vector kernels of decode and of the speculative verify (1 to 16 rows) on the
// checkpoint's stored formats, no requantization. Compiled at load (linear.mm) with fast math off.
//
// Formats (one "block" = 32 consecutive values of a weight row along K):
//   FP8   E4M3 codes [rows][k], UE8M0 scales [ceil(rows/32)][k/32] (32x32 blocks)        32 bytes per block
//   FP4   E2M1 codes [rows][k/2] (value 2i in the low nibble of byte i), UE8M0 scales
//         [rows][k/32] (1x32 blocks)                                                      16 bytes per block
//   BF16  [rows][k]                                                                       64 bytes per block
//   F32   [rows][k]                                                                      128 bytes per block
//
// Arithmetic: a decoded weight times its block scale is exact (the scale is a power of two), so each product
// w * s * x rounds as the official w * x then * s does. Each lane keeps 4 FP32 FMA chains per (row, column) over its
// blocks (values i, i+4, .. of a 32-block in chain i % 4 ... see linear.md), adds them pairwise, then the lanes sharing a
// row are added by an xor butterfly. Outputs are FP32, optionally rounded to BF16 (the official GEMMs output BF16).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef LIN_MMA_BULK
#define LIN_MMA_BULK 1  // simdgroup-matrix kernels: decode a thread's weights once per chunk (0: two per step)
#endif

// ---- helpers ------------------------------------------------------------------------------------------------------

inline float bf16r(float x) {  // round to nearest even BF16, returned as FP32
    uint b = as_type<uint>(x);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;  // inf / nan unchanged
    b += 0x7fffu + ((b >> 16) & 1u);
    return as_type<float>(b & 0xffff0000u);
}

inline float e8m0f(uint s) { return as_type<float>(s << 23); }  // 2^(s-127); code 0 gives 0 as the CUDA engine's

// E4M3 value of a code, exactly (RNE grid, no NaN handling: codes 0x7f / 0xff decode to +-480)
inline float e4m3_value(uint c) {
    const uint h = ((c & 0x7fu) << 7) | ((c & 0x80u) << 8);
    return float(as_type<half>(ushort(h))) * 256.0f;
}

// 4 E4M3 codes (the bytes of w, byte 0 first) as float4, each value / 256 (exact: halves hold the E4M3 grid / 256)
inline float4 fp8x4(uint w) {
    const uint a = ((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8);                // bytes 0 and 2
    const uint b = (((w >> 8) & 0x007f007fu) << 7) | (((w >> 8) & 0x00800080u) << 8);  // bytes 1 and 3
    const half2 ha = as_type<half2>(a), hb = as_type<half2>(b);
    return float4(float(ha.x), float(hb.x), float(ha.y), float(hb.y));
}

// 8 E2M1 codes (nibble i of w = value i) as two float4, each value / 16384 (exact)
inline void fp4x8(uint w, thread float4 &lo, thread float4 &hi) {
    const uint ev = w & 0x0f0f0f0fu, od = (w >> 4) & 0x0f0f0f0fu;  // values 0,2,4,6 / 1,3,5,7 in bytes 0..3
    const uint a = ((ev & 0x00070007u) << 9) | ((ev & 0x00080008u) << 12);                // values 0, 4
    const uint b = (((ev >> 8) & 0x00070007u) << 9) | (((ev >> 8) & 0x00080008u) << 12);  // values 2, 6
    const uint c = ((od & 0x00070007u) << 9) | ((od & 0x00080008u) << 12);                // values 1, 5
    const uint d = (((od >> 8) & 0x00070007u) << 9) | (((od >> 8) & 0x00080008u) << 12);  // values 3, 7
    const half2 ha = as_type<half2>(a), hb = as_type<half2>(b), hc = as_type<half2>(c), hd = as_type<half2>(d);
    lo = float4(float(ha.x), float(hc.x), float(hb.x), float(hd.x));
    hi = float4(float(ha.y), float(hc.y), float(hb.y), float(hd.y));
}

inline float4 bf16x2x2(uint a, uint b) {  // values 0,1 from a, 2,3 from b
    return float4(as_type<float>(a << 16), as_type<float>(a & 0xffff0000u), as_type<float>(b << 16),
                  as_type<float>(b & 0xffff0000u));
}

// E4M3 round to nearest even of x within [-448, 448] (subnormals step 2^-9)
inline float e4m3_round(float x) {
    const float a = fabs(x);
    if (a == 0.0f) return x;
    int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    e = max(e, -6);
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    return copysign(rint(a / step) * step, x);  // a / step: division by a power of two, exact
}

inline float pow2_ceil(float t) {  // 2^ceil(log2 t), t positive normal (the official fast_log2_ceil)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return as_type<float>(uint(e + 127) << 23);
}

// ---- the job table --------------------------------------------------------------------------------------------------
// A job: one matrix (rows: its own when nonzero, else a.rows; k a.k) at byte offsets woff / soff of the weight / scale buffers (plus the kernel's own
// offsets), applied to ncol <= 16 input rows. Column c reads x[xrow[c] * x_stride + xoff ..] and writes
// y[yrow[c] * y_stride + yoff + r]; weight[c] is the routing weight (gate/up kernel only).
struct LinJob {
    ulong woff, soff;
    uint ncol, yoff, xoff, rows;  // xoff: floats added to every column's x; rows: 0 = a.rows
    uint xrow[16];
    uint yrow[16];
    float weight[16];
};

struct GemvArgs {
    ulong w_base, s_base;  // added to every job's woff / soff
    uint rows, k, nblk;    // nblk = k / 32
    uint x_stride, y_stride;
    uint round_out;        // 1: round outputs to BF16
    uint srow_stride;      // FP8: scale bytes per 32-row block (nblk); FP4: per row (nblk)
    uint x_by_yrow;        // 1: column c reads x row yrow[c] (the routed down projection reads its pair's mid)
    uint wide_cols;        // lin_gemv_wide: the columns (x row c, y row c; the jobs' xrow / yrow unused)
};

// ---- formats --------------------------------------------------------------------------------------------------------
// Each format loads one row's block kb into W words and returns its q-th float4 (values 4q .. 4q+3), times sc.

enum { F_FP8 = 0, F_FP4 = 1, F_BF16 = 2, F_F32 = 3 };

template <int F> struct Fmt;

template <> struct Fmt<F_FP8> {
    static constant constexpr int W = 8, BYTES = 32;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[8]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 32u);
        const uint4 a = p[0], b = p[1];
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    }
    static inline float scale(device const uchar *s, uint row, uint kb, uint stride) {
        return e8m0f(s[(row >> 5) * stride + kb]) * 256.0f;
    }
};
template <> struct Fmt<F_FP4> {
    static constant constexpr int W = 4, BYTES = 16;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[4]) {
        const uint4 a = *(device const uint4 *)(row + kb * 16u);
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
    }
    static inline float scale(device const uchar *s, uint row, uint kb, uint stride) {
        return e8m0f(s[row * stride + kb]) * 16384.0f;
    }
};
template <> struct Fmt<F_BF16> {
    static constant constexpr int W = 16, BYTES = 64;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[16]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 64u);
        for (int i = 0; i < 4; i++) {
            const uint4 a = p[i];
            w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = a.z, w[4 * i + 3] = a.w;
        }
    }
    static inline float scale(device const uchar *, uint, uint, uint) { return 1.0f; }
};
template <> struct Fmt<F_F32> {
    static constant constexpr int W = 32, BYTES = 128;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[32]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 128u);
        for (int i = 0; i < 8; i++) {
            const uint4 a = p[i];
            w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = a.z, w[4 * i + 3] = a.w;
        }
    }
    static inline float scale(device const uchar *, uint, uint, uint) { return 1.0f; }
};

// the 8 float4 of a loaded block, times sc, handed to f(q, value4)
template <int F> struct Dec;
template <> struct Dec<F_FP8> {
    template <class Fn> static inline void each(thread const uint (&w)[8], float sc, Fn f) {
        for (int q = 0; q < 8; q++) f(q, fp8x4(w[q]) * sc);
    }
};
template <> struct Dec<F_FP4> {
    template <class Fn> static inline void each(thread const uint (&w)[4], float sc, Fn f) {
        for (int q = 0; q < 4; q++) {
            float4 lo, hi;
            fp4x8(w[q], lo, hi);
            f(2 * q, lo * sc);
            f(2 * q + 1, hi * sc);
        }
    }
};
template <> struct Dec<F_BF16> {
    template <class Fn> static inline void each(thread const uint (&w)[16], float, Fn f) {
        for (int q = 0; q < 8; q++) f(q, bf16x2x2(w[2 * q], w[2 * q + 1]));
    }
};
template <> struct Dec<F_F32> {
    template <class Fn> static inline void each(thread const uint (&w)[32], float, Fn f) {
        for (int q = 0; q < 8; q++)
            f(q, float4(as_type<float>(w[4 * q]), as_type<float>(w[4 * q + 1]), as_type<float>(w[4 * q + 2]),
                        as_type<float>(w[4 * q + 3])));
    }
};

// ---- the row-dot core -----------------------------------------------------------------------------------------------
// One simdgroup: G groups of L = 32 / G lanes; group g owns rows row0 + g*RS .. + RS-1 (row0 for the simdgroup);
// lane li of a group takes blocks li, li + L, ... Returns, in every lane of a group, the full sums of its rows by
// column (after the butterfly), in out[r][c].
template <int F, int G, int RS, int NC>
inline void rows_dot(device const uchar *wbase, device const uchar *sbase, uint row_g, uint rows, uint k, uint nblk,
                     uint sstride, thread device const float *(&xp)[NC], uint li, thread float (&out)[RS][NC]) {
    constexpr int L = 32 / G;
    using T = Fmt<F>;
    device const uchar *wr[RS];
    uint rr[RS];
    for (int r = 0; r < RS; r++) {
        rr[r] = min(row_g + uint(r), rows - 1u);
        wr[r] = wbase + (ulong)rr[r] * (ulong)(nblk * T::BYTES);
    }
    float4 acc[RS][NC];
    for (int r = 0; r < RS; r++)
        for (int c = 0; c < NC; c++) acc[r][c] = float4(0.0f);
    for (uint kb = li; kb < nblk; kb += L) {
        uint w[RS][T::W];
        float sc[RS];
        for (int r = 0; r < RS; r++) {
            T::load(wr[r], kb, w[r]);
            sc[r] = T::scale(sbase, rr[r], kb, sstride);
        }
        for (int r = 0; r < RS; r++) {
            Dec<F>::each(w[r], sc[r], [&](int q, float4 wv) {
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(device const float4 *)(xp[c] + kb * 32u + uint(q) * 4u);
                    acc[r][c] = fma(wv, xv, acc[r][c]);
                }
            });
        }
    }
    for (int r = 0; r < RS; r++)
        for (int c = 0; c < NC; c++) {
            float s = (acc[r][c].x + acc[r][c].y) + (acc[r][c].z + acc[r][c].w);
            for (int o = L / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, ushort(o));
            out[r][c] = s;
        }
}

// ---- dense / job GEMV -----------------------------------------------------------------------------------------------
// Grid: (ceil(rows / (NSG G RS)), njobs); threads NSG * 32.
template <int F, int G, int RS, int NC>
kernel void lin_gemv(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                     device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                     constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int L = 32 / G;
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint g = lane / L, li = lane % L;
    const uint rows = j.rows ? j.rows : a.rows;
    const uint row_g = (tg.x * nsg + sg) * (G * RS) + g * RS;
    if ((tg.x * nsg + sg) * (G * RS) >= rows) return;  // the whole simdgroup is past the end (no barriers here)
    device const float *xp[NC];
    for (int c = 0; c < NC; c++) {
        const uint cc = uint(c) < ncol ? uint(c) : 0u;
        xp[c] = X + (ulong)(a.x_by_yrow ? j.yrow[cc] : j.xrow[cc]) * a.x_stride + j.xoff;
    }
    float out[RS][NC];
    rows_dot<F, G, RS, NC>(Wb + a.w_base + j.woff, Sb + a.s_base + j.soff, row_g, rows, a.k, a.nblk, a.srow_stride,
                           xp, li, out);
    if (li != 0) return;
    for (int r = 0; r < RS; r++) {
        const uint row = row_g + uint(r);
        if (row >= rows) break;
        for (int c = 0; c < NC; c++) {
            if (uint(c) >= ncol) break;
            const float v = out[r][c];
            Y[(ulong)j.yrow[c] * a.y_stride + j.yoff + row] = a.round_out ? bf16r(v) : v;
        }
    }
}

// ---- the simdgroup-matrix row-dot (2 to 16 columns) -------------------------------------------------------------------
// C[8 rows][8 columns] += A[8 rows][8 k] B[8 k][8 columns] by simdgroup_multiply_accumulate (FP32). Within a chunk of 8 S
// values of k, step s (0 .. S-1) takes virtual k v (0..7) = actual k S v + s: so the thread holding A[fm][fn], A[fm][fn+1]
// (lane layout as MLX's: fm = (q & 4) + (lane / 2) % 4, fn = (q & 2) * 2 + (lane % 2) * 2, q = lane / 4) needs the 2 S
// consecutive weights from S fn of its row (16 bytes for FP8, S = 8, and FP4, S = 16; 32 for BF16, S = 8), and the
// thread holding B[fm][fn], B[fm][fn+1] the S consecutive inputs from S fm of its two columns. The sum over k does not
// depend on the order, so this is the same dot product; each product w s x rounds as w x then s (s a power of two).
template <int F> struct Mma;
template <> struct Mma<F_FP8> {
    static constant constexpr int S = 8, CH = 64;
    struct Raw { uint4 w; float sc; };
    static inline Raw load(device const uchar *row, uint ch, uint fn, device const uchar *s, uint r, uint nblk) {
        Raw o;
        o.w = *(device const uint4 *)(row + ch * 64u + fn * 8u);
        o.sc = e8m0f(s[(r >> 5) * nblk + ch * 2u + fn / 4u]) * 256.0f;
        return o;
    }
    static inline void decode(thread const Raw &o, thread float4 (&v)[4]) {  // the 16 values, times the scale
        v[0] = fp8x4(o.w.x) * o.sc, v[1] = fp8x4(o.w.y) * o.sc, v[2] = fp8x4(o.w.z) * o.sc, v[3] = fp8x4(o.w.w) * o.sc;
    }
    static inline float2 pair(thread const Raw &o, int st) {  // values st, 8 + st of the 16 bytes
        const uint a = (st < 4 ? o.w.x : o.w.y) >> (8 * (st & 3)), b = (st < 4 ? o.w.z : o.w.w) >> (8 * (st & 3));
        const uint h = ((a & 0x7fu) << 7) | ((a & 0x80u) << 8) | ((b & 0x7fu) << 23) | ((b & 0x80u) << 24);
        return float2(as_type<half2>(h)) * o.sc;
    }
};
template <> struct Mma<F_FP4> {
    static constant constexpr int S = 16, CH = 128;
    struct Raw { uint4 w; float sc; };
    static inline Raw load(device const uchar *row, uint ch, uint fn, device const uchar *s, uint r, uint nblk) {
        Raw o;
        o.w = *(device const uint4 *)(row + ch * 64u + fn * 8u);
        o.sc = e8m0f(s[r * nblk + ch * 4u + fn / 2u]) * 16384.0f;
        return o;
    }
    static inline void decode(thread const Raw &o, thread float4 (&v)[8]) {  // the 32 values, times the scale
        fp4x8(o.w.x, v[0], v[1]);
        fp4x8(o.w.y, v[2], v[3]);
        fp4x8(o.w.z, v[4], v[5]);
        fp4x8(o.w.w, v[6], v[7]);
        for (int i = 0; i < 8; i++) v[i] *= o.sc;
    }
    static inline float2 pair(thread const Raw &o, int st) {  // nibbles st, 16 + st of the 16 bytes
        const uint a = (st < 8 ? o.w.x : o.w.y) >> (4 * (st & 7)), b = (st < 8 ? o.w.z : o.w.w) >> (4 * (st & 7));
        const uint h = ((a & 7u) << 9) | ((a & 8u) << 12) | ((b & 7u) << 25) | ((b & 8u) << 28);
        return float2(as_type<half2>(h)) * o.sc;
    }
};
template <> struct Mma<F_BF16> {
    static constant constexpr int S = 8, CH = 64;
    struct Raw { uint4 a, b; float sc; };
    static inline Raw load(device const uchar *row, uint ch, uint fn, device const uchar *, uint, uint) {
        Raw o;
        device const uint4 *p = (device const uint4 *)(row + ch * 128u + fn * 16u);
        o.a = p[0], o.b = p[1], o.sc = 1.0f;
        return o;
    }
    static inline void decode(thread const Raw &o, thread float4 (&v)[4]) {  // the 16 values
        v[0] = bf16x2x2(o.a.x, o.a.y), v[1] = bf16x2x2(o.a.z, o.a.w), v[2] = bf16x2x2(o.b.x, o.b.y),
        v[3] = bf16x2x2(o.b.z, o.b.w);
    }
    static inline float2 pair(thread const Raw &o, int st) {  // elements st, 8 + st of the 16
        const uint wa = (st < 2 ? o.a.x : st < 4 ? o.a.y : st < 6 ? o.a.z : o.a.w);
        const uint wb = (st < 2 ? o.b.x : st < 4 ? o.b.y : st < 6 ? o.b.z : o.b.w);
        return float2(as_type<float>((st & 1) ? (wa & 0xffff0000u) : (wa << 16)),
                      as_type<float>((st & 1) ? (wb & 0xffff0000u) : (wb << 16)));
    }
};

// One simdgroup: R row tiles (rows row0 .. row0 + 8R - 1) x CT column tiles, chunks ch0, ch0 + cstep, ... of k.
// acc[r][t]: the thread's elements of C tile (r, t): rows fm, columns fn, fn + 1 (+ 8 t).
template <int F, int R, int CT>
inline void rows_mma(device const uchar *wbase, device const uchar *sbase, uint row0, uint rows, uint nblk,
                     thread device const float *(&xp)[2 * CT], uint ch0, uint cstep, uint lane,
                     thread simdgroup_float8x8 (&acc)[R][CT]) {
    using M = Mma<F>;
    constexpr int S = M::S;
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    const uint nch = nblk * 32u / uint(M::CH);
    const uint rowbytes = F == F_FP4 ? nblk * 16u : F == F_FP8 ? nblk * 32u : nblk * 64u;
    device const uchar *wr[R];
    uint rr[R];
    for (int r = 0; r < R; r++) {
        rr[r] = min(row0 + 8u * uint(r) + fm, rows - 1u);
        wr[r] = wbase + (ulong)rr[r] * rowbytes;
    }
    for (int r = 0; r < R; r++)
        for (int t = 0; t < CT; t++) acc[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ch = ch0; ch < nch; ch += cstep) {
        typename M::Raw raw[R];
        for (int r = 0; r < R; r++) raw[r] = M::load(wr[r], ch, fn, sbase, rr[r], nblk);
#if LIN_MMA_BULK
        float4 dv[R][S / 2];  // the thread's 2 S weights of each row tile, decoded once per chunk
        for (int r = 0; r < R; r++) M::decode(raw[r], dv[r]);
#endif
        for (int h = 0; h < S / 8; h++) {  // 8 steps at a time: the inputs of 8 steps in registers
            float4 xv[2 * CT][2];
            for (int c = 0; c < 2 * CT; c++) {
                device const float4 *p = (device const float4 *)(xp[c] + ch * uint(M::CH) + fm * uint(S) + uint(h) * 8u);
                xv[c][0] = p[0], xv[c][1] = p[1];
            }
            for (int st = 0; st < 8; st++) {
                simdgroup_float8x8 b[CT];
                for (int t = 0; t < CT; t++) {
                    const float b0 = st < 4 ? xv[2 * t][0][st] : xv[2 * t][1][st - 4];
                    const float b1 = st < 4 ? xv[2 * t + 1][0][st] : xv[2 * t + 1][1][st - 4];
                    b[t].thread_elements()[0] = b0;
                    b[t].thread_elements()[1] = b1;
                }
                for (int r = 0; r < R; r++) {
                    simdgroup_float8x8 a;
#if LIN_MMA_BULK
                    const int i0 = h * 8 + st, i1 = S + h * 8 + st;
                    const float2 w = float2(dv[r][i0 / 4][i0 % 4], dv[r][i1 / 4][i1 % 4]);
#else
                    const float2 w = M::pair(raw[r], h * 8 + st);
#endif
                    a.thread_elements()[0] = w.x;
                    a.thread_elements()[1] = w.y;
                    for (int t = 0; t < CT; t++) simdgroup_multiply_accumulate(acc[r][t], a, b[t], acc[r][t]);
                }
            }
        }
    }
}

// Grid: (ceil(rows / 8R), njobs); NSG simdgroups split the chunks of k and add their sums in simdgroup order.
template <int F, int R, int CT>
kernel void lin_gemv_mma(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                         device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                         constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][R][CT][32][2];  // NSG <= 8
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    device const float *xp[2 * CT];
    for (int t = 0; t < CT; t++)
        for (int e = 0; e < 2; e++) {
            const uint c = fn + uint(e) + 8u * uint(t), cc = c < ncol ? c : 0u;
            xp[2 * t + e] = X + (ulong)(a.x_by_yrow ? j.yrow[cc] : j.xrow[cc]) * a.x_stride + j.xoff;
        }
    const uint rows = j.rows ? j.rows : a.rows;
    const uint row0 = tg.x * 8u * uint(R);
    if (row0 >= rows) return;  // the whole threadgroup: no barrier is skipped by part of it
    simdgroup_float8x8 acc[R][CT];
    rows_mma<F, R, CT>(Wb + a.w_base + j.woff, Sb + a.s_base + j.soff, row0, rows, a.nblk, xp, sg, nsg, lane, acc);
    for (int r = 0; r < R; r++)
        for (int t = 0; t < CT; t++) {
            red[sg][r][t][lane][0] = acc[r][t].thread_elements()[0];
            red[sg][r][t][lane][1] = acc[r][t].thread_elements()[1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int r = 0; r < R; r++) {
        const uint row = row0 + 8u * uint(r) + fm;
        if (row >= rows) continue;
        for (int t = 0; t < CT; t++)
            for (int e = 0; e < 2; e++) {
                const uint c = fn + uint(e) + 8u * uint(t);
                if (c >= ncol) continue;
                float v = red[0][r][t][lane][e];
                for (uint k = 1; k < nsg; k++) v += red[k][r][t][lane][e];
                Y[(ulong)j.yrow[c] * a.y_stride + j.yoff + row] = a.round_out ? bf16r(v) : v;
            }
    }
}

// ---- many columns (a prompt pass): the simdgroup-matrix kernel over 8 CT columns a threadgroup ------------------------
// The same row-dot as lin_gemv_mma (rows_mma: each simdgroup's chunks of k, the simdgroups' sums added in order), so each
// output has the bits lin_gemv_mma gives it at the same NSG, whatever CT and R: columns c0 .. c0 + 8 CT - 1 of
// a.wide_cols (grid z), column c reading x row c and writing y row c. Grid: (ceil(rows / 8R), njobs, ceil(cols / 8CT)).
// R 4, CT 2 (linear.mm): 1.2-1.8x the 16-column calls' speed at the attention's shapes (more R CT spills registers).
template <int F, int R, int CT>
kernel void lin_gemv_wide(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                          device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                          constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][R][CT][32][2];  // NSG <= 8
    device const LinJob &j = jobs[tg.y];
    const uint ncol = a.wide_cols, c0 = tg.z * 8u * uint(CT);
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    device const float *xp[2 * CT];
    for (int t = 0; t < CT; t++)
        for (int e = 0; e < 2; e++) {
            const uint c = c0 + fn + uint(e) + 8u * uint(t), cc = c < ncol ? c : c0;
            xp[2 * t + e] = X + (ulong)cc * a.x_stride + j.xoff;
        }
    const uint rows = j.rows ? j.rows : a.rows;
    const uint row0 = tg.x * 8u * uint(R);
    if (row0 >= rows) return;  // the whole threadgroup: no barrier is skipped by part of it
    simdgroup_float8x8 acc[R][CT];
    rows_mma<F, R, CT>(Wb + a.w_base + j.woff, Sb + a.s_base + j.soff, row0, rows, a.nblk, xp, sg, nsg, lane, acc);
    for (int r = 0; r < R; r++)
        for (int t = 0; t < CT; t++) {
            red[sg][r][t][lane][0] = acc[r][t].thread_elements()[0];
            red[sg][r][t][lane][1] = acc[r][t].thread_elements()[1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int r = 0; r < R; r++) {
        const uint row = row0 + 8u * uint(r) + fm;
        if (row >= rows) continue;
        for (int t = 0; t < CT; t++)
            for (int e = 0; e < 2; e++) {
                const uint c = c0 + fn + uint(e) + 8u * uint(t);
                if (c >= ncol) continue;
                float v = red[0][r][t][lane][e];
                for (uint k = 1; k < nsg; k++) v += red[k][r][t][lane][e];
                Y[(ulong)c * a.y_stride + j.yoff + row] = a.round_out ? bf16r(v) : v;
            }
    }
}

// ---- the simdgroup-matrix kernels in decode's order (row-count independence, linear.h kExactCols) -------------------
// The row-dot kernel with L = 32 / G lanes per row gives each (row, column) 4 L FMA chains: chain (l, i) runs over the
// blocks kb = l, l + L, .. in order and, within a block, over its values 4 Q + i, Q = 0 .. 7 (the float4 lanes); then
// lane l adds (c0 + c1) + (c2 + c3), and an xor butterfly adds the L lanes (offsets L / 2 .. 1), lane 0's sum being the
// output. simdgroup_multiply_accumulate on FP32 8x8 tiles is a sequential FMA over its 8 k in order, starting from C
// (measured on the M5 Max: bit for bit on 1.28 M random elements, see docs/mac/linear.md). So one MMA with k = Q,
// A[m][Q] = w[m][32 kb + 4 Q + i] and B[Q][n] = x[n][32 kb + 4 Q + i] is 8 steps of chain (kb mod L, i) for 8 rows x 8
// columns at once: the same work per weight as lin_gemv_mma, the same bits as rows_dot<F, G, ..> for every column.
// NSG simdgroups split the blocks: simdgroup s takes kb = s, s + NSG, .. (NSG divides L), so it holds the chains of the
// lanes l = s, s + NSG, .. (L / NSG of them, 4 tiles each); the butterfly's levels L / 2 .. NSG pair lanes of one
// simdgroup and are added in registers, the levels NSG / 2 .. 1 across simdgroups through threadgroup memory. A
// simdgroup keeps at most LIN_XMMA_P lanes' tiles live at a time (more spill to memory: 10-30x slower), looping over
// groups of lanes jj = a + A b; chains of different lanes are independent, so the order of each is unchanged.

// a thread's 8 consecutive values 4 fn .. 4 fn + 7 of block kb of a row, times the block's scale (rows_dot's products)
template <int F> struct XW;
template <> struct XW<F_FP8> {
    static inline void get(device const uchar *row, device const uchar *s, uint r, uint kb, uint sstride, uint fn,
                           thread float4 &lo, thread float4 &hi) {
        const uint2 w = *(device const uint2 *)(row + kb * 32u + fn * 4u);
        const float sc = Fmt<F_FP8>::scale(s, r, kb, sstride);
        lo = fp8x4(w.x) * sc, hi = fp8x4(w.y) * sc;
    }
};
template <> struct XW<F_FP4> {
    static inline void get(device const uchar *row, device const uchar *s, uint r, uint kb, uint sstride, uint fn,
                           thread float4 &lo, thread float4 &hi) {
        const uint w = *(device const uint *)(row + kb * 16u + fn * 2u);
        const float sc = Fmt<F_FP4>::scale(s, r, kb, sstride);
        fp4x8(w, lo, hi);
        lo = lo * sc, hi = hi * sc;
    }
};
template <> struct XW<F_BF16> {
    static inline void get(device const uchar *row, device const uchar *, uint, uint kb, uint, uint fn, thread float4 &lo,
                           thread float4 &hi) {
        const uint4 a = *(device const uint4 *)(row + kb * 64u + fn * 8u);
        lo = bf16x2x2(a.x, a.y), hi = bf16x2x2(a.z, a.w);
    }
};
template <> struct XW<F_F32> {
    static inline void get(device const uchar *row, device const uchar *, uint, uint kb, uint, uint fn, thread float4 &lo,
                           thread float4 &hi) {
        device const float4 *p = (device const float4 *)(row + kb * 128u + fn * 16u);
        lo = p[0], hi = p[1];
    }
};

// One simdgroup, R row tiles (rows row0 + 8 t .. + 7) of 8 columns, blocks s, s + NSG, ..: v[t][e] = the thread's
// elements (row 8 t + fm, column fn + e) of lane s's partial butterfly (levels L / 2 .. NSG added). Each input fragment
// serves the R tiles. With R > 1 one lane's tiles are live at a time (2 lanes x 4 x 2 tiles plus the R weight fragments
// spill: 3x slower; R = 4 spills even so).
#ifndef LIN_XMMA_P
#define LIN_XMMA_P 4
#endif
template <int F, int L, int NSG, int R>
inline void rows_xmma(device const uchar *wbase, device const uchar *sbase, uint row0, uint rows, uint nblk, uint sstride,
                      thread device const float *(&xp)[2], uint s, uint lane, thread float (&v)[R][2]) {
    constexpr int J = L / NSG;          // lanes l = s + NSG jj per simdgroup
    constexpr int PM = R == 1 ? LIN_XMMA_P : 1;
    constexpr int P = J < PM ? J : PM;  // lanes in registers at a time (P x 4 x R tiles)
    constexpr int A = J / P;            // lane groups jj = a + A b, b < P: butterfly levels >= A within a group
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    const uint rowbytes = F == F_FP4 ? nblk * 16u : F == F_FP8 ? nblk * 32u : F == F_BF16 ? nblk * 64u : nblk * 128u;
    const uint rr0 = min(row0 + fm, rows - 1u);
    device const uchar *wr0 = wbase + (ulong)rr0 * rowbytes;
    float r[A][R][2];
#pragma unroll
    for (int ga = 0; ga < A; ga++) {
        simdgroup_float8x8 acc[P][4][R];
#pragma unroll
        for (int b = 0; b < P; b++)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int t = 0; t < R; t++) acc[b][i][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint base = 0; base < nblk; base += uint(L)) {
#pragma unroll
            for (int b = 0; b < P; b++) {
                const uint kb = base + uint((ga + A * b) * NSG) + s;  // lane l = kb mod L = jj NSG + s
                if (kb >= nblk) continue;  // uniform
                const float4 x0 = *(device const float4 *)(xp[0] + kb * 32u + fm * 4u);
                const float4 x1 = *(device const float4 *)(xp[1] + kb * 32u + fm * 4u);
                float4 lo[R], hi[R];
#pragma unroll
                for (int t = 0; t < R; t++) {
                    const uint rt = min(row0 + 8u * uint(t) + fm, rows - 1u);
                    XW<F>::get(t == 0 ? wr0 : wbase + (ulong)rt * rowbytes, sbase, t == 0 ? rr0 : rt, kb, sstride, fn, lo[t], hi[t]);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    simdgroup_float8x8 bm;
                    bm.thread_elements()[0] = x0[i];
                    bm.thread_elements()[1] = x1[i];
#pragma unroll
                    for (int t = 0; t < R; t++) {
                        simdgroup_float8x8 a;
                        a.thread_elements()[0] = lo[t][i];
                        a.thread_elements()[1] = hi[t][i];
                        simdgroup_multiply_accumulate(acc[b][i][t], a, bm, acc[b][i][t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < R; t++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float u[P];
#pragma unroll
                for (int b = 0; b < P; b++)
                    u[b] = (acc[b][0][t].thread_elements()[e] + acc[b][1][t].thread_elements()[e]) +
                           (acc[b][2][t].thread_elements()[e] + acc[b][3][t].thread_elements()[e]);
                for (int o = P / 2; o > 0; o >>= 1)  // butterfly levels A o NSG: lanes b and b + o of the group
                    for (int b = 0; b < o; b++) u[b] = u[b] + u[b + o];
                r[ga][t][e] = u[0];
            }
    }
#pragma unroll
    for (int t = 0; t < R; t++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float u[A];
            for (int ga = 0; ga < A; ga++) u[ga] = r[ga][t][e];
            for (int o = A / 2; o > 0; o >>= 1)  // levels o NSG, NSG <= o NSG < A NSG: across the groups
                for (int ga = 0; ga < o; ga++) u[ga] = u[ga] + u[ga + o];
            v[t][e] = u[0];
        }
}

// The butterfly's levels NSG / 2 .. 1: lane s's partials red[s][i] -> lane 0's sum
template <int NSG>
inline float xmma_finish(threadgroup const float *red, uint stride, uint i) {
    float w[NSG];
    for (int s = 0; s < NSG; s++) w[s] = red[s * stride + i];
    for (int o = NSG / 2; o > 0; o >>= 1)
        for (int s = 0; s < o; s++) w[s] = w[s] + w[s + o];
    return w[0];
}

// lin_gemv in decode's order on simdgroup matrices. Grid (ceil(rows / 8 R), njobs); NSG simdgroups, R row tiles each.
template <int F, int L, int NSG, int R>
kernel void lin_gemv_xmma(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                          device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                          constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[NSG][64 * R];  // [s][(tile 8 + row fm) * 8 + column]
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    device const float *xp[2];
    for (int e = 0; e < 2; e++) {
        const uint c = fn + uint(e), cc = c < ncol ? c : 0u;
        xp[e] = X + (ulong)(a.x_by_yrow ? j.yrow[cc] : j.xrow[cc]) * a.x_stride + j.xoff;
    }
    const uint rows = j.rows ? j.rows : a.rows;
    const uint row0 = tg.x * 8u * uint(R);
    if (row0 >= rows) return;  // the whole threadgroup
    float v[R][2];
    rows_xmma<F, L, NSG, R>(Wb + a.w_base + j.woff, Sb + a.s_base + j.soff, row0, rows, a.nblk, a.srow_stride, xp, sg, lane, v);
    for (int t = 0; t < R; t++)
        for (int e = 0; e < 2; e++) red[sg][(uint(t) * 8u + fm) * 8u + fn + uint(e)] = v[t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32u + lane; i < 64u * uint(R); i += NSG * 32u) {
        const uint r = i / 8u, c = i % 8u, row = row0 + r;
        if (row >= rows || c >= ncol) continue;
        const float y = xmma_finish<NSG>(&red[0][0], 64u * uint(R), i);
        Y[(ulong)j.yrow[c] * a.y_stride + j.yoff + row] = a.round_out ? bf16r(y) : y;
    }
}

// ---- gate + up + SwiGLU (+ routing weight) + FP8 act quant ----------------------------------------------------------
// One threadgroup: 32 consecutive intermediate rows m0 .. m0+31 of one job: gate rows (w1) and up rows (w3), 64 weight
// rows over NSG = 64 / (G RS) simdgroups, all of the job's columns. Then per column, as the official Expert and the CUDA
// engine's k_swiglu_q: g = bf16(gate), u = bf16(up); u = clamp(u, -limit, limit), g = min(g, limit) (limit > 0);
// h = bf16(silu(g) * u * weight); mid = act_quant_fp8(h) over the 32 values (bf16(e4m3(h / s) * s)).
// Optional debug output gu: [pair][2][inter] the unrounded gate / up sums.
struct GateUpArgs {
    ulong w1, s1, w3, s3;  // offsets added to each job's woff (codes) / soff (scales)
    uint inter, k, nblk;   // inter rows, k = input width
    uint x_stride, mid_stride;
    uint srow_stride;
    float limit;
    uint debug;  // 1: also write the unrounded gate / up sums into gu
};

// The SwiGLU epilogue of the gate/up kernels: part[64][NCP] holds the 32 gate then the 32 up sums of rows m0 .. m0 + 31
// by column; simdgroup sg takes columns sg, sg + nsg, ..
template <int NCP>
inline void swiglu_quant(threadgroup float (&part)[64][NCP], device const LinJob &j, constant GateUpArgs &a,
                         device float *MID, device float *GU, uint m0, uint ncol, uint sg, uint nsg, uint lane) {
    for (uint c = sg; c < ncol; c += nsg) {
        const float gs = part[lane][c], us = part[32 + lane][c];
        float gv = bf16r(gs), uv = bf16r(us);
        if (a.limit > 0.0f) {
            uv = min(max(uv, -a.limit), a.limit);
            gv = min(gv, a.limit);
        }
        const float h = bf16r(gv / (1.0f + precise::exp(-gv)) * uv * j.weight[c]);
        const float amax = max(simd_max(fabs(h)), 1e-4f);
        const float s = pow2_ceil(amax * (1.0f / 448.0f));
        const float q = bf16r(e4m3_round(min(max(h / s, -448.0f), 448.0f)) * s);
        MID[(ulong)j.yrow[c] * a.mid_stride + m0 + lane] = q;
        if (a.debug) {
            GU[(ulong)j.yrow[c] * 2u * a.inter + m0 + lane] = gs;
            GU[(ulong)j.yrow[c] * 2u * a.inter + a.inter + m0 + lane] = us;
        }
    }
}

template <int F, int G, int RS, int NC>
kernel void lin_gate_up(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                        device const float *X [[buffer(2)]], device float *MID [[buffer(3)]],
                        constant GateUpArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                        device float *GU [[buffer(6)]], device const uchar *W3b [[buffer(7)]],
                        device const uchar *S3b [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int L = 32 / G;
    threadgroup float part[64][NC];
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint g = lane / L, li = lane % L;
    const uint m0 = tg.x * 32u;
    const uint wrow = sg * (G * RS) + g * RS;  // 0..63: < 32 gate rows, >= 32 up rows (a group never straddles)
    const bool up = wrow >= 32u;
    device const float *xp[NC];
    for (int c = 0; c < NC; c++) xp[c] = X + (ulong)j.xrow[uint(c) < ncol ? c : 0] * a.x_stride + j.xoff;
    float out[RS][NC];
    device const uchar *wb = (up ? W3b + a.w3 : Wb + a.w1) + j.woff;
    device const uchar *sb = (up ? S3b + a.s3 : Sb + a.s1) + j.soff;
    rows_dot<F, G, RS, NC>(wb, sb, m0 + (wrow & 31u), a.inter, a.k, a.nblk, a.srow_stride, xp, li, out);
    if (li == 0)
        for (int r = 0; r < RS; r++)
            for (int c = 0; c < NC; c++) part[wrow + uint(r)][c] = out[r][c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    swiglu_quant<NC>(part, j, a, MID, GU, m0, ncol, sg, nsg, lane);
}

// lin_gate_up with the simdgroup-matrix row-dot: the 64 weight rows are 8 tiles of 8 (4 gate, 4 up); (8 / R) KS
// simdgroups, simdgroup sg takes tiles (sg % (8 / R)) R .. + R - 1 and the chunks of k congruent to sg / (8 / R) mod KS.
template <int F, int R, int CT>
kernel void lin_gate_up_mma(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                            device const float *X [[buffer(2)]], device float *MID [[buffer(3)]],
                            constant GateUpArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                            device float *GU [[buffer(6)]], device const uchar *W3b [[buffer(7)]],
                            device const uchar *S3b [[buffer(8)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NT = 8 / R;
    threadgroup float red[4][64][8 * CT];  // KS <= 4
    threadgroup float part[64][8 * CT];
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint ks = nsg / NT, kpart = sg / NT, t0 = (sg % NT) * R;  // first tile
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    device const float *xp[2 * CT];
    for (int t = 0; t < CT; t++)
        for (int e = 0; e < 2; e++) {
            const uint c = fn + uint(e) + 8u * uint(t), cc = c < ncol ? c : 0u;
            xp[2 * t + e] = X + (ulong)j.xrow[cc] * a.x_stride + j.xoff;
        }
    const uint m0 = tg.x * 32u;
    const bool up = t0 >= 4u;  // R <= 4: a simdgroup's tiles are all gate or all up
    device const uchar *wb = (up ? W3b + a.w3 : Wb + a.w1) + j.woff;
    device const uchar *sb = (up ? S3b + a.s3 : Sb + a.s1) + j.soff;
    simdgroup_float8x8 acc[R][CT];
    rows_mma<F, R, CT>(wb, sb, m0 + (t0 & 3u) * 8u, a.inter, a.nblk, xp, kpart, ks, lane, acc);
    for (int r = 0; r < R; r++)
        for (int t = 0; t < CT; t++)
            for (int e = 0; e < 2; e++) red[kpart][(t0 + uint(r)) * 8u + fm][8u * uint(t) + fn + uint(e)] = acc[r][t].thread_elements()[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32u + lane; i < 64u * 8u * CT; i += nsg * 32u) {
        const uint rr = i / (8u * CT), cc = i % (8u * CT);
        float v = red[0][rr][cc];
        for (uint k = 1; k < ks; k++) v += red[k][rr][cc];
        part[rr][cc] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    swiglu_quant<8 * CT>(part, j, a, MID, GU, m0, ncol, sg, nsg, lane);
}

// lin_gate_up in decode's order on simdgroup matrices: the 64 weight rows are 8 tiles of 8 (4 gate, 4 up); 8 / R x KS
// simdgroups, simdgroup sg takes tiles R (sg % (8 / R)) .. + R - 1 and the blocks of lanes congruent to sg / (8 / R)
// mod KS (rows_xmma, NSG = KS).
template <int F, int L, int KS, int R>
kernel void lin_gate_up_xmma(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                             device const float *X [[buffer(2)]], device float *MID [[buffer(3)]],
                             constant GateUpArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                             device float *GU [[buffer(6)]], device const uchar *W3b [[buffer(7)]],
                             device const uchar *S3b [[buffer(8)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[KS][64 * 8];  // [k part][weight row * 8 + column]
    threadgroup float part[64][8];
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    constexpr uint TS = 8u / uint(R);  // tile slots
    const uint tile0 = (sg % TS) * uint(R), kpart = sg / TS;
    const uint q = lane / 4u;
    const uint fm = (q & 4u) + (lane / 2u) % 4u, fn = (q & 2u) * 2u + (lane % 2u) * 2u;
    device const float *xp[2];
    for (int e = 0; e < 2; e++) {
        const uint c = fn + uint(e), cc = c < ncol ? c : 0u;
        xp[e] = X + (ulong)j.xrow[cc] * a.x_stride + j.xoff;
    }
    const uint m0 = tg.x * 32u;
    const bool up = tile0 >= 4u;  // R <= 4: a slot's tiles are all gate or all up
    device const uchar *wb = (up ? W3b + a.w3 : Wb + a.w1) + j.woff;
    device const uchar *sb = (up ? S3b + a.s3 : Sb + a.s1) + j.soff;
    float v[R][2];
    rows_xmma<F, L, KS, R>(wb, sb, m0 + (tile0 & 3u) * 8u, a.inter, a.nblk, a.srow_stride, xp, kpart, lane, v);
    for (int t = 0; t < R; t++)
        for (int e = 0; e < 2; e++) red[kpart][((tile0 + uint(t)) * 8u + fm) * 8u + fn + uint(e)] = v[t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32u + lane; i < 64u * 8u; i += nsg * 32u) part[i / 8u][i % 8u] = xmma_finish<KS>(&red[0][0], 64u * 8u, i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    swiglu_quant<8>(part, j, a, MID, GU, m0, ncol, sg, nsg, lane);
}

// ---- SwiGLU + FP8 act quant on its own: gu [col][2][inter] (gate then up sums) -> mid [col][mid_stride] ---------------
// The epilogue of the gate/up kernels for gate / up computed elsewhere (the shared expert through gemv_multi). Grid
// (inter, ncol), 32-aligned simdgroups along inter. weight: 1.
kernel void lin_swiglu_quant(device const float *GU [[buffer(0)]], device float *MID [[buffer(1)]],
                             constant uint4 &a [[buffer(2)]],  // inter, mid_stride, -, limit bits
                             uint2 i [[thread_position_in_grid]]) {
    const uint inter = a.x, c = i.y, m = i.x;
    const float limit = as_type<float>(a.w);
    float gv = bf16r(GU[(ulong)c * 2u * inter + m]), uv = bf16r(GU[(ulong)c * 2u * inter + inter + m]);
    if (limit > 0.0f) {
        uv = min(max(uv, -limit), limit);
        gv = min(gv, limit);
    }
    const float h = bf16r(gv / (1.0f + precise::exp(-gv)) * uv * 1.0f);
    const float amax = max(simd_max(fabs(h)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    MID[(ulong)c * a.y + m] = bf16r(e4m3_round(min(max(h / s, -448.0f), 448.0f)) * s);
}

// ---- the routed experts' job tables, built on the GPU from a layer's routing ------------------------------------------
// Pairs (position j < n, rank k < topk) of ids / w / hit / slot ([.][kt] int32 / float). Pass 0 takes the pairs with
// hit != 0, pass 1 the others. The pairs of one slot make one job (an expert read once), its columns in pair order:
// column c = (j, k) reads x row j and writes row j kt + k (mid and output). Jobs with at least big_min columns (big_min >
// 0) go to the big table, else those with at least mid_min (mid_min > 0) to the mid table, the others to the small one;
// within a table jobs are numbered in the order of their first pair. ind: 4 (6 with mid_min) x
// MTLDispatchThreadgroupsIndirectArguments: (gu_x, small jobs, 1), (dn_small, small jobs, 1), (gu_x, big jobs, 1),
// (dn_big, big jobs, 1), (gu_x, mid jobs, 1), (dn_mid, mid jobs, 1). Threadgroup 0 (256 threads, n topk <= 256) builds; the
// others (quant != 0) write xq = act_quant_fp8(x) of the n rows of dim values, 256 values each.
struct PrepArgs {
    ulong expert_bytes;
    uint n, topk, kt, pass;
    uint dim, quant, big_min, mid_min;
    uint gu_x, dn_small, dn_big, dn_mid;
};

kernel void lin_route_prep(device const float *w [[buffer(0)]], device const int *hit [[buffer(1)]],
                           device const int *slot [[buffer(2)]], device LinJob *jsmall [[buffer(3)]],
                           device LinJob *jbig [[buffer(4)]], device uint *ind [[buffer(5)]],
                           device const float *X [[buffer(6)]], device float *XQ [[buffer(7)]],
                           constant PrepArgs &a [[buffer(8)]], device LinJob *jmid [[buffer(9)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
    if (tg > 0) {
        const uint i = (tg - 1u) * 256u + t;
        const bool in = i < a.n * a.dim;  // n dim % 32 == 0: whole simdgroups in or out
        const float v = in ? X[i] : 0.0f;
        const float amax = max(simd_max(fabs(v)), 1e-4f);
        const float s = pow2_ceil(amax * (1.0f / 448.0f));
        if (in) XQ[i] = bf16r(e4m3_round(min(max(v / s, -448.0f), 448.0f)) * s);
        return;
    }
    threadgroup int ssl[256];
    threadgroup uint ssel[256], slead[256], sbig[256], sfirst[256];
    const uint np = a.n * a.topk;
    const uint j = t / max(a.topk, 1u), k = t % max(a.topk, 1u);
    bool sel = false;
    int sl = -1;
    if (t < np) {
        sl = slot[j * a.kt + k];
        // a pair without a slot (-1: a miss the host has not resolved; the layers a failed forward's drain runs) is
        // left out: grouped by slot, every such pair would be one job of up to n * topk columns, past LinJob's 16
        // (its writes then went far outside the tables, into the expert pool). Resolved pairs always have one.
        sel = (hit[j * a.kt + k] != 0) == (a.pass == 0u) && sl >= 0;
    }
    ssel[t] = sel, ssl[t] = sl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = 0, cnt = 0, first = t;
    if (sel)
        for (uint q = 0; q < np; q++)
            if (ssel[q] && ssl[q] == sl) {
                if (q < t) {
                    if (col == 0) first = q;
                    col++;
                }
                cnt++;
            }
    // the table: 2 (big) from big_min columns, 1 (mid) from mid_min, else 0 (small)
    const uint tb = a.big_min > 0u && cnt >= a.big_min ? 2u : a.mid_min > 0u && cnt >= a.mid_min ? 1u : 0u;
    slead[t] = sel && col == 0, sbig[t] = tb, sfirst[t] = first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint ns = 0, nb = 0, nm = 0;
        for (uint q = 0; q < np; q++)
            if (slead[q]) {
                if (sbig[q] == 2u) nb++;
                else if (sbig[q] == 1u) nm++;
                else ns++;
            }
        ind[0] = a.gu_x, ind[1] = ns, ind[2] = 1u;
        ind[3] = a.dn_small, ind[4] = ns, ind[5] = 1u;
        ind[6] = a.gu_x, ind[7] = nb, ind[8] = 1u;
        ind[9] = a.dn_big, ind[10] = nb, ind[11] = 1u;
        if (a.mid_min > 0u) ind[12] = a.gu_x, ind[13] = nm, ind[14] = 1u, ind[15] = a.dn_mid, ind[16] = nm, ind[17] = 1u;
    }
    if (!sel) return;
    uint ji = 0;  // the job's number: leaders of the same table before the group's first pair
    for (uint q = 0; q < first; q++)
        if (slead[q] && sbig[q] == tb) ji++;
    device LinJob &jb = tb == 2u ? jbig[ji] : tb == 1u ? jmid[ji] : jsmall[ji];
    if (col == 0) {
        jb.woff = jb.soff = (ulong)sl * a.expert_bytes;
        jb.ncol = cnt, jb.yoff = 0u, jb.xoff = 0u, jb.rows = 0u;
    }
    jb.xrow[col] = j;
    jb.yrow[col] = j * a.kt + k;
    jb.weight[col] = w[j * a.kt + k];
}

// ---- FP4 experts on the matrix units (matmul2d), 3 to 16 columns a job ------------------------------------------------
// The simdgroup-matrix kernels are compute-bound for FP4 at 3+ columns (FP32 MMA, about 7.5 TMAC/s). Here each k step of
// 64 decodes the 64 weight rows' FP4 codes times their scales into BF16 in threadgroup memory (exact: 2 significant bits
// and a power of two), and gathers the job's columns' inputs into a BF16 tile [BM][64] (exact: the inputs are
// FP8-quantized values), then matmul2d multiply-accumulates into FP32 (as prefill's pf_exp_*). MODE 0, gate/up: 64 rows
// = 32 gate (w1) + 32 up (w3) rows of intermediate rows m0 .. m0 + 31, then the SwiGLU + quant epilogue of lin_gate_up.
// MODE 1, down: 64 rows of w2, y[yrow[c]][row] = bf16(sum). Grid (rows / 64, jobs); NSG simdgroups.
inline uint fp4_bf16(uint c, uint s) {  // an E2M1 code (low 4 bits) times 2^(s - 127), as BF16 bits; s = 0 gives 0
    const uint e = (c >> 1) & 3u, m = c & 1u, sg = (c & 8u) << 12;
    const uint mag = s == 0u ? 0u : e ? (((e + s - 1u) << 7) | (m << 6)) : (m ? ((s - 1u) << 7) : 0u);
    return sg | mag;
}

template <int MODE, int BM, int NSG, int BK>
inline void fp4_tc(device const uchar *W1, device const uchar *S1, device const uchar *W3, device const uchar *S3,
                   device const float *X, device const LinJob &j, uint ncol, uint xstride, bool by_yrow, uint K,
                   uint n0, threadgroup bfloat *ws, threadgroup bfloat *xs, uint tid, threadgroup float (*part)[BM]) {
    constexpr int BN = 64, NT = NSG * 32;
    constexpr int NL = BN * BK / 32 / NT;  // 16-byte loads (32 values) per thread and step
    static_assert(NL >= 1 && BN * BK / 32 % NT == 0, "tile / threads");
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline> XT(xs, extents<int32_t, BK, BM>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> WT(ws, extents<int32_t, BK, BN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(XT), decltype(WT), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    const uint kb = K / 2u, ks = K / 32u;
    // load l of this thread: tile row r = (tid + l NT) / H, part h = (tid + l NT) % H (32 values each, H = BK / 32)
    constexpr uint H = BK / 32;
    device const uchar *wp[NL];
    device const uchar *sp[NL];
    for (int l = 0; l < NL; l++) {
        const uint q = tid + uint(l) * NT, r = q / H, h = q % H;
        const bool up = MODE == 0 && r >= 32u;
        const uint row = MODE == 0 ? n0 + (r & 31u) : n0 + r;
        wp[l] = (up ? W3 : W1) + (ulong)row * kb + h * 16u;
        sp[l] = (up ? S3 : S1) + (ulong)row * ks + h;
    }
    uint4 raw[NL];
    uint sc[NL];
    for (int l = 0; l < NL; l++) raw[l] = *(device const uint4 *)wp[l], sc[l] = sp[l][0];
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (int l = 0; l < NL; l++) {  // decode this step's weights into the tile
            const uint q = tid + uint(l) * NT, r = q / H, c = (q % H) * 32u;
            const uint w4[4] = {raw[l].x, raw[l].y, raw[l].z, raw[l].w};
            for (int i = 0; i < 4; i++) {
                const uint v = w4[i], s = sc[l];
                *(threadgroup uint4 *)(ws + r * BK + c + uint(i) * 8u) =
                    uint4(fp4_bf16(v, s) | (fp4_bf16(v >> 4, s) << 16), fp4_bf16(v >> 8, s) | (fp4_bf16(v >> 12, s) << 16),
                          fp4_bf16(v >> 16, s) | (fp4_bf16(v >> 20, s) << 16), fp4_bf16(v >> 24, s) | (fp4_bf16(v >> 28, s) << 16));
            }
        }
        for (uint i = tid; i < BM * BK / 4; i += NT) {  // the columns' inputs, 4 a step
            const uint m = i / (BK / 4), c = (i % (BK / 4)) * 4, mm = m < ncol ? m : 0u;
            const float4 v = *(device const float4 *)(X + (ulong)(by_yrow ? j.yrow[mm] : j.xrow[mm]) * xstride + j.xoff + k0 + c);
            *(threadgroup packed_bfloat4 *)(xs + m * BK + c) = packed_bfloat4(bfloat4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < K)  // the next step's weights in flight during the product
            for (int l = 0; l < NL; l++) {
                raw[l] = *(device const uint4 *)(wp[l] + (k0 + BK) / 2u);
                sc[l] = sp[l][(k0 + BK) >> 5];
            }
        op.run(XT, WT, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);  // [0] weight row (n), [1] column (m)
        part[idx[0]][idx[1]] = cT[i];
    }
}

// threadgroup memory: the weight tile 64 x 64 BF16 (8 KB), aliased afterwards by part [64][BM] floats; the input tile
template <int BM, int NSG, int BK>
kernel void lin_gate_up_tc(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                           device const float *X [[buffer(2)]], device float *MID [[buffer(3)]],
                           constant GateUpArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                           device float *GU [[buffer(6)]], device const uchar *W3b [[buffer(7)]],
                           device const uchar *S3b [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shm[(64 * BK / 2 > 64 * BM ? 64 * BK / 2 : 64 * BM)];
    threadgroup bfloat xs[BM * BK];
    threadgroup bfloat *ws = (threadgroup bfloat *)shm;
    threadgroup float (*part)[BM] = (threadgroup float (*)[BM])shm;
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint m0 = tg.x * 32u;
    fp4_tc<0, BM, NSG, BK>(Wb + a.w1 + j.woff, Sb + a.s1 + j.soff, W3b + a.w3 + j.woff, S3b + a.s3 + j.soff, X, j, ncol,
                       a.x_stride, false, a.k, m0, ws, xs, tid, part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    swiglu_quant<BM>(*(threadgroup float (*)[64][BM])shm, j, a, MID, GU, m0, ncol, sg, NSG, lane);
}

template <int BM, int NSG, int BK>
kernel void lin_down_tc(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                        device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                        constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[(64 * BK / 2 > 64 * BM ? 64 * BK / 2 : 64 * BM)];
    threadgroup bfloat xs[BM * BK];
    threadgroup bfloat *ws = (threadgroup bfloat *)shm;
    threadgroup float (*part)[BM] = (threadgroup float (*)[BM])shm;
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint rows = j.rows ? j.rows : a.rows, n0 = tg.x * 64u;
    device const uchar *w = Wb + a.w_base + j.woff, *s = Sb + a.s_base + j.soff;
    fp4_tc<1, BM, NSG, BK>(w, s, w, s, X, j, ncol, a.x_stride, a.x_by_yrow != 0u, a.k, n0, ws, xs, tid, part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * ncol; i += NSG * 32u) {
        const uint r = i % 64u, c = i / 64u, row = n0 + r;
        if (row < rows) {
            const float v = part[r][c];
            Y[(ulong)j.yrow[c] * a.y_stride + j.yoff + row] = a.round_out ? bf16r(v) : v;
        }
    }
}

// ---- act_quant_fp8: per 32 values, s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) * s) ------------
kernel void lin_act_quant_fp8(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                              constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float v = i < n ? src[i] : 0.0f;  // n % 32 == 0: whole simdgroups are in or out
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    if (i < n) dst[i] = bf16r(e4m3_round(min(max(v / s, -448.0f), 448.0f)) * s);
}

// ---- peak read bandwidth probe: each thread sums uint4 loads, strided over the grid ---------------------------------
kernel void lin_bw_read(device const uint4 *src [[buffer(0)]], device uint *sink [[buffer(1)]],
                        constant ulong &n4 [[buffer(2)]], uint i [[thread_position_in_grid]],
                        uint nt [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (ulong p = i; p < n4; p += nt * 4ul) {
        const uint4 a = src[p];
        const uint4 b = p + nt < n4 ? src[p + nt] : uint4(0);
        const uint4 c = p + 2ul * nt < n4 ? src[p + 2ul * nt] : uint4(0);
        const uint4 d = p + 3ul * nt < n4 ? src[p + 3ul * nt] : uint4(0);
        acc ^= a ^ b ^ c ^ d;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) sink[0] = 1u;
}
// 128 contiguous bytes per thread and step (8 uint4), as a GEMV lane reading two 64-byte row pieces
kernel void lin_bw_read8(device const uint4 *src [[buffer(0)]], device uint *sink [[buffer(1)]],
                         constant ulong &n4 [[buffer(2)]], uint i [[thread_position_in_grid]],
                         uint nt [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (ulong p = (ulong)i * 8ul; p + 7ul < n4; p += (ulong)nt * 8ul) {
        uint4 v[8];
        for (int k = 0; k < 8; k++) v[k] = src[p + k];
        for (int k = 0; k < 8; k++) acc ^= v[k];
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) sink[0] = 1u;
}
// the same with 64 contiguous bytes per thread and step (4 uint4), 2 steps in flight
kernel void lin_bw_read4(device const uint4 *src [[buffer(0)]], device uint *sink [[buffer(1)]],
                         constant ulong &n4 [[buffer(2)]], uint i [[thread_position_in_grid]],
                         uint nt [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (ulong p = (ulong)i * 4ul; p + 3ul < n4; p += (ulong)nt * 8ul) {
        const uint4 a = src[p], b = src[p + 1], c = src[p + 2], d = src[p + 3];
        const ulong p2 = p + (ulong)nt * 4ul;
        const bool two = p2 + 3ul < n4;
        const uint4 e = two ? src[p2] : uint4(0), f = two ? src[p2 + 1] : uint4(0), g = two ? src[p2 + 2] : uint4(0),
                    h = two ? src[p2 + 3] : uint4(0);
        acc ^= a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) sink[0] = 1u;
}

// ---- instances ------------------------------------------------------------------------------------------------------
#define LIN_GEMV(F, FN, G, RS, NC)                                                                                      \
    template [[host_name("lin_gemv_" #FN "_g" #G "_r" #RS "_c" #NC)]] kernel void lin_gemv<F, G, RS, NC>(            \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint2, uint, uint, uint);
#define LIN_GU(F, FN, G, RS, NC)                                                                                        \
    template [[host_name("lin_gate_up_" #FN "_g" #G "_r" #RS "_c" #NC)]] kernel void lin_gate_up<F, G, RS, NC>(      \
        device const uchar *, device const uchar *, device const float *, device float *, constant GateUpArgs &,      \
        device const LinJob *, device float *, device const uchar *, device const uchar *, uint2, uint, uint, uint);

#define LIN_MMA(F, FN, R, CT)                                                                                           \
    template [[host_name("lin_mma_" #FN "_r" #R "_t" #CT)]] kernel void lin_gemv_mma<F, R, CT>(                       \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint2, uint, uint, uint);

#define LIN_WIDE(F, FN, R, CT)                                                                                          \
    template [[host_name("lin_wide_" #FN "_r" #R "_t" #CT)]] kernel void lin_gemv_wide<F, R, CT>(                     \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint3, uint, uint, uint);

#define LIN_GU_MMA(F, FN, R, CT)                                                                                        \
    template [[host_name("lin_gumma_" #FN "_r" #R "_t" #CT)]] kernel void lin_gate_up_mma<F, R, CT>(                 \
        device const uchar *, device const uchar *, device const float *, device float *, constant GateUpArgs &,      \
        device const LinJob *, device float *, device const uchar *, device const uchar *, uint2, uint, uint, uint);

#define LIN_TC(BM, NSG, BK)                                                                                             \
    template [[host_name("lin_tcgu_m" #BM "_s" #NSG "_k" #BK)]] kernel void lin_gate_up_tc<BM, NSG, BK>(              \
        device const uchar *, device const uchar *, device const float *, device float *, constant GateUpArgs &,      \
        device const LinJob *, device float *, device const uchar *, device const uchar *, uint2, uint, uint, uint);  \
    template [[host_name("lin_tcdn_m" #BM "_s" #NSG "_k" #BK)]] kernel void lin_down_tc<BM, NSG, BK>(                 \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint2, uint);

#define LIN_XMMA(F, FN, L, NSG, R)                                                                                      \
    template [[host_name("lin_xmma_" #FN "_l" #L "_s" #NSG "_r" #R)]] kernel void lin_gemv_xmma<F, L, NSG, R>(         \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint2, uint, uint);

#define LIN_GU_XMMA(F, FN, L, KS, R)                                                                                    \
    template [[host_name("lin_guxmma_" #FN "_l" #L "_s" #KS "_r" #R)]] kernel void lin_gate_up_xmma<F, L, KS, R>(     \
        device const uchar *, device const uchar *, device const float *, device float *, constant GateUpArgs &,      \
        device const LinJob *, device float *, device const uchar *, device const uchar *, uint2, uint, uint, uint);

// linear.mm appends the LIN_GEMV / LIN_GU / LIN_MMA / LIN_GU_MMA / LIN_TC / LIN_XMMA / LIN_GU_XMMA lines of the instances it uses
