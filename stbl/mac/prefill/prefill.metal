// The prefill kernels (stbl/mac/prefill): batched matrix products on the checkpoint's stored formats for chunks of
// 64 to 16,384 positions, on the M5's matrix units through MetalPerformancePrimitives' matmul2d.
//
// Arithmetic. A weight tile is decoded in threadgroup memory to BF16 values that equal the stored values exactly: an FP8
// E4M3 code times its UE8M0 power-of-two scale has 4 significant bits, an FP4 E2M1 code times its scale 2, and BF16 has
// 8 bits and FP32's exponent range, so no decoded weight is rounded. The activations of every FP8 / FP4 product are
// FP8-quantized first (act_quant: per 32 values, a power-of-two scale and E4M3 codes, as the official implementation and
// the CUDA engine do), so they too are BF16 values exactly. Every product of two such values is exact in FP32, and the sums
// accumulate in FP32 on the matrix units. What differs from the CUDA engine is only the order of the FP32 additions.
//
// Layouts. Activations row-major: row m (a position, or a (position, expert) pair) at x + m * ldx. Weights as stored:
// W [N][K] (output row n, input k), FP8 scales [N / 32][K / 32]; routed experts per slot: codes [N][K / 2] (low nibble
// first) and scales [N][K / 32]. Outputs FP32 row-major (y + m * ldy), or BF16 where named.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---- formats ---------------------------------------------------------------------------------------------------

inline float e4m3f(uint c) {  // E4M3 (bias 7, no infinities; 0x7f / 0xff are NaN and do not occur in weights)
    const uint e = (c >> 3) & 15u, m = c & 7u;
    const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (c & 128u) ? -v : v;
}
inline float e8m0f(uint s) { return as_type<float>(s << 23); }  // UE8M0: 2^(s - 127) (s = 0 gives 0, as the CUDA engine)
constant float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// The BF16 bits of a stored code times its UE8M0 scale 2^(s - 127), by integer arithmetic on the exponent (exact: the
// codes have 4 (E4M3) or 2 (E2M1) significant bits). Scale byte 0 gives 0, as e8m0f does. Scales above 2^120 would
// overflow the exponent field; no checkpoint scale comes near.
inline uint fp8_bf16(uint c, uint s) {  // c: one E4M3 byte
    const uint e = (c >> 3) & 15u, sg = (c & 128u) << 8;
    if (s == 0u) return sg;
    if (e) return sg | ((e + s - 7u) << 7) | ((c & 7u) << 4);
    return sg | (as_type<uint>(float(c & 7u) * 0.001953125f * e8m0f(s)) >> 16);  // subnormal codes
}
inline uint fp4_bf16(uint c, uint s) {  // c: an E2M1 code in the low 4 bits
    const uint e = (c >> 1) & 3u, m = c & 1u, sg = (c & 8u) << 12;
    const uint mag = s == 0u ? 0u : e ? (((e + s - 1u) << 7) | (m << 6)) : (m ? ((s - 1u) << 7) : 0u);
    return sg | mag;
}

inline float pow2_ceil(float t) {  // the smallest power of two >= t (t > 0, normal)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
inline float e4m3_round(float x) {  // round to nearest even on the E4M3 grid, |x| <= 448
    const float a = fabs(x);
    if (a < 0.015625f) return rint(x * 512.f) * 0.001953125f;  // subnormal step 2^-9
    const int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;  // 2^e <= a
    const float q = as_type<float>(uint(e - 3 + 127) << 23);    // step 2^(e-3)
    return rint(x / q) * q;
}
inline float bf16r(float v) { return float(bfloat(v)); }  // round to BF16, nearest even

// ---- act_quant: FP8 per 32 values -------------------------------------------------------------------------------
// The official act_quant(x, 32, ue8m0): per 32 consecutive values of a row, s = 2^ceil(log2(max(amax, 1e-4) / 448)),
// value = bf16(e4m3(clamp(x / s)) * s). One thread a value, a SIMD group a block (rows of k % 32 == 0 values).
// Writes the BF16 values (exact) into qb and, when f32 != 0, the same values as FP32 into qf.
kernel void pf_act_quant_fp8(device const float *x [[buffer(0)]], device bfloat *qb [[buffer(1)]], device float *qf [[buffer(2)]],
                             constant uint3 &p [[buffer(3)]],  // n values, ld src (0: packed), f32 out
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;  // n % 32 == 0: whole SIMD groups leave together
    const float v = x[i];
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const float q = bf16r(e4m3_round(clamp(v / s, -448.f, 448.f)) * s);
    qb[i] = bfloat(q);
    if (p.z) qf[i] = q;
}

// ---- dense GEMM: Y[M][N] = X[M][K] . W[N][K]^T -------------------------------------------------------------------
struct GemmP {
    int M, N, K;     // per group
    int ldx, ldy;    // row strides (elements)
    int x_gk;        // group g reads x columns g * x_gk ..
    int y_gn;        // and writes y columns g * y_gn ..; its weights are rows g * N .. of the matrix
    int round_out;   // 1: outputs rounded to BF16 (the official BF16 tensors)
    int ksc;         // FP8: scale columns (K_total / 32) of the stored matrix
};

// Decodes rows n0 .. n0 + BN - 1, columns k0 .. k0 + BK - 1 of W into ws [BN][BK].
template <int WT, int BN, int BK, int NT>
inline void deq_tile(threadgroup bfloat *ws, device const uchar *w, device const uchar *sc, int n0, int nlast, int k0, int K, int ksc, uint tid) {
    if (WT == 0) {  // FP8 E4M3 with 32 x 32 UE8M0 scales
        for (int i = tid; i < BN * BK / 4; i += NT) {
            const int r = i / (BK / 4), c = (i % (BK / 4)) * 4, n = min(n0 + r, nlast);  // rows past the matrix: its last (not stored)
            const uint v = *(device const uint *)(w + (size_t)n * K + k0 + c);
            const uint s = sc[(size_t)(n >> 5) * ksc + ((k0 + c) >> 5)];
            *(threadgroup uint2 *)(ws + r * BK + c) =
                uint2(fp8_bf16(v & 255u, s) | (fp8_bf16((v >> 8) & 255u, s) << 16), fp8_bf16((v >> 16) & 255u, s) | (fp8_bf16(v >> 24, s) << 16));
        }
    } else {  // BF16 as stored
        for (int i = tid; i < BN * BK / 4; i += NT) {
            const int r = i / (BK / 4), c = (i % (BK / 4)) * 4, n = min(n0 + r, nlast);
            *(threadgroup uint2 *)(ws + r * BK + c) = *(device const uint2 *)((device const bfloat *)w + (size_t)n * K + k0 + c);
        }
    }
}

template <typename XT, int WT, int BM, int BN, int NSG>
inline void gemm_body(device const XT *x, device const uchar *w, device const uchar *sc, device float *y, constant GemmP &p,
                      threadgroup bfloat *ws, uint3 tg, uint tid) {
    constexpr int BK = 64, NT = NSG * 32;
    const int g = tg.z, m0 = tg.y * BM, n0 = tg.x * BN, nw0 = g * p.N + n0;
    x += (size_t)g * p.x_gk;
    y += (size_t)g * p.y_gn;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device XT, dextents<int32_t, 2>, tensor_inline> X((device XT *)x, dextents<int32_t, 2>(p.K, p.M), array<int, 2>{1, p.ldx});
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W0(ws, extents<int32_t, BK, BN>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W1(ws + BN * BK, extents<int32_t, BK, BN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X), decltype(W0), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    const bool full = m0 + BM <= p.M;
    for (int k0 = 0, t = 0; k0 < p.K; k0 += BK, t ^= 1) {
        deq_tile<WT, BN, BK, NT>(ws + t * BN * BK, w, sc, nw0, g * p.N + p.N - 1, k0, p.K, p.ksc, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            auto tX = X.template slice<BK, BM>(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        } else {
            auto tX = X.slice(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);  // [0] column (n), [1] row (m)
        const int m = m0 + idx[1], n = n0 + idx[0];
        if (m < p.M && n < p.N) y[(size_t)m * p.ldy + n] = p.round_out ? bf16r(cT[i]) : cT[i];
    }
}

#define PF_GEMM(name, XT, WT, BM, BN, NSG)                                                                                         \
    kernel void name(device const XT *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], \
                     device float *y [[buffer(3)]], constant GemmP &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]]) {                                                                   \
        threadgroup bfloat ws[2 * BN * 64];                                                                                        \
        gemm_body<XT, WT, BM, BN, NSG>(x, w, sc, y, p, ws, tg, tid);                                                               \
    }
#define PF_GEMM_TILES(xn, XT, wn, WT)                         \
    PF_GEMM(pf_gemm_##xn##_##wn##_128x64, XT, WT, 128, 64, 4) \
    PF_GEMM(pf_gemm_##xn##_##wn##_64x64, XT, WT, 64, 64, 4)   \
    PF_GEMM(pf_gemm_##xn##_##wn##_32x64, XT, WT, 32, 64, 4)   \
    PF_GEMM(pf_gemm_##xn##_##wn##_256x64, XT, WT, 256, 64, 8) \
    PF_GEMM(pf_gemm_##xn##_##wn##_128x128, XT, WT, 128, 128, 8)
PF_GEMM_TILES(bf16, bfloat, fp8, 0)
PF_GEMM_TILES(f16, half, fp8, 0)
PF_GEMM_TILES(f32, float, fp8, 0)
PF_GEMM_TILES(bf16, bfloat, bf16, 1)
PF_GEMM_TILES(f32, float, bf16, 1)

// ---- routed experts (FP4 E2M1, scales per row per 32 inputs), grouped by expert ------------------------------------
// The chunk's (position, expert) pairs sorted by expert: expert batch entry e has rows q0[e] .. q0[e] + cnt[e] - 1 of the
// gathered activations, its weights at slot byte offset off[e] of the slot buffer.
struct ExpP {
    int D, I;            // hidden 5120, intermediate 2304
    float limit;         // SwiGLU clamp (10)
    int pad;
    ulong seg[6];        // byte offsets in a slot: w1 codes, w1 scales, w3 codes, w3 scales, w2 codes, w2 scales
};

// Rows n0 .. n0 + BN - 1, inputs k0 .. k0 + BK - 1 of an FP4 matrix (K inputs a row) into ws [BN][BK].
template <int BN, int BK, int NT>
inline void deq_fp4(threadgroup bfloat *ws, device const uchar *w, device const uchar *sc, int n0, int k0, int K, uint tid) {
    for (int i = tid; i < BN * BK / 8; i += NT) {  // 4 bytes = 8 values a step
        const int r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        const uint v = *(device const uint *)(w + (size_t)(n0 + r) * (K / 2) + (k0 + c) / 2);
        const uint s = sc[(size_t)(n0 + r) * (K / 32) + ((k0 + c) >> 5)];
        *(threadgroup uint4 *)(ws + r * BK + c) = uint4(fp4_bf16(v, s) | (fp4_bf16(v >> 4, s) << 16), fp4_bf16(v >> 8, s) | (fp4_bf16(v >> 12, s) << 16),
                                                      fp4_bf16(v >> 16, s) | (fp4_bf16(v >> 20, s) << 16), fp4_bf16(v >> 24, s) | (fp4_bf16(v >> 28, s) << 16));
    }
}

// One FP4 product of every pair row of every expert of the batch. Grid: (Nout / BN, row tiles); row tile y is items[y]:
// an expert entry and its first row (the host's tile plan, pf_expert_tiles). MODE 0, gate and up: K = D inputs, Nout = 2 I outputs, output n < I from w1 row n, n >= I from w3 row n - I,
// gu[q][n] = bf16(x_q . w_n) (the CUDA engine's round_out GEMMs). MODE 1, down: K = I, Nout = D from w2,
// eo[yi[q]][n] = bf16(midq_q . w2_n), the pair's output row yi[q] (position j, route r: j * topk + r).
template <int MODE, int BM, int BN, int NSG>
inline void exp_body(device const bfloat *xin, device const uchar *slots, device const ulong *off, device const int *q0, device const int *cnt,
                     device const int *yi, device void *out, constant ExpP &p, device const int2 *items, threadgroup bfloat *ws, uint3 tg, uint tid) {
    constexpr int BK = 64, NT = NSG * 32;
    const int2 it = items[tg.y];  // (entry, first row) of this row tile
    const int e = it.x, rows = cnt[e], m0 = it.y, n0 = tg.x * BN;
    const int qa = q0[e], K = MODE == 0 ? p.D : p.I, Nout = MODE == 0 ? 2 * p.I : p.D;
    device const uchar *slot = slots + off[e];
    const int sg = MODE == 1 ? 4 : n0 < p.I ? 0 : 2, nr = MODE == 0 && n0 >= p.I ? n0 - p.I : n0;  // BN divides I
    device const uchar *wc = slot + p.seg[sg], *wsc = slot + p.seg[sg + 1];
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    // rows past the expert's last: the next expert's or the padding (outputs not stored)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X((device bfloat *)xin + (size_t)qa * K, dextents<int32_t, 2>(K, m0 + BM));
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W0(ws, extents<int32_t, BK, BN>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W1(ws + BN * BK, extents<int32_t, BK, BN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X), decltype(W0), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    for (int k0 = 0, t = 0; k0 < K; k0 += BK, t ^= 1) {  // two stages, one barrier a step
        deq_fp4<BN, BK, NT>(ws + t * BN * BK, wc, wsc, nr, k0, K, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tX = X.template slice<BK, BM>(k0, m0);
        if (t) op.run(tX, W1, cT);
        else op.run(tX, W0, cT);
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);  // [0] column, [1] row
        const int m = m0 + idx[1], n = n0 + idx[0];
        if (m >= rows) continue;
        if (MODE == 0) ((device bfloat *)out)[(size_t)(qa + m) * Nout + n] = bfloat(cT[i]);
        else ((device bfloat *)out)[(size_t)yi[qa + m] * Nout + n] = bfloat(cT[i]);
    }
}

#define PF_EXP(name, MODE, BM, BN, NSG)                                                                                           \
    kernel void name(device const bfloat *xin [[buffer(0)]], device const uchar *slots [[buffer(1)]], device const ulong *off [[buffer(2)]], \
                     device const int *q0 [[buffer(3)]], device const int *cnt [[buffer(4)]], device const int *yi [[buffer(5)]],          \
                     device void *out [[buffer(6)]], constant ExpP &p [[buffer(7)]], device const int2 *items [[buffer(8)]],                  \
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                               \
        threadgroup bfloat ws[2 * BN * 64];                                                                                               \
        exp_body<MODE, BM, BN, NSG>(xin, slots, off, q0, cnt, yi, out, p, items, ws, tg, tid);                                                   \
    }
PF_EXP(pf_exp_gu_32x64, 0, 32, 64, 4)
PF_EXP(pf_exp_gu_64x64, 0, 64, 64, 4)
PF_EXP(pf_exp_gu_128x64, 0, 128, 64, 4)
PF_EXP(pf_exp_gu_256x64, 0, 256, 64, 8)
PF_EXP(pf_exp_dn_32x64, 1, 32, 64, 4)
PF_EXP(pf_exp_dn_64x64, 1, 64, 64, 4)
PF_EXP(pf_exp_dn_128x64, 1, 128, 64, 4)
PF_EXP(pf_exp_dn_256x64, 1, 256, 64, 8)

// SwiGLU with the clamps and the pair's routing weight, then act_quant of the result (the CUDA engine's k_pf_swiglu and
// stbl_act_quant_fp8): mid = bf16(silu(min(g, L)) * clamp(u, -L, L) * wt[q]), g = gu[q][i], u = gu[q][I + i];
// midq[q][i] = act_quant(mid) (BF16), mid itself into midf when p.z. One thread a value, a SIMD group 32 values of a row.
kernel void pf_swiglu_quant(device const bfloat *gu [[buffer(0)]], device const float *wt [[buffer(1)]], device bfloat *midq [[buffer(2)]],
                            device float *midf [[buffer(3)]], constant uint4 &p [[buffer(4)]],  // Q, I, write midf, limit (float bits)
                            uint i [[thread_position_in_grid]]) {
    const uint I = p.y, q = i / I, c = i % I;
    if (q >= p.x) return;  // I % 32 == 0: whole SIMD groups leave together
    const float L = as_type<float>(p.w);
    float gv = gu[(size_t)q * 2 * I + c], uv = gu[(size_t)q * 2 * I + I + c];
    if (L > 0) uv = clamp(uv, -L, L), gv = min(gv, L);
    const float v = bf16r(gv / (1.f + precise::exp(-gv)) * uv * wt[q]);
    if (p.z) midf[i] = v;
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    midq[i] = bfloat(bf16r(e4m3_round(clamp(v / s, -448.f, 448.f)) * s));
}

// ---- gathers and sums ---------------------------------------------------------------------------------------------
// dst[q][k] = src[xi[q]][k] (BF16 rows of k values, 4 a thread)
kernel void pf_gather_rows(device const bfloat *src [[buffer(0)]], device const int *xi [[buffer(1)]], device bfloat *dst [[buffer(2)]],
                           constant uint2 &p [[buffer(3)]],  // k, rows
                           uint2 i [[thread_position_in_grid]]) {
    const uint c = i.x * 4, q = i.y;
    if (c >= p.x || q >= p.y) return;
    *(device uint2 *)(dst + (size_t)q * p.x + c) = *(device const uint2 *)(src + (size_t)xi[q] * p.x + c);
}

// out[j][d] = bf16(sum over r < topk of eo[j * topk + r][d] (in route order) + shared[j][d]) (the CUDA k_pf_moe_sum)
kernel void pf_moe_sum(device const bfloat *eo [[buffer(0)]], device const float *shared [[buffer(1)]], device float *out [[buffer(2)]],
                       constant uint3 &p [[buffer(3)]],  // positions, topk, dim
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.z) return;
    const uint j = i / p.z, d = i % p.z;
    float v = 0.f;
    for (uint r = 0; r < p.y; r++) v += float(eo[((size_t)j * p.y + r) * p.z + d]);
    out[i] = bf16r(v + shared[i]);
}

// ---- the layer-wise pass's glue (prefill.mm) ----------------------------------------------------------------------

// The shared expert's SwiGLU + act_quant on FP32 gate / up rows (gu [Q][ld]: gate at column c, up at I + c), weight 1:
// midq[q][c] = act_quant(bf16(silu(min(g, L)) * clamp(u, -L, L))) as BF16.
kernel void pf_swiglu_quant_f32(device const float *gu [[buffer(0)]], device bfloat *midq [[buffer(1)]],
                                constant uint4 &p [[buffer(2)]],  // Q, I, ld, limit bits
                                uint i [[thread_position_in_grid]]) {
    const uint I = p.y, q = i / I, c = i % I;
    if (q >= p.x) return;
    const float L = as_type<float>(p.w);
    float gv = gu[(size_t)q * p.z + c], uv = gu[(size_t)q * p.z + I + c];
    if (L > 0) uv = clamp(uv, -L, L), gv = min(gv, L);
    const float v = bf16r(gv / (1.f + precise::exp(-gv)) * uv);
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    midq[i] = bfloat(bf16r(e4m3_round(clamp(v / s, -448.f, 448.f)) * s));
}

kernel void pf_f32_to_bf16(device const float *x [[buffer(0)]], device bfloat *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = bfloat(x[i]);  // exact for the BF16 / FP8 values it is used on
}
kernel void pf_bf16_to_f32(device const bfloat *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = float(x[i]);
}
kernel void pf_copy_u32(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}
// The embedding rows (BF16 [n][dim]) into every one of the hc copies of the streams h [n][hc][dim] (blk_embed's values).
kernel void pf_embed_rows(device const bfloat *e [[buffer(0)]], device float *h [[buffer(1)]], constant uint3 &p [[buffer(2)]],  // n, hc, dim
                          uint i [[thread_position_in_grid]]) {
    const uint dim = p.z, hc = p.y;
    if (i >= p.x * hc * dim) return;
    const uint j = i / (hc * dim), d = i % dim;
    h[i] = float(e[(size_t)j * dim + d]);
}

// The ANE path (STBL_MAC_ANE, docs/mac/ane.md): FP16 rows for Core AI's models and back. a = {rows, cols, src row stride,
// dst row stride} in elements; one thread per element.
kernel void pf_rows_f32_to_f16(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], constant uint4 &a [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const uint r = i / a.y, c = i % a.y;
    if (r < a.x) y[r * a.w + c] = half(x[r * a.z + c]);
}
kernel void pf_rows_f16_to_bf16(device const half *x [[buffer(0)]], device bfloat *y [[buffer(1)]], constant uint4 &a [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    const uint r = i / a.y, c = i % a.y;
    if (r < a.x) y[r * a.w + c] = bfloat(float(x[r * a.z + c]));
}

kernel void pf_rows_f16_to_f32(device const half *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint4 &a [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const uint r = i / a.y, c = i % a.y;
    if (r < a.x) y[r * a.w + c] = float(x[r * a.z + c]);
}
