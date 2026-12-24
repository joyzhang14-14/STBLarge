// The Engram kernels' Metal source (engram.h Kernels), compiled at load by the core's context with
// ctx_library_source; "formats.metal.h" resolves from core_dir(). Kept as a C++ raw string so that the library needs no
// file next to it at run time (the engine's build has no rules for module files).
#pragma once

namespace stbl::mac::engram {

inline const char *kEngramMetal = R"METAL(
// Engram kernels (engram.h Kernels), as stbl/models/deepseek_v41/kernels_engram.cu, ops/act_quant.cu and the FP8
// GEMV compute them. Compiled at load by the core's context (formats.metal.h from stbl/mac/core).
#include "formats.metal.h"

#include <metal_stdlib>
using namespace metal;
using namespace stbl_fmt;

inline float bf16r(float x) { return bf16_to_float(float_to_bf16(x)); }

// 2^ceil(log2(t)) for positive normal t (the official fast_log2_ceil / fast_pow2), and its exact inverse
inline int log2_ceil(float t) {
    const uint b = as_type<uint>(t);
    return int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
}
inline float pow2i(int e) { return as_type<float>(uint(e + 127) << 23); }

// Staged rows [rows][264] (256 E4M3 values, 8 E8M0 scales) -> x [rows][256]: the table's BF16 values
// (bf16(e4m3 * scale), ParallelEngramEmbedding) quantized to FP8 per 32 the way the official linear() does before its
// fp8_gemm (act_quant, block 32, UE8M0 scale 2^ceil(log2(max(amax, 1e-4) / 448))), kept dequantized as floats.
// One thread per value; the 32 values of a scale block are one simdgroup (threadgroups of 256, total a multiple of 256).
kernel void engram_rows_quant(device const uchar *rows [[buffer(0)]], device float *x [[buffer(1)]],
                              constant uint &total [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= total) return;
    const uint r = i >> 8, c = i & 255u;
    device const uchar *row = rows + r * 264u;
    const float v = bf16r(fp8_e4m3_to_float(row[c]) * ue8m0_to_float(row[256u + (c >> 5)]));
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const int e = log2_ceil(amax * (1.0f / 448.0f));
    const float q = clamp(v * pow2i(-e), -448.0f, 448.0f);  // v / 2^e, exact
    x[i] = bf16r(fp8_e4m3_to_float(float_to_fp8_e4m3(q)) * pow2i(e));
}

// y[p][row] = bf16(sum_k W[row][k] * scale[row/32][k/32] * x[p][k]) for p < n <= NP. A threadgroup = one 32-row scale
// block: 8 simdgroups x 4 rows; a lane reads 16 weight bytes (half a scale block) a step, 512 bytes a simdgroup step.
// FP32 accumulation. k a multiple of 512.
template <int NP>
kernel void engram_gemv_fp8(device const uchar *w [[buffer(0)]], device const uchar *ws [[buffer(1)]],
                            device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                            constant uint4 &dims [[buffer(4)]],  // rows, k, n
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x, k = dims.y, n = dims.z;
    const uint row0 = tg * 32u + sg * 4u;
    device const uchar *srow = ws + (size_t)tg * (k >> 5);
    float acc[4][NP];
    for (int r = 0; r < 4; r++)
        for (int p = 0; p < NP; p++) acc[r][p] = 0.0f;
    for (uint col = lane * 16u; col < k; col += 512u) {
        const float s = ue8m0_to_float(srow[col >> 5]);
        float4 wv[4][4];
        for (int r = 0; r < 4; r++) {
            const uint4 b = row0 + r < rows ? *(device const uint4 *)(w + (size_t)(row0 + r) * k + col) : uint4(0);
            wv[r][0] = float4(fp8x4_e4m3_to_half4_fast(b.x)) * s;
            wv[r][1] = float4(fp8x4_e4m3_to_half4_fast(b.y)) * s;
            wv[r][2] = float4(fp8x4_e4m3_to_half4_fast(b.z)) * s;
            wv[r][3] = float4(fp8x4_e4m3_to_half4_fast(b.w)) * s;
        }
        for (int p = 0; p < NP; p++) {
            if ((uint)p >= n) break;
            device const float4 *xp = (device const float4 *)(x + (size_t)p * k + col);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            for (int r = 0; r < 4; r++)
                acc[r][p] += dot(wv[r][0], x0) + dot(wv[r][1], x1) + dot(wv[r][2], x2) + dot(wv[r][3], x3);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int p = 0; p < NP; p++) {
            if ((uint)p >= n) break;
            const float t = simd_sum(acc[r][p]);
            if (lane == 0 && row0 + r < rows) y[(size_t)p * rows + row0 + r] = bf16r(t);
        }
}

template [[host_name("engram_gemv_fp8_1")]] kernel void engram_gemv_fp8<1>(device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, uint, uint, uint);
template [[host_name("engram_gemv_fp8_2")]] kernel void engram_gemv_fp8<2>(device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, uint, uint, uint);
template [[host_name("engram_gemv_fp8_4")]] kernel void engram_gemv_fp8<4>(device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, uint, uint, uint);
template [[host_name("engram_gemv_fp8_8")]] kernel void engram_gemv_fp8<8>(device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, uint, uint, uint);
template [[host_name("engram_gemv_fp8_16")]] kernel void engram_gemv_fp8<16>(device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, uint, uint, uint);

struct GateArgs {
    uint dim, hc;
    float eps, inv_sqrt_dim;
};

// The gate, one threadgroup (256 threads) per (position j, hc copy c): key = kv[j][c], value = kv[j][hc];
// rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps); d = sum(h*w*key) * rstd / sqrt(dim), w = q_weight*k_weight;
// gate = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))); h = bf16(h + gate * value). dead[j]: h left as is.
kernel void engram_gate(device float *h [[buffer(0)]], device const float *kv [[buffer(1)]],
                        device const float *qk [[buffer(2)]], device const uchar *dead [[buffer(3)]],
                        constant GateArgs &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg / a.hc, c = tg % a.hc;
    if (dead[j]) return;
    device float *hj = h + ((size_t)j * a.hc + c) * a.dim;
    device const float *key = kv + (size_t)j * (a.hc + 1) * a.dim + (size_t)c * a.dim;
    device const float *value = kv + (size_t)j * (a.hc + 1) * a.dim + (size_t)a.hc * a.dim;
    device const float *wq = qk + (size_t)c * a.dim;
    float hh = 0.0f, kk = 0.0f, dt = 0.0f;
    for (uint i = tid; i < a.dim; i += 256u) {
        const float hv = hj[i], kv_ = key[i];
        hh += hv * hv;
        kk += kv_ * kv_;
        dt += hv * wq[i] * kv_;
    }
    threadgroup float part[3][8];
    threadgroup float gate;
    hh = simd_sum(hh), kk = simd_sum(kk), dt = simd_sum(dt);
    if (lane == 0) part[0][sg] = hh, part[1][sg] = kk, part[2][sg] = dt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int w = 0; w < 8; w++) s0 += part[0][w], s1 += part[1][w], s2 += part[2][w];
        const float rstd = precise::rsqrt(s0 / float(a.dim) + a.eps) * precise::rsqrt(s1 / float(a.dim) + a.eps);
        const float d = s2 * rstd * a.inv_sqrt_dim;
        gate = 1.0f / (1.0f + precise::exp(-copysign(precise::sqrt(max(fabs(d), 1e-6f)), d)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = gate;
    for (uint i = tid; i < a.dim; i += 256u) hj[i] = bf16r(hj[i] + g * value[i]);
}
)METAL";

}  // namespace stbl::mac::engram
