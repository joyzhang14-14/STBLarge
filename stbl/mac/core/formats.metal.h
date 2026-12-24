// stbl/mac/core/formats.metal.h: decode (and the two encodes the engine needs) of the checkpoint's stored formats,
// for Metal kernels. `#include "formats.metal.h"` (mac_ctx inlines it from stbl/mac/core).
//
// Formats of DeepSeek-V4.1-Flash-1214 (see docs/mac/core.md for which tensor uses which):
//   FP8 E4M3 (e4m3fn): 1 sign, 4 exponent (bias 7), 3 mantissa; no inf; 0x7F / 0xFF are NaN; max 448.
//   UE8M0 (float8_e8m0fnu): an unsigned exponent byte, value 2^(s - 127). As the CUDA engine (stbl/ops/common.cuh
//     e8m0) decodes it: the float with exponent field s and zero mantissa, so s = 0 gives 0.0 (true value 2^-127) and
//     s = 255 gives +inf (true value NaN). ue8m0_to_float_exact gives 2^-127 for 0 and NaN for 255.
//   FP4 E2M1: 1 sign, 2 exponent (bias 1), 1 mantissa; values {0, .5, 1, 1.5, 2, 3, 4, 6} and negatives; code 8 is -0.
//     Stored two per byte, stored as safetensors I8 [rows][cols / 2]: byte i holds value 2i in its LOW nibble and value
//     2i + 1 in its HIGH nibble (official inference/convert.py: low = x & 0x0F first; stbl/ops/convert.cu).
//   BF16: the high 16 bits of an FP32.
#pragma once

#include <metal_stdlib>

namespace stbl_fmt {

using namespace metal;

// ---- FP8 E4M3 ---------------------------------------------------------------------------------------------------

// Exact for every code but NaN (0x7F, 0xFF), which it returns as +-480 (finite). Two ALU ops: the 7 magnitude bits
// placed in a half's exponent/mantissa (bias 15 vs 7, so scaled by 2^8 after); e4m3 subnormals land on half
// subnormals exactly.
inline half fp8_e4m3_to_half_fast(uchar c) {
    return as_type<half>(ushort(((ushort)(c & 0x80) << 8) | ((ushort)(c & 0x7F) << 7))) * half(256.0h);
}
inline float fp8_e4m3_to_float(uchar c) {
    float v = float(fp8_e4m3_to_half_fast(c));
    return (c & 0x7F) == 0x7F ? as_type<float>(0x7FC00000u | ((uint)(c & 0x80) << 24)) : v;
}
// Four codes packed little-endian in a uint (byte j = element j).
inline float4 fp8x4_e4m3_to_float4(uint w) {
    return float4(fp8_e4m3_to_float(uchar(w)), fp8_e4m3_to_float(uchar(w >> 8)), fp8_e4m3_to_float(uchar(w >> 16)),
                  fp8_e4m3_to_float(uchar(w >> 24)));
}
inline half4 fp8x4_e4m3_to_half4_fast(uint w) {
    return half4(fp8_e4m3_to_half_fast(uchar(w)), fp8_e4m3_to_half_fast(uchar(w >> 8)),
                 fp8_e4m3_to_half_fast(uchar(w >> 16)), fp8_e4m3_to_half_fast(uchar(w >> 24)));
}

// float -> E4M3 code, round to nearest even, saturating to +-448 (as CUDA's __nv_fp8_e4m3(x), __NV_SATFINITE);
// NaN -> 0x7F. What the engine uses to quantize activations to FP8 the way the official kernels do.
inline uchar float_to_fp8_e4m3(float x) {
    uint b = as_type<uint>(x);
    uchar sign = uchar((b >> 24) & 0x80);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7F;
    float a = fabs(x);
    if (a >= 464.0f) return sign | 0x7E;  // 448 + half an ulp (16): RNE at the top saturates; >= 464 rounds past 448
    if (a < 0.015625f) {                  // below 2^-6: subnormal grid of step 2^-9
        float q = rint(a * 512.0f);       // exact: a * 2^9 is exact in fp32
        return sign | uchar(q);           // q in 0..8; 8 = the smallest normal 0x08, correct
    }
    uint ab = as_type<uint>(a);
    uint e = (ab >> 23) - 127 + 7;  // 1..15
    uint m = ab & 0x7FFFFFu;
    uint keep = m >> 20, rest = m & 0xFFFFFu;
    if (rest > 0x80000u || (rest == 0x80000u && (keep & 1))) keep++;
    uint code = (e << 3) + keep;  // a mantissa carry bumps the exponent
    if (code > 0x7E) code = 0x7E;
    return sign | uchar(code);
}

// ---- UE8M0 ------------------------------------------------------------------------------------------------------

inline float ue8m0_to_float(uchar s) { return as_type<float>((uint)s << 23); }
inline float ue8m0_to_float_exact(uchar s) {
    return s == 0 ? as_type<float>(0x00400000u) : (s == 255 ? as_type<float>(0x7FC00000u) : as_type<float>((uint)s << 23));
}

// ---- FP4 E2M1 ---------------------------------------------------------------------------------------------------

constant float kFp4Table[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// Code (low 4 bits of `c`) -> value, by bits (no table): exact for all 16.
inline half fp4_e2m1_to_half(uint c) {
    return as_type<half>(ushort(((c & 8u) << 12) | ((c & 7u) << 9))) * half(16384.0h);
}
inline float fp4_e2m1_to_float(uint c) { return float(fp4_e2m1_to_half(c)); }
// One byte -> (value 2i, value 2i + 1) = (low nibble, high nibble).
inline float2 fp4x2_to_float2(uchar b) { return float2(fp4_e2m1_to_float(b & 15u), fp4_e2m1_to_float(b >> 4)); }
inline half2 fp4x2_to_half2(uchar b) { return half2(fp4_e2m1_to_half(b & 15u), fp4_e2m1_to_half(b >> 4)); }
// A uint of 4 bytes (little-endian: as loaded from the I8 tensor) -> its 8 values in order (element j = nibble j,
// nibble j at bits 4j..4j+3).
inline void fp4x8_to_float(uint w, thread float *out) {
    for (uint j = 0; j < 8; j++) out[j] = fp4_e2m1_to_float((w >> (4 * j)) & 15u);
}
inline void fp4x8_to_half(uint w, thread half *out) {
    for (uint j = 0; j < 8; j++) out[j] = fp4_e2m1_to_half((w >> (4 * j)) & 15u);
}
// Eight values as two half4 with 4 ALU ops per half4 (all 4 lanes at once).
inline half4 fp4x4_to_half4(ushort w) {
    ushort4 n = ushort4(w, w >> 4, w >> 8, w >> 12) & ushort4(15);
    ushort4 bits = ((n & ushort4(8)) << 12) | ((n & ushort4(7)) << 9);
    return as_type<half4>(bits) * half4(16384.0h);
}

// ---- BF16 -------------------------------------------------------------------------------------------------------

inline float bf16_to_float(ushort b) { return as_type<float>((uint)b << 16); }
inline float2 bf16x2_to_float2(uint w) { return float2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u)); }
// float -> bf16 bits, round to nearest even (NaN kept quiet).
inline ushort float_to_bf16(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return ushort((b >> 16) | 0x40);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return ushort(b >> 16);
}

}  // namespace stbl_fmt
