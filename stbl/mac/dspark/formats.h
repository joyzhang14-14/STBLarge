// Host-side decode / encode of the checkpoint's formats (the drafter's local stand-in until core publishes its
// formats header): BF16, FP8 E4M3 (OCP, no infinities, 0x7f / 0xff NaN), UE8M0 scales, FP4 E2M1 (two per byte, the
// lower index in the low nibble), and the official act_quant (FP8 per 32 values, power-of-two scales, the result rounded
// to BF16) the reference and the synthetic weights use.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace stbl::mac::dspark {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// round to nearest even, as torch's .to(bfloat16)
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffff) ? 0x40 : 0));
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
inline float bf16r(float f) { return bf16_to_f32(f32_to_bf16(f)); }

inline float e8m0_to_f32(uint8_t s) { return s == 0xff ? NAN : ldexpf(1.0f, (int)s - 127); }

inline float e4m3_to_f32(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    const float v = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
// round to nearest even, saturating at 448 (__nv_fp8_e4m3's satfinite conversion of a value already clamped)
inline uint8_t f32_to_e4m3(float x) {
    const uint8_t sgn = signbit(x) ? 0x80 : 0;
    float a = fabsf(x);
    if (!(a == a)) return 0x7f;
    if (a >= 448.0f) return sgn | 0x7e;
    int e;
    frexpf(a, &e);  // a = f * 2^e, f in [0.5, 1): the unit of the last place is 2^(e - 1 - 3)
    int ex = e - 1;
    if (ex < -6) ex = -6;  // subnormals: steps of 2^-9
    const float step = ldexpf(1.0f, ex - 3);
    const float q = rintf(a / step) * step;  // a / step is exact (power of two); rintf rounds half to even
    if (q == 0) return sgn;
    int e2;
    frexpf(q, &e2);
    int E = e2 - 1;
    if (E < -6) return sgn | (uint8_t)(q / ldexpf(1.0f, -9));  // subnormal code m (e field 0)
    const int m = (int)(q / ldexpf(1.0f, E) * 8.0f) - 8;
    return sgn | (uint8_t)((E + 7) << 3) | (uint8_t)m;
}

inline float e2m1_to_f32(uint8_t nib) {
    static const float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (nib & 8) ? -v[nib & 7] : v[nib & 7];
}

// 2^ceil(log2(x)) for x > 0 (the official fast_round_scale)
inline float pow2_ceil(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    const int e = (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) ? 1 : 0);
    return ldexpf(1.0f, e);
}

// act_quant(x, 32, ue8m0, inplace=True) of n values (n % 32 == 0): per block amax = max(|x|, 1e-4), s = 2^ceil(log2(amax /
// 448)), x <- bf16(e4m3(clamp(x / s)) * s)
inline void act_quant_fp8(float *x, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b + i]));
        const float s = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        for (int i = 0; i < 32; i++) {
            const float v = fminf(fmaxf(x[b + i] / s, -448.f), 448.f);
            x[b + i] = bf16r(e4m3_to_f32(f32_to_e4m3(v)) * s);
        }
    }
}

}  // namespace stbl::mac::dspark
