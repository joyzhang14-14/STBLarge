// tests/mac/linear/ref.h: the CPU reference of the linear kernels (FP64 sums; the format decodes and the FP32 roundings
// of the official implementation).
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <random>
#include <vector>

namespace linref {

inline float f32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}
inline uint32_t bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

inline float bf16r(float x) {
    uint32_t b = bits(x);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;
    b += 0x7fffu + ((b >> 16) & 1u);
    return f32(b & 0xffff0000u);
}

// E4M3 (fn) value of a code; codes 0x7f / 0xff (NaN in the format) give +-480 as the kernels' bit decode does
inline double e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * ldexp(1.0, -6) : (1 + m / 8.0) * ldexp(1.0, e - 7);
    return s ? -v : v;
}
inline double e2m1(uint8_t n) {
    static const double t[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    return t[n & 15];
}
inline double e8m0(uint8_t s) { return s == 0 ? 0.0 : ldexp(1.0, (int)s - 127); }  // code 0 -> 0, as the kernels

inline float pow2_ceil(float t) {
    const uint32_t b = bits(t);
    const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffffu) != 0);
    return f32((uint32_t)(e + 127) << 23);
}
inline float e4m3_round(float x) {  // RNE on the E4M3 grid, |x| <= 448
    const float a = fabsf(x);
    if (a == 0.f) return x;
    int e = (int)((bits(a) >> 23) & 0xff) - 127;
    if (e < -6) e = -6;
    const float step = f32((uint32_t)(e - 3 + 127) << 23);
    return copysignf(rintf(a / step) * step, x);
}
// act_quant(x, 32, ue8m0) in place, as the official kernel (FP32 arithmetic, every step exact but the RNE)
inline void act_quant_fp8(float *x, size_t n) {
    for (size_t b = 0; b < n; b += 32) {
        float amax = 0.f;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b + i]));
        amax = fmaxf(amax, 1e-4f);
        const float s = pow2_ceil(amax * (1.0f / 448.0f));
        for (int i = 0; i < 32; i++) x[b + i] = bf16r(e4m3_round(fminf(fmaxf(x[b + i] / s, -448.f), 448.f)) * s);
    }
}

// value of weight (r, k) of a stored matrix
enum { FP8 = 0, FP4 = 1, BF16 = 2, F32 = 3 };
struct Mat {
    int fmt, rows, k;
    const uint8_t *w, *s;
    double at(int r, int kk) const {
        switch (fmt) {
            case FP8: return e4m3(w[(size_t)r * k + kk]) * e8m0(s[(size_t)(r / 32) * (k / 32) + kk / 32]);
            case FP4: {
                const uint8_t b = w[(size_t)r * (k / 2) + kk / 2];
                return e2m1(kk & 1 ? b >> 4 : b & 15) * e8m0(s[(size_t)r * (k / 32) + kk / 32]);
            }
            case BF16: {
                uint16_t h;
                memcpy(&h, w + ((size_t)r * k + kk) * 2, 2);
                return f32((uint32_t)h << 16);
            }
            default: {
                float f;
                memcpy(&f, w + ((size_t)r * k + kk) * 4, 4);
                return f;
            }
        }
    }
    // FP64 dot of row r with x; also sum |terms| (for the error bound)
    void dot(int r, const float *x, double &y, double &mag) const {
        double s = 0, m = 0;
        for (int kk = 0; kk < k; kk++) {
            const double t = at(r, kk) * (double)x[kk];
            s += t, m += fabs(t);
        }
        y = s, mag = m;
    }
};

// random generators
struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    uint32_t u32() { return (uint32_t)g(); }
    double uni() { return (g() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        std::normal_distribution<double> d(0, 1);
        return d(g);
    }
};

// FP8 codes without the NaN codes 0x7f / 0xff (so the random tests' references are the format's values)
inline uint8_t fp8_code(Rng &r) {
    for (;;) {
        const uint8_t c = (uint8_t)r.u32();
        if ((c & 0x7f) != 0x7f) return c;
    }
}

}  // namespace linref
