// CPU references for the prefill kernels' tests: the stored formats decoded in FP64, the official act_quant, BF16
// rounding, and a seeded generator.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pfref {

inline float bits_f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
inline uint16_t bf16_of(float f) {  // round to nearest even
    uint32_t b = f_bits(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
inline float bf16_f(uint16_t h) { return bits_f((uint32_t)h << 16); }
inline float bf16r(float f) { return bf16_f(bf16_of(f)); }
inline double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double)m, -9);
    return (c & 128) ? -v : v;
}
inline double e8m0(uint8_t s) { return s ? std::ldexp(1.0, (int)s - 127) : 0.0; }
inline double fp4(uint8_t c) {
    static const double t[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -t[c & 7] : t[c & 7];
}
// E4M3 round to nearest even, |x| <= 448
inline double e4m3_round(double x) {
    const double a = std::fabs(x);
    if (a < 0.015625) return std::nearbyint(x * 512.0) / 512.0;
    int e;
    std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
    const double q = std::ldexp(1.0, e - 1 - 3);
    return std::nearbyint(x / q) * q;
}
// the official act_quant(x, 32, ue8m0) on rows of k (k % 32 == 0), as float (BF16 values)
inline void act_quant_fp8(const float *x, float *q, size_t n) {
    for (size_t b = 0; b < n; b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::fmax(amax, std::fabs(x[b + i]));
        amax = std::fmax(amax, 1e-4f);
        const float t = amax * (1.0f / 448.0f);
        int e;
        const float f = std::frexp(t, &e);  // t = f 2^e
        const float s = f == 0.5f ? std::ldexp(1.0f, e - 1) : std::ldexp(1.0f, e);
        for (int i = 0; i < 32; i++) {
            const double v = std::fmin(std::fmax((double)(x[b + i] / s), -448.0), 448.0);
            q[b + i] = bf16r((float)(e4m3_round(v) * s));
        }
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() { double u = uni() + 1e-300, v = uni(); return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v); }
};

// random FP8 weight codes (no NaN: 0x7f / 0xff avoided) and scales around 2^-8 .. 2^-4
inline void fill_fp8(uint8_t *w, size_t n, Rng &r) {
    for (size_t i = 0; i < n; i++) {
        uint8_t c = (uint8_t)r.next();
        if ((c & 0x7f) == 0x7f) c ^= 1;
        w[i] = c;
    }
}
inline void fill_scales(uint8_t *s, size_t n, Rng &r, int lo = 119, int hi = 123) {
    for (size_t i = 0; i < n; i++) s[i] = (uint8_t)(lo + r.next() % (hi - lo + 1));
}

}  // namespace pfref
