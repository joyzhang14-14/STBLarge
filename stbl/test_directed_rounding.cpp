// Host oracle for the directed-rounding shim (stbl/hip_compat.h: __fadd_rd/ru, __fmaf_rd/ru).
// The reference computes the exact sum with full-width integer arithmetic (512-bit magnitude,
// no window, no sticky) and rounds it to the float grid directly, so its rounding path is
// independent of the shim's window+sticky machinery. Cases: random bit patterns, exponent
// biased patterns, near-cancellation triples (c tweaked around -(a*b)), structured mantissa
// and exponent grids, all zero-sign combinations, and kernel-shaped magnitudes. Finite
// operands are compared bit-exact; inf/nan operands only for the IEEE mode-independent
// outcome (inf sign, isnan), since NaN payloads are implementation-defined.
// Build like test_e4m3_codec.cpp (fake HIP headers, __device__ defined away).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "hip_compat.h"

namespace {

// ---- exact reference -------------------------------------------------------
struct Big { uint64_t w[8]; };  // little-endian magnitude; max span needed is < 512 bits

void big_zero(Big &b) { for (int i = 0; i < 8; i++) b.w[i] = 0; }
void big_from_u64(Big &b, uint64_t v) { big_zero(b); b.w[0] = v; }
void big_shl(Big &b, int bits) {
    if (bits <= 0) return;
    const int limb = bits / 64, part = bits % 64;
    uint64_t hi[8];
    for (int i = 0; i < 8; i++) hi[i] = 0;
    for (int i = 7; i >= 0; i--) {
        uint64_t v = 0;
        const int src = i - limb;
        if (src < 0) continue;
        v = b.w[src] << part;
        if (part && src > 0) v |= b.w[src - 1] >> (64 - part);
        hi[i] = v;
    }
    for (int i = 0; i < 8; i++) b.w[i] = hi[i];
}
int big_cmp(const Big &a, const Big &b) {
    for (int i = 7; i >= 0; i--) if (a.w[i] != b.w[i]) return a.w[i] > b.w[i] ? 1 : -1;
    return 0;
}
Big big_add(const Big &a, const Big &b) {
    Big r; unsigned __int128 carry = 0;
    for (int i = 0; i < 8; i++) { unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry; r.w[i] = (uint64_t)s; carry = s >> 64; }
    return r;
}
Big big_sub(const Big &a, const Big &b) {  // a >= b
    Big r; uint64_t borrow = 0;
    for (int i = 0; i < 8; i++) {
        const uint64_t av = a.w[i], bv = b.w[i] + borrow;
        r.w[i] = av - bv;
        borrow = (bv > av) ? 1 : 0;
    }
    return r;
}
int big_bitlen(const Big &b) {
    for (int i = 7; i >= 0; i--) if (b.w[i]) return i * 64 + (64 - __builtin_clzll(b.w[i]));
    return 0;
}
bool big_any_below(const Big &b, int n) {  // any bit set in [0, n)
    if (n > 512) n = 512;
    for (int i = 0; i < n / 64; i++) if (b.w[i]) return true;
    const int part = n % 64;
    return part && (b.w[n / 64] & ((1ull << part) - 1)) != 0;
}
uint64_t big_shifted(const Big &b, int n) {  // bits [n, n+64) as an integer (n+64 <= 512 here)
    uint64_t v = 0;
    for (int k = 63; k >= 0; k--) {
        int bit = n + k;
        v <<= 1;
        if (bit < 512 && ((b.w[bit / 64] >> (bit % 64)) & 1ull)) v |= 1;
    }
    return v;
}

uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

struct Parts { uint32_t m; int e; bool neg; };
Parts split_ref(float f) {
    const uint32_t u = fbits(f);
    Parts p; p.neg = (u >> 31) != 0;
    const uint32_t raw = (u >> 23) & 0xffu;
    p.m = u & 0x7fffffu;
    if (raw == 0) p.e = -126;
    else { p.m |= 0x800000u; p.e = (int)raw - 127; }
    return p;
}

// Exact a*b + c rounded toward +inf (up) or -inf. Finite operands only.
uint32_t ref_fmaf_dir(float a, float b, float c, bool up) {
    const Parts pa = split_ref(a), pb = split_ref(b), pc = split_ref(c);
    const bool sp = pa.neg ^ pb.neg;
    const uint64_t mp = (uint64_t)pa.m * pb.m;
    const int ep = pa.e + pb.e - 46;
    const uint64_t mc = pc.m;
    const int ec = pc.e - 23;
    if (mp == 0) {
        if (mc != 0) return fbits(c);
        if (sp == pc.neg) return pc.neg ? 0x80000000u : 0u;
        return up ? 0u : 0x80000000u;
    }
    const int s0 = mc ? (ep < ec ? ep : ec) : ep;
    Big P, C;
    big_from_u64(P, mp); big_shl(P, ep - s0);
    big_from_u64(C, mc); if (mc) big_shl(C, ec - s0);
    Big W; bool neg;
    if (sp == pc.neg) { W = big_add(P, C); neg = sp; }
    else if (big_cmp(P, C) >= 0) { W = big_sub(P, C); neg = sp; }
    else { W = big_sub(C, P); neg = pc.neg; }
    if (big_bitlen(W) == 0) return up ? 0u : 0x80000000u;  // exact cancellation
    const int L = big_bitlen(W);
    int ev = s0 + L - 1;
    int eu = ev - 23;
    if (eu < -149) eu = -149;
    const int ish = eu - s0;  // >= 0 except possibly small negatives when eu=-149 and s0 > -149
    uint64_t idx;
    bool inexact;
    if (ish < 0) { idx = big_shifted(W, 0) << (-ish); inexact = false; }
    else { idx = big_shifted(W, ish); inexact = big_any_below(W, ish); }
    const bool mag_up = (!neg && up) || (neg && !up);
    if (mag_up && inexact) idx += 1;
    uint32_t bits;
    if (eu == -149) bits = (neg ? 0x80000000u : 0u) | (uint32_t)idx;
    else {
        if (idx >= (1ull << 24)) { idx >>= 1; ev += 1; }
        if (ev > 127) bits = (neg ? 0x80000000u : 0u) | (mag_up ? 0x7f800000u : 0x7f7fffffu);
        else bits = (neg ? 0x80000000u : 0u) | ((uint32_t)(ev + 127) << 23) | ((uint32_t)idx - 0x800000ull);
    }
    return bits;
}

// ---- case generation -------------------------------------------------------
uint64_t rng_state = 0x5eed1234abcd9876ull;
uint64_t rnd() {  // splitmix64
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
bool finite_bits(uint32_t u) { return ((u >> 23) & 0xffu) != 0xffu; }
float rand_finite() {
    for (;;) { uint32_t u = (uint32_t)rnd(); if (finite_bits(u)) return from_bits(u); }
}
float rand_biased() {  // exponents clustered at subnormal/tiny/1/huge boundaries
    static const uint32_t exps[] = {0u, 1u, 2u, 3u, 60u, 124u, 125u, 126u, 127u, 128u, 129u, 200u, 252u, 253u, 254u};
    uint32_t u = ((uint32_t)rnd() & 0x80000000u) | (exps[rnd() % 15] << 23) | ((uint32_t)rnd() & 0x7fffffu);
    return from_bits(u);
}
float rand_kernelish() {  // screening-shaped magnitudes: raw exponent 100..127, either sign
    return from_bits(((uint32_t)rnd() & 0x80000000u) | ((100u + (uint32_t)(rnd() % 28)) << 23) | ((uint32_t)rnd() & 0x7fffffu));
}

int failures = 0, cases = 0;
void check(float a, float b, float c, int kind) {  // kind: 0 add(a,c), 1 sub(a,c), 2 fma(a,b,c)
    for (int m = 0; m < 2; m++) {
        const bool up = m == 1;
        uint32_t got, want;
        if (kind == 2) {
            got = fbits(up ? __fmaf_ru(a, b, c) : __fmaf_rd(a, b, c));
            want = ref_fmaf_dir(a, b, c, up);
        } else if (kind == 0) {
            got = fbits(up ? __fadd_ru(a, c) : __fadd_rd(a, c));
            want = ref_fmaf_dir(a, 1.0f, c, up);
        } else {
            got = fbits(up ? __fsub_ru(a, c) : __fsub_rd(a, c));
            want = ref_fmaf_dir(a, 1.0f, -c, up);
        }
        cases++;
        if (got != want && failures < 10)
            printf("FAIL %s a=%08x b=%08x c=%08x up=%d got=%08x want=%08x\n", kind == 2 ? "fma" : (kind == 0 ? "add" : "sub"),
                   fbits(a), fbits(b), fbits(c), (int)up, got, want);
        if (got != want) failures++;
    }
}

}  // namespace

int main() {
    // Zero-sign combinations and specials (finite).
    const float zs[] = {0.0f, -0.0f, 1.0f, -1.0f, from_bits(1u), from_bits(0x80000001u), from_bits(0x7f7fffffu), from_bits(0xff7fffffu)};
    for (float a : zs) for (float b : zs) for (float c : zs) check(a, b, c, 2);
    for (float a : zs) for (float c : zs) { check(a, 1.0f, c, 0); check(a, 1.0f, c, 1); }

    // Structured mantissas x exponents x signs.
    const uint32_t mant[] = {0u, 1u, 2u, 0x400000u, 0x555555u, 0x7fffffu, 0x123456u, 0x7f0000u};
    const uint32_t exps[] = {0u, 1u, 2u, 100u, 126u, 127u, 128u, 200u, 253u, 254u};
    for (int i = 0; i < 60000; i++) {
        uint32_t ua = ((uint32_t)rnd() & 0x80000000u) | (exps[rnd() % 10] << 23) | mant[rnd() % 8];
        uint32_t ub = ((uint32_t)rnd() & 0x80000000u) | (exps[rnd() % 10] << 23) | mant[rnd() % 8];
        uint32_t uc = ((uint32_t)rnd() & 0x80000000u) | (exps[rnd() % 10] << 23) | mant[rnd() % 8];
        check(from_bits(ua), from_bits(ub), from_bits(uc), (int)(rnd() % 3));
    }
    // Fully random and biased finite triples.
    for (int i = 0; i < 200000; i++) check(rand_finite(), rand_finite(), rand_finite(), 2);
    for (int i = 0; i < 200000; i++) check(rand_biased(), rand_biased(), rand_biased(), 2);
    for (int i = 0; i < 100000; i++) check(rand_finite(), rand_finite(), rand_finite(), (int)(rnd() & 1));
    // Near-cancellation: c tweaked by a few ulps around -(a*b) (host RN product).
    static const int tweaks[] = {-1000, -16, -3, -2, -1, 0, 1, 2, 3, 16, 1000};
    for (int i = 0; i < 200000; i++) {
        float a = rand_biased(), b = rand_biased();
        float p = a * b;
        if (!finite_bits(fbits(p))) continue;
        uint32_t uc = fbits(-p);
        int64_t v = (int64_t)(uc & 0x7fffffffu) + tweaks[rnd() % 11];
        if (v < 0) v = 0;
        uc = (uc & 0x80000000u) | (uint32_t)v;
        float c = from_bits(uc);
        if (!finite_bits(fbits(c))) continue;
        check(a, b, c, 2);
    }
    // Kernel-shaped: +-cb*X + z with cb ~ [0,2), X >= 0, z moderate (either sign).
    for (int i = 0; i < 100000; i++) {
        float cb = rand_kernelish();
        float xf = from_bits((((uint32_t)rnd() % 28 + 100u) << 23) | ((uint32_t)rnd() & 0x7fffffu));
        float z = rand_kernelish();
        check(-fabsf(cb), xf, z, 2);
        check(fabsf(cb), xf, z, 2);
    }

    // Inf/nan operands: mode-independent IEEE outcome (inf sign / isnan).
    const float infs[] = {from_bits(0x7f800000u), from_bits(0xff800000u)};
    const float fins[] = {0.0f, -0.0f, 1.0f, -1.0f, 3.5f, from_bits(0x7fc00000u)};
    int special_bad = 0;
    for (float ia : infs) for (float b : fins) for (float c : fins) {
        const float got = __fmaf_ru(ia, b, c);
        const float want = ia * b + c;
        if (fbits(got) != fbits(want) && !(want != want && got != got)) special_bad++;
    }
    for (float a : fins) for (float ib : infs) {
        const float g2 = __fadd_ru(a, ib);
        const float w2 = a + ib;
        if (fbits(g2) != fbits(w2) && !(w2 != w2 && g2 != g2)) special_bad++;
    }

    printf("directed rounding: %d cases, %d failures, %d special failures\n", cases, failures, special_bad);
    return (failures || special_bad) ? 1 : 0;
}
