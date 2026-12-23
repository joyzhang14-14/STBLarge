// CPU oracle test for the software E4M3 codec in hip_compat.h (the STBL_HIP fallback when
// <hip/hip_fp8.h> is absent). Needs only a host C++ compiler and the fake HIP headers in
// stbl/testhip (committed; used by CI as well); run from the repository root:
//   g++ -std=c++17 -O2 -DSTBL_HIP=1 -D__host__= -D__device__= -D__forceinline__=inline \
//     -Istbl/testhip -Istbl stbl/test_e4m3_codec.cpp -o /tmp/test_e4m3 && /tmp/test_e4m3
// (stbl/testhip needs hip/hip_runtime.h, hip/hip_bfloat16.hpp, and hip/hip_fp16.hpp stubs, and no hip_fp8.h.)
// Oracle: decode every code from the format definition in double; encode by nearest code, ties to even.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "hip_compat.h"

static double oracle_value(uint8_t c) {
    double s = (c & 0x80) ? -1.0 : 1.0;
    int e = (c >> 3) & 0xf, m = c & 7;
    if (e == 15 && m == 7) return NAN;
    if (e == 0) return s * m * std::ldexp(1.0, -9);
    return s * (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
}
static uint8_t oracle_code(double v) {
    if (std::isnan(v)) return 0x7f;
    uint8_t sign = std::signbit(v) ? 0x80 : 0;
    double a = std::fabs(v);
    int best = -1;
    double bd = 1e300;
    for (int c = 0; c < 0x7f; c++) {
        double d = std::fabs(a - oracle_value((uint8_t)c));
        if (d < bd - 1e-12 || (std::fabs(d - bd) <= 1e-12 && best >= 0 && (best & 1) && !(c & 1))) {
            bd = d, best = c;
        }
    }
    return (uint8_t)(sign | best);
}

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char* what, double v, int got, int want) {
        if (!ok) {
            if (++fails < 8) std::printf("FAIL %s v=%.17g got=%d want=%d\n", what, v, got, want);
        }
    };
    // decode: all 256 codes exact vs oracle (as float)
    for (int c = 0; c < 256; c++) {
        __nv_fp8_e4m3 cvt;
        cvt.__x = (uint8_t)c;
        float got = (float)cvt;
        double want = oracle_value((uint8_t)c);
        uint32_t got_bits;
        std::memcpy(&got_bits, &got, 4);
        bool ok = std::isnan(want) ? std::isnan(got) : (double)got == want && (got_bits >> 31) == (uint32_t)(c >> 7);
        check(ok, "decode", c, (int)got, 0);
        if (!ok && fails < 8) std::printf("  code=%02x got=%g want=%g\n", c, got, want);
    }
    // encode: code values, midpoints, midpoints +- 1ulp, random sweep
    std::vector<double> vals;
    for (int c = 0; c < 0x7f; c++) vals.push_back(oracle_value((uint8_t)c));
    for (int c = 0; c < 0x7e; c++) {
        double mid = (oracle_value((uint8_t)c) + oracle_value((uint8_t)(c + 1))) / 2;
        vals.push_back(mid);
        vals.push_back(std::nextafter(mid, 1e30));
        vals.push_back(std::nextafter(mid, -1e30));
        vals.push_back(-mid);
    }
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> dist(-500, 500);
    for (int i = 0; i < 200000; i++) vals.push_back(dist(rng));
    vals.push_back(0.0);
    vals.push_back(448.0);
    vals.push_back(464.0);
    vals.push_back(500.0);
    // inf handled below: oracle_loop has no nearest code for it, codec saturates like cvt.rn.satfinite
    for (double v : vals) {
        uint8_t got = __nv_fp8_e4m3((float)v).__x;
        uint8_t want = oracle_code((double)(float)v);  // oracle sees the same float the codec sees
        check(got == want, "encode", v, got, want);
    }
    // NaN keeps sign bit pattern of cvt: payload ignored, code 0x7f | sign
    check(__nv_fp8_e4m3(NAN).__x == 0x7f, "nan", NAN, __nv_fp8_e4m3(NAN).__x, 0x7f);
    check(__nv_fp8_e4m3(-NAN).__x == 0xff, "nan", -NAN, __nv_fp8_e4m3(-NAN).__x, 0xff);
    {  // -0.0 keeps its sign bit through decode and round-trips to code 0x80 (bit-exact, == cannot see it)
        __nv_fp8_e4m3 mz;
        mz.__x = 0x80;
        float gz = (float)mz;
        uint32_t bits;
        std::memcpy(&bits, &gz, 4);
        check(bits == 0x80000000u, "negzero-decode", 0, (int)bits, 0);
        check(__nv_fp8_e4m3(gz).__x == 0x80, "negzero-encode", 0, __nv_fp8_e4m3(gz).__x, 0x80);
    }
    check(__nv_fp8_e4m3(INFINITY).__x == 0x7e, "inf", INFINITY, __nv_fp8_e4m3(INFINITY).__x, 0x7e);
    check(__nv_fp8_e4m3(-INFINITY).__x == 0xfe, "inf", -INFINITY, __nv_fp8_e4m3(-INFINITY).__x, 0xfe);
    std::printf(fails ? "E4M3 codec: %d FAILURES\n" : "E4M3 codec: all pass (%d encode cases, 256 decode)\n", fails ? fails : (int)vals.size());
    return fails != 0;
}
