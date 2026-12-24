// tests/mac/core/test_formats.mm: formats.metal.h against independent CPU decoders, bit for bit.
//   FP8 E4M3: all 256 codes (float and fast half paths); UE8M0: all 256 (engine and exact variants);
//   FP4 E2M1: all 16 codes, all 256 bytes as nibble pairs (order: low nibble = element 2i), the uint/ushort packed paths;
//   BF16: all 65,536; float->E4M3 RNE-saturating encode: every code boundary and midpoint +-1 ulp plus 4 M random floats;
//   float->BF16: 4 M random floats and specials.
#include "../../../stbl/mac/core/mac_ctx.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace stbl::mac;

static int fails = 0;
#define CHECK(c, ...)                                                                                                   \
    do {                                                                                                                \
        if (!(c)) {                                                                                                     \
            if (fails < 20) fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__), fprintf(stderr, __VA_ARGS__),          \
                fprintf(stderr, "\n");                                                                                  \
            fails++;                                                                                                    \
        }                                                                                                               \
    } while (0)

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint16_t hbits_of_float(float f) {  // exact float->half for values representable in half (test values only)
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

// ---- CPU references (written from the format definitions, not from the kernel code) --------------------------------
static float ref_e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    float v;
    if (e == 15 && m == 7) return s ? -NAN : NAN;
    if (e == 0) v = std::ldexp((float)m, -9);
    else v = std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
static float ref_e8m0_engine(uint8_t s) { return bitsf((uint32_t)s << 23); }  // stbl/ops/common.cuh e8m0
static float ref_e8m0_exact(uint8_t s) { return s == 255 ? NAN : std::ldexp(1.0f, (int)s - 127); }
static float ref_e2m1(unsigned c) {
    static const float t[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};  // official convert.py FP4_TABLE (sign: code bit 3)
    return (c & 8) ? -t[c & 7] : t[c & 7];
}
static float ref_bf16(uint16_t b) { return bitsf((uint32_t)b << 16); }
// nearest E4M3 code by search, ties to the even code, saturate to 448
static uint8_t ref_to_e4m3(float x) {
    if (std::isnan(x)) return 0x7F;
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    double a = std::fabs((double)x);
    if (a >= 448) return sign | 0x7E;
    int best = 0;
    double bd = 1e300;
    for (int c = 0; c <= 0x7E; c++) {
        double d = std::fabs((double)ref_e4m3((uint8_t)c) - a);
        if (d < bd || (d == bd && (c & 1) == 0 && (best & 1))) bd = d, best = c;
    }
    return sign | (uint8_t)best;
}
static uint16_t ref_to_bf16(float x) {
    if (std::isnan(x)) return (uint16_t)((fbits(x) >> 16) | 0x40);
    uint32_t b = fbits(x);
    uint32_t lo = b & 0xFFFF, hi = b >> 16;
    if (lo > 0x8000 || (lo == 0x8000 && (hi & 1))) hi++;
    return (uint16_t)hi;
}
static bool same_float(float a, float b) {  // bit-equal, or both NaN
    return fbits(a) == fbits(b) || (std::isnan(a) && std::isnan(b));
}

static const char *kSrc = R"(
#include "formats.metal.h"
using namespace stbl_fmt;
kernel void dec8(device const uchar *in [[buffer(0)]], device float *e4 [[buffer(1)]], device ushort *e4h [[buffer(2)]],
                 device float *e8 [[buffer(3)]], device float *e8x [[buffer(4)]], device float2 *f4 [[buffer(5)]],
                 uint i [[thread_position_in_grid]]) {
    uchar c = in[i];
    e4[i] = fp8_e4m3_to_float(c);
    e4h[i] = as_type<ushort>(fp8_e4m3_to_half_fast(c));
    e8[i] = ue8m0_to_float(c);
    e8x[i] = ue8m0_to_float_exact(c);
    f4[i] = fp4x2_to_float2(c);
}
kernel void dec_fp4_packed(device const uint *w [[buffer(0)]], device float *out [[buffer(1)]],
                           device half *outh [[buffer(2)]], device half *out4 [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    float v[8]; half h[8];
    fp4x8_to_float(w[i], v);
    fp4x8_to_half(w[i], h);
    half4 a = fp4x4_to_half4(ushort(w[i])), b = fp4x4_to_half4(ushort(w[i] >> 16));
    for (uint j = 0; j < 8; j++) out[i * 8 + j] = v[j], outh[i * 8 + j] = h[j];
    for (uint j = 0; j < 4; j++) out4[i * 8 + j] = a[j], out4[i * 8 + 4 + j] = b[j];
}
kernel void dec_fp4_code(device float *out [[buffer(0)]], device ushort *outh [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = fp4_e2m1_to_float(i);
    outh[i] = as_type<ushort>(fp4_e2m1_to_half(i));
}
kernel void dec_bf16(device const ushort *in [[buffer(0)]], device float *out [[buffer(1)]],
                     device const uint *in2 [[buffer(2)]], device float2 *out2 [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    out[i] = bf16_to_float(in[i]);
    if (i < 32768) out2[i] = bf16x2_to_float2(in2[i]);
}
kernel void enc(device const float *in [[buffer(0)]], device uchar *e4 [[buffer(1)]], device ushort *bf [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    e4[i] = float_to_fp8_e4m3(in[i]);
    bf[i] = float_to_bf16(in[i]);
}
)";

int main() {
    Ctx &c = ctx_default();
    id<MTLLibrary> lib = ctx_library_source(&c, "test_formats", kSrc);

    // ---- 256-code decodes
    id<MTLBuffer> in = ctx_alloc(&c, 256), e4 = ctx_alloc(&c, 256 * 4), e4h = ctx_alloc(&c, 256 * 2),
                  e8 = ctx_alloc(&c, 256 * 4), e8x = ctx_alloc(&c, 256 * 4), f4 = ctx_alloc(&c, 256 * 8);
    for (int i = 0; i < 256; i++) buf_as<uint8_t>(in)[i] = (uint8_t)i;
    // ---- packed FP4: 4096 random words + the nibble-walk words
    const int NW = 4096;
    id<MTLBuffer> w = ctx_alloc(&c, NW * 4), wo = ctx_alloc(&c, NW * 32), woh = ctx_alloc(&c, NW * 16),
                  wo4 = ctx_alloc(&c, NW * 16);
    std::mt19937 rng(1234);
    for (int i = 0; i < NW; i++) buf_as<uint32_t>(w)[i] = i < 16 ? 0x76543210u + 0x11111111u * 0 + (uint32_t)i * 0 : rng();
    buf_as<uint32_t>(w)[0] = 0x76543210u, buf_as<uint32_t>(w)[1] = 0xFEDCBA98u;
    id<MTLBuffer> code = ctx_alloc(&c, 16 * 4), codeh = ctx_alloc(&c, 16 * 2);
    // ---- BF16
    id<MTLBuffer> bin = ctx_alloc(&c, 65536 * 2), bout = ctx_alloc(&c, 65536 * 4), b2in = ctx_alloc(&c, 32768 * 4),
                  b2out = ctx_alloc(&c, 32768 * 8);
    for (int i = 0; i < 65536; i++) buf_as<uint16_t>(bin)[i] = (uint16_t)i;
    for (int i = 0; i < 32768; i++) buf_as<uint32_t>(b2in)[i] = rng();
    // ---- encodes
    std::vector<float> xs;
    for (int cc = 0; cc < 0x7F; cc++) {  // codes, their midpoints and neighbours
        float v = ref_e4m3((uint8_t)cc), n = ref_e4m3((uint8_t)(cc + 1));
        if (cc == 0x7E) n = 480.f;  // the would-be next value: tests saturation region
        float mid = (v + n) / 2;
        for (float x : {v, mid, std::nextafter(mid, 0.f), std::nextafter(mid, 1e30f), std::nextafter(v, 1e30f)})
            xs.push_back(x), xs.push_back(-x);
    }
    for (float x : {0.f, -0.f, 448.f, 449.f, 463.99f, 464.f, 465.f, 1e6f, INFINITY, -INFINITY, NAN, 1e-30f, 1e-45f,
                    0.0009765625f, 0.0009765626f, 0.0029296875f, 0.015625f, 0.0156249f})
        xs.push_back(x), xs.push_back(-x);
    std::uniform_real_distribution<float> ue(-30, 10);
    while (xs.size() < (1u << 22)) {
        float m = std::ldexp(1.0f, (int)ue(rng)) * (1 + (rng() & 0xFFFFFF) / 16777216.0f);
        xs.push_back(rng() & 1 ? -m : m);
    }
    const size_t NX = xs.size();
    id<MTLBuffer> xin = ctx_upload(&c, xs.data(), NX * 4), xe4 = ctx_alloc(&c, NX), xbf = ctx_alloc(&c, NX * 2);

    Step s = step_begin(&c);
    id<MTLComputeCommandEncoder> e = step_encoder(s);
    set_buffers(e, {in, e4, e4h, e8, e8x, f4});
    dispatch_1d(e, ctx_pipeline(&c, lib, "dec8"), 256);
    set_buffers(e, {w, wo, woh, wo4});
    dispatch_1d(e, ctx_pipeline(&c, lib, "dec_fp4_packed"), NW);
    set_buffers(e, {code, codeh});
    dispatch_1d(e, ctx_pipeline(&c, lib, "dec_fp4_code"), 16);
    set_buffers(e, {bin, bout, b2in, b2out});
    dispatch_1d(e, ctx_pipeline(&c, lib, "dec_bf16"), 65536);
    set_buffers(e, {xin, xe4, xbf});
    dispatch_1d(e, ctx_pipeline(&c, lib, "enc"), NX);
    step_run(s);

    int n_e4 = 0, n_e4h = 0, n_e8 = 0, n_f4 = 0;
    for (int i = 0; i < 256; i++) {
        float r = ref_e4m3((uint8_t)i);
        CHECK(same_float(buf_as<float>(e4)[i], r), "e4m3 code %02x: gpu %g ref %g", i, buf_as<float>(e4)[i], r);
        n_e4++;
        if ((i & 0x7F) != 0x7F) {
            CHECK(buf_as<uint16_t>(e4h)[i] == hbits_of_float(r), "e4m3 half code %02x", i);
            n_e4h++;
        }
        CHECK(fbits(buf_as<float>(e8)[i]) == fbits(ref_e8m0_engine((uint8_t)i)), "e8m0 code %d", i);
        CHECK(same_float(buf_as<float>(e8x)[i], ref_e8m0_exact((uint8_t)i)), "e8m0 exact code %d: %g vs %g", i,
              buf_as<float>(e8x)[i], ref_e8m0_exact((uint8_t)i));
        n_e8++;
        float lo = buf_as<float>(f4)[2 * i], hi = buf_as<float>(f4)[2 * i + 1];
        CHECK(fbits(lo) == fbits(ref_e2m1(i & 15)) && fbits(hi) == fbits(ref_e2m1(i >> 4)), "fp4 byte %02x", i);
        n_f4++;
    }
    for (int i = 0; i < 16; i++) {
        CHECK(fbits(buf_as<float>(code)[i]) == fbits(ref_e2m1(i)), "fp4 code %d: %g", i, buf_as<float>(code)[i]);
        CHECK(buf_as<uint16_t>(codeh)[i] == hbits_of_float(ref_e2m1(i)), "fp4 half code %d", i);
    }
    // nibble order on 0x76543210: elements 0..7 = codes 0..7
    for (int j = 0; j < 8; j++) CHECK(buf_as<float>(wo)[j] == ref_e2m1(j), "fp4 nibble order j=%d", j);
    for (int i = 0; i < NW; i++) {
        uint32_t x = buf_as<uint32_t>(w)[i];
        for (int j = 0; j < 8; j++) {
            float r = ref_e2m1((x >> (4 * j)) & 15);
            CHECK(fbits(buf_as<float>(wo)[i * 8 + j]) == fbits(r), "fp4x8 float w=%08x j=%d", x, j);
            CHECK(((uint16_t *)buf_ptr(woh))[i * 8 + j] == hbits_of_float(r), "fp4x8 half w=%08x j=%d", x, j);
            CHECK(((uint16_t *)buf_ptr(wo4))[i * 8 + j] == hbits_of_float(r), "fp4x4 half4 w=%08x j=%d", x, j);
        }
    }
    int n_bf = 0;
    for (int i = 0; i < 65536; i++) {
        CHECK(fbits(buf_as<float>(bout)[i]) == fbits(ref_bf16((uint16_t)i)), "bf16 %04x", i);
        n_bf++;
    }
    for (int i = 0; i < 32768; i++) {
        uint32_t x = buf_as<uint32_t>(b2in)[i];
        CHECK(fbits(buf_as<float>(b2out)[2 * i]) == fbits(ref_bf16(x & 0xFFFF)) &&
                  fbits(buf_as<float>(b2out)[2 * i + 1]) == fbits(ref_bf16(x >> 16)),
              "bf16x2 %08x", x);
    }
    // encodes: the reference search is slow; check the structured set fully, then the random ones against a cache of
    // per-code boundaries (same answer, faster): use the search for the first 20,000 and the decoded-distance rule after.
    int n_enc = 0;
    for (size_t i = 0; i < NX; i++) {
        float x = xs[i];
        uint8_t g = buf_as<uint8_t>(xe4)[i];
        if (i < 20000) {
            uint8_t r = ref_to_e4m3(x);
            CHECK(g == r, "to_e4m3(%a): gpu %02x ref %02x", x, g, r);
        } else {  // property check: g's value is a nearest representable (or saturated), ties to even
            double a = std::fabs((double)x), v = std::fabs((double)ref_e4m3(g));
            bool sign_ok = ((g & 0x80) != 0) == std::signbit(x) || (g & 0x7F) == 0;
            bool ok = sign_ok;
            if (a >= 448) ok = ok && (g & 0x7F) == 0x7E;
            else {
                uint8_t m = g & 0x7F;
                double up = m < 0x7E ? std::fabs((double)ref_e4m3(m + 1)) : 1e300;
                double dn = m > 0 ? std::fabs((double)ref_e4m3(m - 1)) : -1e300;
                double dv = std::fabs(v - a);
                ok = ok && dv <= std::fabs(up - a) && dv <= std::fabs(a - dn);
                if (dv == std::fabs(up - a) || dv == std::fabs(a - dn)) ok = ok && (m & 1) == 0;
            }
            CHECK(ok, "to_e4m3(%a): gpu %02x", x, g);
        }
        uint16_t b = buf_as<uint16_t>(xbf)[i];
        CHECK(b == ref_to_bf16(x), "to_bf16(%a): gpu %04x ref %04x", x, b, ref_to_bf16(x));
        n_enc++;
    }
    printf("formats: e4m3 %d codes (+%d fast-half), ue8m0 %d x2 variants, fp4 16 codes + %d bytes + %d packed words, "
           "bf16 %d + 32768 pairs, encodes %d floats: %s\n",
           n_e4, n_e4h, n_e8, n_f4, NW, n_bf, n_enc, fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
