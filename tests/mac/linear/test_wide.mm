// tests/mac/linear/test_wide.mm: gemv with more than 16 columns (a prompt pass's rows) against the same columns in calls
// of 16, at the attention's shapes: the outputs must be bit for bit the same (each output's sum order is the 16-column
// call's). Also the GPU time per 16 columns of both.
//   test_wide [cols]     (default 128)
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <random>
#include <string>

#include "harness.h"

using namespace lintest;

static int g_fail = 0;

static Matrix make(Dev &d, Fmt f, int rows, int k, std::mt19937 &rng) {
    Matrix m;
    m.fmt = f, m.rows = rows, m.k = k;
    const uint64_t wb = f == Fmt::FP8 ? (uint64_t)rows * k : (uint64_t)rows * k * 2;
    const uint64_t sb = f == Fmt::FP8 ? (uint64_t)((rows + 31) / 32) * (k / 32) : 0;
    m.w = d.buf(wb);
    uint8_t *w = d.ptr<uint8_t>(m.w);
    if (f == Fmt::FP8) {
        for (uint64_t i = 0; i < wb; i++) {
            uint8_t c = rng() & 0xff;
            if ((c & 0x7f) == 0x7f) c ^= 1;  // no NaN codes
            w[i] = c;
        }
        m.s = d.buf(std::max<uint64_t>(sb, 16));
        uint8_t *s = d.ptr<uint8_t>(m.s);
        for (uint64_t i = 0; i < sb; i++) s[i] = 112 + rng() % 16;
    } else {
        uint16_t *b = (uint16_t *)w;
        std::normal_distribution<float> nd(0.f, 0.02f);
        for (uint64_t i = 0; i < wb / 2; i++) {
            const float v = nd(rng);
            uint32_t u;
            memcpy(&u, &v, 4);
            b[i] = (uint16_t)(u >> 16);
        }
    }
    return m;
}

// x: bf16 values (as the attention's FP8-quantized or bf16 activations are)
static void fill_x(Dev &d, Buf x, size_t n, std::mt19937 &rng) {
    float *p = d.ptr<float>(x);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < n; i++) {
        const float v = nd(rng);
        uint32_t u;
        memcpy(&u, &v, 4);
        u &= 0xffff0000u;
        memcpy(&p[i], &u, 4);
    }
}

struct Shape {
    const char *name;
    Fmt f;
    int rows, k, groups;  // groups > 1: gemv_grouped (rows / groups each, x slices of k)
    int multi_rows2;      // > 0: gemv_multi with a second matrix of these rows (same k)
};

int main(int argc, char **argv) {
    @autoreleasepool {
        const int cols = argc > 1 ? atoi(argv[1]) : 128;
        Dev d;
        if (!d.open()) return 1;
        std::mt19937 rng(7);
        const Shape shapes[] = {
            {"wq_a + wkv fp8 [1280 | 512 x 5120]", Fmt::FP8, 1280, 5120, 1, 512},
            {"wq_b fp8 [32768 x 1280]", Fmt::FP8, 32768, 1280, 1, 0},
            {"wo_a fp8 8 x [1024 x 4096]", Fmt::FP8, 8192, 4096, 8, 0},
            {"wo_b fp8 [5120 x 8192]", Fmt::FP8, 5120, 8192, 1, 0},
            {"index wq_b fp8 [4096 x 1280]", Fmt::FP8, 4096, 1280, 1, 0},
            {"compressor wkv + wgate bf16 [512 | 512 x 5120]", Fmt::BF16, 512, 5120, 1, 512},
            {"compressor wkv bf16 [512 x 5120]", Fmt::BF16, 512, 5120, 1, 0},
            {"index wk bf16 [128 x 512]", Fmt::BF16, 128, 512, 1, 0},
            {"weights_proj bf16 [32 x 5120]", Fmt::BF16, 32, 5120, 1, 0},
        };
        for (const Shape &s : shapes) {
            const int kin = s.k * s.groups;
            const int yrows = s.rows + s.multi_rows2;
            Matrix m = make(d, s.f, s.rows, s.k, rng);
            Matrix m2;
            Buf wcat, scat;
            Matrix mm[2];
            if (s.multi_rows2) {  // gemv_multi wants both in one weight buffer (and one scale buffer)
                m2 = make(d, s.f, s.multi_rows2, s.k, rng);
                const uint64_t esz = s.f == Fmt::FP8 ? 1 : 2;
                const uint64_t b1 = (uint64_t)s.rows * s.k * esz, b2 = (uint64_t)s.multi_rows2 * s.k * esz;
                wcat = d.buf(b1 + b2);
                memcpy(d.ptr<uint8_t>(wcat), d.ptr<uint8_t>(m.w), b1);
                memcpy(d.ptr<uint8_t>(wcat) + b1, d.ptr<uint8_t>(m2.w), b2);
                mm[0] = m, mm[1] = m2;
                mm[0].w = Buf{wcat.buf, 0}, mm[1].w = Buf{wcat.buf, b1};
                if (s.f == Fmt::FP8) {
                    const uint64_t s1 = (uint64_t)((s.rows + 31) / 32) * (s.k / 32), s2 = (uint64_t)((s.multi_rows2 + 31) / 32) * (s.k / 32);
                    scat = d.buf(s1 + s2);
                    memcpy(d.ptr<uint8_t>(scat), d.ptr<uint8_t>(m.s), s1);
                    memcpy(d.ptr<uint8_t>(scat) + s1, d.ptr<uint8_t>(m2.s), s2);
                    mm[0].s = Buf{scat.buf, 0}, mm[1].s = Buf{scat.buf, s1};
                } else {
                    mm[0].s = mm[1].s = Buf{};
                }
            }
            Buf x = d.buf((size_t)cols * kin * 4), ya = d.buf((size_t)cols * yrows * 4), yb = d.buf((size_t)cols * yrows * 4);
            fill_x(d, x, (size_t)cols * kin, rng);
            auto call = [&](id<MTLComputeCommandEncoder> e, Buf xx, Buf yy, int nc) {
                if (s.multi_rows2) {
                    const Buf ys[2] = {yy, Buf{yy.buf, yy.off + (uint64_t)s.rows * 4}};
                    const int st[2] = {yrows, yrows};
                    d.lin.gemv_multi(e, mm, ys, st, 2, xx, kin, nc, true);
                } else if (s.groups > 1) {
                    d.lin.gemv_grouped(e, m, s.rows / s.groups, s.k, xx, kin, yy, yrows, nc, true);
                } else {
                    d.lin.gemv(e, m, xx, kin, yy, yrows, nc, true);
                }
            };
            auto wide = [&](id<MTLComputeCommandEncoder> e) { call(e, x, ya, cols); };
            auto by16 = [&](id<MTLComputeCommandEncoder> e) {
                for (int c0 = 0; c0 < cols; c0 += 16)
                    call(e, Buf{x.buf, (uint64_t)c0 * kin * 4}, Buf{yb.buf, (uint64_t)c0 * yrows * 4}, 16);
            };
            memset(d.ptr<uint8_t>(ya), 0xff, (size_t)cols * yrows * 4);
            memset(d.ptr<uint8_t>(yb), 0xee, (size_t)cols * yrows * 4);
            d.run(wide);
            d.run(by16);
            const size_t nout = (size_t)cols * yrows;
            size_t diff = 0;
            const uint32_t *pa = d.ptr<uint32_t>(ya), *pb = d.ptr<uint32_t>(yb);
            for (size_t i = 0; i < nout; i++) diff += pa[i] != pb[i];
            double tw = 1e30, t16 = 1e30;
            for (int t = 0; t < 5; t++) tw = std::min(tw, d.run([&](id<MTLComputeCommandEncoder> e) { for (int r = 0; r < 4; r++) wide(e); }) / 4);
            for (int t = 0; t < 5; t++) t16 = std::min(t16, d.run([&](id<MTLComputeCommandEncoder> e) { for (int r = 0; r < 4; r++) by16(e); }) / 4);
            printf("%-48s %d columns: %zu of %zu outputs differ; per 16 columns %.1f us wide, %.1f us in 16s (%.2fx)\n", s.name, cols,
                   diff, nout, tw * 1e6 / (cols / 16), t16 * 1e6 / (cols / 16), t16 / tw);
            if (diff) g_fail++;
        }
        printf(g_fail ? "test_wide: FAILED\n" : "test_wide: all bit for bit\n");
        return g_fail ? 1 : 0;
    }
}
