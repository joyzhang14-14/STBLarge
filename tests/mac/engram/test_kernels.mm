// The Engram kernels against CPU references on synthetic data of the model's shapes (24 rows of 256 a position,
// wkv [25600][6144] FP8 with 32x32 UE8M0 scales, h [n][4][5120]), and their GPU times.
//   rows_quant: bit for bit (BF16 dequant and FP8 act quant are exact operations on exact inputs)
//   gemv_fp8:   FP64 reference; |gpu - ref| <= 2^-7 |ref| + 2^-20 sum|w x|  (BF16 output rounding: half an ulp, up
//               to 2^-8 relative, plus the FP32 sum's error;
//               FP32 accumulation of 6144 terms adds well under 2^-20 of the absolute sum)
//   gate:       FP64 reference from the GPU's kv; |gpu - ref| <= 2^-7 |ref| + 2^-24 (the BF16 rounding of the result;
//               the gate itself is computed in FP32 to ~1e-6); dead positions bit for bit unchanged
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <random>
#include <vector>

#include "engram/engram.h"

using namespace stbl::mac;
using namespace stbl::mac::engram;

static int fails = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                        \
            printf("\n");                               \
            fails++;                                    \
        }                                               \
    } while (0)

static const int R = 24, K = 6144, N = (kHc + 1) * kDim;

static uint8_t fp8_byte(std::mt19937 &g) {  // any E4M3 code but NaN
    for (;;) {
        const uint8_t b = (uint8_t)g();
        if ((b & 0x7f) != 0x7f) return b;
    }
}

// CPU: staged rows -> x, as the kernel (float arithmetic, every step exact or a defined rounding)
static void ref_rows_quant(const uint8_t *rows, int nrows, float *x) {
    for (int r = 0; r < nrows; r++)
        for (int b = 0; b < 8; b++) {
            float v[32], amax = 0;
            for (int i = 0; i < 32; i++) {
                const int c = b * 32 + i;
                v[i] = bf16_round(e4m3_value(rows[r * 264 + c]) * e8m0_value(rows[r * 264 + 256 + b]));
                amax = fmaxf(amax, fabsf(v[i]));
            }
            amax = fmaxf(amax, 1e-4f);
            int e;
            const float f = frexpf(amax * (1.0f / 448.0f), &e);  // t = f 2^e, f in [0.5, 1): ceil(log2 t) = e - (f == 0.5)
            const float s = ldexpf(1.0f, f == 0.5f ? e - 1 : e);
            for (int i = 0; i < 32; i++) {
                const float q = fminf(fmaxf(v[i] / s, -448.f), 448.f);
                x[r * 256 + b * 32 + i] = bf16_round(e4m3_round(q) * s);
            }
        }
}

// the best of 5 command buffers of `reps` back-to-back dispatches (the first ones run while the GPU clock ramps up)
static double gpu_ms(Ctx *c, int reps, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    double best = 1e9;
    for (int k = 0; k < 5; k++) {
        Step s = step_begin(c);
        auto e = step_encoder(s);
        for (int i = 0; i < reps; i++) f(e);
        step_run(s);
        best = std::min(best, step_gpu_ms(s) / reps);
    }
    return best;
}

int main() {
    Ctx &c = ctx_default();
    Kernels k(&c);
    std::mt19937 g(11);
    const int NP = 16;

    // ---- rows_quant ----
    id<MTLBuffer> rows = ctx_alloc(&c, (size_t)NP * R * 264);
    uint8_t *rp = (uint8_t *)[rows contents];
    for (int r = 0; r < NP * R; r++) {
        for (int i = 0; i < 256; i++) rp[r * 264 + i] = fp8_byte(g);
        for (int b = 0; b < 8; b++) rp[r * 264 + 256 + b] = (uint8_t)(110 + g() % 20);  // 2^-17 .. 2^2
    }
    for (int i = 0; i < 256; i++) rp[i] = 0;                                     // an all-zero row: amax clamped to 1e-4
    for (int i = 0; i < 256; i++) rp[264 + i] = (uint8_t)(g() % 8 | (g() & 0x80));  // E4M3 subnormals only
    rp[264 + 256] = 127;
    for (int b = 0; b < 8; b++) rp[2 * 264 + 256 + b] = (uint8_t)(70 + b);        // tiny scales
    id<MTLBuffer> x = ctx_alloc(&c, (size_t)NP * K * 4);
    {
        Step s = step_begin(&c);
        k.rows_quant(step_encoder(s), rows, 0, x, 0, NP * R);
        step_run(s);
    }
    std::vector<float> xr((size_t)NP * K);
    ref_rows_quant(rp, NP * R, xr.data());
    size_t diff = 0;
    for (size_t i = 0; i < xr.size(); i++) diff += memcmp(&xr[i], (float *)[x contents] + i, 4) != 0;
    CHECK(diff == 0, "rows_quant: %zu of %zu values differ from the CPU", diff, xr.size());
    printf("rows_quant: %zu values, %zu differ (bit for bit)\n", xr.size(), diff);

    // ---- gemv_fp8 ----
    id<MTLBuffer> w = ctx_alloc(&c, (size_t)N * K), ws = ctx_alloc(&c, (size_t)(N / 32) * (K / 32));
    uint8_t *wp = (uint8_t *)[w contents], *sp = (uint8_t *)[ws contents];
    for (size_t i = 0; i < (size_t)N * K; i++) wp[i] = fp8_byte(g);
    for (size_t i = 0; i < (size_t)(N / 32) * (K / 32); i++) sp[i] = (uint8_t)(112 + g() % 8);
    id<MTLBuffer> y = ctx_alloc(&c, (size_t)NP * N * 4);
    const float *xg = (const float *)[x contents];
    for (int n : {1, 3, 16}) {
        memset([y contents], 0xff, (size_t)NP * N * 4);
        Step s = step_begin(&c);
        k.gemv_fp8(step_encoder(s), w, ws, x, 0, y, 0, N, K, n);
        step_run(s);
        const float *yg = (const float *)[y contents];
        size_t bad = 0, exact = 0, checked = 0;
        double worst = 0;
        const int stride = n == 16 ? 13 : 1;  // the 16-position check samples rows (CPU time)
        for (int row = 0; row < N; row += stride)
            for (int p = 0; p < n; p++) {
                double ref = 0, mag = 0;
                for (int kk = 0; kk < K; kk++) {
                    const double t = (double)e4m3_value(wp[(size_t)row * K + kk]) * e8m0_value(sp[(row / 32) * (K / 32) + kk / 32]) *
                                     xg[(size_t)p * K + kk];
                    ref += t, mag += fabs(t);
                }
                const double got = yg[(size_t)p * N + row], err = fabs(got - ref);
                const double tol = ldexp(fabs(ref), -7) + ldexp(mag, -20);
                checked++;
                exact += got == (double)bf16_round((float)ref);
                if (err > tol) bad++;
                worst = fmax(worst, err / (tol > 0 ? tol : 1));
            }
        CHECK(bad == 0, "gemv_fp8 n=%d: %zu of %zu outputs out of tolerance", n, bad, checked);
        printf("gemv_fp8 n=%d: %zu outputs, %zu out of tolerance, %.2f%% equal to bf16(FP64), worst err/tol %.3f\n", n,
               checked, bad, 100.0 * exact / checked, worst);
    }

    // ---- gate ----
    const int n = 5;
    id<MTLBuffer> h = ctx_alloc(&c, (size_t)n * kHc * kDim * 4), qk = ctx_alloc(&c, (size_t)kHc * kDim * 4);
    id<MTLBuffer> dead = ctx_alloc(&c, 16);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h0((size_t)n * kHc * kDim);
    for (auto &v : h0) v = bf16_round(nd(g) * 0.5f);
    float *qkp = (float *)[qk contents];
    for (int i = 0; i < kHc * kDim; i++) qkp[i] = bf16_round(1.0f + 0.3f * nd(g)) * bf16_round(1.0f + 0.3f * nd(g));
    // kv: the gemv's output for positions 0..n-1 (y holds n = 16), plus a position whose key matches h (gate near 1)
    // and one with an opposite key (gate near 0)
    const float *kvp = (const float *)[y contents];
    std::vector<float> kvv(kvp, kvp + (size_t)n * N);
    for (int i = 0; i < kHc * kDim; i++) kvv[(size_t)1 * N + i] = bf16_round(h0[(size_t)1 * kHc * kDim + i] * 3.f);
    for (int i = 0; i < kHc * kDim; i++) kvv[(size_t)2 * N + i] = bf16_round(-h0[(size_t)2 * kHc * kDim + i]);
    id<MTLBuffer> kvb = ctx_upload(&c, kvv.data(), kvv.size() * 4);
    uint8_t *dp = (uint8_t *)[dead contents];
    memset(dp, 0, 16);
    dp[3] = 1;
    memcpy([h contents], h0.data(), h0.size() * 4);
    {
        Step s = step_begin(&c);
        k.gate(step_encoder(s), h, 0, kvb, 0, qk, dead, 0, n, 1e-20f);
        step_run(s);
    }
    const float *hg = (const float *)[h contents];
    size_t bad = 0, exact = 0;
    double gmin = 1, gmax = 0;
    for (int j = 0; j < n; j++)
        for (int cc = 0; cc < kHc; cc++) {
            const float *hj = &h0[((size_t)j * kHc + cc) * kDim];
            const float *key = &kvv[(size_t)j * N + (size_t)cc * kDim], *val = &kvv[(size_t)j * N + (size_t)kHc * kDim];
            double hh = 0, kk = 0, d = 0;
            for (int i = 0; i < kDim; i++) {
                hh += (double)hj[i] * hj[i], kk += (double)key[i] * key[i];
                d += (double)hj[i] * qkp[(size_t)cc * kDim + i] * key[i];
            }
            const double rstd = 1 / sqrt(hh / kDim + 1e-20) / sqrt(kk / kDim + 1e-20);
            const double dd = d * rstd / sqrt((double)kDim);
            const double gate = 1 / (1 + exp(-copysign(sqrt(fmax(fabs(dd), 1e-6)), dd)));
            if (!dp[j]) gmin = fmin(gmin, gate), gmax = fmax(gmax, gate);
            for (int i = 0; i < kDim; i++) {
                const float got = hg[((size_t)j * kHc + cc) * kDim + i];
                if (dp[j]) {
                    bad += memcmp(&got, &hj[i], 4) != 0;
                    continue;
                }
                const double ref = hj[i] + gate * val[i];
                exact += got == bf16_round((float)ref);
                if (fabs(got - ref) > ldexp(fabs(ref), -7) + ldexp(1.0, -24)) bad++;
            }
        }
    CHECK(bad == 0, "gate: %zu values out of tolerance (or a dead position changed)", bad);
    printf("gate: %d positions x %d copies (one dead), %zu out of tolerance, %.2f%% equal to bf16(FP64), gates %.4f .. %.4f\n",
           n, kHc, bad, 100.0 * exact / ((size_t)(n - 1) * kHc * kDim), gmin, gmax);

    // ---- times at the model's shapes (one Engram layer) ----
    const double tq = gpu_ms(&c, 50, [&](id<MTLComputeCommandEncoder> e) { k.rows_quant(e, rows, 0, x, 0, R); });
    const double tg1 = gpu_ms(&c, 20, [&](id<MTLComputeCommandEncoder> e) { k.gemv_fp8(e, w, ws, x, 0, y, 0, N, K, 1); });
    const double tg5 = gpu_ms(&c, 20, [&](id<MTLComputeCommandEncoder> e) { k.gemv_fp8(e, w, ws, x, 0, y, 0, N, K, 5); });
    const double tg16 = gpu_ms(&c, 10, [&](id<MTLComputeCommandEncoder> e) { k.gemv_fp8(e, w, ws, x, 0, y, 0, N, K, 16); });
    const double tt = gpu_ms(&c, 50, [&](id<MTLComputeCommandEncoder> e) { k.gate(e, h, 0, kvb, 0, qk, dead, 0, 1, 1e-20f); });
    const double gb = ((double)N * K + (N / 32) * (K / 32)) / 1e9;
    printf("times (ms, GPU, best of 5 command buffers of back-to-back dispatches): rows_quant 1 pos %.4f; gemv 1 pos %.3f (%.0f GB/s), "
           "5 pos %.3f, 16 pos %.3f; gate 1 pos %.4f\n",
           tq, tg1, gb / (tg1 / 1e3), tg5, tg16, tt);
    printf(fails ? "test_kernels FAILED\n" : "test_kernels passed\n");
    return fails ? 1 : 0;
}
