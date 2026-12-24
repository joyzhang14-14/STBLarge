// tests/mac/linear/test_linear.mm: every linear kernel against the CPU reference (ref.h) on synthetic data at the
// model's shapes. Sums are checked against an FP64 reference within the FP32 error bound of the kernel's summation
// (gamma_n * sum |terms|, n the longest chain of additions a value goes through); the roundings (BF16 outputs, FP8 act
// quant, the SwiGLU) are checked bit for bit against the same operations on the kernel's own unrounded sums.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <string>

#include "harness.h"
#include "ref.h"

using namespace lintest;
using namespace linref;

static int g_fail = 0;
static void report(const char *name, bool ok, const std::string &detail) {
    printf("%-58s %s  %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_fail++;
    fflush(stdout);
}

// the longest addition chain of one output. Row-dot kernel: 8 FMAs per block per chain over ceil(nblk / L) blocks, the
// pairwise add of the 4 chains (2), the butterfly (log2 L). Simdgroup-matrix kernel: k / NSG products added into the
// accumulator in some order (8 per step), then the NSG partial sums.
static double gamma_n(int n) { return n * ldexp(1.0, -24) / (1 - n * ldexp(1.0, -24)); }
static double gamma_for(int k, int g) {
    const int L = 32 / g, nblk = k / 32, per = (nblk + L - 1) / L;
    return gamma_n(8 * per + 2 + (int)log2((double)L) + 1);
}
static double gamma_cfg(int k, const Cfg &c) {
    if (c.mma == 2) return gamma_n(k + 16);  // matmul2d: k / 64 steps into FP32, the unit's order inside
    if (c.mma == 3) return gamma_for(k, c.g);  // exact simdgroup-matrix: the row-dot kernel's order with c.g
    if (c.mma) return gamma_n(k / c.nsg + c.nsg + 8);
    return gamma_for(k, c.g);
}
static double gamma_gu(int k, const Cfg &c) {  // gate/up: the simdgroup-matrix kernel splits k over nsg / (8 / rs)
    if (c.mma == 2) return gamma_n(k + 16);
    if (c.mma == 3) return gamma_for(k, c.g);
    if (c.mma) {
        const int ks = c.nsg / (8 / c.rs);
        return gamma_n(k / ks + ks + 8);
    }
    return gamma_for(k, c.g);
}

// random activations: normal * amp, act-quantized to FP8 when q
static std::vector<float> rand_x(Rng &r, size_t n, double amp, bool q) {
    std::vector<float> x(n);
    for (auto &v : x) v = (float)(r.normal() * amp);
    if (q) act_quant_fp8(x.data(), n);
    return x;
}

// a random stored matrix in buffers w, s
struct RandMat {
    Mat m;
    Buf w, s;
};
static RandMat rand_mat(Dev &d, Rng &r, int fmt, int rows, int k, int smin = 116, int smax = 124) {
    RandMat o;
    o.m.fmt = fmt, o.m.rows = rows, o.m.k = k;
    size_t wb = fmt == FP8 ? (size_t)rows * k : fmt == FP4 ? (size_t)rows * k / 2 : fmt == BF16 ? (size_t)rows * k * 2 : (size_t)rows * k * 4;
    size_t sb = fmt == FP8 ? (size_t)((rows + 31) / 32) * (k / 32) : fmt == FP4 ? (size_t)rows * (k / 32) : 16;
    o.w = d.buf(wb), o.s = d.buf(sb);
    uint8_t *w = d.ptr<uint8_t>(o.w), *s = d.ptr<uint8_t>(o.s);
    pfor(rows, [&](int row) {
        Rng rr(r.g() ^ 0 ^ (uint64_t)row * 0x9e3779b97f4a7c15ull);
        (void)0;
        switch (fmt) {
            case FP8:
                for (int i = 0; i < k; i++) w[(size_t)row * k + i] = fp8_code(rr);
                break;
            case FP4:
                for (int i = 0; i < k / 2; i++) w[(size_t)row * k / 2 + i] = (uint8_t)rr.u32();
                break;
            case BF16:
                for (int i = 0; i < k; i++) {
                    const uint16_t h = (uint16_t)(bits((float)(rr.normal() * 0.02)) >> 16);
                    memcpy(w + ((size_t)row * k + i) * 2, &h, 2);
                }
                break;
            default:
                for (int i = 0; i < k; i++) {
                    const float f = (float)(rr.normal() * 0.02);
                    memcpy(w + ((size_t)row * k + i) * 4, &f, 4);
                }
        }
    });
    for (size_t i = 0; i < sb; i++) s[i] = (uint8_t)(smin + r.u32() % (smax - smin + 1));
    o.m.w = w, o.m.s = s;
    return o;
}

static Matrix as_matrix(const RandMat &rm) {
    Matrix m;
    m.fmt = (Fmt)rm.m.fmt, m.w = rm.w, m.s = rm.s, m.rows = rm.m.rows, m.k = rm.m.k;
    return m;
}

// ---- decode coverage --------------------------------------------------------------------------------------------------

static void test_fp8_codes(Dev &d) {
    // row r holds code r at column r % 32, zeros elsewhere; x = 1: y[r] = e4m3(r) * scale, exactly
    for (int sc : {127, 113, 140}) {
        RandMat o;
        o.m = {FP8, 256, 32, nullptr, nullptr};
        o.w = d.buf(256 * 32), o.s = d.buf(8);
        uint8_t *w = d.ptr<uint8_t>(o.w), *s = d.ptr<uint8_t>(o.s);
        memset(w, 0, 256 * 32);
        for (int r = 0; r < 256; r++) w[r * 32 + r % 32] = (uint8_t)r;
        for (int i = 0; i < 8; i++) s[i] = (uint8_t)sc;
        o.m.w = w, o.m.s = s;
        Buf x = d.buf(32 * 4), y = d.buf(256 * 4);
        for (int i = 0; i < 32; i++) d.ptr<float>(x)[i] = 1.f;
        d.run([&](id<MTLComputeCommandEncoder> e) { d.lin.gemv(e, as_matrix(o), x, 32, y, 256, 1, false); });
        int bad = 0;
        for (int r = 0; r < 256; r++) {
            const double want = e4m3((uint8_t)r) * e8m0((uint8_t)sc);
            if ((double)d.ptr<float>(y)[r] != want) bad++;
        }
        char t[64];
        snprintf(t, sizeof t, "fp8: all 256 E4M3 codes, scale 2^%d", sc - 127);
        report(t, bad == 0, bad ? std::to_string(bad) + " wrong" : "exact (0x7f/0xff decode to +-480)");
    }
}

static void test_fp4_codes(Dev &d) {
    // row r: byte r % 16 = r (values 2i, 2i+1 = low, high nibble); x pairs (1, 64): y = e2m1(lo) + 64 e2m1(hi), exactly
    for (int sc : {127, 120, 133}) {
        RandMat o;
        o.m = {FP4, 256, 32, nullptr, nullptr};
        o.w = d.buf(256 * 16), o.s = d.buf(256);
        uint8_t *w = d.ptr<uint8_t>(o.w), *s = d.ptr<uint8_t>(o.s);
        memset(w, 0, 256 * 16);
        for (int r = 0; r < 256; r++) w[r * 16 + r % 16] = (uint8_t)r, s[r] = (uint8_t)sc;
        o.m.w = w, o.m.s = s;
        Buf x = d.buf(32 * 4), y = d.buf(256 * 4);
        for (int i = 0; i < 32; i++) d.ptr<float>(x)[i] = i & 1 ? 64.f : 1.f;
        d.run([&](id<MTLComputeCommandEncoder> e) { d.lin.gemv(e, as_matrix(o), x, 32, y, 256, 1, false); });
        int bad = 0;
        for (int r = 0; r < 256; r++) {
            const double want = (e2m1(r & 15) + 64 * e2m1(r >> 4)) * e8m0((uint8_t)sc);
            if ((double)d.ptr<float>(y)[r] != want) bad++;
        }
        char t[64];
        snprintf(t, sizeof t, "fp4: all 256 code bytes (both nibbles), scale 2^%d", sc - 127);
        report(t, bad == 0, bad ? std::to_string(bad) + " wrong" : "exact");
    }
}

// ---- GEMV ---------------------------------------------------------------------------------------------------------------

// checks y (unrounded run) against FP64 for rows r % row_step == 0, and the rounded run yr == bf16r(y) exactly
static bool check_gemv(const Mat &m, const std::vector<std::vector<float>> &xs, const float *y, const float *yr,
                       int y_stride, int row_step, double gam, std::string &detail, int yoff = 0) {
    const int ncol = (int)xs.size();
    std::atomic<int> bad{0}, badr{0};
    std::vector<double> worst(m.rows, 0);
    pfor((m.rows + row_step - 1) / row_step, [&](int i) {
        const int r = i * row_step;
        for (int c = 0; c < ncol; c++) {
            double want, mag;
            m.dot(r, xs[c].data(), want, mag);
            const double got = y[(size_t)c * y_stride + yoff + r];
            const double bound = gam * mag + 1e-38;
            const double ratio = fabs(got - want) / bound;
            worst[r] = std::max(worst[r], ratio);
            if (!(ratio <= 1.0)) bad++;
            if (yr && bf16r((float)got) != yr[(size_t)c * y_stride + yoff + r]) badr++;
        }
    });
    const double w = *std::max_element(worst.begin(), worst.end());
    char t[160];
    snprintf(t, sizeof t, "max |err| / bound %.3g (bound gamma_n sum|terms|, gamma %.2g)%s", w, gam,
             badr ? (" BF16 output mismatches: " + std::to_string(badr.load())).c_str() : "");
    detail = t;
    return bad == 0 && badr == 0;
}

static void test_gemv(Dev &d, Rng &r, int fmt, int rows, int k, std::vector<int> ncols, int row_step, const char *what) {
    RandMat o = rand_mat(d, r, fmt, rows, k);
    const Matrix M = as_matrix(o);
    const bool q = fmt == FP8 || fmt == FP4;
    for (int ncol : ncols) {
        std::vector<std::vector<float>> xs;
        Buf x = d.buf((size_t)ncol * k * 4), y = d.buf((size_t)ncol * rows * 4), yr = d.buf((size_t)ncol * rows * 4);
        for (int c = 0; c < ncol; c++) {
            xs.push_back(rand_x(r, k, c == 0 ? 1.0 : 0.01 + c, q));
            memcpy(d.ptr<float>(x) + (size_t)c * k, xs[c].data(), (size_t)k * 4);
        }
        d.run([&](id<MTLComputeCommandEncoder> e) {
            d.lin.gemv(e, M, x, k, y, rows, ncol, false);
            d.lin.gemv(e, M, x, k, yr, rows, ncol, true);
        });
        const Cfg cfg = Linear::pick((Fmt)fmt, rows, k, ncol);
        std::string det;
        const bool ok = check_gemv(o.m, xs, d.ptr<float>(y), d.ptr<float>(yr), rows, row_step, gamma_cfg(k, cfg), det);
        char t[120];
        snprintf(t, sizeof t, "gemv%s %s %s [%d x %d] x %d col%s", cfg.mma == 2 ? "(matmul2d)" : cfg.mma == 3 ? "(xmma)" : cfg.mma ? "(mma)" : "", fmt == FP8 ? "fp8" : fmt == FP4 ? "fp4" : fmt == BF16 ? "bf16" : "f32",
                 what, rows, k, ncol, row_step > 1 ? " (rows sampled)" : "");
        report(t, ok, det);
    }
}

// several matrices in one dispatch (gemv_multi) give what separate gemv calls give, bit for bit
static void test_multi(Dev &d, Rng &r) {
    for (int fmt : {FP8, BF16}) {
        const int k = 5120, rows[3] = {1280, 512, 96};
        const size_t esz = fmt == FP8 ? 1 : 2;
        size_t wtot = 0, stot = 0;
        for (int rr : rows) wtot += (size_t)rr * k * esz, stot += (size_t)(rr / 32) * (k / 32);
        Buf W = d.buf(wtot + 64), S = d.buf(stot + 64);
        Matrix m[3];
        size_t wo = 0, so = 0;
        for (int i = 0; i < 3; i++) {
            RandMat o = rand_mat(d, r, fmt, rows[i], k);
            m[i] = as_matrix(o);
            memcpy(d.ptr<uint8_t>(W) + wo, d.ptr<uint8_t>(o.w), (size_t)rows[i] * k * esz);
            m[i].w = Buf{W.buf, wo};
            if (fmt == FP8) {
                memcpy(d.ptr<uint8_t>(S) + so, d.ptr<uint8_t>(o.s), (size_t)(rows[i] / 32) * (k / 32));
                m[i].s = Buf{S.buf, so};
            } else {
                m[i].s = Buf{};
            }
            wo += (size_t)rows[i] * k * esz + 16, so += (size_t)(rows[i] / 32) * (k / 32) + 8;
        }
        for (int ncol : {1, 6}) {
            Buf x = d.buf((size_t)ncol * k * 4), Y = d.buf((size_t)ncol * 2000 * 4 + 64), Z = d.buf((size_t)ncol * 2000 * 4 + 64);
            for (int c = 0; c < ncol; c++) {
                auto xv = rand_x(r, k, 1.0, fmt == FP8);
                memcpy(d.ptr<float>(x) + (size_t)c * k, xv.data(), (size_t)k * 4);
            }
            Buf ys[3], zs[3];
            int st[3] = {2000, 2000, 2000};
            uint64_t off = 4;
            for (int i = 0; i < 3; i++) ys[i] = Buf{Y.buf, off * 4}, zs[i] = Buf{Z.buf, off * 4}, off += rows[i];
            const Cfg cfg = Linear::pick((Fmt)fmt, 1280, k, ncol, 3);  // the same kernel configuration for both
            d.run([&](id<MTLComputeCommandEncoder> e) {
                d.lin.gemv_multi(e, m, ys, st, 3, x, k, ncol, fmt == FP8, cfg);
                for (int i = 0; i < 3; i++) d.lin.gemv(e, m[i], x, k, zs[i], 2000, ncol, fmt == FP8, cfg);
            });
            const bool same = memcmp(d.ptr<float>(Y), d.ptr<float>(Z), (size_t)ncol * 2000 * 4) == 0;
            char t[96];
            snprintf(t, sizeof t, "gemv_multi %s [1280, 512, 96 x 5120] x %d col", fmt == FP8 ? "fp8" : "bf16", ncol);
            report(t, same, same ? "bit-identical to three gemv calls" : "differs");
        }
    }
}

// weights read in place from a shard mmap are only 8-byte aligned: the same matrix at buffer offset 8
static void test_offset8(Dev &d, Rng &r) {
    for (int fmt : {FP8, FP4, BF16}) {
        const int rows = 512, k = 5120;
        RandMat o = rand_mat(d, r, fmt, rows, k);
        const size_t wb = fmt == FP8 ? (size_t)rows * k : fmt == FP4 ? (size_t)rows * k / 2 : (size_t)rows * k * 2;
        Buf w8 = d.buf(wb + 16);
        w8.off = 8;
        memcpy(d.ptr<uint8_t>(w8), o.m.w, wb);
        Matrix m = as_matrix(o), m8 = m;
        m8.w = w8;
        for (int ncol : {1, 6}) {
            Buf x = d.buf((size_t)ncol * k * 4), y = d.buf((size_t)ncol * rows * 4), y8 = d.buf((size_t)ncol * rows * 4);
            for (int c = 0; c < ncol; c++) {
                auto xv = rand_x(r, k, 1.0, true);
                memcpy(d.ptr<float>(x) + (size_t)c * k, xv.data(), (size_t)k * 4);
            }
            d.run([&](id<MTLComputeCommandEncoder> e) {
                d.lin.gemv(e, m, x, k, y, rows, ncol, false);
                d.lin.gemv(e, m8, x, k, y8, rows, ncol, false);
            });
            const bool same = memcmp(d.ptr<float>(y), d.ptr<float>(y8), (size_t)ncol * rows * 4) == 0;
            char t[96];
            snprintf(t, sizeof t, "gemv %s weights at an 8-byte aligned offset, %d col", fmt == FP8 ? "fp8" : fmt == FP4 ? "fp4" : "bf16", ncol);
            report(t, same, same ? "bit-identical to the 16-byte aligned run" : "differs: 16-byte alignment required");
        }
    }
}

static void test_grouped(Dev &d, Rng &r) {
    const int rows = 8192, k = 4096, G = 8, rpg = 1024;
    RandMat o = rand_mat(d, r, FP8, rows, k);
    for (int ncol : {1, 5}) {
        // x row c: [G][k]
        Buf x = d.buf((size_t)ncol * G * k * 4), y = d.buf((size_t)ncol * rows * 4), yr = d.buf((size_t)ncol * rows * 4);
        std::vector<std::vector<float>> xg(ncol);
        for (int c = 0; c < ncol; c++) {
            xg[c] = rand_x(r, (size_t)G * k, 1.0, true);
            memcpy(d.ptr<float>(x) + (size_t)c * G * k, xg[c].data(), (size_t)G * k * 4);
        }
        d.run([&](id<MTLComputeCommandEncoder> e) {
            d.lin.gemv_grouped(e, as_matrix(o), rpg, k, x, G * k, y, rows, ncol, false);
            d.lin.gemv_grouped(e, as_matrix(o), rpg, k, x, G * k, yr, rows, ncol, true);
        });
        std::atomic<int> bad{0};
        std::vector<double> worst(rows, 0);
        const double gam = gamma_cfg(k, Linear::pick(Fmt::FP8, rpg, k, ncol, 8));
        pfor(rows, [&](int row) {
            const int g = row / rpg;
            for (int c = 0; c < ncol; c++) {
                double want, mag;
                o.m.dot(row, xg[c].data() + (size_t)g * k, want, mag);
                const float got = d.ptr<float>(y)[(size_t)c * rows + row];
                const double ratio = fabs(got - want) / (gam * mag + 1e-38);
                worst[row] = std::max(worst[row], ratio);
                if (!(ratio <= 1) || bf16r(got) != d.ptr<float>(yr)[(size_t)c * rows + row]) bad++;
            }
        });
        char t[96], det[96];
        snprintf(t, sizeof t, "gemv_grouped fp8 wo_a [8 x 1024 x 4096] x %d col", ncol);
        snprintf(det, sizeof det, "max |err| / bound %.3g", *std::max_element(worst.begin(), worst.end()));
        report(t, bad == 0, det);
    }
}

// ---- act quant ------------------------------------------------------------------------------------------------------------

static void test_act_quant(Dev &d, Rng &r) {
    const int n = 5120 * 4;
    std::vector<float> x(n);
    for (int i = 0; i < n; i++) {
        const int b = i / 32;
        const double amp = b % 7 == 0 ? 1e-6 : b % 7 == 1 ? 1e3 : b % 7 == 2 ? 0 : ldexp(1.0, (int)(r.u32() % 40) - 20);
        x[i] = (float)(r.normal() * amp);
        if (i % 97 == 0) x[i] = bf16r(x[i]);
    }
    Buf a = d.buf(n * 4), b = d.buf(n * 4);
    memcpy(d.ptr<float>(a), x.data(), n * 4);
    d.run([&](id<MTLComputeCommandEncoder> e) { d.lin.act_quant_fp8(e, a, b, n); });
    std::vector<float> want = x;
    act_quant_fp8(want.data(), n);
    int bad = 0;
    for (int i = 0; i < n; i++) bad += bits(want[i]) != bits(d.ptr<float>(b)[i]);
    report("act_quant_fp8 [4 x 5120], magnitudes 0 .. 1e3", bad == 0, bad ? std::to_string(bad) + " differ" : "bit exact");
    // idempotent: an already quantized row (block's fp8_input) comes back unchanged
    Buf c = d.buf(n * 4);
    d.run([&](id<MTLComputeCommandEncoder> e) { d.lin.act_quant_fp8(e, b, c, n); });
    const bool same = memcmp(d.ptr<float>(b), d.ptr<float>(c), (size_t)n * 4) == 0;
    report("act_quant_fp8 of its own output", same, same ? "unchanged (re-quantizing is harmless)" : "changed");
}

// ---- experts ------------------------------------------------------------------------------------------------------------

// silu(g) * u * w as the kernel (FP32, exp)
static float swiglu_ref(float gs, float us, float w, float limit) {
    float gv = bf16r(gs), uv = bf16r(us);
    if (limit > 0) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
    }
    return bf16r(gv / (1.0f + expf(-gv)) * uv * w);
}

// checks mid (FP8-quantized SwiGLU output) of one pair from the kernel's own sums gu: returns the mismatches
static int check_mid(const float *gu, const float *mid, int inter, float w, float limit, int &close) {
    int bad = 0;
    for (int b = 0; b < inter; b += 32) {
        float h[32];
        for (int i = 0; i < 32; i++) h[i] = swiglu_ref(gu[b + i], gu[inter + b + i], w, limit);
        act_quant_fp8(h, 32);
        for (int i = 0; i < 32; i++)
            if (bits(h[i]) != bits(mid[b + i])) {
                bad++;
                // one FP8 step off (an exp ulp moving a BF16 / E4M3 rounding): counted, not failed
                if (fabsf(h[i] - mid[b + i]) <= fabsf(h[i]) * 0.126f + 1e-30f) close++;
            }
    }
    return bad;
}

struct ExpertSet {
    ExpertLayout lay;
    Buf slots;
    int nslot;
    std::vector<Mat> w1, w3, w2;
};

static ExpertSet make_experts(Dev &d, Rng &r, int nslot, ExpertLayout lay = {}) {
    ExpertSet s;
    s.lay = lay;
    s.nslot = nslot;
    s.slots = d.buf(s.lay.slot * nslot);
    uint8_t *base = d.ptr<uint8_t>(s.slots);
    const int D = s.lay.dim, I = s.lay.inter;
    pfor(nslot * 64, [&](int t) {  // codes, in parallel
        Rng rr(0x5eed0000ull + t);
        const int e = t / 64, part = t % 64;
        uint8_t *sl = base + s.lay.slot * e;
        const size_t n13 = (size_t)I * D / 2, n2 = (size_t)D * I / 2;
        for (size_t i = part; i < n13; i += 64) sl[s.lay.w1 + i] = (uint8_t)rr.u32(), sl[s.lay.w3 + i] = (uint8_t)rr.u32();
        for (size_t i = part; i < n2; i += 64) sl[s.lay.w2 + i] = (uint8_t)rr.u32();
    });
    for (int e = 0; e < nslot; e++) {
        uint8_t *sl = base + s.lay.slot * e;
        // scales 2^-13 .. 2^-9 for w1 / w3 (sums ~0.1 at x ~ 1), 2^-12 .. 2^-8 for w2
        for (size_t i = 0; i < (size_t)I * D / 32; i++) {  // every 5th / 7th row about 100x larger: sums beyond 10
            const size_t row = i / (D / 32);
            sl[s.lay.s1 + i] = (uint8_t)(114 + r.u32() % 5 + (row % 5 == 0 ? 7 : 0));
            sl[s.lay.s3 + i] = (uint8_t)(114 + r.u32() % 5 + (row % 7 == 0 ? 7 : 0));
        }
        for (size_t i = 0; i < (size_t)D * I / 32; i++) sl[s.lay.s2 + i] = (uint8_t)(115 + r.u32() % 5);
        s.w1.push_back({FP4, I, D, sl + s.lay.w1, sl + s.lay.s1});
        s.w3.push_back({FP4, I, D, sl + s.lay.w3, sl + s.lay.s3});
        s.w2.push_back({FP4, D, I, sl + s.lay.w2, sl + s.lay.s2});
    }
    return s;
}

static void test_experts(Dev &d, Rng &r, ExpertSet &es, int ntok, int topk, const char *what) {
    const int D = es.lay.dim, I = es.lay.inter;
    const float limit = 10.f;
    // routing: token t picks topk distinct slots with weights
    std::vector<std::vector<std::pair<int, int>>> per_slot(es.nslot);  // (token, pair)
    std::vector<float> pw(ntok * topk);
    int npairs = 0;
    for (int t = 0; t < ntok; t++) {
        std::vector<int> pick;
        while ((int)pick.size() < topk) {
            const int e = r.u32() % es.nslot;
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int e : pick) {
            pw[npairs] = (float)(0.05 + 0.5 * r.uni());
            per_slot[e].push_back({t, npairs++});
        }
    }
    std::vector<Job> jobs;
    int maxc = 0;
    for (int e = 0; e < es.nslot; e++) {
        if (per_slot[e].empty()) continue;
        Job j;
        j.woff = j.soff = es.lay.slot * e;
        j.ncol = per_slot[e].size();
        for (size_t c = 0; c < per_slot[e].size(); c++)
            j.xrow[c] = per_slot[e][c].first, j.yrow[c] = per_slot[e][c].second, j.weight[c] = pw[per_slot[e][c].second];
        maxc = std::max(maxc, (int)j.ncol);
        jobs.push_back(j);
    }
    jobs.push_back(Job{});  // an empty job (ncol 0) is skipped
    Buf jb = d.buf(jobs.size() * sizeof(Job));
    memcpy(d.ptr<Job>(jb), jobs.data(), jobs.size() * sizeof(Job));
    Buf x = d.buf((size_t)ntok * D * 4), mid = d.buf((size_t)npairs * I * 4), gu = d.buf((size_t)npairs * 2 * I * 4),
        y = d.buf((size_t)npairs * D * 4);
    std::vector<std::vector<float>> xs(ntok);
    for (int t = 0; t < ntok; t++) {
        xs[t] = rand_x(r, D, 1.0, true);
        memcpy(d.ptr<float>(x) + (size_t)t * D, xs[t].data(), (size_t)D * 4);
    }
    d.run([&](id<MTLComputeCommandEncoder> e) {
        d.lin.expert_gate_up(e, es.lay, es.slots, jb, (int)jobs.size(), maxc, x, mid, limit, gu);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        d.lin.expert_down(e, es.lay, es.slots, jb, (int)jobs.size(), maxc, mid, y);
    });
    // gate / up sums vs FP64
    const double gam = gamma_gu(D, Linear::pick_gate_up(Fmt::FP4, maxc));
    std::atomic<int> bad{0}, badm{0}, close{0}, clamped{0};
    std::vector<double> worst(npairs, 0);
    for (int e = 0; e < es.nslot; e++)
        for (auto [t, p] : per_slot[e]) {
            pfor(I / 8, [&](int i8) {
                for (int i = i8 * 8; i < i8 * 8 + 8; i++)
                    for (int h = 0; h < 2; h++) {
                        double want, mag;
                        (h ? es.w3 : es.w1)[e].dot(i, xs[t].data(), want, mag);
                        const double got = d.ptr<float>(gu)[(size_t)p * 2 * I + h * I + i];
                        const double ratio = fabs(got - want) / (gam * mag + 1e-38);
                        if (fabs(got) > limit) clamped++;
                        if (!(ratio <= 1)) bad++;
                        if (ratio > worst[p]) worst[p] = ratio;  // benign race on a double max: diagnostics only
                    }
            });
            int cl = 0;
            badm += check_mid(d.ptr<float>(gu) + (size_t)p * 2 * I, d.ptr<float>(mid) + (size_t)p * I, I, pw[p], limit, cl);
            close += cl;
        }
    char t[128], det[200];
    snprintf(t, sizeof t, "expert gate+up fp4 %s: %d tok x top%d, %zu jobs, max %d col", what, ntok, topk, jobs.size() - 1, maxc);
    snprintf(det, sizeof det, "sums max |err|/bound %.3g; %d sums beyond the clamp", *std::max_element(worst.begin(), worst.end()),
             clamped.load());
    report(t, bad == 0, det);
    snprintf(t, sizeof t, "expert swiglu+quant fp4 %s (from the kernel's sums)", what);
    snprintf(det, sizeof det, "%d of %d differ (all within one FP8 step: %d)", badm.load(), npairs * I, close.load());
    report(t, badm.load() <= npairs * I / 1000 && close.load() == badm.load(), det);
    // down vs FP64 from the kernel's mid
    std::atomic<int> badd{0};
    std::vector<double> wd(npairs, 0);
    const double gd = gamma_cfg(I, Linear::pick(Fmt::FP4, D, I, maxc, (int)jobs.size()));
    for (int e = 0; e < es.nslot; e++)
        for (auto [tk, p] : per_slot[e]) {
            const float *m = d.ptr<float>(mid) + (size_t)p * I;
            pfor(D / 16, [&](int i16) {
                double w = 0;
                for (int i = i16 * 16; i < i16 * 16 + 16; i++) {
                    double want, mag;
                    es.w2[e].dot(i, m, want, mag);
                    const float got = d.ptr<float>(y)[(size_t)p * D + i];
                    // the kernel output is BF16-rounded: allow the bound plus half a BF16 ulp of the result
                    const double tol = gd * mag + fabs(want) * ldexp(1.0, -8) * 1.0001 + 1e-38;
                    const double ratio = fabs(got - want) / tol;
                    w = std::max(w, ratio);
                    if (!(ratio <= 1) || bf16r(got) != got) badd++;
                }
                (void)w;
            });
        }
    snprintf(t, sizeof t, "expert down fp4 %s (BF16 out)", what);
    report(t, badd == 0, badd ? std::to_string(badd.load()) + " outside bound" : "within FP32 bound + BF16 rounding");
}

static void test_shared(Dev &d, Rng &r) {
    const int D = 5120, I = 2304;
    RandMat w1 = rand_mat(d, r, FP8, I, D, 112, 118), w3 = rand_mat(d, r, FP8, I, D, 112, 118);
    for (int ncol : {1, 6, 16}) {
        Buf x = d.buf((size_t)ncol * D * 4), mid = d.buf((size_t)ncol * I * 4), gu = d.buf((size_t)ncol * 2 * I * 4);
        std::vector<std::vector<float>> xs(ncol);
        for (int c = 0; c < ncol; c++) {
            xs[c] = rand_x(r, D, 1.0, true);
            memcpy(d.ptr<float>(x) + (size_t)c * D, xs[c].data(), (size_t)D * 4);
        }
        d.run([&](id<MTLComputeCommandEncoder> e) {
            d.lin.shared_gate_up(e, as_matrix(w1), as_matrix(w3), x, D, mid, I, ncol, 10.f, gu);
        });
        // the scratch path (gemv_multi + swiglu_quant): the same mid as the fused kernel's, from its own BF16 sums
        Buf w13 = d.buf((size_t)2 * I * D), s13 = d.buf((size_t)2 * (I / 32) * (D / 32)), mid2 = d.buf((size_t)ncol * I * 4),
            scr = d.buf((size_t)ncol * 2 * I * 4);
        memcpy(d.ptr<uint8_t>(w13), d.ptr<uint8_t>(w1.w), (size_t)I * D);
        memcpy(d.ptr<uint8_t>(w13) + (size_t)I * D, d.ptr<uint8_t>(w3.w), (size_t)I * D);
        memcpy(d.ptr<uint8_t>(s13), d.ptr<uint8_t>(w1.s), (size_t)(I / 32) * (D / 32));
        memcpy(d.ptr<uint8_t>(s13) + (I / 32) * (D / 32), d.ptr<uint8_t>(w3.s), (size_t)(I / 32) * (D / 32));
        Matrix m1 = as_matrix(w1), m3 = as_matrix(w3);
        m1.w = Buf{w13.buf, 0}, m3.w = Buf{w13.buf, (uint64_t)I * D}, m1.s = Buf{s13.buf, 0}, m3.s = Buf{s13.buf, (uint64_t)(I / 32) * (D / 32)};
        d.run([&](id<MTLComputeCommandEncoder> e) {
            d.lin.shared_gate_up(e, m1, m3, x, D, mid2, I, ncol, 10.f, {}, {}, scr);
        });
        int badm2 = 0, close2 = 0;
        if (ncol > kExactCols)  // the scratch path: more columns than the exact kernels take
            for (int c = 0; c < ncol; c++)
                badm2 += check_mid(d.ptr<float>(scr) + (size_t)c * 2 * I, d.ptr<float>(mid2) + (size_t)c * I, I, 1.f, 10.f, close2);
        const double gam = gamma_gu(D, Linear::pick_gate_up(Fmt::FP8, ncol));
        std::atomic<int> bad{0}, badm{0}, close{0};
        for (int c = 0; c < ncol; c++) {
            pfor(I, [&](int i) {
                for (int h = 0; h < 2; h++) {
                    double want, mag;
                    (h ? w3 : w1).m.dot(i, xs[c].data(), want, mag);
                    const double got = d.ptr<float>(gu)[(size_t)c * 2 * I + h * I + i];
                    if (!(fabs(got - want) <= gam * mag + 1e-38)) bad++;
                }
            });
            int cl = 0;
            badm += check_mid(d.ptr<float>(gu) + (size_t)c * 2 * I, d.ptr<float>(mid) + (size_t)c * I, I, 1.f, 10.f, cl);
            close += cl;
        }
        char t[96], det[128];
        snprintf(t, sizeof t, "shared expert gate+up fp8 [2 x 2304 x 5120] x %d col", ncol);
        snprintf(det, sizeof det, "sums %d outside bound; swiglu+quant %d of %d differ (%d within one FP8 step)", bad.load(),
                 badm.load(), ncol * I, close.load());
        report(t, bad == 0 && badm.load() <= ncol * I / 1000 && close.load() == badm.load(), det);
        if (ncol > kExactCols) {
            snprintf(t, sizeof t, "shared expert gate+up fp8 x %d col, scratch path", ncol);
            snprintf(det, sizeof det, "swiglu+quant %d of %d differ from its BF16 sums (%d within one FP8 step)", badm2, ncol * I, close2);
            report(t, badm2 <= ncol * I / 1000 && close2 == badm2, det);
        }
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool quick = argc > 1 && strcmp(argv[1], "quick") == 0;
        Dev d;
        if (!d.open()) return 1;
        Rng r(20261219);
        test_fp8_codes(d);
        test_fp4_codes(d);
        test_act_quant(d, r);
        const std::vector<int> cols = quick ? std::vector<int>{1, 5} : std::vector<int>{1, 2, 3, 5, 6, 8, 12, 16};
        // the model's FP8 matrices: wq_a, wq_b, wkv, wo_b, shared w1/w3, shared w2
        test_gemv(d, r, FP8, 1280, 5120, cols, 1, "wq_a");
        test_gemv(d, r, FP8, 32768, 1280, cols, 3, "wq_b");
        test_gemv(d, r, FP8, 512, 5120, cols, 1, "wkv");
        test_gemv(d, r, FP8, 5120, 8192, cols, 3, "wo_b");
        test_gemv(d, r, FP8, 2304, 5120, {1, 16}, 1, "shared w1");
        test_gemv(d, r, FP8, 5120, 2304, cols, 1, "shared w2");
        test_gemv(d, r, FP8, 100, 160, {1, 3, 16}, 1, "ragged (rows % 32 != 0)");
        test_grouped(d, r);
        test_offset8(d, r);
        test_multi(d, r);
        test_gemv(d, r, BF16, 384, 5120, cols, 1, "router gate");
        test_gemv(d, r, BF16, 129280, 5120, {1, 2, 16}, 101, "head");
        test_gemv(d, r, F32, 512, 5120, {1, 4}, 1, "f32");
        test_gemv(d, r, FP4, 5120, 2304, {1, 7}, 1, "expert w2 shape");
        test_gemv(d, r, FP4, 2304, 5120, {1, 16}, 1, "expert w1 shape");
        {
            ExpertSet es = make_experts(d, r, 12);
            test_experts(d, r, es, 1, 6, "decode");
            test_experts(d, r, es, 6, 6, "verify");
            if (!quick) test_experts(d, r, es, 16, 6, "verify");
        }
        {
            ExpertSet es = make_experts(d, r, 7, ExpertLayout::cuda());
            test_experts(d, r, es, 1, 6, "decode, CUDA slot layout");
            test_experts(d, r, es, 4, 6, "verify, CUDA slot layout");
        }
        test_shared(d, r);
        printf("\n%s: %d failed\n", g_fail ? "FAIL" : "OK", g_fail);
        return g_fail ? 1 : 0;
    }
}
