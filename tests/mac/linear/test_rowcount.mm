// tests/mac/linear/test_rowcount.mm: every linear entry point the engine's forward uses gives each column (position) the
// same bits whatever the number of columns of the call. A column's output from a call of n columns (n = 1 .. 8, the
// forward's widest) must equal, bit for bit, its output from a call of that column alone: then a token's values do not
// depend on how many drafts its verify forward carried (docs/mac/linear.md, "Row-count independence").
//
// The sums are compared before any rounding where the entry point allows it (round_bf16 off, the gate/up kernels' debug
// sums), so that a different summation order shows in almost every value, not only where a BF16 rounding flips.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>

#include "harness.h"
#include "ref.h"

using namespace lintest;
using namespace linref;

static int g_fail = 0;
static void report(const std::string &name, bool ok, const std::string &detail) {
    printf("%-70s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_fail++;
    fflush(stdout);
}

static const int kN = 8;  // the forward's widest (engine kMaxPos)

// a random stored matrix (codes and scales of the checkpoint's formats)
static Matrix rand_matrix(Dev &d, Rng &r, Fmt f, int rows, int k) {
    Matrix m;
    m.fmt = f, m.rows = rows, m.k = k;
    const size_t wb = f == Fmt::FP8 ? (size_t)rows * k : f == Fmt::FP4 ? (size_t)rows * k / 2 : f == Fmt::BF16 ? (size_t)rows * k * 2 : (size_t)rows * k * 4;
    const size_t sb = f == Fmt::FP8 ? (size_t)((rows + 31) / 32) * (k / 32) : f == Fmt::FP4 ? (size_t)rows * (k / 32) : 16;
    m.w = d.buf(wb), m.s = d.buf(sb);
    uint8_t *w = d.ptr<uint8_t>(m.w), *s = d.ptr<uint8_t>(m.s);
    const uint64_t seed = r.g();
    pfor(64, [&](int part) {
        Rng rr(seed ^ (uint64_t)(part + 1) * 0x9e3779b97f4a7c15ull);
        if (f == Fmt::FP8) {
            for (size_t i = part; i < wb; i += 64) w[i] = fp8_code(rr);
        } else if (f == Fmt::FP4) {
            for (size_t i = part; i < wb; i += 64) w[i] = (uint8_t)rr.u32();
        } else if (f == Fmt::BF16) {
            for (size_t i = part; i < wb / 2; i += 64) {
                const uint16_t h = (uint16_t)(bits((float)(rr.normal() * 0.02)) >> 16);
                memcpy(w + i * 2, &h, 2);
            }
        } else {
            for (size_t i = part; i < wb / 4; i += 64) {
                const float v = (float)(rr.normal() * 0.02);
                memcpy(w + i * 4, &v, 4);
            }
        }
    });
    for (size_t i = 0; i < sb; i++) s[i] = (uint8_t)(116 + r.u32() % 9);
    return m;
}

// n rows of k random activations (FP8-quantized when q), stride k
static Buf rand_x(Dev &d, Rng &r, int n, int k, bool q) {
    Buf x = d.buf((size_t)n * k * 4);
    float *p = d.ptr<float>(x);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < k; i++) p[(size_t)j * k + i] = (float)(r.normal() * (0.5 + j));
        if (q) act_quant_fp8(p + (size_t)j * k, k);
    }
    return x;
}

static int count_diff(const float *a, const float *b, size_t n) {
    int c = 0;
    for (size_t i = 0; i < n; i++) c += memcmp(a + i, b + i, 4) != 0;
    return c;
}

// gemv / gemv_grouped / gemv_multi: f(e, x, xoff_rows, y, ncol) encodes the call on columns [xoff_rows, + ncol) of x into y
// (rows outputs per column, stride ystride); the n-column call against n one-column calls.
static void check_dense(Dev &d, Rng &r, const std::string &name, int k, int yfloats, bool q,
                        const std::function<void(id<MTLComputeCommandEncoder>, Buf, Buf, int)> &f) {
    Buf x = rand_x(d, r, kN, k, q);
    Buf y1 = d.buf((size_t)kN * yfloats * 4);
    for (int c = 0; c < kN; c++)
        d.run([&](id<MTLComputeCommandEncoder> e) {
            f(e, Buf{x.buf, x.off + (uint64_t)c * k * 4}, Buf{y1.buf, y1.off + (uint64_t)c * yfloats * 4}, 1);
        });
    std::string det;
    bool ok = true;
    for (int n = 2; n <= kN; n++) {
        Buf yn = d.buf((size_t)n * yfloats * 4);
        d.run([&](id<MTLComputeCommandEncoder> e) { f(e, x, yn, n); });
        const int bad = count_diff(d.ptr<float>(y1), d.ptr<float>(yn), (size_t)n * yfloats);
        if (bad) ok = false;
        det += " n" + std::to_string(n) + ":" + std::to_string(bad);
    }
    report(name, ok, "values differing from the 1-column calls," + det);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        Dev d;
        if (!d.open()) return 1;
        Rng r(20261220);
        // dense matrices of the forward: attention (wq_a, wkv, wq_b, wo_a grouped, wo_b, indexer, compressor), the shared
        // expert's w2, the router and the head (BF16), and FP4 at the routed shapes
        struct Shape {
            const char *what;
            Fmt f;
            int rows, k;
        };
        const Shape shapes[] = {
            {"wq_a", Fmt::FP8, 1280, 5120},        {"wkv", Fmt::FP8, 512, 5120},          {"wq_b", Fmt::FP8, 32768, 1280},
            {"indexer wq_b", Fmt::FP8, 4096, 1280}, {"wo_b", Fmt::FP8, 5120, 8192},       {"shared w2", Fmt::FP8, 5120, 2304},
            {"compressor wkv (bf16)", Fmt::BF16, 512, 5120}, {"indexer wk (bf16)", Fmt::BF16, 128, 512},
            {"indexer weights_proj (bf16)", Fmt::BF16, 64, 5120}, {"router (bf16)", Fmt::BF16, 384, 5120},
            {"head (bf16)", Fmt::BF16, 129280, 5120}, {"f32", Fmt::F32, 512, 5120},
            {"fp4 [5120 x 2304]", Fmt::FP4, 5120, 2304}, {"fp4 [2304 x 5120]", Fmt::FP4, 2304, 5120},
        };
        for (const Shape &s : shapes) {
            if (argc > 1 && !strstr(s.what, argv[1])) continue;
            const Matrix m = rand_matrix(d, r, s.f, s.rows, s.k);
            const bool q = s.f == Fmt::FP8 || s.f == Fmt::FP4;
            for (bool round : {false, true}) {
                if (round && s.rows > 40000) continue;
                char nm[128];
                snprintf(nm, sizeof nm, "gemv %s [%d x %d]%s", s.what, s.rows, s.k, round ? " bf16 out" : "");
                check_dense(d, r, nm, s.k, s.rows, q, [&](id<MTLComputeCommandEncoder> e, Buf x, Buf y, int n) {
                    d.lin.gemv(e, m, x, s.k, y, s.rows, n, round);
                });
            }
        }
        // every exact simdgroup-matrix configuration (R row tiles x NSG), 2-8 columns, against decode's one-column call
        if (argc <= 1 || strstr("xmma configs", argv[1])) {
            const Shape sw[] = {{"wq_b", Fmt::FP8, 32768, 1280}, {"ragged", Fmt::FP8, 100, 1280}, {"router (bf16)", Fmt::BF16, 384, 5120},
                                {"f32", Fmt::F32, 136, 5120}, {"fp4 down", Fmt::FP4, 5120, 2304}, {"indexer wk (bf16)", Fmt::BF16, 128, 512}};
            for (const Shape &s : sw) {
                const Matrix m = rand_matrix(d, r, s.f, s.rows, s.k);
                const int g = Linear::decode_g(s.f, s.k);
                for (int R : {1, 2})
                    for (int nsg : {1, 2, 4, 8}) {
                        if ((32 / g) % nsg || nsg > s.k / 32) continue;
                        char nm[128];
                        snprintf(nm, sizeof nm, "xmma configs %s [%d x %d] g%d r%d s%d", s.what, s.rows, s.k, g, R, nsg);
                        check_dense(d, r, nm, s.k, s.rows, s.f != Fmt::BF16 && s.f != Fmt::F32,
                                    [&](id<MTLComputeCommandEncoder> e, Buf x, Buf y, int n) {
                                        d.lin.gemv(e, m, x, s.k, y, s.rows, n, false, n == 1 ? Cfg{} : Cfg{g, R, nsg, 3});
                                    });
                    }
            }
        }
        if (argc <= 1 || strstr("wo_a grouped", argv[1])) {
            const Matrix m = rand_matrix(d, r, Fmt::FP8, 8192, 4096);
            check_dense(d, r, "gemv_grouped wo_a [8 x 1024 x 4096]", 8 * 4096, 8192, true,
                        [&](id<MTLComputeCommandEncoder> e, Buf x, Buf y, int n) {
                            d.lin.gemv_grouped(e, m, 1024, 4096, x, 8 * 4096, y, 8192, n, false);
                        });
        }
        if (argc <= 1 || strstr("gemv_multi", argv[1])) {
            for (Fmt f : {Fmt::FP8, Fmt::BF16}) {
                // two matrices in one buffer (wq_a + wkv; the compressor's wkv + wgate), outputs in one buffer
                const int k = 5120, r0 = f == Fmt::FP8 ? 1280 : 512, r1 = 512;
                const Matrix both = rand_matrix(d, r, f, r0 + r1, k);
                const uint64_t es = f == Fmt::FP8 ? 1 : 2;
                Matrix m[2] = {both, both};
                m[0].rows = r0, m[1].rows = r1;
                m[1].w.off += (uint64_t)r0 * k * es;
                if (f == Fmt::FP8) m[1].s.off += (uint64_t)(r0 / 32) * (k / 32);
                const int yf = 2 * 1280;
                check_dense(d, r, f == Fmt::FP8 ? "gemv_multi wq_a + wkv" : "gemv_multi compressor wkv + wgate (bf16)", k, yf,
                            f == Fmt::FP8, [&](id<MTLComputeCommandEncoder> e, Buf x, Buf y, int n) {
                                const Buf ys[2] = {y, Buf{y.buf, y.off + 1280 * 4}};
                                const int st[2] = {yf, yf};
                                d.lin.gemv_multi(e, m, ys, st, 2, x, k, n, false);
                            });
            }
        }
        if (argc <= 1 || strstr("shared gate+up", argv[1])) {
            // the shared expert as block calls it: w1 and w3 of one buffer, a scratch buffer; mid (and the fused kernel's
            // debug sums) per column
            const int D = 5120, I = 2304;
            const Matrix both = rand_matrix(d, r, Fmt::FP8, 2 * I, D);
            Matrix w1 = both, w3 = both;
            w1.rows = w3.rows = I;
            w3.w.off += (uint64_t)I * D, w3.s.off += (uint64_t)(I / 32) * (D / 32);
            Buf scr = d.buf((size_t)kN * 2 * I * 4);
            check_dense(d, r, "shared_gate_up (mid, as block calls it)", D, I, true,
                        [&](id<MTLComputeCommandEncoder> e, Buf x, Buf y, int n) {
                            d.lin.shared_gate_up(e, w1, w3, x, D, y, I, n, 10.f, {}, {}, scr);
                        });
            Buf mid = d.buf((size_t)kN * I * 4);
            check_dense(d, r, "shared_gate_up (gate / up sums)", D, 2 * I, true,
                        [&](id<MTLComputeCommandEncoder> e, Buf x, Buf gu, int n) {
                            d.lin.shared_gate_up(e, w1, w3, x, D, mid, I, n, 10.f, gu, {}, scr);
                        });
            for (int R : {1, 2})
                for (int ks : {1, 2, 4}) {
                    char nm[96];
                    snprintf(nm, sizeof nm, "xmma configs shared gate/up sums r%d k%d", R, ks);
                    check_dense(d, r, nm, D, 2 * I, true, [&](id<MTLComputeCommandEncoder> e, Buf x, Buf gu, int n) {
                        d.lin.shared_gate_up(e, w1, w3, x, D, mid, I, n, 10.f, gu, n == 1 ? Cfg{} : Cfg{4, R, 8 / R * ks, 3}, scr);
                    });
                }
        }
        if (argc <= 1 || strstr("routed", argv[1])) {
            // the routed experts as the engine calls them (routed_encode, both passes): n positions against each alone.
            // Positions share experts as drafts do, so jobs of 1 to n columns occur.
            const int D = 5120, I = 2304, KT = 8, NS = 10, topk = 6;
            const size_t eb = 18825216;
            const ExpertLayout lay = expert_layout(D, I, eb);
            Buf pool = d.buf(eb * NS);
            {
                uint8_t *p = d.ptr<uint8_t>(pool);
                pfor(NS * 64, [&](int t) {
                    Rng rr(0xabc0000ull + t);
                    const int e = t / 64, part = t % 64;
                    uint8_t *sl = p + eb * e;
                    for (size_t i = part; i < lay.s1; i += 64) sl[i] = (uint8_t)rr.u32();
                    for (size_t i = lay.s1 + part; i < lay.s3 + (size_t)I * D / 32; i += 64) {
                        const bool w2 = i >= lay.s2 && i < lay.s3;
                        const size_t row = (i - (w2 ? lay.s2 : i >= lay.s3 ? lay.s3 : lay.s1)) / ((w2 ? I : D) / 32);
                        sl[i] = (uint8_t)(w2 ? 115 + rr.u32() % 5 : 114 + rr.u32() % 5 + (row % 6 == 0 ? 7 : 0));
                    }
                });
            }
            Buf w = d.buf(kN * KT * 4), hit = d.buf(kN * KT * 4), slot = d.buf(kN * KT * 4), xn = d.buf((size_t)kN * D * 4);
            for (int j = 0; j < kN; j++) {
                std::vector<int> pick;
                while ((int)pick.size() < topk) {
                    const int e = (j % 3 + (int)(r.u32() % 8)) % NS;
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < topk; k++) {
                    d.ptr<float>(w)[j * KT + k] = (float)(0.05 + 0.4 * r.uni());
                    d.ptr<int>(hit)[j * KT + k] = r.uni() < 0.7;
                    d.ptr<int>(slot)[j * KT + k] = (pick[k] * 7) % NS;
                }
                for (int i = 0; i < D; i++) d.ptr<float>(xn)[(size_t)j * D + i] = bf16r((float)r.normal());
            }
            const size_t row = (size_t)KT * D;  // floats of one position's outputs
            Buf out1 = d.buf(kN * row * 4);
            // the one-position calls read position 0's routing and input: run each alone with its rows moved to 0
            Buf w1 = d.buf(KT * 4), h1 = d.buf(KT * 4), s1 = d.buf(KT * 4), x1 = d.buf((size_t)D * 4), o1 = d.buf(row * 4);
            for (int j = 0; j < kN; j++) {
                memcpy(d.ptr<float>(w1), d.ptr<float>(w) + j * KT, KT * 4);
                memcpy(d.ptr<int>(h1), d.ptr<int>(hit) + j * KT, KT * 4);
                memcpy(d.ptr<int>(s1), d.ptr<int>(slot) + j * KT, KT * 4);
                memcpy(d.ptr<float>(x1), d.ptr<float>(xn) + (size_t)j * D, (size_t)D * 4);
                d.run([&](id<MTLComputeCommandEncoder> e) {
                    for (int pass : {0, 1})
                        routed_encode(e, D, I, 10.f, KT, pool.buf, eb, topk, x1.buf, o1.buf, 1, w1.buf, h1.buf, s1.buf, pass);
                });
                memcpy(d.ptr<float>(out1) + j * row, d.ptr<float>(o1), row * 4);
            }
            std::string det;
            bool ok = true;
            for (int n = 2; n <= kN; n++) {
                Buf on = d.buf(kN * row * 4);
                d.run([&](id<MTLComputeCommandEncoder> e) {
                    for (int pass : {0, 1})
                        routed_encode(e, D, I, 10.f, KT, pool.buf, eb, topk, xn.buf, on.buf, n, w.buf, hit.buf, slot.buf, pass);
                });
                int bad = 0;
                for (int j = 0; j < n; j++)
                    bad += count_diff(d.ptr<float>(out1) + j * row, d.ptr<float>(on) + j * row, (size_t)topk * D);
                if (bad) ok = false;
                det += " n" + std::to_string(n) + ":" + std::to_string(bad);
            }
            report("routed_encode (bf16 outputs, both passes)", ok, "values differing from each position alone," + det);
            // the expert kernels' own sums: gate/up debug sums and the down projection unrounded, 1 .. 8 columns of one
            // job (an expert shared by n positions) against 1
            Buf jb = d.buf(sizeof(Job));
            auto job = [&](int n) {
                Job jj;
                jj.woff = jj.soff = 3 * eb;
                jj.ncol = n;
                for (int c = 0; c < n; c++) jj.xrow[c] = c, jj.yrow[c] = c, jj.weight[c] = 0.25f + 0.1f * c;
                memcpy(d.ptr<Job>(jb), &jj, sizeof jj);
            };
            Buf xq = rand_x(d, r, kN, D, true), mid = d.buf((size_t)kN * I * 4);
            {
                Buf g1 = d.buf((size_t)kN * 2 * I * 4), gn = d.buf((size_t)kN * 2 * I * 4), m1 = d.buf((size_t)I * 4);
                for (int c = 0; c < kN; c++) {
                    job(1);
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.expert_gate_up(e, lay, pool, jb, 1, 1, Buf{xq.buf, (uint64_t)c * D * 4}, m1,
                                             10.f, Buf{g1.buf, (uint64_t)c * 2 * I * 4});
                    });
                }
                std::string dt;
                bool okg = true;
                for (int n = 2; n <= kN; n++) {
                    job(n);
                    d.run([&](id<MTLComputeCommandEncoder> e) { d.lin.expert_gate_up(e, lay, pool, jb, 1, n, xq, mid, 10.f, gn); });
                    const int bad = count_diff(d.ptr<float>(g1), d.ptr<float>(gn), (size_t)n * 2 * I);
                    if (bad) okg = false;
                    dt += " n" + std::to_string(n) + ":" + std::to_string(bad);
                }
                report("expert_gate_up fp4 (gate / up sums), one job of n columns", okg, "values differing from 1 column," + dt);
                for (int R : {1, 2})
                    for (int ks : {1, 2, 4}) {
                        std::string dx;
                        bool okx = true;
                        for (int n = 2; n <= kN; n++) {
                            job(n);
                            d.run([&](id<MTLComputeCommandEncoder> e) {
                                d.lin.expert_gate_up(e, lay, pool, jb, 1, n, xq, mid, 10.f, gn, Cfg{1, R, 8 / R * ks, 3});
                            });
                            const int bad = count_diff(d.ptr<float>(g1), d.ptr<float>(gn), (size_t)n * 2 * I);
                            if (bad) okx = false;
                            dx += " n" + std::to_string(n) + ":" + std::to_string(bad);
                        }
                        report("xmma configs expert_gate_up fp4 r" + std::to_string(R) + " k" + std::to_string(ks), okx,
                               "values differing from 1 column," + dx);
                    }
            }
            {
                Buf mq = rand_x(d, r, kN, I, true), y1 = d.buf((size_t)kN * D * 4), yn = d.buf((size_t)kN * D * 4);
                // expert_down reads x row yrow[c] (its pair's mid) and rounds to BF16: use gemv on the slot's w2 instead
                Matrix w2;
                w2.fmt = Fmt::FP4, w2.rows = D, w2.k = I;
                w2.w = Buf{pool.buf, 3 * eb + lay.w2}, w2.s = Buf{pool.buf, 3 * eb + lay.s2};
                for (int c = 0; c < kN; c++)
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.gemv(e, w2, Buf{mq.buf, (uint64_t)c * I * 4}, I, Buf{y1.buf, (uint64_t)c * D * 4}, D, 1, false,
                                   Linear::pick(Fmt::FP4, D, I, 1, 6));
                    });
                std::string dt;
                bool okd = true;
                for (int n = 2; n <= kN; n++) {
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.gemv(e, w2, mq, I, yn, D, n, false, Linear::pick(Fmt::FP4, D, I, n, 6));
                    });
                    const int bad = count_diff(d.ptr<float>(y1), d.ptr<float>(yn), (size_t)n * D);
                    if (bad) okd = false;
                    dt += " n" + std::to_string(n) + ":" + std::to_string(bad);
                }
                report("expert down fp4 [5120 x 2304] (sums, routed's config)", okd, "values differing from 1 column," + dt);
            }
        }
        printf("\n%s: %d failed\n", g_fail ? "FAIL" : "OK", g_fail);
        return g_fail ? 1 : 0;
    }
}
