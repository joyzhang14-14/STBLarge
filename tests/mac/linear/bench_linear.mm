// tests/mac/linear/bench_linear.mm: GPU time per call and weight bytes per second of the linear kernels at the model's
// shapes, against this Mac's peak read bandwidth (measured first). Weights rotate over copies totalling >= 512 MiB so that
// every call reads DRAM (the system level cache holds tens of MB). Each figure: the best of 5 command buffers of `reps`
// serial dispatches (GPU start to end over the reps).
//   bench_linear            the table (docs/mac/linear.md)
//   bench_linear tune       sweep G / RS / NSG per shape and column count, print the best
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <unistd.h>

#include <algorithm>
#include <random>
#include <set>
#include <string>

#include "harness.h"

using namespace lintest;

static double g_peak = 0;

// the GPU's "Device Utilization %" (ioreg), -1 if unknown: other processes' GPU work skews timings
static int gpu_util() {
    FILE *f = popen("ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -o '\"Device Utilization %\"=[0-9]*' | head -1", "r");
    if (!f) return -1;
    char b[128] = {};
    const bool got = fgets(b, sizeof b, f) != nullptr;
    pclose(f);
    const char *e = strchr(b, '=');
    return got && e ? atoi(e + 1) : -1;
}
// waits (up to max_s) until the GPU has been idle (< 5%) for 3 consecutive seconds; returns the last reading
static int wait_idle(int max_s) {
    int quiet = 0, u = -1;
    for (int t = 0; t < max_s && quiet < 3; t++) {
        u = gpu_util();
        quiet = u >= 0 && u < 5 ? quiet + 1 : 0;
        if (quiet < 3) sleep(1);
    }
    return u;
}

static double best_of(Dev &d, int tries, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    double best = 1e30;
    for (int t = 0; t < tries; t++) best = std::min(best, d.run(f));
    return best;
}

static void peak_bw(Dev &d) {
    const uint64_t bytes = 2ull << 30;
    Buf src = d.buf(bytes), sink = d.buf(64);
    memset(d.ptr<uint8_t>(src), 1, bytes);
    printf("peak read bandwidth (2 GiB; A: 4 x 16 B per thread in flight, strided; B: 2 x 64 B contiguous; C: 128 B contiguous):\n");
    for (int v : {0, 1, 2})
        for (int th : {40 * 256, 40 * 1024, 40 * 2048, 40 * 4096, 40 * 8192}) {
            const double t = best_of(d, 5, [&](id<MTLComputeCommandEncoder> e) { d.lin.bw_read(e, src, bytes, sink, th, v); });
            const double gbs = bytes / t / 1e9;
            g_peak = std::max(g_peak, gbs);
            printf("  %c %7d threads: %7.1f GB/s\n", "ABC"[v], th, gbs);
        }
    printf("  peak: %.1f GB/s\n\n", g_peak);
}

// one case: `bytes` of weights per call; enc(e, copy) encodes one call on weight copy `copy`
struct Case {
    std::string name;
    uint64_t bytes;
    int copies;
    std::function<void(id<MTLComputeCommandEncoder>, int, int ncol, Cfg)> enc;
};

static double time_case(Dev &d, Case &c, int ncol, Cfg cfg, int reps) {
    const double t = best_of(d, 5, [&](id<MTLComputeCommandEncoder> e) {
        for (int i = 0; i < reps; i++) c.enc(e, i % c.copies, ncol, cfg);
    });
    return t / reps;
}

// copies of a random FP8 / BF16 / FP4 matrix so that copies * bytes >= 512 MiB
struct Mats {
    std::vector<Matrix> m;
    uint64_t bytes = 0;
};
static Mats make_mats(Dev &d, Fmt f, int rows, int k) {
    Mats o;
    const uint64_t wb = f == Fmt::FP8 ? (uint64_t)rows * k : f == Fmt::FP4 ? (uint64_t)rows * k / 2 : f == Fmt::BF16 ? (uint64_t)rows * k * 2 : (uint64_t)rows * k * 4;
    const uint64_t sb = f == Fmt::FP8 ? (uint64_t)((rows + 31) / 32) * (k / 32) : f == Fmt::FP4 ? (uint64_t)rows * (k / 32) : 0;
    o.bytes = wb + sb;
    const int copies = std::max<int>(2, (int)((1ull << 29) / o.bytes + 1));
    for (int i = 0; i < copies; i++) {
        Matrix m;
        m.fmt = f, m.rows = rows, m.k = k;
        m.w = d.buf(wb);
        m.s = d.buf(std::max<uint64_t>(sb, 16));
        uint32_t *p = d.ptr<uint32_t>(m.w);
        for (uint64_t j = 0; j < wb / 4; j++) p[j] = (uint32_t)(j * 2654435761u) & 0x3e3e3e3eu;  // finite codes
        memset(d.ptr<uint8_t>(m.s), 120, std::max<uint64_t>(sb, 16));
        o.m.push_back(m);
    }
    return o;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool tune = argc > 1 && strcmp(argv[1], "tune") == 0;
        const char *only = argc > 2 ? argv[2] : nullptr;
        Dev d;
        if (!d.open()) return 1;
        printf("device: %s; GPU utilization before: %d%% (waited for idle: %d%%)\n", d.dev.name.UTF8String, gpu_util(),
               wait_idle(300));
        peak_bw(d);
        Buf x = d.buf(16 * 32768 * 4), y = d.buf(16 * 129280 * 4), sink = d.buf(64);
        {
            float *xp = d.ptr<float>(x);
            for (int i = 0; i < 16 * 32768; i++) xp[i] = (float)((i % 13) - 6) * 0.125f;
        }
        std::vector<Case> cases;
        auto dense = [&](const char *name, Fmt f, int rows, int k, bool round) {
            auto *ms = new Mats(make_mats(d, f, rows, k));
            cases.push_back({name, ms->bytes, (int)ms->m.size(), [&d, ms, x, y, k, rows, round](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 d.lin.gemv(e, ms->m[i], x, k, y, rows, nc, round, cfg);
                             }});
        };
        dense("wq_a fp8 [1280 x 5120]", Fmt::FP8, 1280, 5120, true);
        dense("wq_b fp8 [32768 x 1280]", Fmt::FP8, 32768, 1280, true);
        dense("wkv fp8 [512 x 5120]", Fmt::FP8, 512, 5120, true);
        {
            auto *ms = new Mats(make_mats(d, Fmt::FP8, 8192, 4096));
            cases.push_back({"wo_a fp8 grouped [8 x 1024 x 4096]", ms->bytes, (int)ms->m.size(),
                             [&d, ms, x, y](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 d.lin.gemv_grouped(e, ms->m[i], 1024, 4096, x, 8 * 4096, y, 8192, nc, true, cfg);
                             }});
        }
        dense("wo_b fp8 [5120 x 8192]", Fmt::FP8, 5120, 8192, true);
        dense("shared w2 fp8 [5120 x 2304]", Fmt::FP8, 5120, 2304, true);
        {
            auto *m1 = new Mats(make_mats(d, Fmt::FP8, 2304, 5120));
            cases.push_back({"shared gate+up fp8 [2 x 2304 x 5120]", 2 * m1->bytes, (int)m1->m.size() / 2,
                             [&d, m1, x, y](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 d.lin.shared_gate_up(e, m1->m[2 * i], m1->m[2 * i + 1], x, 5120, y, 2304, nc, 10.f, {}, cfg);
                             }});
        }
        {
            // the shared expert's scratch path (gemv_multi + swiglu_quant): w1 and w3 in one buffer
            auto *m13 = new Mats(make_mats(d, Fmt::FP8, 4608, 5120));
            Buf *scr = new Buf(d.buf((size_t)16 * 2 * 2304 * 4));
            cases.push_back({"shared gate+up fp8, scratch path", m13->bytes, (int)m13->m.size(),
                             [&d, m13, x, y, scr](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 Matrix a = m13->m[i], b = a;
                                 a.rows = b.rows = 2304;
                                 b.w.off += (uint64_t)2304 * 5120, b.s.off += (uint64_t)72 * 160;
                                 d.lin.shared_gate_up(e, a, b, x, 5120, y, 2304, nc, 10.f, {}, cfg, *scr);
                             }});
        }
        dense("router bf16 [384 x 5120]", Fmt::BF16, 384, 5120, false);
        dense("head bf16 [129280 x 5120]", Fmt::BF16, 129280, 5120, false);
        dense("compressor wkv bf16 [512 x 5120]", Fmt::BF16, 512, 5120, false);
        dense("indexer wq_b fp8 [4096 x 1280]", Fmt::FP8, 4096, 1280, true);
        {
            // routed experts: 6 experts (jobs) per call, in slots of one buffer of >= 512 MiB
            ExpertLayout lay;
            const int nslot = (int)((1ull << 29) / lay.slot + 11) / 6 * 6;
            Buf slots = d.buf(lay.slot * nslot);
            uint32_t *p = d.ptr<uint32_t>(slots);
            for (uint64_t j = 0; j < lay.slot * nslot / 4; j++) p[j] = (uint32_t)(j * 2654435761u) & 0x77777777u;
            const int sets = nslot / 6;
            auto *jobs = new std::vector<Buf>();
            for (int s = 0; s < sets; s++)
                for (int nc : {1, 2, 3, 4, 6, 8, 12, 16}) {
                    Buf jb = d.buf(6 * sizeof(Job));
                    for (int e = 0; e < 6; e++) {
                        Job &j = d.ptr<Job>(jb)[e];
                        j = Job{};
                        j.woff = j.soff = lay.slot * (s * 6 + e);
                        j.ncol = nc;
                        for (int c = 0; c < nc; c++) j.xrow[c] = c, j.yrow[c] = e * 16 + c, j.weight[c] = 0.3f;
                    }
                    jobs->push_back(jb);
                }
            auto jix = [](int s, int nc) {
                int k = 0;
                for (int c : {1, 2, 3, 4, 6, 8, 12, 16}) {
                    if (c == nc) break;
                    k++;
                }
                return s * 8 + k;
            };
            const uint64_t gu_bytes = 6 * 2 * ((uint64_t)lay.inter * lay.dim / 2 + (uint64_t)lay.inter * lay.dim / 32);
            const uint64_t dn_bytes = 6 * ((uint64_t)lay.inter * lay.dim / 2 + (uint64_t)lay.inter * lay.dim / 32);
            cases.push_back({"experts gate+up fp4 6 x [2 x 2304 x 5120]", gu_bytes, sets,
                             [&d, lay, slots, jobs, jix, x, y](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 d.lin.expert_gate_up(e, lay, slots, (*jobs)[jix(i, Linear::cols_instance(nc) == nc ? nc : Linear::cols_instance(nc))], 6, nc, x, y, 10.f, {}, cfg);
                             }});
            cases.push_back({"experts down fp4 6 x [5120 x 2304]", dn_bytes, sets,
                             [&d, lay, slots, jobs, jix, x, y](id<MTLComputeCommandEncoder> e, int i, int nc, Cfg cfg) {
                                 d.lin.expert_down(e, lay, slots, (*jobs)[jix(i, Linear::cols_instance(nc))], 6, nc, x, y, cfg);
                             }});
        }
        // routed (the engine's call): n positions x top 6 over a pool of >= 512 MiB of slots, both passes (70% hits)
        struct RoutedCase {
            int n, hitpct;
            double bytes;
            Buf w, hit, slot[8];  // slot: 8 rotations of the slot ids (41 apart) so that the reads come from DRAM
            int distinct;
        };
        std::vector<RoutedCase> rcases;
        const size_t reb = 18825216;
        const int rslots = (int)((1ull << 30) / reb + 48);  // 8 rotations of up to ~40 experts: ~1.9 GB
        Buf rpool = d.buf(reb * rslots), rxn = d.buf((size_t)8 * 5120 * 4), rout = d.buf((size_t)8 * 8 * 5120 * 4);
        {
            uint32_t *p = d.ptr<uint32_t>(rpool);
            for (uint64_t j = 0; j < reb * rslots / 4; j++) p[j] = (uint32_t)(j * 2654435761u) & 0x77777777u;
            for (int i = 0; i < 8 * 5120; i++) d.ptr<float>(rxn)[i] = (float)((i % 13) - 6) * 0.125f;
            std::mt19937 g(7);
            for (int hp : {100, 70})
            for (int n : {1, 3, 6, 8}) {
                RoutedCase c;
                c.n = n, c.hitpct = hp;
                c.w = d.buf(64 * 4), c.hit = d.buf(64 * 4);
                for (auto &b : c.slot) b = d.buf(64 * 4);
                std::set<int> uniq;
                // drafts share experts: position j draws from a window of 16 experts around the first's choice
                for (int j = 0; j < n; j++) {
                    std::vector<int> pick;
                    while ((int)pick.size() < 6) {
                        const int e = j == 0 || g() % 3 == 0 ? (int)(g() % 40) : (int)(g() % 16);
                        if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                    }
                    for (int k = 0; k < 6; k++) {
                        d.ptr<float>(c.w)[j * 8 + k] = 0.2f, d.ptr<int>(c.hit)[j * 8 + k] = (int)(g() % 100) < hp;
                        for (int v = 0; v < 8; v++) d.ptr<int>(c.slot[v])[j * 8 + k] = (pick[k] + 41 * v) % rslots;
                        uniq.insert(pick[k] * 2 + (d.ptr<int>(c.hit)[j * 8 + k] ? 0 : 1));
                    }
                }
                c.distinct = (int)uniq.size();  // experts read (per pass)
                c.bytes = (double)c.distinct * 18800640.0;
                rcases.push_back(c);
            }
        }
        auto run_routed = [&](const RoutedCase &c, int reps) {
            return best_of(d, 5, [&](id<MTLComputeCommandEncoder> e) {
                       for (int i = 0; i < reps; i++) {
                           id<MTLBuffer> sl = c.slot[i % 8].buf;
                           stbl::mac::linear::routed_encode(e, 5120, 2304, 10.f, 8, rpool.buf, reb, 6, rxn.buf, rout.buf, c.n,
                                                            c.w.buf, c.hit.buf, sl, 0);
                           stbl::mac::linear::routed_encode(e, 5120, 2304, 10.f, 8, rpool.buf, reb, 6, rxn.buf, rout.buf, c.n,
                                                            c.w.buf, c.hit.buf, sl, 1);
                       }
                   }) / reps;
        };
        const std::vector<int> ncols = {1, 2, 4, 6, 8, 12, 16};  // the table's columns (tbest's order)
        // rounds: the whole table this many times (LIN_BENCH_ROUNDS, default 3), each cell the fastest round: the GPU is
        // shared with other processes whose bursts last seconds
        const int rounds = getenv("LIN_BENCH_ROUNDS") ? std::max(1, atoi(getenv("LIN_BENCH_ROUNDS"))) : 3;
        std::vector<double> rbest(rcases.size(), 1e30);
        std::vector<std::vector<double>> tbest(cases.size(), std::vector<double>(7, 1e30));
        if (!tune)
            for (int round = 0; round < rounds; round++) {
                if (round) wait_idle(60);
                for (size_t i = 0; i < rcases.size(); i++) rbest[i] = std::min(rbest[i], run_routed(rcases[i], 20));
                for (size_t ci = 0; ci < cases.size(); ci++) {
                    if (only && !strstr(cases[ci].name.c_str(), only)) continue;
                    for (int q = 0; q < 7; q++) {
                        const int nc = (int[]){1, 2, 4, 6, 8, 12, 16}[q];
                        const int reps = std::max(4, std::min(60, (int)(4e9 / cases[ci].bytes)));
                        tbest[ci][q] = std::min(tbest[ci][q], time_case(d, cases[ci], nc, {}, reps));
                    }
                }
                fprintf(stderr, "round %d done\n", round + 1);
            }
        if (!tune) {  // the reference bandwidth: the probe's, or a kernel's own stream when that is faster (the head's)
            double best = 0;
            for (size_t ci = 0; ci < cases.size(); ci++)
                for (double t : tbest[ci])
                    if (t < 1e29) best = std::max(best, cases[ci].bytes / t / 1e9);
            printf("reference read bandwidth: %.1f GB/s (probe %.1f, fastest kernel stream %.1f); %d rounds, each cell the fastest\n\n",
                   std::max(g_peak, best), g_peak, best, rounds);
            g_peak = std::max(g_peak, best);
        }
        if (!tune && (!only || strstr("routed", only))) {
            printf("routed (both passes; bytes = distinct experts read x 18.8 MB):\n");
            for (size_t ri = 0; ri < rcases.size(); ri++) {
                auto &c = rcases[ri];
                const double t = rbest[ri];
                printf("  %3d%% hits, %d pos x top6: %2d expert reads  %8.1f us  %6.0f GB/s (%3.0f%% of peak)\n", c.hitpct, c.n,
                       c.distinct, t * 1e6, c.bytes / t / 1e9, 100 * c.bytes / t / 1e9 / g_peak);
            }
            printf("\n");
        }
        if (!tune) {
            printf("%-42s %10s", "kernel (weights + scales per call)", "MB");
            for (int nc : ncols) printf("  %6s n=%-2d", "us", nc);
            printf("\n");
            for (size_t ci = 0; ci < cases.size(); ci++) {
                auto &c = cases[ci];
                if (only && !strstr(c.name.c_str(), only)) continue;
                printf("%-42s %10.2f", c.name.c_str(), c.bytes / 1e6);
                std::string gbs;
                for (int q = 0; q < 7; q++) {
                    const double t = tbest[ci][q];
                    printf("  %9.1f", t * 1e6);
                    char b[32];
                    snprintf(b, sizeof b, "  %8.0f%%", 100 * c.bytes / t / 1e9 / g_peak);
                    gbs += b;
                    fflush(stdout);
                }
                printf("\n%-42s %10s%s\n", "  (% of peak read bandwidth)", "", gbs.c_str());
            }
            return 0;
        }
        // tune: sweep configurations (row-dot G / RS / NSG; simdgroup-matrix RS / NSG)
        for (auto &c : cases) {
            if (only && !strstr(c.name.c_str(), only)) continue;
            const bool gu = c.name.find("gate+up") != std::string::npos;
            const Fmt fmt = c.name.find("fp4") != std::string::npos ? Fmt::FP4 : c.name.find("bf16") != std::string::npos ? Fmt::BF16 : Fmt::FP8;
            // LIN_TUNE_G=g: row-dot candidates of that G only (the row-count-independent kernels keep decode's G);
            // LIN_TUNE_MAXN=n: column counts up to n
            const int only_g = getenv("LIN_TUNE_G") ? atoi(getenv("LIN_TUNE_G")) : 0;
            // LIN_TUNE_R=r: exact simdgroup-matrix candidates of r row tiles only
            const int max_n = getenv("LIN_TUNE_MAXN") ? atoi(getenv("LIN_TUNE_MAXN")) : 16;
            printf("tune %s: row-dot G %s, columns up to %d\n", c.name.c_str(), only_g ? std::to_string(only_g).c_str() : "any", max_n);
            for (int nc : ncols) {
                if (nc > max_n) continue;
                const int reps = std::max(4, std::min(40, (int)(3e9 / c.bytes)));
                std::vector<Cfg> cand;
                for (int g : {1, 2, 4, 8})
                    if (!only_g || g == only_g)
                    for (int rs : {1, 2, 4, 8})
                        for (int nsg : gu ? std::vector<int>{0} : std::vector<int>{1, 2, 4, 8}) {
                            if (gu && 64 / (g * rs) > 32) continue;
                            if (rs * Linear::cols_instance(nc) > 32) continue;
                            cand.push_back({g, rs, nsg, 0});
                        }
                if (nc >= 3 && fmt == Fmt::FP4)
                    for (int bm : {16, 32})
                        for (int n : {4, 8})
                            for (int bk : {64, 128})
                                if (nc <= bm && 64 * bk / 32 % (32 * n) == 0) cand.push_back({bk, bm, n, 2});
                if (nc >= 2 && nc <= kExactCols)  // decode's order on simdgroup matrices
                    for (int r : {1, 2})
                        for (int n : {1, 2, 4, 8}) {
                            if (gu && n > 4) continue;  // KS <= 4
                            if (getenv("LIN_TUNE_R") && atoi(getenv("LIN_TUNE_R")) != r) continue;
                            cand.push_back({only_g ? only_g : 1, r, gu ? 8 / r * n : n, 3});
                        }
                if (nc >= 2)
                    for (int rs : {1, 2, 4})
                        for (int n : {1, 2, 4, 8}) {
                            if (gu && n > 4) continue;
                            cand.push_back({0, rs, gu ? (8 / rs) * n : n, 1});
                        }
                std::vector<std::pair<double, Cfg>> res;
                for (const Cfg &cfg : cand) {
                    std::string err;
                    const char *kind = cfg.mma == 3 ? (gu ? "guxmma" : "xmma") : cfg.mma == 2 ? (gu ? "tcgu" : "tcdn") : cfg.mma ? (gu ? "gumma" : "mma") : (gu ? "gate_up" : "gemv");
                    const bool ok = cfg.mma == 3 ? d.lin.pipeline(kind, fmt, cfg.g, gu ? cfg.nsg * cfg.rs / 8 : cfg.nsg, cfg.rs, &err) != nil
                                                 : d.lin.pipeline(kind, fmt, cfg.g, cfg.rs, cfg.mma == 2 ? cfg.nsg : cfg.mma ? (nc > 8 ? 2 : 1) : Linear::cols_instance(nc), &err) != nil;
                    if (!ok) {
                        fprintf(stderr, "%s\n", err.c_str());
                        continue;
                    }
                    try {
                        res.push_back({time_case(d, c, nc, cfg, reps), cfg});
                    } catch (std::exception &) {
                    }
                }
                std::sort(res.begin(), res.end(), [](auto &a, auto &b) { return a.first < b.first; });
                const double tdef = time_case(d, c, nc, {}, reps);
                printf("%-42s n=%-2d default %7.1f us (%3.0f%%)  best:", c.name.c_str(), nc, tdef * 1e6,
                       100 * c.bytes / tdef / 1e9 / g_peak);
                const size_t show = getenv("LIN_TUNE_SHOW") ? atoi(getenv("LIN_TUNE_SHOW")) : 4;
                for (size_t i = 0; i < std::min<size_t>(show, res.size()); i++) {
                    const Cfg &q = res[i].second;
                    if (q.mma == 3) printf("  xmma g%d r%d s%d %.1f (%3.0f%%)", q.g, q.rs, q.nsg, res[i].first * 1e6, 100 * c.bytes / res[i].first / 1e9 / g_peak);
                    else if (q.mma == 2) printf("  tc m%d s%d k%d %.1f (%3.0f%%)", q.rs, q.nsg, q.g, res[i].first * 1e6, 100 * c.bytes / res[i].first / 1e9 / g_peak);
                    else if (q.mma) printf("  mma r%d s%d %.1f (%3.0f%%)", q.rs, q.nsg, res[i].first * 1e6, 100 * c.bytes / res[i].first / 1e9 / g_peak);
                    else printf("  g%d r%d s%d %.1f (%3.0f%%)", q.g, q.rs, q.nsg, res[i].first * 1e6, 100 * c.bytes / res[i].first / 1e9 / g_peak);
                }
                printf("\n");
                fflush(stdout);
            }
        }
        (void)sink;
        return 0;
    }
}
