// The DSpark drafter on Metal against the FP64 CPU reference (ref_dspark.cpp, the official math), on synthetic weights at
// the real shapes and, when the checkpoint's mtp.* shards are complete, on the real weights; then µs per draft.
//   test_drafter [--real DIR] [--bench N] [--skip-synthetic]
#import <Foundation/Foundation.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "../../../stbl/mac/dspark/drafter.h"
#include "../../../stbl/mac/dspark/formats.h"
#include "../../../stbl/mac/dspark/st_reader.h"
#include "ref_dspark.h"

using namespace stbl::mac::dspark;

static int g_fail = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            printf("FAIL %s: ", #cond);          \
            printf(__VA_ARGS__);                 \
            printf("\n");                        \
            g_fail++;                            \
        }                                        \
    } while (0)

struct Err {
    double rel = 0, maxabs = 0;
    size_t over_ulp = 0;  // elements more than one BF16 unit of the reference value apart
};
static Err compare(const std::vector<float> &a, const std::vector<float> &b) {
    Err e;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        const double d = (double)a[i] - b[i];
        num += d * d, den += (double)b[i] * b[i];
        e.maxabs = std::max(e.maxabs, fabs(d));
        const double ulp = std::max(fabs((double)b[i]) * (1.0 / 128), 1e-30);
        e.over_ulp += fabs(d) > ulp * 1.01;
    }
    e.rel = sqrt(num / std::max(den, 1e-300));
    return e;
}
static void show(const char *what, const Err &e, size_t n) {
    printf("  %-22s rel L2 %.2e  max |d| %.2e  >1 BF16 ulp %zu of %zu\n", what, e.rel, e.maxabs, e.over_ulp, n);
}

static std::vector<float> random_features(uint64_t seed, int rows, size_t TD) {
    std::vector<float> v((size_t)rows * TD);
    uint64_t s = seed;
    for (float &x : v) {
        double u = 0;
        for (int k = 0; k < 4; k++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            u += (s >> 11) * (1.0 / 9007199254740992.0);
        }
        x = bf16r((float)((u - 2.0) * 1.7320508));
    }
    return v;
}

// One draft compared with the reference. The GPU sums in FP32 in another order than the FP64 reference, so a value can land
// on the other side of a BF16 or FP8 rounding boundary and move by a BF16 unit (0.4 %) or an FP8 unit (6 to 12 %); every
// FP8-quantized linear turns a 1e-3 input difference into about 1e-2 that way, and the router's top 3 flips on near ties.
// So the bar is the reference's own drift when only its summation order and precision change (FP32, reversed; the plan's
// quality bar), times 3; past a routing near tie (checked to be one) only the drafts up to it are compared. The stage
// tests (stage_tests: equal inputs, a stage at a time) are the tight check of the kernels.
static void check_draft(Drafter &d, const dspark_ref::Ref &ref, const dspark_ref::Ref &ref32, int pos, int token, int n, const char *label) {
    printf("%s: pos %d, token %d, %d drafts\n", label, pos, token, n);
    int ids[kMaxPos];
    float conf[kMaxPos];
    d.draft(token, ids, conf, n);
    const DraftTiming t = d.timing();
    const auto t0 = std::chrono::steady_clock::now();
    const dspark_ref::Out r = ref.draft(pos, token, n), r32 = ref32.draft(pos, token, n);
    printf("  (reference %.1f s; GPU draft %.0f us)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
           t.total_us);
    const Config &c = d.config();
    const size_t used = (size_t)std::min(c.window, pos) * c.head_dim;  // the slots the attention reads
    for (int b = 0; b < c.blocks; b++) {
        std::vector<float> gw = d.window(b), rw = ref.window(b);
        gw.resize(used), rw.resize(used);
        const Err e = compare(gw, rw);
        char w[32];
        snprintf(w, sizeof w, "window %d", b);
        show(w, e, used);
        CHECK(e.rel < 1e-2, "window %d rel %.3e", b, e.rel);
    }
    // the routing of every block. A position whose top-k set differs is a near tie of the router when its K-th and K+1-th
    // keys are closer than 4x the router products' error measured at that block; past the first block with a difference
    // every position differs by O(1) (a block attends to all its positions), so the comparison stops there.
    const std::vector<float> rf = d.debug("ids", (size_t)c.blocks * kMaxPos * c.topk);
    const std::vector<float> gs = d.debug("scores", (size_t)c.blocks * kMaxPos * c.experts);
    const int *gid = (const int *)rf.data();
    int flips = 0;
    for (int b = 0; b < c.blocks && !flips; b++) {
        double sdiff = 0;
        for (int j = 0; j < n; j++)
            for (int e = 0; e < c.experts; e++)
                sdiff = std::max(sdiff, fabs((double)gs[((size_t)b * kMaxPos + j) * c.experts + e] - r.scores[((size_t)b * n + j) * c.experts + e]));
        double min_gap = 1e30;
        for (int j = 0; j < n; j++) {
            std::vector<int> g(gid + ((size_t)b * kMaxPos + j) * c.topk, gid + ((size_t)b * kMaxPos + j + 1) * c.topk);
            std::vector<int> rr(r.route.begin() + ((size_t)b * n + j) * c.topk, r.route.begin() + ((size_t)b * n + j + 1) * c.topk);
            std::sort(g.begin(), g.end()), std::sort(rr.begin(), rr.end());
            const double gap = r.route_gap[(size_t)b * n + j];
            min_gap = std::min(min_gap, gap);
            if (g != rr) {
                printf("  routing differs: block %d position %d, reference gap %.2e, router error %.2e\n", b, j, gap, sdiff);
                CHECK(gap < 4 * sdiff, "routing differs at a gap of %.3e (router error %.3e)", gap, sdiff);
                flips++;
            }
        }
        printf("  block %d: router products max |d| %.2e, smallest top-k gap %.2e%s\n", b, sdiff, min_gap,
               flips ? ": a near tie, later values not compared" : "");
    }
    // the yardstick: the reference against itself summed in FP32 in reverse order (the same math, another order: its FP8 and
    // BF16 rounding boundaries fall elsewhere just as the GPU's do); the GPU may be at most 3x as far from the reference
    const Err sf = compare(r32.features, r.features), sl = compare(r32.logits, r.logits);
    printf("  self-drift (FP32 reversed): features rel %.2e, logits rel %.2e\n", sf.rel, sl.rel);
    const double tol = flips ? 1e30 : 3 * sf.rel + 2e-3, tol_l = flips ? 1e30 : 3 * sl.rel + 2e-3;  // past a near tie: drafts only
    const Err ef = compare(d.last_features(), r.features), eh = compare(d.last_head_input(), r.head_in);
    const Err el = compare(d.exact_logits(n), r.logits);  // the FP8 copy (the screen scores with the MXFP4 copy)
    show("features", ef, r.features.size());
    show("head input", eh, r.head_in.size());
    show("draft logits", el, r.logits.size());
    CHECK(ef.rel < tol, "features rel %.3e", ef.rel);
    CHECK(eh.rel < tol, "head input rel %.3e", eh.rel);
    CHECK(el.rel < tol_l, "logits rel %.3e", el.rel);
    // the drafts: equal, unless the reference's top two are closer than the logits' error allows; the chain stops at the
    // first such draft (the next context differs)
    int same = 0, close = 0;
    for (int k = 0; k < n; k++) {
        const double tol = flips ? 1e30 : 8 * std::max(el.maxabs, sl.maxabs);
        printf("  draft %d: GPU %6d conf %+.4f | ref %6d conf %+.4f margin %.4f\n", k, ids[k], conf[k], r.ids[k], r.conf[k], r.margin[k]);
        if (ids[k] != r.ids[k]) {
            CHECK(r.margin[k] < tol, "draft %d differs with a reference margin %.4f (tolerance %.4f)", k, r.margin[k], tol);
            close++;
            break;
        }
        same++;
        if (!flips)
            CHECK(fabs(conf[k] - r.conf[k]) < 0.02 + 3 * fabs(r32.conf[k] - r.conf[k]), "confidence %d: %.4f vs %.4f (self-drift %.4f)", k, conf[k],
                  r.conf[k], r32.conf[k]);
    }
    printf("  drafts equal %d, stopped at a near tie %d\n", same, close);
}

static void stage_tests(Drafter &d, int P);

static void synthetic_tests() {
    printf("== synthetic weights at the real shapes ==\n");
    {
        Config one;
        one.blocks = 1;
        auto d1 = Drafter::synthetic(1, 4096, one);
        stage_tests(*d1, 20);
        stage_tests(*d1, 140);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto d = Drafter::synthetic(1, 4096);
    printf("built in %.1f s, resident %.2f GB (experts %.2f GB, slot %llu bytes)\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), d->resident_bytes() / 1e9,
           (double)d->expert_slot_bytes() * d->config().experts * d->config().blocks / 1e9, (unsigned long long)d->expert_slot_bytes());
    const Config &c = d->config();
    const size_t TD = (size_t)c.T() * c.dim;
    {
        // a prefill of 140 positions (the ring wraps: its last 128 enter the windows), a draft after it
        dspark_ref::Ref ref(*d), ref32(*d, true);
        const int P = 140;
        std::vector<float> mh = random_features(7, P, TD);
        d->set_features(0, P, mh.data());
        for (int p = P - c.window; p < P; p++) ref.feed(p, mh.data() + (size_t)p * TD), ref32.feed(p, mh.data() + (size_t)p * TD);
        check_draft(*d, ref, ref32, P, 1234, c.block, "prefill 140, draft");
        // a verify of 4 rows at 140 keeping 2: positions 140, 141 enter the windows at the next draft, 142, 143 never
        std::vector<float> mv = random_features(8, 4, TD);
        d->set_features(P, 4, mv.data());
        d->rollback(P + 2);
        ref.feed(P, mv.data()), ref.feed(P + 1, mv.data() + TD), ref32.feed(P, mv.data()), ref32.feed(P + 1, mv.data() + TD);
        check_draft(*d, ref, ref32, P + 2, 99, c.block, "verify 4 keep 2, draft");
    }
    {
        // a short sequence: the window not yet full (nwin = 10), and a block of 7 (STBL_DRAFT_EXT's)
        dspark_ref::Ref ref(*d), ref32(*d, true);
        d->reset();
        const int P = 10;
        std::vector<float> mh = random_features(9, P, TD);
        d->set_features(0, P, mh.data());
        for (int p = 0; p < P; p++) ref.feed(p, mh.data() + (size_t)p * TD), ref32.feed(p, mh.data() + (size_t)p * TD);
        check_draft(*d, ref, ref32, P, 128000, 7, "prefill 10, long block");
    }
    {
        // the Markov bias and its cache: a kept vector is the one computed afresh
        std::vector<float> a = d->markov_bias(4242), b = d->markov_bias(4242);
        CHECK(memcmp(a.data(), b.data(), a.size() * 4) == 0, "cached Markov bias differs");
        const std::vector<float> e = d->markov_embed(4242);
        const Drafter::Tensor mhd = d->tensor("markov.head");
        double maxd = 0;
        for (int t = 0; t < c.vocab; t += 997) {
            double s = 0;
            for (int k = 0; k < c.rank; k++) s += (double)bf16_to_f32(((const uint16_t *)mhd.data)[(size_t)t * c.rank + k]) * e[k];
            maxd = std::max(maxd, fabs(s - a[t]));
        }
        printf("Markov bias vs FP64: max |d| %.2e\n", maxd);
        CHECK(maxd < 1e-4, "Markov bias max |d| %.3e", maxd);
    }
}

// One block, every stage against the reference from the same inputs: P positions of window (P > 128: the ring full), the
// reference given the GPU's window rows (they can differ by an FP8 step where main_proj's FP32 sum lands on the other side of
// a rounding boundary: tested apart, in check_draft). With equal inputs every stage agrees to its summation order: 1e-3.
// The routed experts are checked on the GPU's own routing and FFN input (exactly, up to FP32 summation order).
static void stage_tests(Drafter &d, int P) {
    const Config &c = d.config();
    const size_t TD = (size_t)c.T() * c.dim;
    printf("stages of a 1-block drafter, window of %d positions:\n", std::min(P, c.window));
    dspark_ref::Ref ref(d);
    const int n = 5;
    d.reset();
    std::vector<float> mh = random_features(7 + P, P, TD);
    d.set_features(0, P, mh.data());
    for (int p = std::max(0, P - c.window); p < P; p++) ref.feed(p, mh.data() + (size_t)p * TD);
    int ids[kMaxPos];
    float conf[kMaxPos];
    d.draft(77, ids, conf, n);
    {
        std::vector<float> gw = d.window(0), rw = ref.window(0);
        const size_t used = (size_t)std::min(P, c.window) * c.head_dim;
        gw.resize(used), rw.resize(used);
        const Err e = compare(gw, rw);
        show("window", e, used);
        CHECK(e.rel < 1e-2, "window rel %.3e", e.rel);
    }
    ref.set_window(0, d.window(0));
    ref.draft(P, 77, n, false);
    const size_t qd = (size_t)c.heads * c.head_dim;
    struct S {
        const char *gpu, *ref;
        size_t count;
    } st[] = {{"qr", "qr", (size_t)n * c.q_rank}, {"q", "q", n * qd}, {"kvs", "kvs", (size_t)n * c.head_dim}, {"o", "o", n * qd},
              {"low", "low", (size_t)n * c.o_groups * c.o_rank}, {"scores", "scores", (size_t)n * c.experts}};
    for (const S &x : st) {
        const Err e = compare(d.debug(x.gpu, x.count), ref.dbg[x.ref]);
        show(x.gpu, e, x.count);
        CHECK(e.rel < 1e-3, "stage %s rel %.3e", x.gpu, e.rel);
    }
    // the FFN input differs from the reference's by the attention's last-bit differences, which FP8 quantization of the
    // shared expert's input amplifies (an element on the other side of an FP8 boundary moves by 6 to 12 %): shown, bounded
    for (const S &x : {S{"shout", "shout", (size_t)n * c.dim}, S{"sub", "moe_out", (size_t)n * c.dim}}) {
        const Err e = compare(d.debug(x.gpu, x.count), ref.dbg[x.ref]);
        show(x.gpu, e, x.count);
        CHECK(e.rel < 3e-2, "stage %s rel %.3e", x.gpu, e.rel);
    }
    // the routed experts on the GPU's own routing and quantized FFN input
    const std::vector<float> idf = d.debug("ids", (size_t)n * c.topk), w = d.debug("wts", (size_t)n * c.topk);
    const int *gid = (const int *)idf.data();
    const std::vector<float> x = d.debug("xqm", (size_t)n * c.dim);
    const Drafter::Tensor ex = d.tensor("0.experts");
    const std::vector<float> eo = d.debug("eo", (size_t)n * c.topk * c.dim);
    const Drafter::ExpertOffsets lo = d.expert_offsets();
    for (int p = 0; p < 2; p++) {
        const uint8_t *slot = (const uint8_t *)ex.data + (size_t)gid[p] * ex.cols;
        std::vector<float> mid(c.inter);
        for (int r = 0; r < c.inter; r++) {
            double g = 0, u = 0;
            for (int k = 0; k < c.dim; k++) {
                const uint8_t b1 = slot[lo.w1 + (size_t)r * c.dim / 2 + k / 2], b3 = slot[lo.w3 + (size_t)r * c.dim / 2 + k / 2];
                const int sh = (k & 1) * 4;
                g += e2m1_to_f32((b1 >> sh) & 15) * e8m0_to_f32(slot[lo.w1s + (size_t)r * c.dim / 32 + k / 32]) * x[(size_t)(p / c.topk) * c.dim + k];
                u += e2m1_to_f32((b3 >> sh) & 15) * e8m0_to_f32(slot[lo.w3s + (size_t)r * c.dim / 32 + k / 32]) * x[(size_t)(p / c.topk) * c.dim + k];
            }
            double gv = bf16r((float)g), uv = bf16r((float)u);
            uv = std::min(std::max(uv, (double)-c.swiglu_limit), (double)c.swiglu_limit), gv = std::min(gv, (double)c.swiglu_limit);
            mid[r] = bf16r((float)(w[p] * (gv / (1 + exp(-gv)) * uv)));
        }
        act_quant_fp8(mid.data(), c.inter);
        std::vector<float> out(c.dim);
        for (int r = 0; r < c.dim; r++) {
            double acc = 0;
            for (int k = 0; k < c.inter; k++)
                acc += e2m1_to_f32((slot[lo.w2 + (size_t)r * c.inter / 2 + k / 2] >> ((k & 1) * 4)) & 15) *
                       e8m0_to_f32(slot[lo.w2s + (size_t)r * c.inter / 32 + k / 32]) * mid[k];
            out[r] = bf16r((float)acc);
        }
        // the linear module's routed kernels (its own tests check them bit for bit): here the wiring (slot layout, ids,
        // weights, rows). Their FP32 sums in another order may put a value of mid on the other side of an FP8 boundary
        std::vector<float> ge(eo.begin() + (size_t)p * c.dim, eo.begin() + (size_t)(p + 1) * c.dim);
        const Err ee = compare(ge, out);
        printf("  expert %3d (pair %d): gate, up, SwiGLU, quant, down rel %.2e\n", gid[p], p, ee.rel);
        CHECK(ee.rel < 2e-2, "expert rel %.3e", ee.rel);
    }
}

static void bench(Drafter &d, int iters) {
    const Config &c = d.config();
    const size_t TD = (size_t)c.T() * c.dim;
    d.reset();
    std::vector<float> mh = random_features(11, 128, TD);
    d.set_features(0, 128, mh.data());
    int ids[kMaxPos];
    float conf[kMaxPos];
    d.draft(5, ids, conf);  // warm-up (pipelines, page faults)
    auto run = [&](const char *what, bool rule, bool forced_all) {
        std::vector<double> tot, blk, hd, st, fl;
        int steps = 0, nvs = 0;
        int pos = 128;
        for (int it = 0; it < iters; it++) {
            // a verify of 3 rows kept 2 before each draft: the draft writes 2 window rows first, as in decode
            std::vector<float> mv = random_features(100 + it, 3, TD);
            d.set_features(pos, 3, mv.data());
            pos += 2;
            d.rollback(pos);
            if (rule) {
                const DraftRule r = forced_all ? DraftRule{0.0, 0.0, 0.0} : DraftRule{0.10, 0.025, 0.02};
                nvs += d.draft_auto(1000 + it, ids, conf, r);
                d.round_end(2);
            } else {
                d.draft(1000 + it, ids, conf);
            }
            const DraftTiming &t = d.timing();
            tot.push_back(t.total_us), blk.push_back(t.blocks_us), hd.push_back(t.head_us), st.push_back(t.steps_us);
            steps += t.steps;
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        printf("  %-34s median total %7.0f us: flush + blocks %6.0f, first step (head) %6.0f, all steps %6.0f; %.2f steps, %.2f drafts "
               "a round\n",
               what, med(tot), med(blk), med(hd), med(st), (double)steps / iters, rule ? (double)nvs / iters : (double)c.block);
    };
    printf("timing (%d rounds each; other GPU jobs may be running):\n", iters);
    run("stbl_draft (5 drafts)", false, false);
    {
        // a calibration that prices every draft as right: the rule runs all 5 steps (its slowest round)
        DraftCalib keep = d.calib();
        d.calib().mg_w[0] = 0, d.calib().mg_w[1] = 12, d.calib().mg_w[2] = 0;
        run("stbl_draft_auto, all 5 worth it", true, true);
        d.calib() = keep;
    }
    run("stbl_draft_auto, a=100ms s=25ms", true, false);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string real;
        int iters = 20;
        bool syn = true;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--real") && i + 1 < argc) real = argv[++i];
            else if (!strcmp(argv[i], "--bench") && i + 1 < argc) iters = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--skip-synthetic")) syn = false;
            else if (!strcmp(argv[i], "--profile")) {
                auto d = real.empty() ? Drafter::synthetic(2, 4096) : Drafter::open(real, 4096);
                const Config &c = d->config();
                std::vector<float> mh = random_features(11, 128, (size_t)c.T() * c.dim);
                d->set_features(0, 128, mh.data());
                int ids[kMaxPos];
                float conf[kMaxPos];
                d->draft(5, ids, conf);
                for (auto &p : d->profile(5, 10)) printf("  %-30s %8.1f us\n", p.first.c_str(), p.second);
                return 0;
            }

        }
        try {
            if (syn) {
                synthetic_tests();
                auto d = Drafter::synthetic(2, 4096);
                bench(*d, iters);
            }
            if (!real.empty()) {
                StDir f(real);
                const bool have = f.find("mtp.2.confidence_head.proj.weight") && f.find("mtp.0.main_proj.weight") && f.find("head.weight") &&
                                  f.find("embed.weight") && f.find("mtp.2.ffn.experts.127.w2.weight") && f.find("mtp.0.attn.wq_a.weight");
                if (!have) {
                    printf("== real weights: SKIPPED, the shards holding mtp.* / head.weight are not complete in %s (%zu complete, %zu "
                           "incomplete) ==\n",
                           real.c_str(), f.shards.size(), f.skipped.size());
                } else {
                    printf("== real weights from %s ==\n", real.c_str());
                    auto t0 = std::chrono::steady_clock::now();
                    auto d = Drafter::open(real, 4096);
                    printf("loaded in %.1f s, resident %.2f GB\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                           d->resident_bytes() / 1e9);
                    const Config &c = d->config();
                    const size_t TD = (size_t)c.T() * c.dim;
                    dspark_ref::Ref ref(*d), ref32(*d, true);
                    // target features: random BF16 at the hidden stream's scale (the real ones need the main model: the engine's test)
                    std::vector<float> mh = random_features(21, 40, TD);
                    d->set_features(0, 40, mh.data());
                    for (int p = 0; p < 40; p++) ref.feed(p, mh.data() + (size_t)p * TD), ref32.feed(p, mh.data() + (size_t)p * TD);
                    check_draft(*d, ref, ref32, 40, 671, c.block, "real weights, prefill 40");
                    bench(*d, iters);
                }
            }
        } catch (const std::exception &e) {
            printf("FAIL exception: %s\n", e.what());
            return 1;
        }
        printf(g_fail ? "test_drafter: %d FAILED\n" : "test_drafter: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
