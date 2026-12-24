// The drafter on the real weights against the official implementation's own drafts (the ref module's golden files,
// ~/mk-ref/dsv41-1214: inference/model.py on the CPU, greedy). For each sample: the target's layer-input streams of every
// position (run.npz `streams` 36..38: the outputs of the layers before 37..39) go through the GPU capture into the windows, then at each of the 15 decode
// steps the drafter drafts after the step's greedy token, and its 5 drafts, its routing (mtp_routes) and, where the spec
// call was recorded, its confidences and biased logits are compared with the official ones.
//   test_golden CKPT_DIR GOLDEN_DIR
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../../../stbl/mac/dspark/drafter.h"
#include "../../../stbl/mac/dspark/st_reader.h"
#include "npz.h"

using namespace stbl::mac::dspark;

static int g_fail = 0;
#define CHECK(cond, ...)                \
    do {                                \
        if (!(cond)) {                  \
            printf("FAIL %s: ", #cond); \
            printf(__VA_ARGS__);        \
            printf("\n");               \
            g_fail++;                   \
        }                               \
    } while (0)

static bool exists(const std::string &p) { return access(p.c_str(), R_OK) == 0; }

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string ckpt = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        const std::string gold = argc > 2 ? argv[2] : std::string(getenv("HOME")) + "/mk-ref/dsv41-1214";
        if (!exists(gold + "/en-story/run.npz")) {
            printf("test_golden: SKIPPED (no golden files in %s)\n", gold.c_str());
            return 0;
        }
        std::unique_ptr<Drafter> d;
        id<MTLBuffer> shared_embed = nil;
        try {
            if (getenv("DSPARK_TEST_SHARED_EMBED")) {
                // the main model's embedding table in a buffer of its own, at an offset (as the block module would share it)
                StDir st(ckpt);
                StDirSource src(st);
                SrcTensor t;
                if (!src.find("embed.weight", t)) throw std::runtime_error("no embed.weight");
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                shared_embed = [dev newBufferWithLength:t.nbytes + 16384 options:MTLResourceStorageModeShared];
                src.read(t, 0, t.nbytes, (uint8_t *)[shared_embed contents] + 16384);
                d = Drafter::open(src, Config::from_json(ckpt + "/config.json"), 4096, dev, nil, "", shared_embed, 16384);
                printf("the embedding shared (an external buffer at offset 16384): resident %.2f GB\n", d->resident_bytes() / 1e9);
            } else {
                d = Drafter::open(ckpt, 4096);
            }
        } catch (const std::exception &e) {
            printf("test_golden: SKIPPED (the drafter's shards: %s)\n", e.what());
            return 0;
        }
        const Config &c = d->config();
        id<MTLBuffer> hb = [d->device() newBufferWithLength:(size_t)kMaxPos * c.hc * c.dim * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [d->device() newCommandQueue];
        int total = 0, equal = 0, chains = 0, chain_equal = 0, routes = 0, routes_equal = 0, acc_ours = 0, acc_off = 0;
        double worst_margin = 0;
        std::vector<double> t_total, t_blocks, t_steps, t_gpu, t_enc, t_pg;
        std::vector<int> cands;
        double worst_conf = 0, worst_logit_rel = 0;
        for (const char *sample : {"en-story", "chat", "c-hashtable"}) {
            const std::string dir = gold + "/" + sample;
            if (!exists(dir + "/run.npz")) continue;
            auto run = npz::load(dir + "/run.npz");
            const std::vector<int64_t> prompt = run.at("prompt_ids").i64(), ids = run.at("ids").i64(), drafts = run.at("drafts").i64();
            const std::vector<int64_t> mroutes = run.at("mtp_routes").i64();
            const npz::Array &streams = run.at("streams");  // [positions][40][hc][dim]: each layer's output, the next one's input
            const int P = (int)prompt.size(), S = (int)run.at("drafts").shape[0], L = (int)streams.shape[1];
            const float *st = (const float *)streams.data.data();
            printf("== %s: %d prompt positions, %d decode steps ==\n", sample, P, S);
            d->reset();
            // the target layers' input streams of positions p0 .. p0 + n - 1 through the GPU capture (as the engine does)
            auto capture = [&](int p0, int n) {
                for (int t = 0; t < c.T(); t++) {
                    float *h = (float *)[hb contents];
                    for (int j = 0; j < n; j++)
                        memcpy(h + (size_t)j * c.hc * c.dim, st + (((size_t)(p0 + j) * L) + c.targets[t] - 1) * c.hc * c.dim, (size_t)c.hc * c.dim * 4);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    d->encode_capture(e, t, hb, 0, p0, n);
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                d->forward_done(p0, n);
            };
            for (int p = 0; p < P; p += kMaxPos) capture(p, std::min(kMaxPos, P - p));
            for (int k = 0; k < S; k++) {
                capture(P + k, 1);  // the step's position
                const int token = (int)ids[k + 1];
                int got[kMaxPos];
                float conf[kMaxPos];
                d->draft(token, got, conf, c.block);
                t_total.push_back(d->timing().total_us), t_blocks.push_back(d->timing().blocks_us), t_steps.push_back(d->timing().steps_us);
                for (int x : d->screen_counts()) cands.push_back(x);
                t_gpu.push_back(d->timing().blocks_gpu_us), t_enc.push_back(d->timing().encode_us), t_pg.push_back(d->timing().picks_gpu_us);
                const std::vector<float> t2 = d->last_top2();
                std::string line;
                bool broken = false;
                for (int j = 0; j < c.block; j++) {
                    const int want = (int)drafts[(size_t)k * c.block + j];
                    total++, equal += got[j] == want;
                    if (got[j] != want && !broken) {
                        broken = true;
                        worst_margin = std::max(worst_margin, (double)(t2[2 * j] - t2[2 * j + 1]));
                        char b[96];
                        snprintf(b, sizeof b, " first differs at %d (%d vs %d, our margin %.3f)", j, got[j], want, t2[2 * j] - t2[2 * j + 1]);
                        line = b;
                    }
                }
                chains++, chain_equal += !broken;
                // accepted against the true greedy continuation (ids[k + 2 ..]), ours and the official drafts'
                for (int j = 0, a1 = 1, a2 = 1; j < c.block && k + 2 + j < (int)ids.size(); j++) {
                    a1 = a1 && got[j] == (int)ids[k + 2 + j], a2 = a2 && drafts[(size_t)k * c.block + j] == ids[k + 2 + j];
                    acc_ours += a1, acc_off += a2;
                }
                // the drafter's routing: block b, position j, the set of 3 experts
                const std::vector<float> rf = d->debug("ids", (size_t)c.blocks * kMaxPos * c.topk);
                const int *gid = (const int *)rf.data();
                int r_eq = 0;
                for (int b = 0; b < c.blocks; b++)
                    for (int j = 0; j < c.block; j++) {
                        std::vector<int> g(gid + ((size_t)b * kMaxPos + j) * c.topk, gid + ((size_t)b * kMaxPos + j + 1) * c.topk), w;
                        for (int r = 0; r < c.topk; r++) w.push_back((int)mroutes[(((size_t)k * c.blocks + b) * c.block + j) * c.topk + r]);
                        std::sort(g.begin(), g.end()), std::sort(w.begin(), w.end());
                        routes++, routes_equal += g == w, r_eq += g == w;
                    }
                printf("  step %2d: token %6d drafts %6d %6d %6d %6d %6d | official %6lld %6lld %6lld %6lld %6lld | routes %2d/15%s\n", k, token,
                       got[0], got[1], got[2], got[3], got[4], drafts[k * 5], drafts[k * 5 + 1], drafts[k * 5 + 2], drafts[k * 5 + 3],
                       drafts[k * 5 + 4], r_eq, line.c_str());
                // the recorded spec calls (call 2k + 3): confidences and the biased logits
                char nm[64];
                snprintf(nm, sizeof nm, "/call%03d-spec.npz", 2 * k + 3);
                if (exists(dir + nm)) {
                    auto sp = npz::load(dir + nm);
                    const std::vector<float> oc = sp.at("dspark.confidence").f32(), ol = sp.at("dspark.logits").f32();
                    const std::vector<int64_t> oid = sp.at("dspark.output_ids").i64();
                    const std::vector<float> lg = d->exact_logits(c.block);  // the FP8 copy's (the screen's A is an estimate)
                    double cmax = 0, num = 0, den = 0;
                    int prev = token;
                    for (int j = 0; j < c.block; j++) {
                        // our row j with the bias of the official context (the official drafts' previous token)
                        if (j > 0) prev = (int)oid[j];
                        const std::vector<float> bias = d->markov_bias(prev);
                        for (int v = 0; v < c.vocab; v++) {
                            const double dd = (double)lg[(size_t)j * c.vocab + v] + bias[v] - ol[(size_t)j * c.vocab + v];
                            num += dd * dd, den += (double)ol[(size_t)j * c.vocab + v] * ol[(size_t)j * c.vocab + v];
                        }
                        if (j == 0 || got[j - 1] == (int)oid[j]) cmax = std::max(cmax, (double)fabs(conf[j] - oc[j]));
                    }
                    const double lrel = sqrt(num / den);
                    worst_conf = std::max(worst_conf, cmax), worst_logit_rel = std::max(worst_logit_rel, lrel);
                    printf("           confidences %+.3f %+.3f %+.3f %+.3f %+.3f | official %+.3f %+.3f %+.3f %+.3f %+.3f; biased logits rel L2 "
                           "%.3e (our head: the FP8 copy)\n",
                           conf[0], conf[1], conf[2], conf[3], conf[4], oc[0], oc[1], oc[2], oc[3], oc[4], lrel);
                }
            }
        }
        printf("drafts equal %d of %d (%.1f %%), whole blocks equal %d of %d, every first difference at our margin <= %.3f; routing sets "
               "equal %d of %d (%.1f %%); confidence max |d| %.3f; biased logits rel L2 at most %.3e\n",
               equal, total, 100.0 * equal / std::max(total, 1), chain_equal, chains, worst_margin, routes_equal, routes,
               100.0 * routes_equal / std::max(routes, 1), worst_conf, worst_logit_rel);
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        if (!cands.empty()) {
            std::sort(cands.begin(), cands.end());
            printf("the draft head's MXFP4 screen: candidates a pick median %d, p90 %d, max %d (of %d rows)\n", cands[cands.size() / 2],
                   cands[cands.size() * 9 / 10], cands.back(), c.vocab);
        }
        printf("the first draft after load: %.0f us\n", t_total.empty() ? 0.0 : t_total[0]);
        printf("stbl_draft on the real features: median %.0f us (flush + blocks %.0f: GPU %.0f, encoding %.0f; head and 5 picks %.0f: GPU %.0f) "
               "over %zu drafts\n",
               med(t_total), med(t_blocks), med(t_gpu), med(t_enc), med(t_steps), med(t_pg), t_total.size());
        printf("drafts right against the true continuation (all 5 verified): ours %d, the official drafts' %d, over %d rounds\n", acc_ours, acc_off,
               chains);
        // The official drafts come from the BF16 head in FP32 and a CPU summation order; ours from the CUDA engine's FP8 copy
        // of the head and the GPU's order: near ties may go the other way, after which a chain follows its own context.
        // Measured (2026-12-19): 90.2 % equal, first differences at margins <= 0.28, routing 98.8 %, confidences 0.127,
        // logits 3.6e-2. The bars: a near tie only (margin < 0.5 logit), most drafts equal, the routing a near-tie matter.
        CHECK(equal >= 0.85 * total, "only %d of %d drafts equal", equal, total);
        CHECK(worst_margin < 0.5, "a draft differs at a margin of %.3f: not a near tie", worst_margin);
        CHECK(routes_equal >= 0.97 * routes, "only %d of %d routing sets equal", routes_equal, routes);
        CHECK(worst_conf < 0.25, "confidence differs by %.3f", worst_conf);
        CHECK(worst_logit_rel < 0.06, "biased logits rel %.3e", worst_logit_rel);
        printf(g_fail ? "test_golden: %d FAILED\n" : "test_golden: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
