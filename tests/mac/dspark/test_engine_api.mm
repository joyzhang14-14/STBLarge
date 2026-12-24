// The drafter through the engine's interface (stbl/mac/dspark/dspark.h) as engine/step.mm and engine/api.mm call it:
// load from Modules (core's context and reader; DSPARK_SYNTHETIC when the shards are not there), capture on the engine's
// steps at layers 37..39 from Acts::h, forwarded / rollback / round_end around draft_auto, and the state's round trip
// (a draft after restore gives the same drafts and confidences, bit for bit, as before the save).
#import <Foundation/Foundation.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "core/mac_ctx.h"
#include "core/safetensors.h"
#include "dspark/drafter.h"
#include "dspark/dspark.h"
#include "dspark/formats.h"
#include "dspark/st_reader.h"

// dspark.mm's streamed-expert server (DSPARK_STREAM=1) calls the expert store; this test links no store and never streams
#include "experts/experts.h"
namespace stbl::mac::experts {
int resolve(Store *, int, const Route &) { throw std::runtime_error("test: no expert store"); }
bool wait(Store *, int, uint64_t, std::string &, const std::atomic<int64_t> *) { return false; }
void release(Store *, int) {}
id<MTLBuffer> pool(const Store *) { return nil; }
size_t expert_bytes(const Store *, int) { return 0; }
}  // namespace stbl::mac::experts

// the library's embedded Metal table: none in this test (the drafter reads dspark.metal from its path)
struct StblMetalSource {
    const char *name, *text;
};
extern "C" const StblMetalSource stbl_mac_metal_sources[] = {{nullptr, nullptr}};

using namespace stbl::mac;

// the block module is not linked here (Modules::block stays null): its embedding accessor's stand-in
namespace stbl::mac::block {
id<MTLBuffer> embed_buffer(const Block *) { return nil; }
id<MTLBuffer> embed_rows(Block *, const int *, int, size_t *) { return nil; }
}  // namespace stbl::mac::block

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

static void fill_streams(id<MTLBuffer> h, int n, int hc, int dim, uint64_t seed) {
    float *p = (float *)[h contents];
    for (size_t i = 0; i < (size_t)n * hc * dim; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = dspark::bf16r((float)((int)((seed >> 33) % 2001) - 1000) / 400.0f);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        Ctx *ctx = ctx_create();
        // ModelCfg from config.json (the engine's own reader is engine/config.cpp; the fields the drafter reads)
        const dspark::Config dc = dspark::Config::from_json(dir + "/config.json");
        ModelCfg cfg;
        cfg.dir = dir, cfg.vocab = dc.vocab, cfg.dim = dc.dim, cfg.heads = dc.heads, cfg.head_dim = dc.head_dim, cfg.rope_dim = dc.rope;
        cfg.q_rank = dc.q_rank, cfg.o_rank = dc.o_rank, cfg.o_groups = dc.o_groups, cfg.window = dc.window, cfg.inter = dc.inter;
        cfg.eps = dc.eps, cfg.hc_eps = dc.hc_eps, cfg.route_scale = dc.route_scale, cfg.swiglu_limit = dc.swiglu_limit, cfg.rope_theta = dc.rope_theta;
        cfg.hc = dc.hc, cfg.sinkhorn = dc.sinkhorn, cfg.ds_layers = dc.blocks, cfg.ds_block = dc.block, cfg.ds_noise = dc.noise;
        cfg.ds_markov = dc.rank, cfg.ds_experts = dc.experts, cfg.ds_topk = dc.topk, cfg.ds_targets = dc.targets, cfg.max_pos = 4096;
        st::Model ck;
        std::string err;
        ck.open(dir, &err);
        const st::Tensor *probe = ck.find("mtp.2.confidence_head.proj.weight");
        const bool real = probe && ck.readable(*probe) && ck.find("head.weight") && ck.readable(*ck.find("head.weight"));
        if (!real) setenv("DSPARK_SYNTHETIC", "4", 1);
        printf("== the engine's interface (%s weights) ==\n", real ? "real" : "synthetic");
        Modules m;
        m.ctx = ctx, m.ckpt = &ck, m.cfg = &cfg;
        dspark::Dspark *d = dspark::load(m, err);
        if (!d) {
            printf("FAIL load: %s\n", err.c_str());
            return 1;
        }
        printf("loaded: resident %.2f GB, block %d\n", dspark::resident_bytes(d) / 1e9, dspark::block(d));
        CHECK(dspark::block(d) == 5, "block %d", dspark::block(d));
        for (int il = 0; il < 40; il++) CHECK(dspark::is_target(d, il) == (il >= 37 && il <= 39), "is_target %d", il);
        Acts acts;
        acts.h = ctx_alloc(ctx, (size_t)kMaxPos * cfg.hc * cfg.dim * 4);
        uint64_t seed = 1;
        // a forward of n rows at pos: one engine step per target layer (the streams differ by layer)
        auto forward = [&](int pos, int n) {
            for (int il = 37; il <= 39; il++) {
                fill_streams(acts.h, n, cfg.hc, cfg.dim, seed++);
                Step s = step_begin(ctx);
                dspark::capture(d, s, il, acts, n);
                step_run(s);
            }
            dspark::forwarded(d, pos, n);
        };
        // a prompt in forwards of 8 with no draft between (the feature ring keeps them)
        int pos = 0;
        for (; pos < 40; pos += 8) forward(pos, 8);
        // decode rounds: draft_auto, a verify of nv + 1 rows, keep 1 + (nv > 0), round end
        int ids[8], conf_n = 0;
        float conf[8];
        const dspark::Rule rule{0.10, 0.025, 0.02};
        for (int r = 0; r < 6; r++) {
            const int nv = dspark::draft(d, 1000 + r, pos, 0, &rule, ids, conf, err);
            CHECK(nv >= 0 && nv <= 5, "draft_auto: %d %s", nv, err.c_str());
            if (nv < 0) return 1;
            forward(pos, nv + 1);
            const int keep = 1 + (nv > 0);
            dspark::rollback(d, keep);
            dspark::round_end(d, nv, keep - 1);
            pos += keep;
            conf_n += nv;
        }
        printf("6 rounds of draft_auto, %d drafts verified\n", conf_n);
        // a wrong position is refused
        CHECK(dspark::draft(d, 5, pos + 1, 0, nullptr, ids, conf, err) == -1, "a draft at the wrong position");
        // the state's round trip
        std::vector<uint8_t> st(dspark::state_bytes(d, pos));
        CHECK(dspark::save(d, pos, st.data(), st.size(), err), "save: %s", err.c_str());
        int a[8] = {0}, b[8] = {0};
        float ca[8] = {0}, cb[8] = {0};
        CHECK(dspark::draft(d, 777, pos, 0, nullptr, a, ca, err) == 5, "draft: %s", err.c_str());
        dspark::reset(d);
        for (int p = 0; p < 16; p += 8) forward(p, 8);  // something else in between
        CHECK(dspark::draft(d, 777, 16, 0, nullptr, b, cb, err) == 5, "draft: %s", err.c_str());
        CHECK(dspark::restore(d, pos, st.data(), st.size(), err), "restore: %s", err.c_str());
        CHECK(dspark::draft(d, 777, pos, 0, nullptr, b, cb, err) == 5, "draft: %s", err.c_str());
        CHECK(!memcmp(a, b, sizeof a) && !memcmp(ca, cb, sizeof ca), "drafts after restore differ: %d %d %d %d %d / %d %d %d %d %d", a[0], a[1],
              a[2], a[3], a[4], b[0], b[1], b[2], b[3], b[4]);
        printf("drafts: %d %d %d %d %d, confidences %.3f %.3f %.3f %.3f %.3f\n", a[0], a[1], a[2], a[3], a[4], ca[0], ca[1], ca[2], ca[3], ca[4]);
        printf("state: %zu bytes; drafts after restore %s\n", st.size(), memcmp(a, b, sizeof a) ? "DIFFER" : "the same, bit for bit");
        st[0] = 'X';
        CHECK(!dspark::restore(d, pos, st.data(), st.size(), err), "a foreign state accepted");
        uint64_t hits = 1, misses = 1;
        dspark::stats(d, &hits, &misses);
        CHECK(hits == 0 && misses == 0, "stats");
        dspark::close(d);
        ctx_destroy(ctx);
        printf(g_fail ? "test_engine_api: %d FAILED\n" : "test_engine_api: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
