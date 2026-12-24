// The engine's interface (engram.h "the engine's interface"; docs/mac/engine.md) on the real checkpoint: open, has,
// begin / rows_ready / apply on acts.h for layers 1 and 14, against the module's Runner; a forward of 20 positions (more
// than one GEMV dispatch) against 20 one-position forwards; rollback; save / reset / restore.
//   test_api MODEL_DIR
#include <stdio.h>
#include <string.h>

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

static const size_t H = (size_t)kHc * kDim;

// one forward through the interface: begin, rows_ready, apply(1), apply(14); h in and out
static std::vector<float> forward(Engram *e, Ctx &c, const std::vector<int> &tok, int pos0, const std::vector<float> &h0) {
    const int n = (int)tok.size();
    Acts a{};
    a.h = ctx_upload(&c, h0.data(), h0.size() * 4);
    begin(e, tok.data(), n, pos0);
    std::string err;
    if (!rows_ready(e, 5000000000ull, err)) CHECK(false, "rows_ready: %s", err.c_str());
    Step s = step_begin(&c);
    apply(e, s, 1, a, n);
    apply(e, s, 14, a, n);
    step_run(s);
    const float *p = (const float *)[a.h contents];
    return std::vector<float>(p, p + h0.size());
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_api MODEL_DIR\n");
        return 2;
    }
    Ctx &c = ctx_default();
    st::Model model;
    std::string err;
    if (!model.open(argv[1], &err)) return fprintf(stderr, "%s\n", err.c_str()), 2;
    ModelCfg cfg;  // the fields open reads (the engine fills them from config.json)
    cfg.dir = argv[1], cfg.layers = 40, cfg.dim = kDim, cfg.hc = kHc, cfg.eps = 1e-20f;
    cfg.engram_layers = {1, 14}, cfg.engram_rows = {384006168, 384016682}, cfg.engram_head_dim = 256;
    Engram *e = open(&c, &model, cfg, 4096, err);
    if (!e) return printf("FAIL open: %s\n", err.c_str()), 1;
    CHECK(has(e, 1) && has(e, 14) && !has(e, 0) && !has(e, 2) && !has(e, 39), "has");
    printf("open: resident %.1f MB\n", resident_bytes(e) / 1e6);

    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int> toks(24);
    for (auto &t : toks) t = (int)(g() % 129280);
    std::vector<std::vector<float>> h0(24, std::vector<float>(H));
    for (auto &v : h0)
        for (auto &x : v) x = bf16_round(nd(g) * 0.1f);

    // 20 one-position forwards (decode)
    std::vector<std::vector<float>> one(20);
    for (int p = 0; p < 20; p++) one[p] = forward(e, c, {toks[p]}, p, h0[p]);
    // the same 20 positions as one forward (rolled back to 0): two GEMV dispatches (16 + 4); bit for bit the same
    {
        std::vector<float> hin;
        for (int p = 0; p < 20; p++) hin.insert(hin.end(), h0[p].begin(), h0[p].end());
        rollback(e, 0);
        const std::vector<float> out = forward(e, c, std::vector<int>(toks.begin(), toks.begin() + 20), 0, hin);
        size_t diff = 0, changed = 0;
        for (int p = 0; p < 20; p++)
            for (size_t i = 0; i < H; i++) {
                diff += out[p * H + i] != one[p][i];
                changed += one[p][i] != h0[p][i];
            }
        CHECK(diff == 0, "a 20-position forward differs from 20 one-position forwards at %zu values", diff);
        CHECK(changed > 20 * H / 2, "Engram changed too little of the stream");
        printf("20 positions in one forward vs 20 one-position forwards: %zu of %zu values differ\n", diff, 20 * H);
    }
    // against the Runner directly (the module's own path, per-layer events), positions 20..23 as a verify of 4
    {
        std::vector<float> hin;
        for (int p = 20; p < 24; p++) hin.insert(hin.end(), h0[p].begin(), h0[p].end());
        const std::vector<float> api = forward(e, c, std::vector<int>(toks.begin() + 20, toks.end()), 20, hin);
        rollback(e, 20);
        Runner *r = runner(e);
        id<MTLBuffer> hb = ctx_upload(&c, hin.data(), hin.size() * 4);
        const int32_t t4[4] = {toks[20], toks[21], toks[22], toks[23]};
        begin(e, t4, 4, 20);  // releases the API's ticket; then use the runner with its own
        const uint64_t t = r->prepare(t4, 20, 4);
        Step s = step_begin(&c);
        r->encode_layer(s, t, 0, hb, 0);
        r->encode_layer(s, t, 1, hb, 0);
        step_run(s);
        r->release(t);
        CHECK(memcmp([hb contents], api.data(), api.size() * 4) == 0, "the interface differs from the Runner");
    }
    // state: save at 22, reset, restore, then position 22 again: the same as straight on
    {
        const size_t sb = state_bytes(e, 22);
        std::vector<uint8_t> st(sb);
        CHECK(save(e, 22, st.data(), sb, err), "save: %s", err.c_str());
        const std::vector<float> a = forward(e, c, {toks[22]}, 22, h0[22]);
        reset(e);
        CHECK(restore(e, 22, st.data(), sb, err), "restore: %s", err.c_str());
        const std::vector<float> b = forward(e, c, {toks[22]}, 22, h0[22]);
        CHECK(a == b, "position 22 after save / reset / restore differs");
        st[9] ^= 0x7f;  // an id out of range
        st[10] = 0x7f;
        CHECK(!restore(e, 22, st.data(), sb, err), "a corrupt state was accepted");
        CHECK(!restore(e, 21, st.data(), sb, err), "a state of another length was accepted");
        printf("state: %zu bytes at 22 positions; save / reset / restore gives the same next position\n", sb);
    }
    close(e);
    printf(fails ? "test_api FAILED\n" : "test_api passed\n");
    return fails ? 1 : 0;
}
