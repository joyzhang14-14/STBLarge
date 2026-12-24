// test_store: the engine-facing store on the real checkpoint: GPU lookup against the device slot table, host resolve /
// wait / release, the bytes in the pool at slot * expert_bytes equal the named tensors, guesses prefetched for the
// next group land and then hit on the GPU, pins hold against eviction, the drafter's groups.
#import <Metal/Metal.h>

#include "experts/experts.h"
#include "experts/layout.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace stbl::mac;
using namespace stbl::mac::experts;
static int fails = 0;
#define CHECK(c)                                                                          \
  do {                                                                                    \
    if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; }    \
  } while (0)

static Route make_route(Ctx* c, int group) {
  Route r;
  r.group = group;
  r.ids = ctx_alloc(c, 4 * kMaxPos * kMaxTopk);
  r.w = ctx_alloc(c, 4 * kMaxPos * kMaxTopk);
  r.hit = ctx_alloc(c, 4 * kMaxPos * kMaxTopk);
  r.slot = ctx_alloc(c, 4 * kMaxPos * kMaxTopk);
  r.miss = ctx_alloc(c, 4 * (1 + kMaxPos * kMaxTopk));
  r.guess = ctx_alloc(c, 4 * (1 + kMaxGuess));
  memset(buf_ptr(r.guess), 0, 4 * (1 + kMaxGuess));
  return r;
}

static void set_ids(const Route& r, const std::vector<std::vector<int>>& pos) {
  int32_t* ids = buf_as<int32_t>(r.ids);
  for (size_t j = 0; j < pos.size(); ++j)
    for (size_t k = 0; k < pos[j].size(); ++k) ids[j * kMaxTopk + k] = pos[j][k];
}

static void gpu_lookup(Ctx* c, Store* x, int n, const Route& r) {
  Step s = step_begin(c);
  lookup(x, s, n, r);
  step_run(s);
}

// The slot's bytes against the six tensors read by name with core's reader.
static bool slot_matches(st::Model& m, Store* x, int slot, int group, int e, int layers) {
  const uint8_t* p = (const uint8_t*)[pool(x) contents] + (size_t)slot * expert_bytes(x, group);
  std::string pre = (group < layers ? "layers." + std::to_string(group) : "mtp." + std::to_string(group - layers)) +
                    ".ffn.experts." + std::to_string(e) + ".";
  const char* names[6] = {"w1.weight", "w2.weight", "w3.weight", "w1.scale", "w2.scale", "w3.scale"};
  const uint64_t off[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                           SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  for (int k = 0; k < 6; ++k) {
    const st::Tensor* t = m.find(pre + names[k]);
    if (!t) return false;
    std::vector<uint8_t> b(t->nbytes);
    if (!m.read(*t, b.data())) return false;
    if (memcmp(b.data(), p + off[k], b.size()) != 0) return false;
  }
  return true;
}

int main() {
  @autoreleasepool {
    std::string dir = std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
    Ctx* c = ctx_create();
    st::Model m;
    std::string err;
    if (!m.open(dir, &err)) {
      printf("test_store: no checkpoint (%s), skipped\n", err.c_str());
      return 0;
    }
    ModelCfg cfg;
    cfg.dir = dir;
    cfg.dim = 5120;
    cfg.inter = 2304;
    cfg.layers = 40;
    cfg.experts = 384;
    cfg.topk = 6;
    cfg.ds_layers = 3;
    cfg.ds_experts = 128;
    cfg.ds_topk = 3;
    setenv("STBL_MAC_LOOKAHEAD", "3", 1);  // this test checks the deeper guesses (the default is 1 since 2026-12-20)
    Store* x = open(c, &m, cfg, -160, err);  // 160 slots, 3 GB
    CHECK(x);
    if (!x) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CHECK(slots(x) == 160 && free_slots(x) == 160 && expert_bytes(x, 0) == kSlotBytes);
    printf("store: experts from %s\n", source(x).c_str());
    const char* pk = getenv("STBL_MAC_EXPERTS_PACK");
    if (pk && strcmp(pk, "0") == 0) CHECK(source(x).rfind("shards", 0) == 0);
    CHECK([pool(x) length] >= 160 * kSlotBytes);

    // Layer 3, two positions (a verify forward): everything misses first.
    Route r3 = make_route(c, 3), r4 = make_route(c, 4);
    set_ids(r3, {{5, 17, 200, 383, 0, 91}, {17, 5, 44, 300, 120, 7}});
    int32_t* g = buf_as<int32_t>(r3.guess);
    g[0] = 3;
    g[1] = 10, g[2] = 11, g[3] = 12;  // guesses for layer 4
    gpu_lookup(c, x, 2, r3);
    int32_t* miss = buf_as<int32_t>(r3.miss);
    int32_t* hit = buf_as<int32_t>(r3.hit);
    CHECK(miss[0] == 10);  // 12 entries, 2 repeated
    CHECK(miss[1] == 5 && miss[2] == 17 && miss[7] == 44);
    for (int i = 0; i < 6; ++i) CHECK(hit[i] == 0 && hit[kMaxTopk + i] == 0);
    int pend = resolve(x, 2, r3);
    CHECK(pend == 10);
    CHECK(wait(x, 3, 10ull * 1000000000, err));
    int32_t* sl = buf_as<int32_t>(r3.slot);
    CHECK(sl[0] == sl[kMaxTopk + 1] && sl[1] == sl[kMaxTopk + 0]);  // 5 and 17 share their slots
    int ok = 0;
    const int ids3[2][6] = {{5, 17, 200, 383, 0, 91}, {17, 5, 44, 300, 120, 7}};
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 6; ++k) ok += slot_matches(m, x, sl[j * kMaxTopk + k], 3, ids3[j][k], 40);
    CHECK(ok == 12);
    release(x, 3);

    // Lookahead (depth 3, set above): the guesses for layers 5 and 6 written into ahead_guess(3, 2) and (3, 3) are read when
    // layer 3 resolves (checked below, after the guesses have landed).
    CHECK(lookahead(x) == 3 && ahead_guess(x, 3, 2) && ahead_guess(x, 3, 3) && !ahead_guess(x, 3, 4) && !ahead_guess(x, 3, 1));
    {
      int32_t* a2 = buf_as<int32_t>(ahead_guess(x, 3, 2));
      int32_t* a3 = buf_as<int32_t>(ahead_guess(x, 3, 3));
      a2[0] = 2, a2[1] = 250, a2[2] = 251;  // layer 5
      a3[0] = 1, a3[1] = 252;               // layer 6
    }

    // The same route again: all hits on the GPU, same slots, nothing to wait for.
    std::vector<int32_t> before(sl, sl + 2 * kMaxTopk);
    gpu_lookup(c, x, 2, r3);
    CHECK(miss[0] == 0);
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 6; ++k) CHECK(hit[j * kMaxTopk + k] == 1 && sl[j * kMaxTopk + k] == before[j * kMaxTopk + k]);
    CHECK(resolve(x, 2, r3) == 0);

    // The lookahead's guesses for layers 5 and 6 landed.
    for (int i = 0; i < 400; ++i) {
      Route r56 = make_route(c, 5);
      set_ids(r56, {{250, 251, 0, 0, 0, 0}});
      gpu_lookup(c, x, 1, r56);
      if (buf_as<int32_t>(r56.hit)[0] && buf_as<int32_t>(r56.hit)[1]) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    {
      Route r5 = make_route(c, 5), r6 = make_route(c, 6);
      set_ids(r5, {{250, 251, 0, 0, 0, 0}});
      set_ids(r6, {{252, 0, 0, 0, 0, 0}});
      gpu_lookup(c, x, 1, r5);
      gpu_lookup(c, x, 1, r6);
      CHECK(buf_as<int32_t>(r5.hit)[0] == 1 && buf_as<int32_t>(r5.hit)[1] == 1 && buf_as<int32_t>(r6.hit)[0] == 1);
      buf_as<int32_t>(ahead_guess(x, 3, 2))[0] = 0;
      buf_as<int32_t>(ahead_guess(x, 3, 3))[0] = 0;
    }

    // The guesses for layer 4 land; layer 4 routing to 10 and 11 hits on the GPU.
    for (int i = 0; i < 400; ++i) {
      gpu_lookup(c, x, 1, [&] { set_ids(r4, {{10, 11, 12, 1, 2, 3}}); return r4; }());
      if (buf_as<int32_t>(r4.hit)[0] && buf_as<int32_t>(r4.hit)[1] && buf_as<int32_t>(r4.hit)[2]) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(buf_as<int32_t>(r4.hit)[0] == 1 && buf_as<int32_t>(r4.hit)[1] == 1 && buf_as<int32_t>(r4.hit)[2] == 1);
    CHECK(buf_as<int32_t>(r4.miss)[0] == 3);
    resolve(x, 1, r4);
    CHECK(wait(x, 4, 0, err));
    for (int k = 0; k < 6; ++k) CHECK(slot_matches(m, x, buf_as<int32_t>(r4.slot)[k], 4, (int[]){10, 11, 12, 1, 2, 3}[k], 40));
    uint64_t pf[4];
    prefetch_stats(x, pf);
    CHECK(pf[0] == 6 && pf[1] == 3);  // 3 for layer 4 (all routed and landed) + 3 lookahead guesses for layers 5, 6
    release(x, 3);

    // Fill the cache past its size with other layers while layer 4 stays pinned: its slots keep their experts.
    std::vector<int32_t> pinned(buf_as<int32_t>(r4.slot), buf_as<int32_t>(r4.slot) + 6);
    for (int layer = 5; layer < 40; ++layer) {
      Route r = make_route(c, layer);
      set_ids(r, {{layer, layer + 1, layer + 2, layer + 3, layer + 4, layer + 5}});
      gpu_lookup(c, x, 1, r);
      resolve(x, 1, r);
      CHECK(wait(x, layer, 0, err));
      release(x, layer);
    }
    for (int k = 0; k < 6; ++k) CHECK(slot_matches(m, x, pinned[k], 4, (int[]){10, 11, 12, 1, 2, 3}[k], 40));
    // Evicted experts are -1 in the slot table. Layer 3's experts 5 and 17 were routed twice (a higher count) and stay;
    // layer 5's, routed once and the oldest such, went (the cache holds 160 of the 226 experts read).
    gpu_lookup(c, x, 2, r3);
    CHECK(buf_as<int32_t>(r3.hit)[0] == 1 && buf_as<int32_t>(r3.hit)[1] == 1);
    Route r5 = make_route(c, 5);
    set_ids(r5, {{5, 6, 7, 8, 9, 10}});
    gpu_lookup(c, x, 1, r5);
    CHECK(buf_as<int32_t>(r5.miss)[0] == 6);
    release(x, 4);

    // The drafter's group 41 (mtp.1), top 3 of 128.
    Route rd = make_route(c, 41);
    set_ids(rd, {{0, 64, 127}});
    gpu_lookup(c, x, 1, rd);
    CHECK(buf_as<int32_t>(rd.miss)[0] == 3);
    resolve(x, 1, rd);
    CHECK(wait(x, 41, 0, err));
    for (int k = 0; k < 3; ++k) CHECK(slot_matches(m, x, buf_as<int32_t>(rd.slot)[k], 41, (int[]){0, 64, 127}[k], 40));
    release(x, 41);

    // keys / warm.
    uint64_t ks[400];
    int nk = keys(x, ks, 400);
    CHECK(nk == 160);
    uint64_t h, mi, bytes, blocking;
    double ws;
    stats(x, &h, &mi);
    io_stats(x, &bytes, &ws, &blocking);
    printf("store: %llu hits %llu misses, %.2f GB read, %.1f ms blocked in %llu waits\n", (unsigned long long)h,
           (unsigned long long)mi, bytes / 1e9, ws * 1e3, (unsigned long long)blocking);
    close(x);

    // warm: a new store reads the saved keys into free slots.
    Store* y = open(c, &m, cfg, -160, err);
    int started = warm(y, ks, 20);
    CHECK(started == 20);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    Route rk = make_route(c, (int)(ks[0] >> 32));
    set_ids(rk, {{(int)(ks[0] & 0xffffffff), 0, 0, 0, 0, 0}});
    gpu_lookup(c, y, 1, rk);
    CHECK(buf_as<int32_t>(rk.hit)[0] == 1);
    close(y);
    ctx_destroy(c);
  }
  printf(fails ? "test_store: FAILED (%d)\n" : "test_store: OK\n", fails);
  return fails ? 1 : 0;
}
