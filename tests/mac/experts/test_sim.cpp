// test_sim: the route-trace simulator's policy and timing on small cases with known answers.
#include "../../../stbl/mac/experts/sim.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

using namespace stbl::mac::experts;
static int fails = 0;
#define CHECK(c)                                                                          \
  do {                                                                                    \
    if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; }    \
  } while (0)

int main() {
  // 1. Save / load round trip.
  SynthParams sp;
  sp.tokens = 50;
  sp.layers = 4;
  Trace t = synth_trace(sp);
  CHECK(t.tokens() == 50);
  for (int i = 0; i < t.tokens(); ++i)
    for (int l = 0; l < t.layers; ++l) {
      std::set<int> s(t.at(i, l), t.at(i, l) + t.topk);
      CHECK((int)s.size() == t.topk);  // no duplicates within a token
    }
  std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test_sim_trace.txt";
  std::string err;
  CHECK(save_trace(path, t, &err));
  Trace u;
  CHECK(load_trace(path, &u, &err));
  CHECK(u.ids == t.ids && u.layers == t.layers && u.topk == t.topk);
  remove(path.c_str());

  // 2. A cache that holds everything misses exactly once per distinct (layer, expert).
  std::set<int> distinct;
  for (int i = 0; i < t.tokens(); ++i)
    for (int l = 0; l < t.layers; ++l)
      for (int k = 0; k < t.topk; ++k) distinct.insert(l * 1000 + t.at(i, l)[k]);
  auto hits = replay_policy(t, 4 * 384, 128, 0.5);
  int misses = 0;
  for (bool h : hits) misses += !h;
  CHECK(misses == (int)distinct.size());
  CHECK(hits.size() == (size_t)t.tokens() * t.layers * t.topk);

  // 3. Cycling through 7 experts on one layer with 6 slots and pure recency (tail of 1): LRU misses every time.
  Trace c;
  c.layers = 1;
  c.topk = 1;
  for (int i = 0; i < 70; ++i) c.ids.push_back(i % 7);
  hits = replay_policy(c, 6, 128, 0.01);
  int m = 0;
  for (bool h : hits) m += !h;
  CHECK(m == 70);
  // An expert routed often, then not for a while: pure recency evicts it, the decayed count over all slots keeps it.
  Trace hot;
  hot.layers = 1;
  hot.topk = 1;
  for (int i = 0; i < 10; ++i) hot.ids.push_back(0);
  for (int e = 1; e <= 6; ++e) hot.ids.push_back(e);
  hot.ids.push_back(0);
  CHECK(!replay_policy(hot, 6, 128, 0.01).back());
  CHECK(replay_policy(hot, 6, 128, 1.0).back());

  // 4. Timing: a trace that always routes the same experts costs no stall after warm-up; tok/s = 1000 / gpu.
  Trace same;
  same.layers = 40;
  for (int i = 0; i < 20; ++i)
    for (int l = 0; l < 40; ++l)
      for (int k = 0; k < 6; ++k) same.ids.push_back(k);
  SimConfig cfg;
  cfg.slots = 240;
  cfg.warm_tokens = 1;
  cfg.gpu_ms_step = 20;
  SsdModel ssd = SsdModel::measured_m5max();
  SimResult r = simulate(same, cfg, ssd);
  CHECK(r.misses_per_token == 0 && r.stall_ms_per_token == 0 && std::fabs(r.tok_s - 50) < 1e-9);
  // Cold: every expert of the first token misses: 240 reads, 6 per layer.
  cfg.warm_tokens = 0;
  r = simulate(same, cfg, ssd);
  CHECK(std::fabs(r.misses_per_token - 240.0 / 20) < 1e-9);
  CHECK(std::fabs(r.stall_ms_per_token - 40 * ssd.read_ms(6, 8) / 20) < 1e-9);

  // 5. Steps of 4 tokens: the union of the 4 tokens' experts is looked up once per layer.
  cfg.step_tokens = 4;
  cfg.accepted = 2;
  r = simulate(same, cfg, ssd);
  CHECK(r.steps == 5 && std::fabs(r.misses_per_token - 240.0 / 20) < 1e-9);
  CHECK(std::fabs(r.gpu_ms_per_token - 20.0 / 2) < 1e-9);  // per produced token: step time / accepted

  // 6. SSD model: never faster than one read alone; more readers never slower.
  CHECK(ssd.read_ms(1, 8) > 0 && ssd.read_ms(10, 8) <= ssd.read_ms(10, 1) && ssd.read_ms(2, 8) >= ssd.read_ms(1, 8));

  // 7. Guesses that start early shorten the wait but not the SSD busy time.
  SimConfig g;
  g.slots = 300;
  g.gpu_ms_step = 20;
  Trace syn = synth_trace(SynthParams{});
  SimResult a = simulate(syn, g, ssd);
  g.guess_cover = 0.5;
  g.guess_lead_ms = 2;
  SimResult b = simulate(syn, g, ssd);
  CHECK(b.stall_ms_per_token < a.stall_ms_per_token && std::fabs(b.io_ms_per_token - a.io_ms_per_token) < 1e-9);
  printf("sim small cache: %s\n", a.str().c_str());
  printf(fails ? "test_sim: FAILED (%d)\n" : "test_sim: OK\n", fails);
  return fails ? 1 : 0;
}
