#include <climits>
#include "sim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

namespace stbl::mac::experts {

bool load_trace(const std::string& path, Trace* t, std::string* err) {
  std::ifstream f(path);
  if (!f) { *err = "cannot open " + path; return false; }
  std::string tag;
  f >> tag >> t->layers >> t->experts >> t->topk;
  if (tag != "routes" || t->layers <= 0 || t->topk <= 0) { *err = "bad trace header"; return false; }
  t->ids.clear();
  long tok, layer, expect = 0;
  while (f >> tok >> layer) {
    if (tok * t->layers + layer != expect) { *err = "trace lines out of order at token " + std::to_string(tok); return false; }
    for (int k = 0; k < t->topk; ++k) {
      int e;
      f >> e;
      if (e < 0 || e >= t->experts) { *err = "expert id out of range"; return false; }
      t->ids.push_back((uint16_t)e);
    }
    ++expect;
  }
  t->ids.resize((size_t)t->tokens() * t->layers * t->topk);
  return true;
}

bool save_trace(const std::string& path, const Trace& t, std::string* err) {
  FILE* f = fopen(path.c_str(), "w");
  if (!f) { *err = "cannot write " + path; return false; }
  fprintf(f, "routes %d %d %d\n", t.layers, t.experts, t.topk);
  for (int i = 0; i < t.tokens(); ++i)
    for (int l = 0; l < t.layers; ++l) {
      fprintf(f, "%d %d", i, l);
      for (int k = 0; k < t.topk; ++k) fprintf(f, " %d", t.at(i, l)[k]);
      fputc('\n', f);
    }
  fclose(f);
  return true;
}

Trace synth_trace(const SynthParams& p) {
  Trace t;
  t.layers = p.layers;
  t.experts = p.experts;
  t.topk = p.topk;
  t.ids.resize((size_t)p.tokens * p.layers * p.topk);
  std::mt19937_64 rng(p.seed);
  std::vector<double> w(p.experts);
  for (int i = 0; i < p.experts; ++i) w[i] = 1.0 / std::pow(i + 1.0, p.zipf);
  std::discrete_distribution<int> pop(w.begin(), w.end());
  std::vector<std::vector<int>> order(p.layers, std::vector<int>(p.experts));
  for (auto& o : order) {
    for (int i = 0; i < p.experts; ++i) o[i] = i;
    std::shuffle(o.begin(), o.end(), rng);
  }
  std::uniform_real_distribution<double> u(0, 1);
  for (int tok = 0; tok < p.tokens; ++tok) {
    if (p.drift_every > 0 && tok > 0 && tok % p.drift_every == 0)
      for (auto& o : order)
        for (int j = 0; j < p.experts / 8; ++j) std::swap(o[rng() % p.experts], o[rng() % p.experts]);
    for (int l = 0; l < p.layers; ++l) {
      uint16_t* out = &t.ids[((size_t)tok * p.layers + l) * p.topk];
      int lo = std::max(0, tok - p.window);
      for (int k = 0; k < p.topk; ++k) {
        int e;
        for (int tries = 0;; ++tries) {
          if (tok > lo && u(rng) < p.reuse) {
            int src = lo + (int)(rng() % (tok - lo));
            e = t.ids[((size_t)src * p.layers + l) * p.topk + rng() % p.topk];
          } else {
            e = order[l][pop(rng)];
          }
          bool dup = false;
          for (int j = 0; j < k; ++j) dup = dup || out[j] == e;
          if (!dup || tries > 100) break;
        }
        out[k] = (uint16_t)e;
      }
    }
  }
  return t;
}

double SsdModel::read_ms(int n, int readers) const {
  if (n <= 0) return 0;
  int c = std::min(n, readers);
  double g = gbps[std::min<size_t>(c, gbps.size()) - 1];
  // n reads at aggregate rate g; never faster than one read alone.
  double one = expert_bytes / (gbps[0] * 1e9) * 1e3;
  return std::max(one, n * expert_bytes / (g * 1e9) * 1e3);
}

SsdModel SsdModel::measured_m5max() {
  // The cache's own miss latency on this Mac, reading the packed copy (pack.h; one aligned F_NOCACHE read per expert,
  // 4 readers x 4 MiB pieces), from `cache_replay --packed --latency`: n experts missing at once took 1.95 ms (n = 1),
  // 3.3 ms (2), 4.4 ms (3), 5.7 ms (4), 8.5 ms (6), 16.8 ms (12), i.e. 13.2 GB/s from 3 on. docs/mac/experts.md.
  SsdModel m;
  m.gbps = {9.64, 11.4, 13.0, 13.2};
  return m;
}

SsdModel SsdModel::measured_m5max_shards() {
  // The same reading the shards (two misaligned extents: aligned cover + move): 3.12 ms (1), 4.86 ms (2), 4.26 ms
  // (3), 5.7 ms (4), 8.3 ms (6), 15.7 ms (12); ~26% of the shards' pages were in the buffer cache during it.
  SsdModel m;
  m.gbps = {6.03, 7.74, 13.2, 13.2};
  return m;
}

std::string SimResult::str() const {
  char b[512];
  snprintf(b, sizeof b,
           "tokens %d steps %d | misses/token %.2f hit %.2f%% read %.3f GB/token | io %.2f ms stall %.2f ms "
           "gpu %.2f ms per token | %.2f tok/s (io-bound ceiling %.2f)",
           tokens, steps, misses_per_token, hit_rate * 100, gb_per_token, io_ms_per_token, stall_ms_per_token,
           gpu_ms_per_token, tok_s, tok_s_io_bound);
  return b;
}

namespace {

// Mirror of ExpertCache's policy without I/O (no prefetch): see ExpertCache::acquire and take_slot_locked.
struct Policy {
  int n_slots;
  double half_life, tail_frac;
  int experts;
  std::vector<int> where, key;
  std::vector<uint64_t> last_use;
  std::vector<int> pins;
  std::vector<double> heat;
  int next_unused = 0;
  uint64_t tick = 0;
  int64_t position = 0, pos0 = 0;
  // oracle (simulate_log): uses[k] = the record indices where key k is acquired, ascending; now = the current record
  const std::vector<std::vector<int64_t>>* uses = nullptr;
  int64_t now = 0, horizon = 0;  // protect keys used within `horizon` records after now
  bool belady = false;
  int64_t next_use(int k) const {
    const auto& u = (*uses)[k];
    auto it = std::upper_bound(u.begin(), u.end(), now);
    return it == u.end() ? INT64_MAX : *it;
  }

  Policy(int slots, int layers, int ex, double hl, double tf)
      : n_slots(slots), half_life(hl), tail_frac(tf), experts(ex), where((size_t)layers * ex, -1), key(slots, -1),
        last_use(slots, 0), pins(slots, 0), heat(where.size(), 0) {}

  void note(int k) {
    double x = (double)(position - pos0) / half_life;
    if (x > 600) {
      double f = std::exp(-x);
      for (auto& h : heat) h *= f;
      pos0 = position;
      x = 0;
    }
    heat[k] += std::exp(x);
  }
  int take() {
    if (next_unused < n_slots) return next_unused++;
    std::vector<std::pair<uint64_t, int>> ev;
    ev.reserve(n_slots);
    for (int s = 0; s < n_slots; ++s)
      if (pins[s] == 0) ev.push_back({last_use[s], s});
    if (ev.empty()) return -1;
    if (uses && belady) {  // the furthest next use
      int best = -1;
      int64_t far = -1;
      for (auto& e : ev) {
        int s = e.second;
        int64_t nu = key[s] >= 0 ? next_use(key[s]) : INT64_MAX;
        if (nu > far) far = nu, best = s;
      }
      if (key[best] >= 0) where[key[best]] = -1;
      key[best] = -1;
      return best;
    }
    if (uses && horizon > 0) {  // drop the candidates the coming records use (all of them: keep the list)
      std::vector<std::pair<uint64_t, int>> keep;
      for (auto& e : ev)
        if (key[e.second] < 0 || next_use(key[e.second]) > now + horizon) keep.push_back(e);
      if (!keep.empty()) ev.swap(keep);
    }
    size_t tail = std::max<size_t>(1, (size_t)(tail_frac * ev.size()));
    if (tail < ev.size()) std::nth_element(ev.begin(), ev.begin() + tail, ev.end());
    int best = -1;
    double best_h = 0;
    for (size_t i = 0; i < std::min(tail, ev.size()); ++i) {
      int s = ev[i].second;
      double h = key[s] >= 0 ? heat[key[s]] : -1;
      if (best < 0 || h < best_h || (h == best_h && last_use[s] < last_use[best])) {
        best = s;
        best_h = h;
      }
    }
    if (key[best] >= 0) where[key[best]] = -1;
    key[best] = -1;
    return best;
  }
  // One acquire of `ids` (duplicates skipped); appends hit flags; returns misses.
  int acquire(int layer, const std::vector<int>& ids, std::vector<bool>* hits) {
    ++tick;
    std::vector<int> pinned;
    int misses = 0;
    // as ExpertCache::acquire: the lease's present experts are pinned before any miss evicts
    for (int e : ids) {
      const int s0 = where[layer * experts + e];
      if (s0 >= 0) pins[s0]++, pinned.push_back(s0);
    }
    for (size_t i = 0; i < ids.size(); ++i) {
      bool dup = false;
      for (size_t j = 0; j < i; ++j) dup = dup || ids[j] == ids[i];
      if (dup) continue;
      int k = layer * experts + ids[i];
      note(k);
      int s = where[k];
      if (hits) hits->push_back(s >= 0);
      if (s < 0) {
        ++misses;
        s = take();
        if (s < 0) break;  // cannot happen with slots >= ids
        key[s] = k;
        where[k] = s;
      }
      pins[s]++;
      last_use[s] = tick;
      pinned.push_back(s);
    }
    for (int s : pinned) pins[s]--;
    return misses;
  }
};

}  // namespace

bool load_route_log(const std::string& path, RouteLog* log, std::string* err) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) { *err = "cannot open " + path; return false; }
  int ver = 0;
  if (fscanf(f, "routelog %d %d %d %d %d", &ver, &log->layers, &log->experts, &log->topk, &log->groups) != 5 || ver != 1) {
    fclose(f);
    *err = "not a route log: " + path;
    return false;
  }
  log->recs.clear();
  long long fwd;
  int g, n;
  while (fscanf(f, "%lld %d %d", &fwd, &g, &n) == 3) {
    RouteLog::Rec r{fwd, g, n, {}};
    int tk = g < log->layers ? log->topk : 3;
    // the drafter's top-k is not in the header: count the ids on the line
    std::vector<uint16_t> ids;
    int c, v = 0;
    bool in = false;
    while ((c = fgetc(f)) != EOF && c != '\n') {
      if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = true; }
      else if (in) { ids.push_back((uint16_t)v); v = 0; in = false; }
    }
    if (in) ids.push_back((uint16_t)v);
    (void)tk;
    r.ids = std::move(ids);
    log->recs.push_back(std::move(r));
  }
  fclose(f);
  return true;
}

Trace log_to_trace(const RouteLog& log) {
  Trace t;
  t.layers = log.layers;
  t.experts = log.experts;
  t.topk = log.topk;
  // Group records by forward; each forward's main layers in order.
  size_t i = 0;
  while (i < log.recs.size()) {
    int64_t fwd = log.recs[i].fwd;
    std::vector<const RouteLog::Rec*> L(log.layers, nullptr);
    size_t j = i;
    for (; j < log.recs.size() && log.recs[j].fwd == fwd; ++j)
      if (log.recs[j].group < log.layers) L[log.recs[j].group] = &log.recs[j];
    bool full = true;
    for (auto* r : L) full = full && r;
    if (full) {
      int n = L[0]->n;
      for (int p = 0; p < n; ++p)
        for (int l = 0; l < log.layers; ++l)
          for (int k = 0; k < log.topk; ++k) t.ids.push_back(L[l]->ids[(size_t)p * log.topk + k]);
    }
    i = j;
  }
  return t;
}

std::vector<bool> replay_policy(const Trace& tr, int slots, double half_life, double tail_frac, int step_tokens) {
  Policy p(slots, tr.layers, tr.experts, half_life, tail_frac);
  std::vector<bool> hits;
  for (int t0 = 0; t0 + step_tokens <= tr.tokens(); t0 += step_tokens) {
    p.position = t0;
    for (int l = 0; l < tr.layers; ++l) {
      std::vector<int> ids;
      for (int t = t0; t < t0 + step_tokens; ++t)
        for (int k = 0; k < tr.topk; ++k) ids.push_back(tr.at(t, l)[k]);
      p.acquire(l, ids, &hits);
    }
  }
  return hits;
}

SimResult simulate_log(const RouteLog& log, const SimConfig& cfg, const SsdModel& ssd, int64_t warm_positions,
                       double tokens, double gpu_ms_token) {
  Policy p(cfg.slots, log.groups, 384, cfg.half_life, cfg.tail_frac);
  std::vector<std::vector<int64_t>> uses;
  if (cfg.oracle_fwd > 0 || cfg.belady) {
    uses.resize((size_t)log.groups * 384);
    int64_t fwds = 0, last = -1;
    for (size_t i = 0; i < log.recs.size(); ++i) {
      const auto& rc = log.recs[i];
      if (rc.fwd != last) last = rc.fwd, ++fwds;
      for (uint16_t e : rc.ids) {
        auto& u = uses[(size_t)rc.group * 384 + e];
        if (u.empty() || u.back() != (int64_t)i) u.push_back((int64_t)i);
      }
    }
    p.uses = &uses;
    p.belady = cfg.belady;
    p.horizon = (int64_t)std::llround((double)cfg.oracle_fwd * log.recs.size() / std::max<int64_t>(1, fwds));
  }
  SimResult r;
  double lookups = 0, misses = 0, io_ms = 0, stall_ms = 0;
  int64_t pos = 0, counted_pos = 0;
  int64_t last_fwd = -1;
  bool count = false;
  int64_t rec_i = -1;
  for (auto& rec : log.recs) {
    p.now = ++rec_i;
    if (rec.group == 0 && rec.fwd != last_fwd) {
      last_fwd = rec.fwd;
      p.position = pos;
      count = pos >= warm_positions;
      pos += rec.n;
      if (count) {
        counted_pos += rec.n;
        ++r.steps;
      }
    }
    std::vector<int> ids(rec.ids.begin(), rec.ids.end());
    std::vector<bool> h;
    int m = p.acquire(rec.group, ids, &h);
    if (!count) continue;
    lookups += h.size();
    misses += m;
    double extra = cfg.guess_waste * m;
    io_ms += ssd.read_ms((int)std::lround(m + extra), cfg.readers);
    int unguessed = (int)std::lround(m * (1 - cfg.guess_cover));
    double wait = m ? std::max(ssd.read_ms(unguessed, cfg.readers), ssd.read_ms(m, cfg.readers) - cfg.guess_lead_ms) : 0;
    stall_ms += std::max(0.0, wait);
  }
  r.tokens = (int)counted_pos;
  double per_tok = tokens > 0 ? tokens : (double)counted_pos;
  if (per_tok <= 0) return r;
  r.lookups = lookups;
  r.misses = misses;
  r.misses_per_token = misses / per_tok;
  r.hit_rate = lookups ? 1 - misses / lookups : 0;
  r.gb_per_token = misses * (1 + cfg.guess_waste) * ssd.expert_bytes / 1e9 / per_tok;
  r.io_ms_per_token = io_ms / per_tok;
  r.stall_ms_per_token = stall_ms / per_tok;
  r.gpu_ms_per_token = gpu_ms_token;
  r.tok_s = 1000 / (gpu_ms_token + r.stall_ms_per_token);
  r.tok_s_io_bound = 1000 / std::max(r.io_ms_per_token, gpu_ms_token);
  return r;
}

SimResult simulate(const Trace& tr, const SimConfig& cfg, const SsdModel& ssd) {
  Policy p(cfg.slots, tr.layers, tr.experts, cfg.half_life, cfg.tail_frac);
  SimResult r;
  double lookups = 0, misses = 0, io_ms = 0, stall_ms = 0, gpu_ms = 0, exp_bytes = 0;
  int counted_tokens = 0;
  const int k = cfg.step_tokens;
  for (int t0 = 0; t0 + k <= tr.tokens(); t0 += k) {
    p.position = t0;
    bool count = t0 >= cfg.warm_tokens;
    double step_gpu_bytes = cfg.dense_bytes;
    double step_io = 0, step_stall = 0;
    for (int l = 0; l < tr.layers; ++l) {
      std::vector<int> ids;
      for (int t = t0; t < t0 + k; ++t)
        for (int j = 0; j < tr.topk; ++j) ids.push_back(tr.at(t, l)[j]);
      std::vector<bool> h;
      int m = p.acquire(l, ids, &h);
      step_gpu_bytes += h.size() * ssd.expert_bytes;  // every unique expert of the step is read once by the GPU
      lookups += count ? h.size() : 0;
      misses += count ? m : 0;
      // Reads: the misses (plus wasted guesses) keep the SSD busy; the wait is what is left after the guessed
      // part started `guess_lead_ms` earlier.
      double extra = cfg.guess_waste * m;
      double busy = ssd.read_ms((int)std::lround(m + extra), cfg.readers);
      int unguessed = (int)std::lround(m * (1 - cfg.guess_cover));
      double wait = std::max(ssd.read_ms(unguessed, cfg.readers), ssd.read_ms(m, cfg.readers) - cfg.guess_lead_ms);
      if (m == 0) wait = 0;
      step_io += busy;
      step_stall += std::max(0.0, wait);
    }
    double g = cfg.gpu_ms_step >= 0 ? cfg.gpu_ms_step : step_gpu_bytes / (cfg.gpu_gbps * 1e9) * 1e3;
    if (count) {
      io_ms += step_io;
      stall_ms += step_stall;
      gpu_ms += g;
      exp_bytes += 0;
      counted_tokens += k;
      ++r.steps;
    }
  }
  (void)exp_bytes;
  r.tokens = counted_tokens;
  if (!counted_tokens) return r;
  // Per produced token: a step verifies k positions and yields `accepted` tokens.
  double per_tok = cfg.accepted * r.steps;
  r.misses_per_token = misses / counted_tokens;
  r.hit_rate = lookups ? 1 - misses / lookups : 0;
  r.gb_per_token = (misses * (1 + cfg.guess_waste)) * ssd.expert_bytes / 1e9 / per_tok;
  r.io_ms_per_token = io_ms / per_tok;
  r.stall_ms_per_token = stall_ms / per_tok;
  r.gpu_ms_per_token = gpu_ms / per_tok;
  r.tok_s = 1000 / (r.gpu_ms_per_token + r.stall_ms_per_token);
  r.tok_s_io_bound = 1000 / std::max(r.io_ms_per_token, r.gpu_ms_per_token);
  r.lookups = lookups;
  r.misses = misses;
  return r;
}

}  // namespace stbl::mac::experts
