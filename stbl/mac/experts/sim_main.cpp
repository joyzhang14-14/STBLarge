// expert_sim: hit rate, bytes and stall per token of the expert cache for a route trace, and the tok/s that allows.
//
//   expert_sim [--trace FILE | synthetic options] [--slots N,N,...] [--gib G,G,...] [--step K] [--accepted A]
//              [--cover C] [--lead MS] [--waste W] [--readers R] [--warm T] [--gpu-ms MS] [--save FILE]
//              [--ssd packed|shards]   the per-miss cost measured reading the packed copy (default) or the shards
//   synthetic: --tokens N --reuse P --zipf S --window W --drift D --seed X
//   expert_sim --log ROUTES [--warm-pos P] [--log-tokens T] [--gpu-ms-token MS] --gib ...   the engine's route log
//   expert_sim --log ROUTES [--warm-pos P] [--log-tokens T] [--gpu-ms-token MS] --gib ...   the engine's route log
//   expert_sim --calibrate      search reuse/zipf so that misses/token match the CUDA engine's reported numbers
#include "layout.h"
#include "sim.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace stbl::mac::experts;

static std::vector<double> list(const char* s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(atof(x.c_str()));
  return v;
}

int main(int argc, char** argv) {
  SynthParams sp;
  SimConfig cfg;
  std::string trace_path, save_path, log_path;
  int64_t warm_pos = 0;
  double log_tokens = 0, gpu_tok = 0;
  std::vector<double> slots = {4800}, gib;
  bool calibrate = false, shards = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? argv[++i] : (fprintf(stderr, "missing value for %s\n", a.c_str()), exit(2), ""); };
    if (a == "--trace") trace_path = next();
    else if (a == "--log") log_path = next();
    else if (a == "--warm-pos") warm_pos = atoll(next());
    else if (a == "--log-tokens") log_tokens = atof(next());
    else if (a == "--gpu-ms-token") gpu_tok = atof(next());
    else if (a == "--save") save_path = next();
    else if (a == "--slots") slots = list(next());
    else if (a == "--gib") gib = list(next());
    else if (a == "--step") cfg.step_tokens = atoi(next());
    else if (a == "--accepted") cfg.accepted = atof(next());
    else if (a == "--cover") cfg.guess_cover = atof(next());
    else if (a == "--lead") cfg.guess_lead_ms = atof(next());
    else if (a == "--waste") cfg.guess_waste = atof(next());
    else if (a == "--readers") cfg.readers = atoi(next());
    else if (a == "--warm") cfg.warm_tokens = atoi(next());
    else if (a == "--gpu-ms") cfg.gpu_ms_step = atof(next());
    else if (a == "--tokens") sp.tokens = atoi(next());
    else if (a == "--reuse") sp.reuse = atof(next());
    else if (a == "--zipf") sp.zipf = atof(next());
    else if (a == "--window") sp.window = atoi(next());
    else if (a == "--drift") sp.drift_every = atoi(next());
    else if (a == "--seed") sp.seed = strtoull(next(), 0, 10);
    else if (a == "--calibrate") calibrate = true;
    else if (a == "--ssd") shards = std::string(next()) == "shards";
    else if (a == "--oracle-fwd") cfg.oracle_fwd = atoi(next());
    else if (a == "--belady") cfg.belady = true;
    else if (a == "--half-life") cfg.half_life = atof(next());
    else if (a == "--tail") cfg.tail_frac = atof(next());
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  SsdModel ssd = shards ? SsdModel::measured_m5max_shards() : SsdModel::measured_m5max();
  if (calibrate) {
    // Targets from the technical report (DGX Spark, base engine, one token per step): ~12.6 routed-expert misses per
    // token of 240 with the default cache (~5,900 slots), and about 170 with a 4 GiB cache (228 slots), the latter
    // inferred from 2.99 against 11.77 tok/s at ~1.6 ms per expert read.
    printf("reuse zipf window | misses/token at 228 slots, 5900 slots\n");
    for (double reuse : {0.7, 0.8, 0.85, 0.9, 0.93, 0.95})
      for (double zipf : {0.0, 0.4, 0.8, 1.0})
        for (int window : {32, 128, 512}) {
          SynthParams p = sp;
          p.reuse = reuse;
          p.zipf = zipf;
          p.window = window;
          p.tokens = 1500;
          Trace t = synth_trace(p);
          SimConfig c = cfg;
          c.warm_tokens = 500;
          c.slots = 228;
          double small = simulate(t, c, ssd).misses_per_token;
          c.slots = 5900;
          double big = simulate(t, c, ssd).misses_per_token;
          printf("%.2f %.1f %4d | %6.1f %6.2f%s\n", reuse, zipf, window, small, big,
                 (std::fabs(big - 12.6) < 2.5 && std::fabs(small - 170) < 30) ? "   <-" : "");
          fflush(stdout);
        }
    return 0;
  }
  Trace tr;
  std::string err;
  if (!log_path.empty()) {
    RouteLog lg;
    if (!load_route_log(log_path, &lg, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    for (double g : gib) slots.push_back(std::floor(g * (1ull << 30) / kSlotBytes));
    if (!gib.empty()) slots.erase(slots.begin());
    printf("route log %s: %zu resolves; counted after %lld positions, %.0f tokens; gpu %.1f ms/token; cover %.2f lead %.1f "
           "waste %.2f\n", log_path.c_str(), lg.recs.size(), (long long)warm_pos, log_tokens, gpu_tok, cfg.guess_cover,
           cfg.guess_lead_ms, cfg.guess_waste);
    for (double s : slots) {
      cfg.slots = (int)s;
      SimResult r = simulate_log(lg, cfg, ssd, warm_pos, log_tokens, gpu_tok);
      printf("slots %5d (%6.1f GiB) | %s\n", cfg.slots, cfg.slots * (double)kSlotBytes / (1ull << 30), r.str().c_str());
    }
    return 0;
  }
  if (!log_path.empty()) {
    RouteLog lg;
    if (!load_route_log(log_path, &lg, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    for (double g : gib) slots.push_back(std::floor(g * (1ull << 30) / kSlotBytes));
    if (!gib.empty()) slots.erase(slots.begin());
    printf("route log %s: %zu resolves; counted after %lld positions, %.0f tokens; gpu %.1f ms/token; cover %.2f lead %.1f "
           "waste %.2f\n", log_path.c_str(), lg.recs.size(), (long long)warm_pos, log_tokens, gpu_tok, cfg.guess_cover,
           cfg.guess_lead_ms, cfg.guess_waste);
    for (double s : slots) {
      cfg.slots = (int)s;
      SimResult r = simulate_log(lg, cfg, ssd, warm_pos, log_tokens, gpu_tok);
      printf("slots %5d (%6.1f GiB) | %s\n", cfg.slots, cfg.slots * (double)kSlotBytes / (1ull << 30), r.str().c_str());
    }
    return 0;
  }
  if (!trace_path.empty()) {
    if (!load_trace(trace_path, &tr, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    printf("trace %s: %d tokens, %d layers, top %d\n", trace_path.c_str(), tr.tokens(), tr.layers, tr.topk);
  } else {
    tr = synth_trace(sp);
    printf("synthetic trace: %d tokens, reuse %.2f zipf %.2f window %d drift %d seed %llu\n", tr.tokens(), sp.reuse,
           sp.zipf, sp.window, sp.drift_every, (unsigned long long)sp.seed);
  }
  if (!save_path.empty() && !save_trace(save_path, tr, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  for (double g : gib) slots.push_back(std::floor(g * (1ull << 30) / kSlotBytes));
  if (!gib.empty()) slots.erase(slots.begin());
  printf("step %d accepted %.2f cover %.2f lead %.1f ms waste %.2f readers %d warm %d\n", cfg.step_tokens,
         cfg.accepted, cfg.guess_cover, cfg.guess_lead_ms, cfg.guess_waste, cfg.readers, cfg.warm_tokens);
  for (double s : slots) {
    cfg.slots = (int)s;
    SimResult r = simulate(tr, cfg, ssd);
    printf("slots %5d (%6.1f GiB) | %s\n", cfg.slots, cfg.slots * (double)kSlotBytes / (1ull << 30), r.str().c_str());
  }
  return 0;
}
