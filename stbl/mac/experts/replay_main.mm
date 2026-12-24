// cache_replay: the real ExpertCache on the real checkpoint, driven by a route trace, timing the waits; and the
// simulator's prediction for the same trace and slot count, to check the timing model against the machine.
//
//   cache_replay [--dir D] [--slots N] [--readers R] [--piece MiB] [--gpu-ms-layer MS] [--tokens T] [--warm T]
//                [--trace FILE | synthetic options as expert_sim: --reuse --zipf --window --seed]
//                [--guess-oracle P]   prefetch, one layer ahead, a fraction P of the next layer's true misses
//                [--packed]           read from the packed copy (<checkpoint>.mac-experts) instead of the shards
//                [--latency R]        instead of a trace: R timings each of 1, 2, 3, 4, 6, 12 misses at once
//
// Memory: slots x 18.8 MB of shared MTLBuffer (keep slots <= 1000 for < 20 GB).
#import <Metal/Metal.h>

#include "cache.h"
#include "pack.h"
#include "sim.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <sys/mman.h>
#include <algorithm>
#include <thread>

using namespace stbl::mac::experts;

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Fraction of sampled pages of the expert extents that sit in the buffer cache (they would not come from the SSD).
static double cached_fraction(const CheckpointMap& m) {
  std::mt19937 rng(3);
  int hit = 0, n = 0;
  for (int i = 0; i < 400; ++i) {
    int l = rng() % kLayers, e = rng() % kExperts;
    const ExpertExtents* x = m.find(l, e);
    if (!x) continue;
    int fd = open(m.files[x->ext[0].file].c_str(), O_RDONLY);
    uint64_t off = (x->ext[0].off + (rng() % (x->ext[0].len / kPage)) * kPage) / kPage * kPage;
    void* p = mmap(nullptr, kPage, PROT_READ, MAP_SHARED, fd, off);
    close(fd);
    if (p == MAP_FAILED) continue;
    char v = 0;
    mincore(p, kPage, &v);
    hit += (v & MINCORE_INCORE) != 0;
    ++n;
    munmap(p, kPage);
  }
  return n ? (double)hit / n : 0;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string dir = std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214", trace_path;
    CacheConfig cfg;
    cfg.slots = 800;
    cfg.readers = 8;
    SynthParams sp;
    sp.tokens = 400;
    sp.reuse = 0.8;
    sp.zipf = 1.0;
    sp.window = 128;
    int warm = 100;
    double gpu_ms_layer = 0, oracle = 0;
    bool packed = false;
    int latency = 0;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      const char* v = i + 1 < argc ? argv[i + 1] : "0";
      if (a == "--dir") dir = argv[++i];
      else if (a == "--slots") { cfg.slots = atoi(v); ++i; }
      else if (a == "--readers") { cfg.readers = atoi(v); ++i; }
      else if (a == "--piece") { cfg.piece_bytes = (uint64_t)(atof(v) * (1 << 20)); ++i; }
      else if (a == "--gpu-ms-layer") { gpu_ms_layer = atof(v); ++i; }
      else if (a == "--tokens") { sp.tokens = atoi(v); ++i; }
      else if (a == "--warm") { warm = atoi(v); ++i; }
      else if (a == "--trace") { trace_path = v; ++i; }
      else if (a == "--reuse") { sp.reuse = atof(v); ++i; }
      else if (a == "--zipf") { sp.zipf = atof(v); ++i; }
      else if (a == "--window") { sp.window = atoi(v); ++i; }
      else if (a == "--seed") { sp.seed = strtoull(v, 0, 10); ++i; }
      else if (a == "--guess-oracle") { oracle = atof(v); ++i; }
      else if (a == "--packed") packed = true;
      else if (a == "--latency") { latency = atoi(v); ++i; }
      else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    CheckpointMap m = scan_checkpoint(dir);
    if (m.complete_layers() < kLayers) {
      fprintf(stderr, "need all %d layers of experts in complete shards (have %d)\n", kLayers, m.complete_layers());
      return 1;
    }
    Trace tr;
    std::string err;
    if (!trace_path.empty()) {
      if (!load_trace(trace_path, &tr, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    } else {
      tr = synth_trace(sp);
    }
    printf("checkpoint: %d complete layers; %.1f%% of sampled expert pages in the buffer cache before the run\n",
           m.complete_layers(), 100 * cached_fraction(m));
    std::unique_ptr<ExpertSource> src;
    if (packed) {
      auto ps = std::make_unique<PackedSource>();
      std::vector<int> per;
      for (int g = 0; g < kLayers; ++g) per.push_back(kExperts);
      if (!ps->open(default_pack_dir(dir), per, true, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
      src = std::move(ps);
    } else {
      src = std::make_unique<ShardSource>(m, true);
    }
    printf("source: %s\n", packed ? "packed copy" : "shards");
    cfg.max_layers = kLayers;
    auto c = ExpertCache::create(cfg, src.get(), &err);
    if (!c) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (latency > 0) {
      // Miss latency: acquire + wait of n experts no slot holds (random layer, distinct ids), idle otherwise.
      std::mt19937 lr(17);
      for (int n : {1, 2, 3, 4, 6, 12}) {
        std::vector<double> ms;
        for (int rep = 0; rep < latency; ++rep) {
          int layer = lr() % kLayers;
          std::vector<int> ids;
          while ((int)ids.size() < n) {
            int e = lr() % kExperts;
            if (!c->cached(layer, e) && std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
          }
          double a = now_ms();
          Lease le = c->acquire(layer, ids.data(), n);
          if (!c->wait(le)) { fprintf(stderr, "read failed\n"); return 1; }
          ms.push_back(now_ms() - a);
          c->release(le);
        }
        std::sort(ms.begin(), ms.end());
        printf("latency: %2d misses at once: p50 %.2f ms  p90 %.2f ms  p99 %.2f ms  (%.2f ms per expert at p50)\n", n,
               ms[ms.size() / 2], ms[ms.size() * 9 / 10], ms[std::min(ms.size() - 1, ms.size() * 99 / 100)],
               ms[ms.size() / 2] / n);
      }
      printf("cache: %s\n", c->stats().str().c_str());
      return 0;
    }
    std::mt19937 rng(9);
    double wait_ms = 0, t_start = 0;
    uint64_t miss0 = 0, bytes0 = 0;
    for (int t = 0; t < tr.tokens(); ++t) {
      if (t == warm) {
        auto s = c->stats();
        miss0 = s.misses;
        bytes0 = s.bytes_read;
        wait_ms = 0;
        t_start = now_ms();
      }
      c->begin_step(t);
      for (int l = 0; l < tr.layers; ++l) {
        std::vector<int> ids(tr.at(t, l), tr.at(t, l) + tr.topk);
        Lease le = c->acquire(l, ids.data(), (int)ids.size());
        // Oracle guesses for the next layer: a fraction of its true experts that are not cached.
        if (oracle > 0 && l + 1 < tr.layers) {
          std::vector<int> g;
          for (int k = 0; k < tr.topk; ++k) {
            int e = tr.at(t, l + 1)[k];
            if (!c->cached(l + 1, e) && std::uniform_real_distribution<double>(0, 1)(rng) < oracle) g.push_back(e);
          }
          if (!g.empty()) c->prefetch(l + 1, g.data(), (int)g.size());
        }
        double a = now_ms();
        if (!c->wait(le)) { fprintf(stderr, "read failed\n"); return 1; }
        if (t >= warm) wait_ms += now_ms() - a;
        if (gpu_ms_layer > 0) {  // the layer's compute, during which the next guesses are read
          double until = now_ms() + gpu_ms_layer;
          while (now_ms() < until) std::this_thread::yield();
        }
        c->release(le);
      }
    }
    int n = tr.tokens() - warm;
    double wall = now_ms() - t_start;
    auto s = c->stats();
    double misses = (double)(s.misses - miss0) / n;
    printf("replay: slots %u readers %d piece %.1f MiB oracle %.2f gpu/layer %.2f ms | %d tokens: misses/token %.2f, "
           "read %.3f GB/token, wait %.2f ms/token, wall %.2f ms/token (%.2f GB/s while waiting)\n",
           cfg.slots, cfg.readers, cfg.piece_bytes / 1048576.0, oracle, gpu_ms_layer, n, misses,
           (s.bytes_read - bytes0) / 1e9 / n, wait_ms / n, wall / n,
           wait_ms > 0 ? (s.bytes_read - bytes0) / 1e6 / wait_ms : 0.0);
    printf("cache: %s\n", s.str().c_str());
    SimConfig sc;
    sc.slots = cfg.slots;
    sc.readers = cfg.readers;
    sc.warm_tokens = warm;
    sc.gpu_ms_step = gpu_ms_layer * tr.layers;
    SimResult r = simulate(tr, sc, SsdModel::measured_m5max());
    printf("simulator, same trace and slots (no guesses): %s\n", r.str().c_str());
  }
  return 0;
}
