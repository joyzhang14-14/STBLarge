// The engine-facing expert store (experts.h) on top of ExpertCache (cache.h).
#import <Metal/Metal.h>

#include <mach/mach.h>
#include "experts.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "cache.h"
#include "layout.h"
#include "pack.h"

namespace stbl::mac::experts {

namespace {

const char* kLookupSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct LookupArgs { int n, topk, stride, base; };
// One thread: n * topk <= 64 lookups, and the miss list needs them in order without duplicates.
kernel void experts_lookup(device const int* ids [[buffer(0)]], device int* hit [[buffer(1)]],
                           device int* slot [[buffer(2)]], device int* miss [[buffer(3)]],
                           device const int* table [[buffer(4)]], constant LookupArgs& a [[buffer(5)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  int nm = 0;
  for (int j = 0; j < a.n; ++j)
    for (int k = 0; k < a.topk; ++k) {
      int i = j * a.stride + k;
      int e = ids[i];
      int s = table[a.base + e];
      hit[i] = s >= 0 ? 1 : 0;
      slot[i] = s;
      if (s < 0) {
        bool seen = false;
        for (int m = 0; m < nm; ++m) seen = seen || miss[1 + m] == e;
        if (!seen) miss[1 + nm++] = e;
      }
    }
  miss[0] = nm;
}
)";

struct LookupArgs {
  int n, topk, stride, base;
};

}  // namespace

struct Store {
  Ctx* ctx = nullptr;
  ModelCfg cfg;
  int groups = 0;
  CheckpointMap map;
  std::unique_ptr<ExpertSource> src;
  std::string source;  // "packed <dir>" or "shards <dir> (<why the packed copy was not used>)"
  std::unique_ptr<ExpertCache> cache;
  id<MTLBuffer> table = nil;  // int32 [groups][kExperts]
  id<MTLComputePipelineState> lookup = nil;
  std::vector<Lease> leases;  // per group
  std::vector<std::vector<Lease>> kept;  // per group: pins set aside by keep / pin_ahead until release
  int64_t position = 0;       // the eviction count's clock: positions served by the main model's first layer
  int depth = 1, ahead_top = 3;
  std::vector<std::vector<id<MTLBuffer>>> ahead;  // [group][d], d >= 2
  FILE* guess_log = nullptr;  // STBL_MAC_GUESS_LOG=path: every guess (prefetch), for offline study
  FILE* route_log = nullptr;  // STBL_MAC_ROUTE_LOG=path: every resolve's route (sim.h, load_route_log)
  int64_t forwards = 0;
  int borrow_s0 = -1, borrow_m = 0;  // borrow
  int topk(int group) const { return group < cfg.layers ? cfg.topk : cfg.ds_topk; }
  int n_experts(int group) const { return group < cfg.layers ? cfg.experts : cfg.ds_experts; }
};

namespace {
void set_reach(Store* x);
}

Store* open(Ctx* c, st::Model* k, const ModelCfg& cfg, int64_t cache_bytes, std::string& err, int64_t tail_bytes) {
  (void)k;  // the store reads the shards' headers itself (layout.cpp) and keeps its own F_NOCACHE descriptors
  auto x = std::make_unique<Store>();
  x->ctx = c;
  x->cfg = cfg;
  x->groups = cfg.layers + cfg.ds_layers;
  if (cfg.inter != kInter || cfg.dim != kHidden || cfg.experts > kExperts || cfg.ds_experts > kExperts) {
    err = "experts: the store is built for hidden 5120, moe_intermediate 2304, <= 384 experts";
    return nullptr;
  }
  // The packed copy (pack.h) when present and valid: one aligned read per expert, no move. Else the shards.
  std::vector<int> per_group;
  for (int g = 0; g < x->groups; ++g) per_group.push_back(x->n_experts(g));
  const char* pd = getenv("STBL_MAC_EXPERTS_DIR");
  std::string pack_dir = pd && *pd ? pd : default_pack_dir(cfg.dir), why;
  const char* use_pack = getenv("STBL_MAC_EXPERTS_PACK");
  if (!use_pack || strcmp(use_pack, "0") != 0) {
    auto ps = std::make_unique<PackedSource>();
    if (ps->open(pack_dir, per_group, true, &why)) {
      x->src = std::move(ps);
      x->source = "packed " + pack_dir;
    }
  } else {
    why = "STBL_MAC_EXPERTS_PACK=0";
  }
  if (!x->src) {
    x->map = scan_checkpoint(cfg.dir);
    for (int g = 0; g < x->groups; ++g) {
      for (int e = 0; e < x->n_experts(g); ++e) {
        const ExpertExtents* ex = x->map.find(g, e);
        if (!ex || !x->map.file_complete[ex->ext[0].file]) {
          err = "experts: group " + std::to_string(g) + " expert " + std::to_string(e) +
                " is neither in a valid packed copy (" + why + ") nor in a complete shard of " + cfg.dir;
          return nullptr;
        }
      }
    }
    x->src = std::make_unique<ShardSource>(x->map, true);
    x->source = "shards " + cfg.dir + " (no packed copy: " + why + ")";
  }
  const uint64_t buf_slots = [c->dev maxBufferLength] / kSlotBytes;  // one MTLBuffer's most
  uint64_t want = cache_bytes < 0 ? (uint64_t)(-cache_bytes) : (uint64_t)cache_bytes / kSlotBytes;
  CacheConfig cc;
  cc.slots = (uint32_t)std::min<uint64_t>(want, INT32_MAX / 2);
  if (cc.slots < (uint32_t)(2 * kMaxPos * kMaxTopk)) {
    err = "experts: " + std::to_string(cc.slots) + " slots is too few (a verify forward pins up to " +
          std::to_string(2 * kMaxPos * kMaxTopk) + ")";
    return nullptr;
  }
  // As many slots as one MTLBuffer holds; past that, more buffers with one GPU slot numbering (CacheConfig::contiguous):
  // the kernels bind pool() alone and reach GPU slot g at g * kSlotBytes from its start, as with a single buffer.
  uint64_t per_buf = buf_slots;  // STBL_MAC_POOL_BUF_SLOTS (testing): fewer, to split a smaller cache over several buffers
  if (const char* v = getenv("STBL_MAC_POOL_BUF_SLOTS"); v && *v) per_buf = std::max<uint64_t>(3, std::min<uint64_t>(buf_slots, atoll(v)));
  cc.max_buffer_bytes = std::min<uint64_t>(cc.slots, per_buf) * kSlotBytes;
  cc.contiguous = true;
  if (tail_bytes > 0) cc.tail_slots = (uint32_t)std::min<uint64_t>((tail_bytes + kSlotBytes - 1) / kSlotBytes, cc.slots / 2);
  cc.max_layers = x->groups;
  cc.max_experts = kExperts;
  cc.readers = 4;  // 4 x 4 MiB in flight reach the SSD's 13.7 GB/s; more only queues deeper (and delays Engram's rows)
  if (const char* v = getenv("STBL_MAC_READERS"); v && *v) cc.readers = std::max(1, std::min(16, atoi(v)));
  if (const char* v = getenv("STBL_MAC_GUESS_READERS"); v && *v) cc.guess_readers = std::max(1, atoi(v));
  if (const char* v = getenv("STBL_MAC_PIECE_KIB"); v && *v) cc.piece_bytes = (uint64_t)std::max(256, std::min(16384, atoi(v))) << 10;
  if (const char* v = getenv("STBL_MAC_GUESS_PIECE_KIB"); v && *v) cc.guess_piece_bytes = (uint64_t)std::max(256, std::min(16384, atoi(v))) << 10;
  cc.metal_device = (__bridge void*)c->dev;
  x->table = ctx_alloc(c, sizeof(int32_t) * x->groups * kExperts, "experts slot table");
  std::fill_n(buf_as<int32_t>(x->table), x->groups * kExperts, -1);
  cc.device_table = buf_as<int32_t>(x->table);
  const char* vc = getenv("STBL_MAC_EXPERTS_VERIFY");
  cc.verify_crc = vc && strcmp(vc, "1") == 0;
  x->cache = ExpertCache::create(cc, x->src.get(), &err);
  if (!x->cache) return nullptr;
  if (x->cache->buffer_count() > 1) {
    if (!x->cache->gpu_numbered()) {
      err = "experts: the pool takes several buffers but has no GPU slot numbering";
      return nullptr;
    }
    // The kernels reach the other buffers through pool(): each encoder that binds it calls use_reach (core/mac_ctx.h),
    // which useResources them. (A residency set on the queues instead cost a third of the decode speed: c-hashtable
    // 21.1 against 33.1 tok/s at the 100 GiB cap, 47 s of system time against 16.)
    set_reach(x.get());
    fprintf(stderr, "stbl: experts: %u slots (%.1f GiB) in %d buffers (GPU slot numbers up to %d)\n", cc.slots,
            (double)cc.slots * kSlotBytes / (1ull << 30), x->cache->buffer_count(), x->cache->gpu_slot((int)cc.slots - 1));
  }
  try {
    x->lookup = ctx_pipeline(c, ctx_library_source(c, "experts_lookup", kLookupSrc), "experts_lookup");
  } catch (std::exception& e) {
    err = std::string("experts: ") + e.what();
    return nullptr;
  }
  x->leases.resize(x->groups);
  x->kept.resize(x->groups);
  {
    const char* la = getenv("STBL_MAC_LOOKAHEAD");
    x->depth = std::max(1, std::min(8, la && *la ? atoi(la) : 1));  // 1: no guesses beyond il + 1 (see experts.h)
    const char* at = getenv("STBL_MAC_AHEAD_TOP");
    x->ahead_top = std::max(1, std::min(16, at && *at ? atoi(at) : 3));
    x->ahead.resize(x->groups);
    for (int g = 0; g < cfg.layers; ++g)
      for (int d = 0; d <= x->depth; ++d) {
        id<MTLBuffer> b = d >= 2 ? ctx_alloc(c, 4 * (1 + kMaxGuess), "experts ahead guess") : nil;
        if (b) buf_as<int32_t>(b)[0] = 0;
        x->ahead[g].push_back(b);
      }
  }
  if (const char* rl = getenv("STBL_MAC_ROUTE_LOG"); rl && *rl) {
    x->route_log = fopen(rl, "w");
    if (x->route_log) fprintf(x->route_log, "routelog 1 %d %d %d %d\n", cfg.layers, cfg.experts, cfg.topk, x->groups);
  }
  if (const char* gl = getenv("STBL_MAC_GUESS_LOG"); gl && *gl) x->guess_log = fopen(gl, "w");
  return x.release();
}

void close(Store* x) {
  if (x && x->route_log) fclose(x->route_log);
  if (x && x->guess_log) fclose(x->guess_log);
  delete x;
}
int slots(const Store* x) { return (int)x->cache->config().slots; }
int free_slots(const Store* x) { return x->cache->free_slots(); }
size_t expert_bytes(const Store*, int) { return kSlotBytes; }
int pool_buffers(const Store* x) { return x->cache->buffer_count(); }
id<MTLBuffer> pool_buffer(const Store* x, int i) { return (__bridge id<MTLBuffer>)x->cache->metal_buffer(i); }
id<MTLBuffer> pool(const Store* x) { return (__bridge id<MTLBuffer>)x->cache->metal_buffer(x->cache->pool_buffer()); }

void lookup(Store* x, Step& s, int n, const Route& r) {
  id<MTLComputeCommandEncoder> e = step_encoder(s);
  [e setComputePipelineState:x->lookup];
  set_buffers(e, {r.ids, r.hit, r.slot, r.miss, x->table});
  LookupArgs a{n, x->topk(r.group), kMaxTopk, r.group * kExperts};
  set_value(e, a, 5);
  [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

int resolve(Store* x, int n, const Route& r) {
  const int g = r.group, tk = x->topk(g);
  const int32_t* ids = buf_as<int32_t>(r.ids);
  int32_t* slot = buf_as<int32_t>(r.slot);
  // Distinct experts in position-then-rank order.
  std::vector<int> distinct;
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < tk; ++k) {
      int e = ids[j * kMaxTopk + k];
      if (std::find(distinct.begin(), distinct.end(), e) == distinct.end()) distinct.push_back(e);
    }
  if (g == 0) {
    x->position += n;
    x->cache->begin_step(x->position);
    ++x->forwards;
  }
  if (x->route_log) {  // "<forward> <group> <n> <ids, n x topk>"; hits as the GPU saw them follow after '|'
    fprintf(x->route_log, "%lld %d %d", (long long)x->forwards, g, n);
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < tk; ++k) fprintf(x->route_log, " %d", ids[j * kMaxTopk + k]);
    fputc('\n', x->route_log);
  }
  Lease& l = x->leases[g];
  if (l.valid()) x->cache->release(l);  // a group served twice without release: the earlier pins go
  l = x->cache->acquire(g, distinct.data(), (int)distinct.size());
  if (!l.valid()) return -1;  // cannot happen with >= 2 * kMaxPos * kMaxTopk slots and only two groups pinned
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < tk; ++k) {
      int e = ids[j * kMaxTopk + k];
      size_t i = std::find(distinct.begin(), distinct.end(), e) - distinct.begin();
      slot[j * kMaxTopk + k] = (int32_t)x->cache->gpu_slot(l.slots[i]);  // at slot * stride from pool()'s start
    }
  int pending = x->cache->pending(l);
  // The next group's guesses (block::guess), within the same model (main layers or drafter layers).
  const int32_t* guess = buf_as<int32_t>(r.guess);
  int ng = std::min<int>(guess[0], kMaxGuess);
  int next = g + 1;
  bool same_family = (g < x->cfg.layers) == (next < x->cfg.layers) && next < x->groups;
  if (ng > 0 && same_family) {
    x->cache->prefetch(next, guess + 1, ng, 1);
    if (x->guess_log) {  // "<forward> <group> <source> <ids>": the guesses for a group (1 router guess, 2 stall-time)
      fprintf(x->guess_log, "%lld %d 1", (long long)x->forwards, next);
      for (int i = 0; i < ng; ++i) fprintf(x->guess_log, " %d", guess[1 + i]);
      fputc('\n', x->guess_log);
    }
  }
  // Deeper guesses (lookahead): layers g + 2 .. g + depth, from the same input.
  if (g < x->cfg.layers)
    for (int d = 2; d <= x->depth && g + d < x->cfg.layers; ++d) {
      const int32_t* a = buf_as<int32_t>(x->ahead[g][d]);
      int na = std::min<int>(a[0], kMaxGuess);
      if (na > 0) x->cache->prefetch(g + d, a + 1, na, 3);
    }
  return pending;
}

bool wait(Store* x, int group, uint64_t timeout_ns, std::string& err, const std::atomic<int64_t>* stop) {
  const Lease& l = x->leases[group];
  if (!l.valid()) return true;
  return x->cache->wait_for(l, timeout_ns, &err, stop);
}

int pending(Store* x, int group) {
  const Lease& l = x->leases[group];
  return l.valid() ? x->cache->pending(l) : 0;
}

void prefetch(Store* x, int group, const int32_t* ids, int n) {
  if (!x || group < 0 || group >= x->groups || n <= 0) return;
  x->cache->prefetch(group, ids, std::min(n, kMaxGuess), 2);
  if (x->guess_log) {
    fprintf(x->guess_log, "%lld %d 2", (long long)x->forwards, group);
    for (int i = 0; i < std::min(n, kMaxGuess); ++i) fprintf(x->guess_log, " %d", ids[i]);
    fputc('\n', x->guess_log);
  }
}

int prefetch_all(Store* x, int group, const int32_t* ids, int n) {
  if (!x || group < 0 || group >= x->groups || n <= 0) return 0;
  return x->cache->prefetch(group, ids, n);
}

void release(Store* x, int group) {
  if (group < 0 || group >= x->groups) return;
  x->cache->release(x->leases[group]);
  for (Lease& l : x->kept[group]) x->cache->release(l);
  x->kept[group].clear();
}

int64_t borrow(Store* x, size_t bytes, id<MTLBuffer>* buf) {
  if (!x || x->borrow_s0 >= 0) return -1;
  const int m = (int)((bytes + kSlotBytes - 1) / kSlotBytes);
  const int s0 = x->cache->borrow(m);  // within one buffer
  if (s0 < 0) return -1;
  x->borrow_s0 = s0, x->borrow_m = m;
  const SlotRef r = x->cache->slot_ref(s0);
  *buf = (__bridge id<MTLBuffer>)x->cache->metal_buffer((int)r.buffer);
  return (int64_t)r.offset;
}

namespace {
// the pool's other buffers, reached through it (use_reach): those that exist
void set_reach(Store* x) {
  NSMutableArray<id<MTLBuffer>>* o = [NSMutableArray array];
  for (int i = 0; i < x->cache->buffer_count(); ++i)
    if (i != x->cache->pool_buffer() && x->cache->metal_buffer(i)) [o addObject:(__bridge id<MTLBuffer>)x->cache->metal_buffer(i)];
  buf_reach(pool(x), o);
}
}  // namespace

namespace {
double footprint_gib() {
  task_vm_info_data_t i;
  mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &c) != KERN_SUCCESS) return 0;
  return i.phys_footprint / (double)(1ull << 30);
}
}  // namespace

bool shed(Store* x, bool on, std::string& err) {
  if (!x) { err = "no expert store"; return false; }
  const double f0 = footprint_gib();
  bool ok;
  @autoreleasepool {
    ok = x->cache->shed_tail(on, &err);
    set_reach(x);
  }
  if (getenv("STBL_MAC_PREFILL_VERBOSE"))
    fprintf(stderr, "stbl: experts: the cache's tail (%.1f GiB) %s: footprint %.1f -> %.1f GiB\n",
            (double)x->cache->tail_slots() * kSlotBytes / (1ull << 30), on ? "out" : "back", f0, footprint_gib());
  return ok;
}

bool shed_on(const Store* x) { return x && x->cache->tail_shed(); }

int64_t tail_bytes(const Store* x) { return x ? (int64_t)x->cache->tail_slots() * (int64_t)kSlotBytes : 0; }

std::string debug_state(const Store* x) { return x ? x->cache->debug_state() : std::string(); }

void give_back(Store* x) {
  if (!x || x->borrow_s0 < 0) return;
  x->cache->give_back(x->borrow_s0, x->borrow_m);
  x->borrow_s0 = -1, x->borrow_m = 0;
}

void keep(Store* x, int group) {
  if (group < 0 || group >= x->groups || !x->leases[group].valid()) return;
  x->kept[group].push_back(std::move(x->leases[group]));
  x->leases[group] = Lease{};
}

int pin_ahead(Store* x, int group, const int32_t* ids, int n) {
  if (!x || group < 0 || group >= x->groups || n <= 0) return 0;
  int started = 0;
  Lease l = x->cache->pin_ahead(group, ids, n, &started);
  if (l.valid()) x->kept[group].push_back(std::move(l));
  return started;
}

void prompt(Store* x, bool on) {
  if (x) x->cache->set_scan_all(on);
}

void prompt_counts(Store* x, int group, const int* experts, const int* counts, int n, float scale) {
  if (!x || n <= 0) return;
  // weight ln(count) beyond the one acquire noted: the order of a layer's experts, at most a few decay times (half_life)
  // of decode use, so that a long prompt's counts do not keep its experts through the whole answer
  // (STBL_PROMPT_WEIGHT=raw: count - 1)
  static const bool raw = getenv("STBL_PROMPT_WEIGHT") && !strcmp(getenv("STBL_PROMPT_WEIGHT"), "raw");
  std::vector<float> w(n);
  for (int i = 0; i < n; ++i) w[i] = counts[i] <= 1 ? 0.f : raw ? (float)(counts[i] - 1) : (float)std::log((double)counts[i]);
  for (int i = 0; i < n; ++i) w[i] *= scale;
  x->cache->add_heat(group, experts, w.data(), n);
}

void stats(const Store* x, uint64_t* hits, uint64_t* misses) {
  CacheStats s = x->cache->stats();
  *hits = s.hits;
  *misses = s.misses;
}

int keys(const Store* x, uint64_t* out, int cap) { return x->cache->keys(out, cap); }

int warm(Store* x, const uint64_t* k, int n) {
  std::vector<int> layers(n), experts(n);
  for (int i = 0; i < n; ++i) {
    layers[i] = (int)(k[i] >> 32);
    experts[i] = (int)(k[i] & 0xffffffffu);
  }
  return x->cache->warm(layers.data(), experts.data(), n);
}

void prefetch_stats(const Store* x, uint64_t out[4]) {
  CacheStats s = x->cache->stats();
  out[0] = s.guesses;
  out[1] = s.guess_hits;
  out[2] = s.guess_late;
  out[3] = s.guess_demoted + s.guess_abandoned + s.guess_cancelled;
}

int lookahead(const Store* x) { return x->depth; }
int ahead_top(const Store* x) { return x->ahead_top; }
id<MTLBuffer> ahead_guess(Store* x, int group, int d) {
  if (group < 0 || group >= (int)x->ahead.size() || d < 2 || d >= (int)x->ahead[group].size()) return nil;
  return x->ahead[group][d];
}

const std::string& source(const Store* x) { return x->source; }

void hold(Store* x, bool on) { x->cache->hold_guesses(on); }

void io_stats(const Store* x, uint64_t* bytes, double* wait_s, uint64_t* blocking) {
  CacheStats s = x->cache->stats();
  *bytes = s.bytes_read;
  *wait_s = s.wait_seconds;
  *blocking = s.waits_blocked;
}

int verify(const Store* x, uint64_t* bad, int cap) { return x->cache->verify(bad, cap); }

void idle(const Store* x, int64_t out[3]) {
  int pinned = 0, reading = 0;
  x->cache->pin_counts(&pinned, &reading);
  int64_t leases = 0;
  for (const Lease& l : x->leases) leases += l.valid();
  out[0] = pinned, out[1] = reading, out[2] = leases;
}

}  // namespace stbl::mac::experts
