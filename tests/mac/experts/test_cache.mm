// test_cache: the expert cache on a synthetic shard-like file (contents = a hash of the file offset), then on the
// real checkpoint when its shards are present, then a Metal kernel reading slots through slot_refs.
#import <Metal/Metal.h>

#include "../../../stbl/mac/experts/cache.h"
#include "../../../stbl/mac/experts/sim.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace stbl::mac::experts;
static int fails = 0;
#define CHECK(c)                                                                          \
  do {                                                                                    \
    if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; }    \
  } while (0)

static inline uint8_t byte_at(uint64_t o) {
  uint64_t x = o * 0x9E3779B97F4A7C15ull;
  return (uint8_t)((x >> 29) ^ (x >> 47) ^ o);
}

// N experts of layers 0..L-1, E per layer: in the file each expert has its scales (1,105,920 B) then its weights
// (17,694,720 B), after an 8-byte misalignment, like the checkpoint's data region.
class SynthSource : public ExpertSource {
 public:
  SynthSource(const std::string& path, int layers, int experts) : layers_(layers), experts_(experts) {
    const uint64_t n = (uint64_t)layers * experts;
    size_ = 8 + n * kExpertBytes;
    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    std::vector<uint8_t> buf(16 << 20);
    for (uint64_t o = 0; o < size_; o += buf.size()) {
      uint64_t len = std::min<uint64_t>(buf.size(), size_ - o);
      for (uint64_t i = 0; i < len; ++i) buf[i] = byte_at(o + i);
      pwrite(fd, buf.data(), len, o);
    }
    close(fd);
    fd_ = open(path.c_str(), O_RDONLY);
    fcntl(fd_, F_NOCACHE, 1);
  }
  ~SynthSource() override { close(fd_); }
  std::vector<Extent> extents(int layer, int expert) const override {
    if (layer >= layers_ || expert >= experts_) return {};
    if (fail_layer_ == layer) return {{7, 0, 4096, 0}};  // file 7 = bad fd: the read fails
    uint64_t base = 8 + ((uint64_t)layer * experts_ + expert) * kExpertBytes;
    return {{0, base + 3 * kS13Bytes, 3 * kW13Bytes, SlotOffsets::w1}, {0, base, 3 * kS13Bytes, SlotOffsets::s1}};
  }
  int fd(int file) const override { return file == 0 ? fd_ : -1; }
  bool slot_ok(const uint8_t* slot, int layer, int expert) const {
    for (auto& e : extents(layer, expert))
      for (uint64_t i = 0; i < e.len; i += 4093)  // sample every 4093rd byte, plus the ends
        if (slot[e.dst + i] != byte_at(e.off + i) || slot[e.dst + e.len - 1] != byte_at(e.off + e.len - 1))
          return false;
    return true;
  }
  int fail_layer_ = -1;

 private:
  int layers_, experts_, fd_;
  uint64_t size_;
};

static Lease get(ExpertCache& c, int layer, std::vector<int> ids) {
  Lease l = c.acquire(layer, ids.data(), (int)ids.size());
  CHECK(l.valid());
  if (l.valid()) CHECK(c.wait(l));
  return l;
}

static void test_basic(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 8;
  cfg.readers = 4;
  cfg.max_buffer_bytes = 3 * kSlotBytes;  // 3 buffers: 3 + 3 + 2 slots
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  CHECK(c);
  if (!c) { fprintf(stderr, "%s\n", err.c_str()); return; }
  CHECK(c->buffer_count() == 3);
  c->begin_step(0);
  Lease a = get(*c, 0, {3, 5, 3, 9});  // a duplicate counts once
  for (int i = 0; i < 4; ++i) CHECK(src.slot_ok(c->slot_data(a.slots[i]), 0, a.experts[i]));
  CHECK(a.slots[0] == a.slots[2]);
  auto s = c->stats();
  CHECK(s.lookups == 3 && s.misses == 3 && s.hits == 0);
  // Aligned reads: each of the 2 extents read as its 4 KiB-aligned cover (at most 8 KiB more), then moved into place.
  CHECK(s.bytes_read >= 3 * kExpertBytes && s.bytes_read <= 3 * (kExpertBytes + 4 * kDirectAlign));
  CHECK(s.move_seconds > 0);
  c->release(a);
  Lease b = get(*c, 0, {5, 9});
  s = c->stats();
  CHECK(s.hits == 2 && s.misses == 3);
  c->release(b);

  // Fill: 8 slots, 3 used. Pin 8 distinct experts: needs 5 more slots, no eviction yet.
  Lease p = get(*c, 1, {0, 1, 2, 3, 4, 5, 6, 7});
  CHECK(c->stats().evictions == 3);  // 5 free slots + 3 evicted (all unpinned) to hold 8 new experts
  for (int i = 0; i < 8; ++i) CHECK(src.slot_ok(c->slot_data(p.slots[i]), 1, i));
  // Every slot pinned: a new expert cannot be placed.
  Lease q = c->acquire(0, std::vector<int>{11}.data(), 1);
  CHECK(!q.valid());
  CHECK(!c->cached(0, 11));
  c->release(p);
  Lease r = get(*c, 0, {11});
  CHECK(src.slot_ok(c->slot_data(r.slots[0]), 0, 11));
  c->release(r);
  // A failed read: wait returns false, the expert is not cached, its slot is reusable.
  const_cast<SynthSource&>(src).fail_layer_ = 1;
  Lease f = c->acquire(1, std::vector<int>{12}.data(), 1);
  CHECK(f.valid() && !c->wait(f));
  CHECK(!c->cached(1, 12) && c->stats().read_errors == 1);
  c->release(f);
  const_cast<SynthSource&>(src).fail_layer_ = -1;
  printf("basic: %s\n", c->stats().str().c_str());
}

// The eviction order: a slot routed often in recent positions survives one routed once, at equal recency.
static void test_eviction(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 4;
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  cfg.tail_frac = 1.0;  // scan all evictable slots: the choice is by count alone
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  int64_t pos = 0;
  for (int rep = 0; rep < 5; ++rep) {  // expert 0 routed 5 times, 1..3 once each at the end
    c->begin_step(pos++);
    Lease l = get(*c, 0, {0});
    c->release(l);
  }
  for (int e : {1, 2, 3}) {
    c->begin_step(pos++);
    Lease l = get(*c, 0, {e});
    c->release(l);
  }
  c->begin_step(pos++);
  Lease l = get(*c, 0, {4});  // evicts one of 1, 2, 3, not 0
  c->release(l);
  CHECK(c->cached(0, 0) && c->cached(0, 4));
  int n = c->cached(0, 1) + c->cached(0, 2) + c->cached(0, 3);
  CHECK(n == 2);
  // With tail_frac small the coldest by last use goes first: expert 0 (used at tick 5) is the oldest.
  cfg.tail_frac = 0.01;
  auto d = ExpertCache::create(cfg, &src, &err);
  for (int e : {0, 1, 2, 3, 4}) {
    d->begin_step(pos++);
    Lease m = get(*d, 0, {e});
    d->release(m);
  }
  CHECK(!d->cached(0, 0) && d->cached(0, 1) && d->cached(0, 4));
  printf("eviction: ok\n");
}

static void test_prefetch(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 16;
  cfg.readers = 2;
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  c->begin_step(0);
  int g[4] = {1, 2, 3, 4};
  CHECK(c->prefetch(1, g, 4) == 4);
  // Let them land.
  for (int i = 0; i < 200 && !(c->cached(1, 1) && c->cached(1, 2) && c->cached(1, 3) && c->cached(1, 4)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  Lease l = get(*c, 1, {1, 2, 9});
  for (int i = 0; i < 3; ++i) CHECK(src.slot_ok(c->slot_data(l.slots[i]), 1, l.experts[i]));
  auto s = c->stats();
  CHECK(s.guesses == 4 && s.guess_hits == 2 && s.hits == 2 && s.misses == 1);
  CHECK(s.guess_demoted == 2);  // 3 and 4 landed, not routed: demoted, still cached
  CHECK(c->cached(1, 3));
  c->release(l);
  // Guesses replaced before they start are cancelled; with one reader busy on a demand read most never start.
  CacheConfig one = cfg;
  one.readers = 1;
  auto d = ExpertCache::create(one, &src, &err);
  int many[8] = {5, 6, 7, 8, 10, 11, 12, 13};
  d->prefetch(0, many, 8);
  Lease m = d->acquire(0, std::vector<int>{14}.data(), 1);  // routes none of the guesses
  CHECK(d->wait(m));
  s = d->stats();
  CHECK(s.guess_cancelled + s.guess_abandoned + s.guess_demoted == 8);
  CHECK(s.guess_cancelled >= 5);
  CHECK(s.bytes_read < 4 * kExpertBytes);  // the cancelled ones were not read
  d->release(m);
  // A routed guess still waiting is promoted to the demand queue and lands.
  d->prefetch(1, many, 8);
  Lease n = d->acquire(1, std::vector<int>{13}.data(), 1);
  CHECK(d->wait(n) && src.slot_ok(d->slot_data(n.slots[0]), 1, 13));
  d->release(n);
  printf("prefetch: %s\n", d->stats().str().c_str());

  // hold_guesses: no guessed piece starts while held; demand reads still complete; the guesses go on release.
  auto h = ExpertCache::create(cfg, &src, &err);
  h->hold_guesses(true);
  int hg[3] = {1, 2, 3};
  CHECK(h->prefetch(0, hg, 3) == 3);
  Lease hd = h->acquire(1, std::vector<int>{4}.data(), 1);
  CHECK(h->wait(hd));
  h->release(hd);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(h->stats().bytes_read < kExpertBytes + 4 * kDirectAlign + 1);  // only the demand expert
  CHECK(!h->cached(0, 1) && !h->cached(0, 2));
  h->hold_guesses(false);
  for (int i = 0; i < 200 && !(h->cached(0, 1) && h->cached(0, 2) && h->cached(0, 3)); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK(h->cached(0, 1) && h->cached(0, 2) && h->cached(0, 3));
  printf("hold: guesses wait for the hold to end, demand reads do not\n");
}

// Many random acquires with 8 readers and guesses: contents always right, nothing leaks.
static void test_stress(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 24;
  cfg.readers = 8;
  cfg.piece_bytes = 1 << 20;
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  std::mt19937 rng(5);
  int bad = 0;
  for (int step = 0; step < 300; ++step) {
    c->begin_step(step);
    int layer = step % 2;
    int guess[6];
    for (int& x : guess) x = rng() % 16;
    c->prefetch(1 - layer, guess, 6);
    std::vector<int> ids(6);
    for (int& x : ids) x = rng() % 16;
    Lease l = c->acquire(layer, ids.data(), 6);
    CHECK(l.valid());
    if (!l.valid()) break;
    CHECK(c->wait(l));
    for (int i = 0; i < 6; ++i) bad += !src.slot_ok(c->slot_data(l.slots[i]), layer, ids[i]);
    c->release(l);
  }
  CHECK(bad == 0);
  auto s = c->stats();
  CHECK(s.read_errors == 0 && s.hits + s.misses == s.lookups);
  printf("stress: %s\n", s.str().c_str());
}

// The simulator's policy (sim.cpp) makes the same hit / miss decisions as the cache, lookup by lookup.
static void test_sim_matches(const SynthSource& src) {
  SynthParams sp;
  sp.tokens = 40;
  sp.layers = 2;
  sp.experts = 16;
  sp.reuse = 0.5;
  sp.window = 8;
  Trace tr = synth_trace(sp);
  for (double tail : {0.5, 1.0}) {
    std::vector<bool> want = replay_policy(tr, 10, 4.0, tail);  // short half-life: the counts matter
    CacheConfig cfg;
    cfg.slots = 10;
    cfg.max_layers = 2;
    cfg.max_experts = 16;
    cfg.half_life = 4.0;
    cfg.tail_frac = tail;
    std::string err;
    auto c = ExpertCache::create(cfg, &src, &err);
    size_t at = 0;
    int differ = 0;
    for (int t = 0; t < tr.tokens(); ++t) {
      c->begin_step(t);
      for (int l = 0; l < tr.layers; ++l) {
        uint64_t h0 = c->stats().hits;
        std::vector<int> ids(tr.at(t, l), tr.at(t, l) + tr.topk);
        Lease le = get(*c, l, ids);
        c->release(le);
        int got = (int)(c->stats().hits - h0), exp = 0;
        for (int k = 0; k < tr.topk; ++k) exp += want[at++];
        differ += got != exp;
      }
    }
    CHECK(at == want.size());
    CHECK(differ == 0);
  }
  printf("sim policy: same hits as the cache on every acquire\n");
}

// A GPU kernel reads a byte sum of each tensor of a slot through (buffer, offset): the slot is usable by Metal.
static void test_metal(ExpertCache& c, const Lease& l, std::vector<uint64_t> want_sums) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                   "kernel void sum(device const uchar* slot [[buffer(0)]], device atomic_uint* out [[buffer(1)]],"
                   " constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]], uint g [[threads_per_grid]]) {"
                   " uint s = 0; for (uint k = i; k < n; k += g) s += slot[k];"
                   " atomic_fetch_add_explicit(out, s, memory_order_relaxed); }";
  NSError* e = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
  id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sum"] error:&e];
  id<MTLCommandQueue> q = [dev newCommandQueue];
  std::vector<SlotRef> refs(l.slots.size());
  c.slot_refs(l, refs.data());
  id<MTLBuffer> out = [dev newBufferWithLength:4 * refs.size() options:MTLResourceStorageModeShared];
  memset(out.contents, 0, out.length);
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  uint32_t n = (uint32_t)kExpertBytes;
  for (size_t i = 0; i < refs.size(); ++i) {
    [enc setBuffer:(__bridge id<MTLBuffer>)c.metal_buffer(refs[i].buffer) offset:refs[i].offset atIndex:0];
    [enc setBuffer:out offset:4 * i atIndex:1];
    [enc setBytes:&n length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  for (size_t i = 0; i < refs.size(); ++i) CHECK(((uint32_t*)out.contents)[i] == (uint32_t)want_sums[i]);
}

static void test_metal_synth(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 6;
  cfg.max_buffer_bytes = 2 * kSlotBytes;
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  Lease l = get(*c, 0, {0, 1, 2, 3, 4, 5});
  std::vector<uint64_t> sums;
  for (int i = 0; i < 6; ++i) {
    uint64_t s = 0;
    const uint8_t* p = c->slot_data(l.slots[i]);
    for (uint64_t k = 0; k < kExpertBytes; ++k) s += p[k];
    sums.push_back(s);
  }
  test_metal(*c, l, sums);
  c->release(l);
  printf("metal: slots read by a kernel through slot_refs match (3 buffers)\n");
}

// contiguous: 3 buffers with one GPU slot numbering; a kernel bound to the pool buffer alone reads every slot at
// gpu_slot * kSlotBytes (the others' slots past its end), the others made resident by useResource; the device table
// holds GPU numbers; borrow stays within one buffer.
static void test_metal_contiguous(const SynthSource& src) {
  CacheConfig cfg;
  cfg.slots = 7;
  cfg.max_buffer_bytes = 3 * kSlotBytes;  // contiguous: 2 + 2 + 2 + 1 (one slot of slack in each buffer)
  cfg.contiguous = true;
  std::vector<int32_t> table(2 * 16, -1);
  cfg.device_table = table.data();
  cfg.max_layers = 2;
  cfg.max_experts = 16;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  CHECK(c);
  if (!c) { fprintf(stderr, "%s\n", err.c_str()); return; }
  CHECK(c->buffer_count() == 4 && c->gpu_numbered());
  id<MTLBuffer> b0 = (__bridge id<MTLBuffer>)c->metal_buffer(c->pool_buffer());
  for (int s = 0; s < 7; ++s) {
    const SlotRef r = c->slot_ref(s);
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)c->metal_buffer((int)r.buffer);
    CHECK(c->slot_data(s) == (uint8_t*)b.contents + r.offset);
    CHECK(r.offset + kSlotBytes <= b.length);
    CHECK(b.gpuAddress + r.offset == b0.gpuAddress + (uint64_t)c->gpu_slot(s) * kSlotBytes);
  }
  Lease l = get(*c, 0, {0, 1, 2, 3, 4, 5, 6});
  for (int i = 0; i < 7; ++i) CHECK(table[l.experts[i]] == c->gpu_slot(l.slots[i]));
  std::vector<uint64_t> sums;
  for (int i = 0; i < 7; ++i) {
    uint64_t s = 0;
    const uint8_t* p = c->slot_data(l.slots[i]);
    for (uint64_t k = 0; k < kExpertBytes; ++k) s += p[k];
    sums.push_back(s);
  }
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSString* ksrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
                    "kernel void sum(device const uchar* pool [[buffer(0)]], device atomic_uint* out [[buffer(1)]],"
                    " constant ulong2& a [[buffer(2)]], uint i [[thread_position_in_grid]], uint g [[threads_per_grid]]) {"
                    " device const uchar* slot = pool + a.y; uint s = 0; for (uint k = i; k < uint(a.x); k += g) s += slot[k];"
                    " atomic_fetch_add_explicit(out, s, memory_order_relaxed); }";
  NSError* e = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:ksrc options:nil error:&e];
  id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sum"] error:&e];
  id<MTLCommandQueue> q = [dev newCommandQueue];
  id<MTLBuffer> out = [dev newBufferWithLength:4 * 7 options:MTLResourceStorageModeShared];
  memset(out.contents, 0, out.length);
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  for (int b = 0; b < c->buffer_count(); ++b)
    if (b != c->pool_buffer()) [enc useResource:(__bridge id<MTLBuffer>)c->metal_buffer(b) usage:MTLResourceUsageRead];
  for (int i = 0; i < 7; ++i) {
    uint64_t a[2] = {kExpertBytes, (uint64_t)c->gpu_slot(l.slots[i]) * kSlotBytes};
    [enc setBuffer:b0 offset:0 atIndex:0];
    [enc setBuffer:out offset:4 * i atIndex:1];
    [enc setBytes:a length:16 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  for (int i = 0; i < 7; ++i) CHECK(((uint32_t*)out.contents)[i] == (uint32_t)sums[i]);
  c->release(l);
  // borrow: 2 slots fit buffers 0 to 2 (2 slots each) but not buffer 3 (slot 6): the highest run within a buffer is 4-5.
  int s0 = c->borrow(2);
  CHECK(s0 == 4);
  if (s0 >= 0) c->give_back(s0, 2);
  CHECK(c->borrow(3) == -1);  // no buffer holds 3
  printf("metal: contiguous pool, 4 buffers, slots read through the pool buffer by GPU number; borrow within a buffer\n");
}

// The real checkpoint: experts of the first complete layer, read by the cache, equal the named tensors' bytes.
static void test_real() {
  std::string dir = std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
  CheckpointMap m = scan_checkpoint(dir);
  int layer = -1;
  for (auto& [l, v] : m.layer) {
    if (v.size() < (size_t)kExperts) continue;
    bool ok = true;
    for (auto& x : v) ok = ok && x.present() && m.file_complete[x.ext[0].file];
    if (ok) { layer = l; break; }
  }
  if (layer < 0) { printf("real: no complete layer, skipped\n"); return; }
  ShardSource src(m, true);
  CacheConfig cfg;
  cfg.slots = 12;
  std::string err;
  auto c = ExpertCache::create(cfg, &src, &err);
  std::vector<int> ids = {0, 7, 100, 200, 383, 191};
  auto t0 = std::chrono::steady_clock::now();
  Lease l = get(*c, layer, ids);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  // Compare with the tensors read by name.
  std::vector<StTensor> ts;
  uint64_t end;
  int file = m.layer[layer][0].ext[0].file;
  read_safetensors_header(m.files[file], &ts, &end, &err);
  const char* names[6] = {"w1.weight", "w2.weight", "w3.weight", "w1.scale", "w2.scale", "w3.scale"};
  const uint64_t dst[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                           SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  int compared = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    int f = m.layer[layer][ids[i]].ext[0].file;
    int fd = open(m.files[f].c_str(), O_RDONLY);
    std::vector<StTensor> tf;
    read_safetensors_header(m.files[f], &tf, &end, &err);
    std::string pre = (layer >= kLayers ? "mtp." + std::to_string(layer - kLayers) : "layers." + std::to_string(layer)) +
                      ".ffn.experts." + std::to_string(ids[i]) + ".";
    for (int k = 0; k < 6; ++k)
      for (auto& t : tf)
        if (t.name == pre + names[k]) {
          std::vector<uint8_t> b(t.end - t.begin);
          pread(fd, b.data(), b.size(), t.begin);
          CHECK(memcmp(b.data(), c->slot_data(l.slots[i]) + dst[k], b.size()) == 0);
          ++compared;
        }
    close(fd);
  }
  CHECK(compared == 36);
  c->release(l);
  printf("real: layer %d, 6 experts (%.1f MB) in %.1f ms, 36 tensors match by name\n", layer,
         6 * kExpertBytes / 1e6, ms);
}

int main() {
  @autoreleasepool {
    std::string path = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test_cache_synth.bin";
    SynthSource src(path, 2, 16);  // 32 experts, 602 MB
    test_basic(src);
    test_eviction(src);
    test_prefetch(src);
    test_stress(src);
    test_sim_matches(src);
    test_metal_synth(src);
    test_metal_contiguous(src);
    unlink(path.c_str());
    test_real();
  }
  printf(fails ? "test_cache: FAILED (%d)\n" : "test_cache: OK\n", fails);
  return fails ? 1 : 0;
}
