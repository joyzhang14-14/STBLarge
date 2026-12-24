// The expert cache: see experts.h for the contract and docs/mac/experts.md for the design and measurements.
#import <Metal/Metal.h>

#include "cache.h"

#include "../../core/crc32c.h"
#include "../engine/fault.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace stbl::mac::experts {

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string CacheStats::str() const {
  char b[768];
  snprintf(b, sizeof b,
           "lookups %llu hits %llu (%.2f%%) misses %llu | guesses %llu: hit %llu late %llu demoted %llu "
           "abandoned %llu cancelled %llu | evictions %llu | read %.3f GB in %llu pieces, %llu errors, %llu CRC errors, moves+CRC %.2f ms | "
           "wait %.3f ms total over %llu waits (%llu blocked)",
           (unsigned long long)lookups, (unsigned long long)hits, lookups ? 100.0 * hits / lookups : 0.0,
           (unsigned long long)misses, (unsigned long long)guesses, (unsigned long long)guess_hits,
           (unsigned long long)guess_late, (unsigned long long)guess_demoted, (unsigned long long)guess_abandoned,
           (unsigned long long)guess_cancelled, (unsigned long long)evictions, bytes_read / 1e9,
           (unsigned long long)pieces_read, (unsigned long long)read_errors, (unsigned long long)crc_errors, move_seconds * 1e3, wait_seconds * 1e3,
           (unsigned long long)waits, (unsigned long long)waits_blocked);
  return b;
}

// ---- ShardSource ----

ShardSource::ShardSource(const CheckpointMap& map, bool nocache) : map_(map) {
  for (size_t i = 0; i < map.files.size(); ++i) {
    int fd = map.file_complete[i] ? open(map.files[i].c_str(), O_RDONLY) : -1;
    if (fd >= 0) {
      fcntl(fd, F_NOCACHE, nocache ? 1 : 0);
      fcntl(fd, F_RDAHEAD, 0);
    }
    fds_.push_back(fd);
  }
}

ShardSource::~ShardSource() {
  for (int fd : fds_)
    if (fd >= 0) close(fd);
}

std::vector<Extent> ShardSource::extents(int layer, int expert) const {
  const ExpertExtents* x = map_.find(layer, expert);
  if (!x) return {};
  for (auto& e : x->ext)
    if (fds_[e.file] < 0) return {};  // shard not complete
  return x->ext;
}

// ---- ExpertCache ----

ExpertCache::ExpertCache(const CacheConfig& cfg, const ExpertSource* src) : cfg_(cfg), src_(src) {}

std::unique_ptr<ExpertCache> ExpertCache::create(const CacheConfig& cfg, const ExpertSource* src, std::string* err) {
  if (cfg.slots < 2 || cfg.readers < 1 || cfg.piece_bytes < kPage || cfg.max_buffer_bytes < kSlotBytes || !src) {
    *err = "bad cache config";
    return nullptr;
  }
  std::unique_ptr<ExpertCache> c(new ExpertCache(cfg, src));
  c->gstats_on_ = getenv("STBL_MAC_GUESS_STATS") && atoi(getenv("STBL_MAC_GUESS_STATS"));
  c->slots_per_buf_ = (uint32_t)std::min<uint64_t>(cfg.slots, cfg.max_buffer_bytes / kSlotBytes);
  id<MTLDevice> dev = nil;
  if (cfg.allocate_metal) {
    dev = cfg.metal_device ? (__bridge id<MTLDevice>)cfg.metal_device : MTLCreateSystemDefaultDevice();
    if (!dev) { *err = "no Metal device"; return nullptr; }
    if ((uint64_t)c->slots_per_buf_ * kSlotBytes > dev.maxBufferLength)
      c->slots_per_buf_ = (uint32_t)(dev.maxBufferLength / kSlotBytes);
  }
  const uint32_t tail = cfg.tail_slots > 0 && cfg.tail_slots + 2 <= cfg.slots ? cfg.tail_slots : 0;
  const uint32_t head = cfg.slots - tail;
  c->tail0_ = tail ? head : cfg.slots, c->tail_n_ = tail;
  if (tail && (uint64_t)(tail + 1) * kSlotBytes > (cfg.allocate_metal ? (uint64_t)dev.maxBufferLength : UINT64_MAX)) {
    *err = "bad cache config (tail_slots past one buffer)";
    return nullptr;
  }
  // contiguous with more than one buffer: one slot fewer per buffer, so each has a slot's slack to place its first slot
  const bool contig = cfg.allocate_metal && cfg.contiguous && (c->slots_per_buf_ < head || tail > 0);
  if (contig) {
    if (c->slots_per_buf_ < 2) { *err = "bad cache config"; return nullptr; }
    c->slots_per_buf_ -= 1;
  }
  if (c->slots_per_buf_ > head) c->slots_per_buf_ = head;
  for (uint32_t done = 0; done < cfg.slots;) {
    uint32_t n = done < head ? std::min(c->slots_per_buf_, head - done) : tail;
    Buf b;
    b.bytes = (uint64_t)(n + (contig ? 1 : 0)) * kSlotBytes;
    b.slots = n;
    b.s0 = done;
    if (cfg.allocate_metal) {
      id<MTLBuffer> mb = [dev newBufferWithLength:b.bytes options:MTLResourceStorageModeShared];
      if (!mb) { *err = "MTLBuffer allocation of " + std::to_string(b.bytes) + " bytes failed"; return nullptr; }
      b.base = (uint8_t*)mb.contents;
      b.mtl = (void*)CFBridgingRetain(mb);
    } else {
      void* p = mmap(nullptr, b.bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
      if (p == MAP_FAILED) { *err = "mmap failed"; return nullptr; }
      b.base = (uint8_t*)p;
      b.host = true;
    }
    b.gslot0 = (int64_t)done;
    c->bufs_.push_back(b);
    done += n;
  }
  if (contig) {
    // The GPU slot numbers: the buffer at the lowest GPU address is the pool (slot g at g * kSlotBytes from its start);
    // each other buffer's first slot goes where that offset is a whole number of slots (within its slack).
    auto gpu = [&](int i) { return (uint64_t)((__bridge id<MTLBuffer>)c->bufs_[i].mtl).gpuAddress; };
    for (int i = 1; i < (int)c->bufs_.size(); ++i)
      if (gpu(i) < gpu(c->pool_buf_)) c->pool_buf_ = i;
    for (int i = 0; i < (int)c->bufs_.size(); ++i) {
      Buf& b = c->bufs_[i];
      const uint64_t delta = gpu(i) - gpu(c->pool_buf_);
      b.first = (kSlotBytes - delta % kSlotBytes) % kSlotBytes;
      b.gslot0 = (int64_t)((delta + b.first) / kSlotBytes);
      if (b.first % kPage) { *err = "a slot buffer's GPU address is not page-aligned"; return nullptr; }
      if (b.gslot0 + b.slots > INT32_MAX) { *err = "the slot buffers are too far apart on the GPU"; return nullptr; }
    }
    c->contig_ = true;
  }
  c->slots_.reset(new Slot[cfg.slots]);
  c->where_.assign((size_t)cfg.max_layers * cfg.max_experts, -1);
  c->heat_.assign(c->where_.size(), 0.0);
  for (int i = 0; i < cfg.readers; ++i) c->readers_.emplace_back([p = c.get()] { p->reader_main(); });
  return c;
}

ExpertCache::~ExpertCache() {
  if (gstats_on_) {
    const char* nm[4] = {"demand", "router guess", "stall-time guess", "lookahead"};
    for (int i = 1; i < 4; ++i) {
      const GStat& g = gs_[i];
      if (!g.issued) continue;
      fprintf(stderr,
              "guess stats: %s: issued %llu (%.1f GB) | routed: landed %llu, reading %llu (%.1f GB read by then) | not "
              "routed: landed %llu (%.1f GB), reading %llu (%.1f GB read), cancelled %llu; %.1f GB never read; %llu of "
              "them dropped by a later guess\n",
              nm[i], (unsigned long long)g.issued, g.issued_b / 1e9, (unsigned long long)g.hit, (unsigned long long)g.late,
              g.late_b / 1e9, (unsigned long long)g.drop_ready, g.drop_ready_b / 1e9, (unsigned long long)g.drop_reading,
              g.drop_reading_b / 1e9, (unsigned long long)g.drop_cancel, g.drop_saved_b / 1e9,
              (unsigned long long)g.replaced);
      fprintf(stderr, "guess stats: %s by list index: issued/routed/GB read not routed:", nm[i]);
      for (int r = 0; r < 32; ++r)
        if (rs_[i][r].issued)
          fprintf(stderr, " %d:%llu/%llu/%.1f", r, (unsigned long long)rs_[i][r].issued,
                  (unsigned long long)rs_[i][r].routed, rs_[i][r].wasted_b / 1e9);
      fputc('\n', stderr);
    }
    fprintf(stderr, "demand latency (ms, count) by guess pieces in flight x demand pieces ahead (0 / 1-5 / 6+):");
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 3; ++j)
        if (lat_n_[i][j]) fprintf(stderr, " g%d,%s %.2f/%llu", i, j == 0 ? "0" : j == 1 ? "1-5" : "6+",
                                  lat_s_[i][j] * 1e3 / lat_n_[i][j], (unsigned long long)lat_n_[i][j]);
    fputc('\n', stderr);
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_readers_.notify_all();
  for (auto& t : readers_) t.join();
  for (auto& b : bufs_) {
    if (b.host) munmap(b.base, b.bytes);
    else if (b.mtl) CFRelease(b.mtl);
  }
}

uint8_t* ExpertCache::slot_data(int slot) const {
  const Buf& b = bufs_[buf_of(slot)];
  return b.base + b.first + (uint64_t)(slot - b.s0) * kSlotBytes;
}

SlotRef ExpertCache::slot_ref(int slot) const {
  const int i = buf_of(slot);
  const Buf& b = bufs_[i];
  return {(uint32_t)i, b.first + (uint64_t)(slot - b.s0) * kSlotBytes};
}

int ExpertCache::gpu_slot(int slot) const {
  if (!contig_) return slot;
  const Buf& b = bufs_[buf_of(slot)];
  return (int)(b.gslot0 + (slot - b.s0));
}

void ExpertCache::begin_step(int64_t position) {
  std::lock_guard<std::mutex> g(mu_);
  position_ = position;
}

void ExpertCache::add_heat(int layer, const int* experts, const float* weight, int n) {
  std::lock_guard<std::mutex> g(mu_);
  for (int i = 0; i < n; ++i)
    if (layer >= 0 && layer < cfg_.max_layers && experts[i] >= 0 && experts[i] < cfg_.max_experts && weight[i] > 0)
      note_route_locked(key(layer, experts[i]), weight[i]);
}

void ExpertCache::set_scan_all(bool on) {
  std::lock_guard<std::mutex> g(mu_);
  scan_all_ = on;
}

void ExpertCache::note_route_locked(int k, double weight) {
  double x = (double)(position_ - pos0_) / cfg_.half_life;
  if (x > 600) {  // renormalise: counts are relative, only their order matters
    double f = std::exp(-x);
    for (auto& h : heat_) h *= f;
    pos0_ = position_;
    x = 0;
  }
  heat_[k] += weight * std::exp(x);
}

int ExpertCache::take_slot_locked() {
  if (!free_.empty()) {
    int s = free_.back();
    free_.pop_back();
    return s;
  }
  if (int s = next_unused_locked(); s >= 0) return s;
  // Evictable: landed (or failed) and not pinned. Among the coldest tail by last use, the lowest decayed count.
  std::vector<std::pair<uint64_t, int>> ev;
  ev.reserve(cfg_.slots);
  for (uint32_t s = 0; s < cfg_.slots; ++s) {
    const Slot& x = slots_[s];
    if (x.pins == 0 && (x.st == St::Ready || x.st == St::Failed)) ev.push_back({x.last_use, (int)s});
  }
  if (ev.empty()) return -1;
  size_t tail = scan_all_ ? ev.size() : std::max<size_t>(1, (size_t)(cfg_.tail_frac * ev.size()));
  if (tail < ev.size()) std::nth_element(ev.begin(), ev.begin() + tail, ev.end());
  int best = -1;
  double best_h = 0;
  for (size_t i = 0; i < std::min(tail, ev.size()); ++i) {
    const Slot& x = slots_[ev[i].second];
    double h = x.key >= 0 ? heat_[x.key] : -1;
    if (best < 0 || h < best_h || (h == best_h && x.last_use < slots_[best].last_use)) {
      best = ev[i].second;
      best_h = h;
    }
  }
  Slot& v = slots_[best];
  if (v.key >= 0 && where_[v.key] == best) where_[v.key] = -1;
  if (v.key >= 0 && cfg_.device_table && cfg_.device_table[v.key] == gpu_slot(best)) cfg_.device_table[v.key] = -1;
  if (v.guess) {
    v.guess = false;
    guessed_.erase(std::find(guessed_.begin(), guessed_.end(), best));
  }
  v.key = -1;
  v.st = St::Free;
  ++st_.evictions;
  return best;
}

bool ExpertCache::start_read_locked(int s, int k, bool demand) {
  std::vector<Extent> ext = src_->extents(k / cfg_.max_experts, k % cfg_.max_experts);
  if (ext.empty()) return false;
  // Aligned reads (two extents, the checkpoint's layout): each extent is read as the 4 KiB-aligned range around it,
  // to a 4 KiB-aligned place in the slot, and moved down by its misalignment afterwards.
  const bool align = cfg_.aligned_reads && ext.size() == 2;
  std::vector<Extent> pieces;
  std::vector<uint64_t> need;
  std::vector<Fixup> fixups;
  for (auto& e : ext) {
    uint64_t head = align ? e.off % kDirectAlign : 0;
    uint64_t off = e.off - head;
    uint64_t len = align ? (head + e.len + kDirectAlign - 1) / kDirectAlign * kDirectAlign : e.len;
    if (head) fixups.push_back({e.dst + head, e.dst, e.len});
    const uint64_t pb = !demand && cfg_.guess_piece_bytes ? cfg_.guess_piece_bytes : cfg_.piece_bytes;
    const uint64_t piece = align ? pb / kDirectAlign * kDirectAlign : pb;
    for (uint64_t o = 0; o < len; o += piece) {
      uint64_t n = std::min(piece, len - o);
      pieces.push_back({e.file, off + o, n, e.dst + o});
      // Bytes that must be there: up to the extent's real end.
      uint64_t real_end = head + e.len;
      need.push_back(o >= real_end ? 0 : std::min(n, real_end - o));
    }
  }
  Slot& x = slots_[s];
  x.key = k;
  x.st = St::Reading;
  x.claimed_bytes = 0, x.total_bytes = 0;
  for (auto& p : pieces) x.total_bytes += p.len;
  x.src = 0;
  x.guess = !demand;
  x.abandoned = false;
  x.demand = demand;
  ++x.gen;
  x.pieces.reset(new Piece[pieces.size()]);
  x.n_pieces = (int)pieces.size();
  for (size_t i = 0; i < pieces.size(); ++i) {
    x.pieces[i].e = pieces[i];
    x.pieces[i].need = need[i];
  }
  x.fixups = std::move(fixups);
  x.pending = (int)pieces.size();
  x.failed = false;
  where_[k] = s;
  auto& q = demand ? demand_q_ : guess_q_;
  x.lat_bin = -1;
  if (demand && gstats_on_) lat_start_locked(s);
  for (int i = 0; i < x.n_pieces; ++i) q.push_back({s, x.gen, i});
  cv_readers_.notify_all();
  return true;
}

void ExpertCache::promote_locked(int s) {
  Slot& x = slots_[s];
  if (x.demand) return;
  x.demand = true;
  if (gstats_on_) lat_start_locked(s);
  for (int i = 0; i < x.n_pieces; ++i)
    if (!x.pieces[i].claimed) demand_q_.push_back({s, x.gen, i});
  cv_readers_.notify_all();
}

void ExpertCache::lat_start_locked(int s) {
  Slot& x = slots_[s];
  const size_t ahead = demand_q_.size();
  x.t_demand = now_s();
  x.lat_bin = std::min(guess_inflight_, 3) * 3 + (ahead == 0 ? 0 : ahead <= 5 ? 1 : 2);
}

void ExpertCache::gstat_drop_locked(int s, bool replaced) {
  Slot& x = slots_[s];
  GStat& g = gs_[x.src & 3];
  if (replaced) ++g.replaced;
  rs_[x.src & 3][x.rank & 31].wasted_b += x.st == St::Ready ? x.total_bytes : x.claimed_bytes;
  if (x.st == St::Ready) {
    ++g.drop_ready, g.drop_ready_b += x.total_bytes;
  } else if (x.st == St::Reading) {
    if (x.claimed_bytes) ++g.drop_reading;
    else ++g.drop_cancel;
    g.drop_reading_b += x.claimed_bytes, g.drop_saved_b += x.total_bytes - x.claimed_bytes;
  }
}

void ExpertCache::drop_guess_locked(int s) {
  Slot& x = slots_[s];
  x.guess = false;
  guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
  if (x.st == St::Ready) {
    x.last_use = 0;  // demoted to the cold end
    ++st_.guess_demoted;
    return;
  }
  if (x.st != St::Reading) return;
  int claimed_now = 0;
  for (int i = 0; i < x.n_pieces; ++i)
    if (!x.pieces[i].claimed) {
      x.pieces[i].claimed = 1;
      ++claimed_now;
    }
  x.pending -= claimed_now;
  where_[x.key] = -1;
  if (x.pending == 0) {  // nothing in flight: cancelled
    x.key = -1;
    x.st = St::Free;
    free_.push_back(s);
    ++st_.guess_cancelled;
  } else {  // pieces in flight: the slot is freed when they land
    x.abandoned = true;
    ++st_.guess_abandoned;
  }
}

void ExpertCache::finish_slot_locked(int s) {
  Slot& x = slots_[s];
  if (x.abandoned) {
    x.abandoned = false;
    x.key = -1;
    x.st = St::Free;
    free_.push_back(s);
  } else if (x.failed) {
    if (x.key >= 0 && where_[x.key] == s) where_[x.key] = -1;
    x.st = St::Failed;
    if (x.guess) {
      x.guess = false;
      guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
    }
  } else {
    x.st = St::Ready;
    if (x.lat_bin >= 0) {
      lat_n_[x.lat_bin / 3][x.lat_bin % 3]++, lat_s_[x.lat_bin / 3][x.lat_bin % 3] += now_s() - x.t_demand;
      x.lat_bin = -1;
    }
    // The bytes are in place (written by this process's reader threads, ordered before this store by the lock).
    if (cfg_.device_table) __atomic_store_n(&cfg_.device_table[x.key], gpu_slot(s), __ATOMIC_RELEASE);
  }
  cv_done_.notify_all();
}

void ExpertCache::reader_main() {
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    auto can_demand = [&] { return !demand_q_.empty() && (!hold_ || inflight_ < cfg_.hold_inflight); };
    auto can_guess = [&] { return !hold_ && !guess_q_.empty() && guess_inflight_ < cfg_.guess_readers; };
    cv_readers_.wait(lk, [&] { return stop_ || can_demand() || can_guess(); });
    if (stop_) return;
    const bool is_guess = !can_demand();
    auto& q = is_guess ? guess_q_ : demand_q_;
    Job j = q.front();
    q.pop_front();
    Slot& x = slots_[j.slot];
    if (x.gen != j.gen || x.st != St::Reading || x.pieces[j.piece].claimed) continue;
    x.pieces[j.piece].claimed = 1;
    Extent e = x.pieces[j.piece].e;
    x.claimed_bytes += e.len;
    const uint64_t need = x.pieces[j.piece].need;
    uint8_t* dst = slot_data(j.slot) + e.dst;
    int fd = src_->fd(e.file);
    ++inflight_;
    if (is_guess) ++guess_inflight_;
    lk.unlock();
    uint64_t got = 0;
    bool ok = true;
    while (got < e.len) {
      ssize_t r = pread(fd, dst + got, e.len - got, e.off + got);
      if (r < 0 || (r == 0 && got < need)) { ok = false; break; }
      if (r == 0) break;  // end of file inside the alignment padding
      got += r;
    }
    lk.lock();
    if (ok && !x.guess && fault::hit(fault::kExpertRead)) ok = false;  // stbl_mac_fault (tests): a read someone pinned
    if (--inflight_ < cfg_.hold_inflight && hold_) cv_readers_.notify_one();
    if (is_guess && guess_inflight_-- == cfg_.guess_readers && !guess_q_.empty()) cv_readers_.notify_one();
    st_.bytes_read += got;
    ++st_.pieces_read;
    if (!ok) {
      x.failed = true;
      ++st_.read_errors;
    }
    const uint32_t want_crc = cfg_.verify_crc ? src_->crc(x.key / cfg_.max_experts, x.key % cfg_.max_experts) : 0;
    if (x.pending == 1 && !x.failed && !x.abandoned && (!x.fixups.empty() || want_crc)) {
      // The last piece: move the aligned reads into place (and check the CRC), outside the lock. `pending` stays 1
      // until done, so the slot stays Reading: it cannot be evicted, cancelled or reused meanwhile (a drop marks it
      // abandoned and finish_slot_locked frees it).
      std::vector<Fixup> fx = x.fixups;
      uint8_t* base = slot_data(j.slot);
      lk.unlock();
      double t0 = now_s();
      for (auto& f : fx) memmove(base + f.to, base + f.from, f.len);
      bool crc_ok = !want_crc || stblcrc::crc32c(0, base, kSlotBytes) == want_crc;
      double dt = now_s() - t0;
      lk.lock();
      st_.move_seconds += dt;
      if (!crc_ok) {
        x.failed = true;
        ++st_.crc_errors;
      }
    }
    if (--x.pending == 0) finish_slot_locked(j.slot);
  }
}

int ExpertCache::prefetch(int layer, const int* experts, int n, int src) {
  std::lock_guard<std::mutex> g(mu_);
  // Replace this layer's earlier, unrouted guesses that are not guessed again.
  std::vector<int> old;
  for (int s : guessed_)
    if (slots_[s].key / cfg_.max_experts == layer) old.push_back(s);
  for (int s : old) {
    bool again = false;
    for (int i = 0; i < n; ++i) again = again || key(layer, experts[i]) == slots_[s].key;
    if (!again) {
      if (gstats_on_) gstat_drop_locked(s, true);
      drop_guess_locked(s);
    }
  }
  int issued = 0;
  for (int i = 0; i < n; ++i) {
    if (layer < 0 || layer >= cfg_.max_layers || experts[i] < 0 || experts[i] >= cfg_.max_experts) continue;
    int k = key(layer, experts[i]);
    if (where_[k] >= 0) continue;
    int s = take_slot_locked();
    if (s < 0) break;
    if (!start_read_locked(s, k, false)) {
      free_.push_back(s);
      continue;
    }
    slots_[s].last_use = tick_;
    slots_[s].src = src;
    slots_[s].rank = i;
    rs_[src & 3][i & 31].issued++;
    gs_[src & 3].issued++, gs_[src & 3].issued_b += slots_[s].total_bytes;
    guessed_.push_back(s);
    ++st_.guesses;
    ++issued;
  }
  return issued;
}

Lease ExpertCache::acquire(int layer, const int* experts, int n) {
  std::lock_guard<std::mutex> g(mu_);
  ++tick_;
  Lease l;
  l.experts.assign(experts, experts + n);
  l.slots.assign(n, -1);
  // First pin every expert of this lease that is present (landed or reading): a miss below must not evict a hit of the
  // same lease, which the GPU's pass 0 may be reading already (the engine's device lookup runs before this acquire).
  std::vector<int> pre;
  pre.reserve(n);
  for (int i = 0; i < n; ++i) {
    const int e = experts[i];
    if (layer < 0 || layer >= cfg_.max_layers || e < 0 || e >= cfg_.max_experts) continue;
    const int s0 = where_[key(layer, e)];
    if (s0 >= 0 && (slots_[s0].st == St::Ready || slots_[s0].st == St::Reading)) slots_[s0].pins++, pre.push_back(s0);
  }
  for (int i = 0; i < n; ++i) {
    int e = experts[i];
    if (layer < 0 || layer >= cfg_.max_layers || e < 0 || e >= cfg_.max_experts) goto fail;
    int k = key(layer, e);
    int dup = -1;
    for (int j = 0; j < i; ++j)
      if (experts[j] == e) dup = l.slots[j];
    int s = dup >= 0 ? dup : where_[k];
    if (dup < 0) {
      ++st_.lookups;
      note_route_locked(k);
      if (s >= 0 && slots_[s].st == St::Ready) {
        ++st_.hits;
        if (slots_[s].guess) {
          ++st_.guess_hits;
          gs_[slots_[s].src & 3].hit++;
          rs_[slots_[s].src & 3][slots_[s].rank & 31].routed++;
          slots_[s].guess = false;
          guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
        }
      } else if (s >= 0 && slots_[s].st == St::Reading) {
        ++st_.misses;
        if (slots_[s].guess) {
          ++st_.guess_late;
          gs_[slots_[s].src & 3].late++, gs_[slots_[s].src & 3].late_b += slots_[s].claimed_bytes;
          rs_[slots_[s].src & 3][slots_[s].rank & 31].routed++;
          slots_[s].guess = false;
          guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
        }
        promote_locked(s);
      } else {
        ++st_.misses;
        s = take_slot_locked();
        if (s < 0) goto fail;
        if (!start_read_locked(s, k, true)) {
          free_.push_back(s);
          goto fail;
        }
      }
    }
    slots_[s].pins++;
    slots_[s].last_use = tick_;
    l.slots[i] = s;
  }
  {
    // This layer's guesses that it did not route to.
    std::vector<int> old;
    for (int s : guessed_)
      if (slots_[s].key / cfg_.max_experts == layer) old.push_back(s);
    for (int s : old) {
      if (gstats_on_) gstat_drop_locked(s, false);
      drop_guess_locked(s);
    }
  }
  for (int s : pre) slots_[s].pins--;
  l.layer = layer;
  return l;
fail:
  if (getenv("STBL_DEBUG_ACQUIRE")) {
    int nf = 0, nr = 0, nrd = 0, np = 0, nb = 0, nfl = 0;
    for (uint32_t q = 0; q < cfg_.slots; ++q) {
      const Slot& x = slots_[q];
      nf += x.st == St::Free, nr += x.st == St::Ready, nrd += x.st == St::Reading, nfl += x.st == St::Failed, np += x.pins > 0;
      nb += !borrowed_.empty() && borrowed_[q];
    }
    fprintf(stderr, "acquire fail: layer %d n %d slots %u free %d ready %d reading %d failed %d pinned %d borrowed %d free_list %zu\n",
            layer, n, cfg_.slots, nf, nr, nrd, nfl, np, nb, free_.size());
  }
  for (int s : pre) slots_[s].pins--;
  for (int s : l.slots)
    if (s >= 0) slots_[s].pins--;
  return Lease{};
}

bool ExpertCache::wait(const Lease& l) {
  if (!l.valid()) return false;
  std::unique_lock<std::mutex> lk(mu_);
  double t0 = now_s();
  bool blocked = false, ok = true;
  for (;;) {
    bool all = true;
    for (int s : l.slots) {
      if (slots_[s].st == St::Failed) ok = false;
      all = all && slots_[s].st != St::Reading;
    }
    if (all) break;
    blocked = true;
    cv_done_.wait(lk);
  }
  ++st_.waits;
  if (blocked) {
    ++st_.waits_blocked;
    st_.wait_seconds += now_s() - t0;
  }
  return ok;
}

bool ExpertCache::wait_for(const Lease& l, uint64_t timeout_ns, std::string* err, const std::atomic<int64_t>* stop) {
  if (!l.valid()) { *err = "invalid lease"; return false; }
  std::unique_lock<std::mutex> lk(mu_);
  double t0 = now_s();
  auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
  bool blocked = false, ok = true;
  for (;;) {
    bool all = true;
    for (int s : l.slots) {
      if (slots_[s].st == St::Failed) ok = false;
      all = all && slots_[s].st != St::Reading;
    }
    if (all) break;
    blocked = true;
    if (stop) {  // stbl_cancel: looked at every 20 ms
      if (stop->load(std::memory_order_relaxed)) {
        *err = "cancelled";
        ok = false;
        break;
      }
      const auto tick = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
      if (timeout_ns == 0 || tick < deadline) {
        cv_done_.wait_until(lk, tick);
        continue;
      }
    }
    if (timeout_ns == 0) cv_done_.wait(lk);
    else if (cv_done_.wait_until(lk, deadline) == std::cv_status::timeout) {
      *err = "expert read timed out after " + std::to_string(timeout_ns / 1000000) + " ms";
      ok = false;
      break;
    }
  }
  ++st_.waits;
  if (blocked) {
    ++st_.waits_blocked;
    st_.wait_seconds += now_s() - t0;
  }
  if (!ok && err->empty()) *err = "an expert read failed";
  return ok;
}

int ExpertCache::pending(const Lease& l) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<int> seen;
  for (int s : l.slots)
    if (slots_[s].st == St::Reading && std::find(seen.begin(), seen.end(), s) == seen.end()) seen.push_back(s);
  return (int)seen.size();
}

void ExpertCache::hold_guesses(bool on) {
  {
    std::lock_guard<std::mutex> g(mu_);
    hold_ = on;
  }
  cv_readers_.notify_all();
}

int ExpertCache::free_slots() const {
  std::lock_guard<std::mutex> g(mu_);
  int shed = 0;
  if (tail_shed_)
    for (uint32_t s = std::max(next_unused_, tail0_); s < cfg_.slots; ++s) shed++;
  return (int)(cfg_.slots - next_unused_ + free_.size()) - shed;
}

int ExpertCache::warm(const int* layers, const int* experts, int n) {
  std::lock_guard<std::mutex> g(mu_);
  int started = 0;
  for (int i = 0; i < n; ++i) {
    if (layers[i] < 0 || layers[i] >= cfg_.max_layers || experts[i] < 0 || experts[i] >= cfg_.max_experts) continue;
    int k = key(layers[i], experts[i]);
    if (where_[k] >= 0) continue;
    int s;
    if (!free_.empty()) { s = free_.back(); free_.pop_back(); }
    else if ((s = next_unused_locked()) < 0) break;
    if (!start_read_locked(s, k, false)) { free_.push_back(s); continue; }
    slots_[s].guess = false;  // not a guess: kept like a routed expert
    slots_[s].last_use = tick_;
    ++started;
  }
  return started;
}

int ExpertCache::keys(uint64_t* out, int cap) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<std::pair<double, int>> v;
  for (uint32_t s = 0; s < cfg_.slots; ++s)
    if (slots_[s].st == St::Ready && slots_[s].key >= 0) v.push_back({-heat_[slots_[s].key], slots_[s].key});
  std::sort(v.begin(), v.end());
  int n = std::min<int>(cap, (int)v.size());
  for (int i = 0; i < n; ++i)
    out[i] = ((uint64_t)(v[i].second / cfg_.max_experts) << 32) | (uint64_t)(v[i].second % cfg_.max_experts);
  return n;
}

void ExpertCache::slot_refs(const Lease& l, SlotRef* out) const {
  for (size_t i = 0; i < l.slots.size(); ++i) out[i] = slot_ref(l.slots[i]);
}

void ExpertCache::release(Lease& l) {
  if (!l.valid()) return;
  std::lock_guard<std::mutex> g(mu_);
  for (int s : l.slots) slots_[s].pins--;
  l.layer = -1;
}

Lease ExpertCache::pin_ahead(int layer, const int* experts, int n, int* started) {
  std::lock_guard<std::mutex> g(mu_);
  Lease l;
  int st = 0;
  for (int i = 0; i < n; ++i) {
    const int e = experts[i];
    if (layer < 0 || layer >= cfg_.max_layers || e < 0 || e >= cfg_.max_experts) continue;
    if (std::find(l.experts.begin(), l.experts.end(), e) != l.experts.end()) continue;
    const int k = key(layer, e);
    int s = where_[k];
    if (s >= 0 && (slots_[s].st == St::Ready || slots_[s].st == St::Reading)) {
      if (slots_[s].guess) {  // pinned now: no longer a guess a later prefetch or acquire may drop
        slots_[s].guess = false;
        guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
      }
    } else {
      s = take_slot_locked();
      if (s < 0) break;
      if (!start_read_locked(s, k, false)) {
        free_.push_back(s);
        continue;
      }
      slots_[s].guess = false;
      ++st;
    }
    slots_[s].pins++;
    slots_[s].last_use = tick_;
    l.experts.push_back(e);
    l.slots.push_back(s);
  }
  if (started) *started = st;
  l.layer = layer;
  return l;
}

int ExpertCache::next_unused_locked() {
  while (next_unused_ < cfg_.slots && !borrowed_.empty() && borrowed_[next_unused_]) ++next_unused_;
  return next_unused_ < cfg_.slots ? (int)next_unused_++ : -1;
}

int ExpertCache::borrow(int m) {
  std::lock_guard<std::mutex> g(mu_);
  if (m <= 0 || m > (int)cfg_.slots) return -1;
  if (borrowed_.empty()) borrowed_.assign(cfg_.slots, 0);
  for (int s0 = (int)cfg_.slots - m; s0 >= 0; --s0) {
    int bad = -1;
    if (buf_of(s0) != buf_of(s0 + m - 1)) {  // across two buffers
      s0 = (int)bufs_[buf_of(s0 + m - 1)].s0 - m + 1;
      continue;
    }
    for (int s = s0 + m - 1; s >= s0 && bad < 0; --s)
      if (borrowed_[s] || slots_[s].pins > 0 || slots_[s].st == St::Reading) bad = s;
    if (bad >= 0) {
      s0 = bad - m + 1;  // the next window to try ends below the bad slot
      continue;
    }
    for (int s = s0; s < s0 + m; ++s) {
      Slot& x = slots_[s];
      if (x.key >= 0) {
        if (where_[x.key] == s) where_[x.key] = -1;
        if (cfg_.device_table && cfg_.device_table[x.key] == gpu_slot(s)) cfg_.device_table[x.key] = -1;
      }
      if (x.guess) {
        x.guess = false;
        guessed_.erase(std::find(guessed_.begin(), guessed_.end(), s));
      }
      x.key = -1;
      x.st = St::Free;
      borrowed_[s] = 1;
    }
    free_.erase(std::remove_if(free_.begin(), free_.end(), [&](int s) { return s >= s0 && s < s0 + m; }), free_.end());
    return s0;
  }
  return -1;
}

void ExpertCache::give_back(int s0, int m) {
  std::lock_guard<std::mutex> g(mu_);
  if (s0 < 0 || borrowed_.empty()) return;
  for (int s = s0; s < s0 + m && s < (int)cfg_.slots; ++s) {
    if (!borrowed_[s]) continue;
    borrowed_[s] = 0;
    if ((uint32_t)s < next_unused_) free_.push_back(s);
  }
}

bool ExpertCache::shed_tail(bool on, std::string* err) {
  std::unique_lock<std::mutex> lk(mu_);
  if (!tail_n_ || bufs_.back().host) { *err = "the expert cache has no tail buffer"; return false; }
  if (pool_buf_ == (int)bufs_.size() - 1) { *err = "the tail buffer is the pool's (lowest on the GPU): it cannot go"; return false; }
  if (on == tail_shed_) return true;
  const int s0 = (int)tail0_, m = (int)tail_n_;
  Buf& b = bufs_.back();
  if (!on) {
    if (!b.host) {
      // a new buffer: its GPU address decides where its first slot goes, as at create (contiguous numbering)
      id<MTLBuffer> pool = (__bridge id<MTLBuffer>)bufs_[pool_buf_].mtl;
      id<MTLBuffer> mb = [pool.device newBufferWithLength:b.bytes options:MTLResourceStorageModeShared];
      if (!mb) { *err = "MTLBuffer allocation of " + std::to_string(b.bytes) + " bytes failed"; return false; }
      if (mb.gpuAddress < pool.gpuAddress) {
        *err = "the tail's new buffer lies below the pool on the GPU; it stays out";
        return false;
      }
      const uint64_t delta = mb.gpuAddress - pool.gpuAddress;
      const uint64_t first = (kSlotBytes - delta % kSlotBytes) % kSlotBytes;
      if (first % kPage || (delta + first) / kSlotBytes + b.slots > INT32_MAX) {
        *err = "the tail's new buffer cannot be numbered with the pool's slots; it stays out";
        return false;
      }
      b.first = first, b.gslot0 = (int64_t)((delta + first) / kSlotBytes);
      b.base = (uint8_t*)mb.contents;
      b.mtl = (void*)CFBridgingRetain(mb);
    }
    tail_shed_ = false;
    lk.unlock();
    give_back(s0, m);
    return true;
  }
  if (borrowed_.empty()) borrowed_.assign(cfg_.slots, 0);
  for (int s = s0; s < s0 + m; ++s) {
    if (borrowed_[s]) { *err = "a tail slot is borrowed"; return false; }
    if (slots_[s].pins > 0) { *err = "a tail slot is pinned"; return false; }
    if (slots_[s].guess) drop_guess_locked(s);  // a reading guess: abandoned, freed when its pieces in flight land
  }
  // demand reads into the tail (none between forwards) and abandoned guesses' pieces in flight: wait for them to land
  for (;;) {
    bool reading = false;
    for (int s = s0; s < s0 + m && !reading; ++s) reading = slots_[s].st == St::Reading;
    if (!reading) break;
    cv_done_.wait(lk);
  }
  for (int s = s0; s < s0 + m; ++s) {
    Slot& x = slots_[s];
    if (x.pins > 0) { *err = "a tail slot is pinned"; return false; }
    if (x.key >= 0) {
      if (where_[x.key] == s) where_[x.key] = -1;
      if (cfg_.device_table && cfg_.device_table[x.key] == gpu_slot(s)) cfg_.device_table[x.key] = -1;
    }
    x.key = -1;
    x.st = St::Free;
    borrowed_[s] = 1;
  }
  free_.erase(std::remove_if(free_.begin(), free_.end(), [&](int s) { return s >= s0 && s < s0 + m; }), free_.end());
  // the buffer goes (its memory back to the system once the GPU is done with it and nothing else holds it: the store
  // takes it out of the pool's reach); purgeable-empty did not free anything (tests/mac/ane/test_purge.mm)
  if (b.mtl) {
    if (getenv("STBL_MAC_PREFILL_VERBOSE")) fprintf(stderr, "stbl: experts: the tail's buffer: %ld references before its release\n", (long)CFGetRetainCount(b.mtl));
    CFRelease(b.mtl);
  }
  b.mtl = nullptr, b.base = nullptr;
  tail_shed_ = true;
  return true;
}

bool ExpertCache::cached(int layer, int expert) const {
  std::lock_guard<std::mutex> g(mu_);
  int s = where_[key(layer, expert)];
  return s >= 0 && slots_[s].st == St::Ready;
}

CacheStats ExpertCache::stats() const {
  std::lock_guard<std::mutex> g(mu_);
  return st_;
}

void ExpertCache::pin_counts(int* pinned, int* reading) const {
  std::lock_guard<std::mutex> g(mu_);
  int p = 0, r = 0;
  for (uint32_t s = 0; s < cfg_.slots; ++s) p += slots_[s].pins > 0, r += slots_[s].st == St::Reading;
  *pinned = p, *reading = r;
}

int ExpertCache::verify(uint64_t* bad, int cap) const {
  std::lock_guard<std::mutex> g(mu_);
  int n = 0, checked = 0;
  for (uint32_t s = 0; s < cfg_.slots; ++s) {
    const Slot& x = slots_[s];
    if (x.st != St::Ready || x.key < 0) continue;
    const uint32_t want = src_->crc(x.key / cfg_.max_experts, x.key % cfg_.max_experts);
    if (!want) continue;
    ++checked;
    if (stblcrc::crc32c(0, slot_data(s), kSlotBytes) != want) {
      if (n < cap) bad[n] = (uint64_t)(x.key / cfg_.max_experts) << 32 | (uint64_t)(x.key % cfg_.max_experts);
      ++n;
    }
  }
  return checked ? n : -1;
}

std::string ExpertCache::debug_state() const {
  std::lock_guard<std::mutex> g(mu_);
  int rd = 0, rdg = 0, ab = 0, pn = 0;
  for (uint32_t s = 0; s < cfg_.slots; ++s) {
    const Slot& x = slots_[s];
    if (x.st == St::Reading) ++rd, rdg += !x.demand, ab += x.abandoned;
    pn += x.pins > 0;
  }
  char b[256];
  snprintf(b, sizeof b, "demand_q %zu guess_q %zu inflight %d guess_inflight %d guessed %zu reading %d (not demand %d, abandoned %d) pinned %d hold %d",
           demand_q_.size(), guess_q_.size(), (int)inflight_, (int)guess_inflight_, guessed_.size(), rd, rdg, ab, pn, (int)hold_);
  return b;
}

void ExpertCache::reset_stats() {
  std::lock_guard<std::mutex> g(mu_);
  st_ = CacheStats{};
}

}  // namespace stbl::mac::experts
