// The SSD expert stream of DeepSeek-V4.1-Flash-1214 on Apple silicon: routed experts read with pread from the
// checkpoint's shards into slots of a few shared MTLBuffers, cached across steps, prefetched from guesses.
//
// Use, per MoE layer of a step (all calls from one engine thread; reader threads are internal):
//
//   cache.begin_step(position);                       // once per step: the clock of the eviction heat
//   cache.prefetch(layer + 1, guesses, n);            // optional: experts the next layer will probably route to
//   Lease l = cache.acquire(layer, ids, n);           // pins the experts, starts demand reads of the misses
//   cache.wait(l);                                    // blocks until every expert of the lease is in its slot
//   cache.slot_refs(l, refs);                         // (buffer, byte offset) per expert for the kernels
//   ... encode the expert kernels, commit ...
//   cache.release(l);                                 // after the GPU has finished reading the slots
//
// The design follows the CUDA engine (stbl/core/expert_store.cu, evict_scan.cu, moe_sched.cu, guess_front.cu):
//   - eviction: among the coldest `tail_frac` of evictable slots by last use, the one with the lowest decayed
//     routing count, count += exp((position - pos0) / half_life), half_life 128 positions;
//   - a guess that its layer then routes to is a hit if landed, else its unread pieces move to the demand queue;
//     a guess its layer does not route to is demoted to the cold end if landed, abandoned (slot freed once its
//     in-flight pieces land) if reading, cancelled if not started;
//   - demand pieces are read before guessed pieces; a piece already being read is never cancelled.
// See docs/mac/experts.md.
#pragma once
#include "layout.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace stbl::mac::experts {

struct CacheConfig {
  uint32_t slots = 256;                    // number of expert slots (kSlotBytes each)
  uint64_t max_buffer_bytes = 16ull << 30;  // slots are spread over MTLBuffers of at most this size
  // With more than one buffer: one GPU numbering of the slots (gpu_slot), slot g at g * kSlotBytes from the GPU address
  // of pool_buffer(), the buffer at the lowest GPU address, so that a kernel given that buffer alone reaches every slot
  // (the others' slots lie past its end: an encoder whose kernels read slots must useResource the other buffers). Each
  // buffer then holds one slot fewer and places its first slot (within that slot's slack) where its offset from the pool
  // buffer is a whole number of slots. device_table holds GPU slot numbers. One buffer: as without it.
  bool contiguous = false;
  // > 0: the last tail_slots slots in a buffer of their own (contiguous numbering), which shed_tail can hand back to the
  // system while the slots are out of the cache (the ANE helper's memory during an ANE prefill, docs/mac/ane.md)
  uint32_t tail_slots = 0;
  int readers = 4;                         // reader threads (4 pieces of 4 MiB in flight already reach the SSD's rate)
  // guessed pieces in flight at most: one reader always free for a stalled layer's demand pieces (4 readers, 3 for
  // guesses: forced rounds +0.1 to +1.3% on 7 samples, same tokens; 5 or 6 readers with 3 for guesses were flat)
  int guess_readers = 3;
  int hold_inflight = 1;                   // while held (hold_guesses): demand pieces in flight at most, no guesses
  uint64_t piece_bytes = 4ull << 20;       // reads are split into pieces of at most this size
  uint64_t guess_piece_bytes = 0;          // guessed reads' pieces (0: piece_bytes); smaller frees readers sooner for demand
  bool nocache = true;                     // F_NOCACHE on the shard files (no second copy in the buffer cache)
  bool verify_crc = false;                 // check each filled slot against the source's CRC32C (when it has one)
  bool aligned_reads = true;               // read 4 KiB-aligned ranges and move into place (see layout.h)
  int max_layers = kLayers + 3;            // backbone + the mtp (DSpark) layers
  int max_experts = kExperts;
  double half_life = 128;                  // positions, for the decayed routing count
  double tail_frac = 0.5;                  // fraction of evictable slots (coldest by last use) scanned for a victim
  bool allocate_metal = true;              // false: plain page-aligned host memory (simulation / tests without GPU)
  int32_t* device_table = nullptr;         // optional int32 [max_layers][max_experts] the GPU looks experts up in:
                                           // the slot once the expert has landed, -1 otherwise (kept by the cache)
  void* metal_device = nullptr;            // (__bridge void*) id<MTLDevice>, e.g. the core module's Ctx::dev;
                                           // null: MTLCreateSystemDefaultDevice() (the same device on this Mac)
};

struct SlotRef {
  uint32_t buffer;  // index into buffers()
  uint64_t offset;  // byte offset of the slot in that buffer; tensors at SlotOffsets:: from here
};

struct Lease {
  int layer = -1;
  std::vector<int> experts;  // as given to acquire
  std::vector<int> slots;    // slot per expert
  bool valid() const { return layer >= 0; }
};

struct CacheStats {
  uint64_t lookups = 0, hits = 0, misses = 0;       // demand lookups by acquire
  uint64_t guess_hits = 0;                          // misses avoided by a landed guess (also counted in hits)
  uint64_t guess_late = 0;                          // routed guesses still reading at acquire (counted in misses)
  uint64_t guesses = 0, guess_cancelled = 0, guess_abandoned = 0, guess_demoted = 0;
  uint64_t evictions = 0;
  uint64_t bytes_read = 0, pieces_read = 0, read_errors = 0, crc_errors = 0;
  double move_seconds = 0;  // reader threads moving aligned reads into place and checking CRCs (verify_crc)
  double wait_seconds = 0;                          // time blocked in wait()
  uint64_t waits = 0, waits_blocked = 0;
  std::string str() const;
};

// A source of expert bytes: by default the shard files of a CheckpointMap; tests may substitute their own.
class ExpertSource {
 public:
  virtual ~ExpertSource() = default;
  // The reads that fill the slot for (layer, expert); empty if the expert is unknown.
  virtual std::vector<Extent> extents(int layer, int expert) const = 0;
  virtual int fd(int file) const = 0;
  // CRC32C of the slot's kSlotBytes once filled (0: not known; the packed copy knows it).
  virtual uint32_t crc(int layer, int expert) const { return 0; }
};

class ShardSource : public ExpertSource {
 public:
  ShardSource(const CheckpointMap& map, bool nocache);
  ~ShardSource() override;
  std::vector<Extent> extents(int layer, int expert) const override;
  int fd(int file) const override { return fds_[file]; }

 private:
  const CheckpointMap& map_;
  std::vector<int> fds_;
};

class ExpertCache {
 public:
  // Returns null and sets *err on failure (no Metal device, allocation failure, bad config).
  static std::unique_ptr<ExpertCache> create(const CacheConfig& cfg, const ExpertSource* src, std::string* err);
  ~ExpertCache();

  void begin_step(int64_t position);
  // Starts reads (low priority) of the experts not cached; never evicts pinned or reading slots; returns how many
  // reads it issued. A second prefetch for the same layer replaces the first's not-yet-routed guesses.
  // src: who guessed (guess statistics only, STBL_MAC_GUESS_STATS): 1 the router guess, 2 the stall-time guess, 3 lookahead
  int prefetch(int layer, const int* experts, int n, int src = 1);
  // Pins the experts (duplicates allowed), starts demand reads of the misses. Throws nothing; returns an invalid
  // lease if no slot can be freed (every slot pinned).
  Lease acquire(int layer, const int* experts, int n);
  // Blocks until the lease's slots hold their experts. False if a read failed.
  bool wait(const Lease& l);
  // The same with a timeout (0: none); false with *err on a failed read or a timeout.
  bool wait_for(const Lease& l, uint64_t timeout_ns, std::string* err, const std::atomic<int64_t>* stop = nullptr);
  int pending(const Lease& l) const;  // distinct slots of the lease still reading
  void slot_refs(const Lease& l, SlotRef* out) const;  // one per expert of the lease
  void release(Lease& l);
  // A prompt pass's read-ahead: pins the experts (distinct), starting reads of those not present at low priority (behind
  // every demand piece, like a guess, but never dropped as one: an acquire that routes to it promotes it to demand). Does
  // not count as routing (no heat, no stats). Stops early, with a shorter lease, when no slot can be freed.
  Lease pin_ahead(int layer, const int* experts, int n, int* started);
  // Takes m contiguous slots out of the cache for the caller's own use (their experts dropped) until give_back: slots
  // neither pinned nor being read, the highest such run within one buffer. Returns the first slot, or -1 when there is no
  // such run.
  int borrow(int m);
  void give_back(int s0, int m);
  // CacheConfig::tail_slots: on, takes the tail's slots out of the cache (their experts dropped; waits for reads into
  // them to land) and marks its buffer purgeable-empty, so that its memory goes back to the system; off, takes the memory
  // again and gives the slots back, empty. False with *err (a tail slot pinned, no tail).
  bool shed_tail(bool on, std::string* err);
  bool tail_shed() const { return tail_shed_; }
  uint32_t tail_slots() const { return tail_n_; }

  // Metal: the buffers the slots live in (id<MTLBuffer> as void*, bridged), and their CPU addresses.
  int buffer_count() const { return (int)bufs_.size(); }
  void* metal_buffer(int i) const { return bufs_[i].mtl; }
  uint8_t* buffer_contents(int i) const { return bufs_[i].base; }
  uint8_t* slot_data(int slot) const;
  SlotRef slot_ref(int slot) const;
  // The slot's GPU number (CacheConfig::contiguous; else the slot itself): its bytes at gpu_slot * kSlotBytes from the
  // GPU address of pool_buffer().
  int gpu_slot(int slot) const;
  int pool_buffer() const { return pool_buf_; }
  bool gpu_numbered() const { return contig_; }  // contiguous with more than one buffer

  bool cached(int layer, int expert) const;  // landed (ready) in a slot
  int free_slots() const;                    // never used or freed (no eviction needed)
  // While on, readers start no guessed pieces and keep at most hold_inflight demand pieces in flight, so that small
  // latency-critical reads of others (Engram rows) are not queued behind the expert stream in the SSD.
  void hold_guesses(bool on);
  // A prompt pass: each expert's routing count beyond the one its acquire noted (weight = tokens - 1), so that the
  // decayed counts rank experts by how much the prompt used them.
  void add_heat(int layer, const int* experts, const float* weight, int n);
  // While on, eviction scans every evictable slot for the lowest decayed count (not only the coldest tail by last use):
  // a layer-wise prompt pass then keeps each layer's most used experts instead of only the last layers'.
  void set_scan_all(bool on);
  // Reads the given (layer, expert) into free slots only (never evicts); returns how many reads it started.
  int warm(const int* layers, const int* experts, int n);
  // The cached experts, most used (decayed routing count) first: layer << 32 | expert.
  int keys(uint64_t* out, int cap) const;
  CacheStats stats() const;
  void reset_stats();
  // Slots pinned by a lease, slots reading (a debug check: between forwards no slot is pinned).
  void pin_counts(int* pinned, int* reading) const;
  // A debug check: every landed slot's bytes against the source's CRC32C (when it has them); the keys of those that
  // differ into bad (up to cap); returns how many differ, or -1 when the source has no CRCs. Slow (reads every slot).
  int verify(uint64_t* bad, int cap) const;
  std::string debug_state() const;  // queue lengths, reads in flight, guesses, slots reading (debugging)
  const CacheConfig& config() const { return cfg_; }

 private:
  enum class St : uint8_t { Free, Reading, Ready, Failed };
  struct Piece {
    Extent e;       // the read: 4 KiB-aligned file range and slot destination (unless the expert is split)
    uint64_t need;  // bytes of it that must come back (the aligned range may run past the end of the file)
    std::atomic<uint8_t> claimed{0};
  };
  struct Fixup {  // after the reads: move `len` bytes from `from` to `to` inside the slot
    uint64_t from, to, len;
  };
  struct Slot {
    int key = -1;
    St st = St::Free;
    int pins = 0;
    bool guess = false;       // filled by prefetch and not yet routed to
    bool abandoned = false;   // its expert was dropped while reading; free when the reads finish
    bool demand = false;      // its pieces are on the demand queue
    int src = 0;              // the guess's source (prefetch), 0 demand
    int rank = 0;             // its index in the prefetch list
    uint64_t claimed_bytes = 0, total_bytes = 0;  // of this fill: bytes taken by readers, bytes in all
    uint32_t gen = 0;
    uint64_t last_use = 0;
    std::unique_ptr<Piece[]> pieces;
    int n_pieces = 0;
    std::vector<Fixup> fixups;
    std::atomic<int> pending{0};
    std::atomic<bool> failed{false};
    double t_demand = 0;  // STBL_MAC_GUESS_STATS: when it became a demand read (started or promoted)
    int lat_bin = -1;     // its latency bin (guess pieces in flight, demand pieces queued ahead), -1 none
  };
  struct Job {
    int slot;
    uint32_t gen;
    int piece;
  };
  struct Buf {
    void* mtl = nullptr;
    uint8_t* base = nullptr;
    uint64_t bytes = 0;
    bool host = false;
    uint32_t slots = 0;   // slots it holds
    uint64_t first = 0;   // byte offset of its first slot
    int64_t gslot0 = 0;   // GPU number of its first slot
    uint32_t s0 = 0;      // its first slot
  };

  ExpertCache(const CacheConfig& cfg, const ExpertSource* src);
  int key(int layer, int expert) const { return layer * cfg_.max_experts + expert; }
  int take_slot_locked();
  int next_unused_locked();  // the next never-used slot that is not borrowed, or -1
  std::vector<uint8_t> borrowed_;  // borrow: slots out of the cache
  int buf_of(int slot) const { return slot >= (int)tail0_ ? (int)bufs_.size() - 1 : slot / (int)slots_per_buf_; }
  uint32_t tail0_ = 0, tail_n_ = 0;  // the tail's first slot (cfg.slots: none) and its slots
  bool tail_shed_ = false;
  bool start_read_locked(int slot, int key, bool demand);
  void promote_locked(int slot);
  void drop_guess_locked(int slot);
  void finish_slot_locked(int slot);
  void note_route_locked(int key, double weight = 1);
  bool scan_all_ = false;  // set_scan_all
  void reader_main();

  CacheConfig cfg_;
  const ExpertSource* src_;
  std::vector<Buf> bufs_;
  uint32_t slots_per_buf_ = 0;
  bool contig_ = false;   // contiguous, with more than one buffer
  int pool_buf_ = 0;      // the buffer at the lowest GPU address
  std::unique_ptr<Slot[]> slots_;
  std::vector<int> where_;           // key -> slot or -1
  std::vector<double> heat_;         // key -> decayed routing count
  std::vector<int> guessed_;         // slots holding guesses (any layer), unrouted
  uint32_t next_unused_ = 0;
  std::vector<int> free_;
  uint64_t tick_ = 0;
  int64_t position_ = 0, pos0_ = 0;

  mutable std::mutex mu_;
  std::condition_variable cv_readers_, cv_done_;
  // STBL_MAC_GUESS_STATS (printed at exit): per guess source, how many were issued and routed, and what the unrouted ones
  // had read when dropped; and per index in the prefetch list. Counted always, under mu_.
  bool gstats_on_ = false;
  struct GStat {
    uint64_t issued = 0, issued_b = 0, hit = 0, late = 0, late_b = 0, drop_ready = 0, drop_ready_b = 0, drop_reading = 0,
             drop_reading_b = 0, drop_saved_b = 0, drop_cancel = 0, replaced = 0;
  } gs_[4];
  struct RStat {
    uint64_t issued = 0, routed = 0, wasted_b = 0;
  } rs_[4][32];
  void gstat_drop_locked(int s, bool replaced);
  // Demand read latency (start or promotion to landed), by guess pieces in flight (0..3) x demand pieces queued ahead (0, 1-5,
  // 6+) at that moment: count, seconds.
  uint64_t lat_n_[4][3] = {};
  double lat_s_[4][3] = {};
  void lat_start_locked(int s);
  std::deque<Job> demand_q_, guess_q_;
  bool stop_ = false;
  bool hold_ = false;
  int inflight_ = 0;
  int guess_inflight_ = 0;  // pieces taken from the guess queue still being read
  std::vector<std::thread> readers_;
  CacheStats st_;
};

}  // namespace stbl::mac::experts
