// stbl/mac/experts/experts.h: the expert store the engine uses (docs/mac/engine.md, docs/mac/experts.md).
// Objective-C++ (ARC). The engine's protocol for one routed layer (engine/step.mm): the GPU routes (block::router), looks
// its experts up in the device slot table (lookup) and signals; the host reads the route from shared memory (resolve:
// hits pinned, misses given slots and their reads started, the next group's guesses prefetched), waits for the misses
// only when there are any (wait), and signals the GPU on, which meanwhile computed the shared expert and the hits.
//
// Underneath: ExpertCache (cache.h): slots in one shared MTLBuffer (the pool), reader threads doing F_NOCACHE pread of
// 4 KiB-aligned ranges of the checkpoint's shards, eviction by decayed routing count among the coldest half (as
// stbl/core/expert_store.cu), guesses settled as the CUDA engine does. A slot holds one expert at the fixed offsets of
// SlotOffsets (layout.h): w1 | w2 | w3 (FP4, [rows][cols/2]), then 16 KiB on, s1 | s2 | s3 (UE8M0, [rows][cols/32]).
#pragma once
#include <atomic>
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::experts {

struct Store;

// groups: the main model's layers (0 .. layers - 1), then the drafter's (layers .. layers + ds_layers - 1).
// cache_bytes >= 0: the slots may take that many bytes; < 0: -cache_bytes slots. Past one MTLBuffer's most (the device's
// maxBufferLength: 86.59 GB on the M5 Max = 4,599 slots of 18,825,216 bytes, 80.6 GiB) the slots go on in more buffers,
// numbered on the GPU so that pool() still reaches every slot at slot * expert_bytes (cache.h, CacheConfig::contiguous).
Store *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int64_t cache_bytes, std::string &err, int64_t tail_bytes = 0);
// tail_bytes > 0 (open): that much of the cache (whole slots, within cache_bytes) in a buffer of its own, which shed can
// hand back to the system (purgeable) while the ANE helper process holds its models (docs/mac/ane.md, "Helper"). on: its
// slots out of the cache, their experts dropped, the memory freed; off: the memory taken again, the slots back, empty.
// Between forwards only. False with err.
bool shed(Store *x, bool on, std::string &err);
bool shed_on(const Store *x);
int64_t tail_bytes(const Store *x);
void close(Store *x);
int slots(const Store *x);
int free_slots(const Store *x);
size_t expert_bytes(const Store *x, int group);  // the slot stride: slot s starts at s * expert_bytes in pool()
// The slots' buffer the kernels bind. With several buffers, the slots of the others lie past its end in GPU addresses (the
// slot numbers the store gives, r.slot and its device table, are GPU numbers); an encoder whose kernels read slots calls
// use_reach(e, pool) (core/mac_ctx.h), which makes the others resident for it.
id<MTLBuffer> pool(const Store *x);
int pool_buffers(const Store *x);                     // every buffer the slots live in
id<MTLBuffer> pool_buffer(const Store *x, int i);

// GPU: for the n positions, r.ids -> r.slot (the slot, or -1) and r.hit (1/0) through the device slot table, and
// r.miss = {count, distinct missing ids by position then rank}. One thread; encodes into step_encoder(s).
void lookup(Store *x, Step &s, int n, const Route &r);

// Host, after the layer's routed event: pins the route's experts (the hits the GPU's pass 0 reads among them), gives
// each miss a slot (evicting only unpinned landed slots) and starts its read, writes every entry's slot into r.slot,
// and starts reads of r.guess for group + 1 (within the main layers, or within the drafter's). Returns how many of the
// route's experts are still being read (0: no need to wait).
int resolve(Store *x, int n, const Route &r);
// Until the group's reads have landed and the slot table has them. false with err on a failed read or a timeout
// (timeout_ns 0: none). stop: when given, the wait also ends (false, err "cancelled") once *stop is non-zero (looked at
// every 20 ms; stbl_cancel's flag).
bool wait(Store *x, int group, uint64_t timeout_ns, std::string &err, const std::atomic<int64_t> *stop = nullptr);
// The group's distinct experts still being read (0: wait would not block).
int pending(Store *x, int group);
// The GPU is past the group's experts: its pins go.
void release(Store *x, int group);
// Reads the listed experts of `group` ahead (guesses: demand reads go first; a guess not routed when its group is acquired
// is cancelled). The engine's stall-time guess of the next layer uses it.
void prefetch(Store* x, int group, const int32_t* ids, int n);
// prefetch without the kMaxGuess cap (the prompt pass's guesses of a whole layer); returns the reads started
int prefetch_all(Store *x, int group, const int32_t *ids, int n);

// Lookahead (STBL_MAC_LOOKAHEAD = D, default 1 = off; 0 also means off): besides r.guess (layer il + 1, from block::guess on layer il's FFN
// input), the engine also runs block::guess for layers il + 2 .. il + D on the same input, each into
// ahead_guess(x, il, d); resolve(il) starts their reads too, so a layer's likely experts are first requested D layers
// before its router (upstream's guess of il + 2 from the same input, generalized). A later, closer guess for the same
// layer replaces an earlier one: what landed stays (cold), what has not started is cancelled.
// Off by default since the engine's stall-time guess (step.mm, STBL_MAC_SPEC): with it, D = 3 was slower on 7 of 7
// samples (256 tokens, 90 GiB, 2026-12-19: e.g. c-hashtable 22.8 -> 23.7, bfcl-multiple_0 18.4 -> 19.6, chat 20.8 ->
// 21.5 tok/s with D = 1): its guesses from a stale input are mostly wrong and their reads take SSD bandwidth.
int lookahead(const Store *x);
int ahead_top(const Store *x);                          // guesses per position for d >= 2 (STBL_MAC_AHEAD_TOP, default 3)
id<MTLBuffer> ahead_guess(Store *x, int group, int d);  // d in 2 .. lookahead(x): int32 [1 + kMaxGuess], like Route::guess

// The layer-wise prompt pass (prefill): prompt(x, true) before it, prompt(x, false) after; prompt_counts after a
// group's resolve, each expert's token count in the prompt. The cache then keeps each layer's most used experts.
void prompt(Store *x, bool on);
void prompt_counts(Store *x, int group, const int *experts, const int *counts, int n, float scale = 1);  // scale: the weights times this
// The prompt pass runs each layer over all its passes before the next layer. keep(x, group) after a pass's resolve sets
// the group's pins aside: the group's next resolve adds to them instead of releasing them, and release(x, group) drops
// them all. pin_ahead(x, group, ids, n) pins the listed experts of a group (kept likewise until release) and starts the
// reads of those not cached at low priority, behind every demand read: the next layer's experts read while this one
// computes. Returns the reads it started.
void keep(Store *x, int group);
int pin_ahead(Store *x, int group, const int32_t *ids, int n);
// The prompt pass's residual streams live in the cache's memory while it runs: borrow(x, bytes) takes enough contiguous
// slots out of the cache (their experts dropped; none pinned or being read), all in one buffer, and returns that buffer in
// *buf and the byte offset in it where they start, or -1; give_back(x) returns them (once the GPU is done with them). One
// borrow at a time.
int64_t borrow(Store *x, size_t bytes, id<MTLBuffer> *buf);
void give_back(Store *x);
std::string debug_state(const Store *x);
void stats(const Store *x, uint64_t *hits, uint64_t *misses);
int keys(const Store *x, uint64_t *keys, int cap);  // layer << 32 | expert, the most used first
int warm(Store *x, const uint64_t *keys, int n);    // reads listed experts into free slots (never evicts)
// {guesses read, guesses routed and landed in time, guesses routed but still reading, guesses not routed}
void prefetch_stats(const Store *x, uint64_t out[4]);
// Engram's rows first (docs/mac/engram.md asks for it): between hold(x, true) and hold(x, false) the store starts no
// guessed reads and keeps at most one demand piece (4 MiB) in flight. The engine calls hold(true) right before
// engram::begin queues a token's rows and hold(false) at rows_ready. (Not in the engine's expected header yet.)
void hold(Store *x, bool on);
// Where the experts come from: "packed <dir>" (the packed copy, pack.h: one aligned read per expert) or
// "shards <dir> (<why not packed>)". open() uses the packed copy at $STBL_MAC_EXPERTS_DIR or <checkpoint>.mac-experts
// when every group file is valid, unless STBL_MAC_EXPERTS_PACK=0; STBL_MAC_EXPERTS_VERIFY=1 checks each read's CRC32C.
const std::string &source(const Store *x);
// For stbl_io_bytes / stbl_read_wait / stbl_blocking: bytes read from the SSD, seconds blocked in wait, waits that
// blocked. (Not in the engine's expected header yet: docs/mac/experts.md, requests.)
void io_stats(const Store *x, uint64_t *bytes, double *wait_s, uint64_t *blocking);
// A debug check of the state between forwards: {slots pinned, slots reading, groups holding a lease}.
void idle(const Store *x, int64_t out[3]);
int verify(const Store *x, uint64_t *bad, int cap);  // ExpertCache::verify (a debug check)

}  // namespace stbl::mac::experts
