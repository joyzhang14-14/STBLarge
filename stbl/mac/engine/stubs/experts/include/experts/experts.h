// STUB of stbl/mac/experts/experts.h: the interface the engine expects of the expert store (docs/mac/engine.md). Replaced
// by the real header when stbl/mac/experts/module.mk exists.
//
// The protocol of one routed layer (engine/step.mm): the GPU routes (block::router), looks its experts up in the
// device-side slot table (lookup) and signals; the host then reads the route from shared memory (resolve: hits pinned,
// misses given slots and their reads started, the next layer's guesses prefetched), waits for the misses only when there
// are any (wait), and signals the GPU on, which meanwhile computed the shared expert and the hit experts.
#pragma once
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::experts {

struct Store;  // the slots (one or a few MTLBuffers), the device slot table int32 [groups][experts] (-1: not cached), the
               // host's cache map / LRU / pins, reader threads (pread into slots), prefetch queue

// groups: the main model's layers, then the drafter's (layers + ds_layers); cache_bytes: what the slots may take (the
// engine sizes it under STBL_MEM_CAP_GIB: engine/api.mm cache_bytes), or, negative, a slot count (stbl_open's expert_slots).
Store *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int64_t cache_bytes, std::string &err);
void close(Store *x);
int slots(const Store *x);
int free_slots(const Store *x);
size_t expert_bytes(const Store *x, int group);  // one expert of the group as stored in a slot
id<MTLBuffer> pool(const Store *x);           // the slots' buffer the routed-expert kernels read (linear::routed)

// GPU: r.ids -> r.slot / r.hit through the device slot table, and r.miss (count, distinct missing ids).
void lookup(Store *x, Step &s, int n, const Route &r);

// Host, after the layer's routed event. Pins the hits; gives each miss a slot (evicting unpinned ones; never a slot a
// queued kernel reads) and starts its read; writes the misses' slots into r.slot; starts prefetches of r.guess for
// group + 1 into free or cold slots. Returns the misses.
int resolve(Store *x, int n, const Route &r);
// Until resolve's reads have landed and the slot table has them (false with err: a read failed, or timeout).
bool wait(Store *x, int group, uint64_t timeout_ns, std::string &err);
// The GPU is past the group's experts: its pins go.
void release(Store *x, int group);

// stbl.h: stbl_stats, stbl_cache_keys / warm / free_slots, stbl_prefetch, stbl_blocking, stbl_io_bytes.
void stats(const Store *x, uint64_t *hits, uint64_t *misses);
int keys(const Store *x, uint64_t *keys, int cap);   // layer << 32 | expert, the most used first
int warm(Store *x, const uint64_t *keys, int n);     // reads listed experts into free slots (never evicts)
void prefetch_stats(const Store *x, uint64_t out[4]);

}  // namespace stbl::mac::experts
