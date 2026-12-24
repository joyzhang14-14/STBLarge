// STUB of stbl/mac/attn/attn.h: the interface the engine expects of the attention module (docs/mac/engine.md). Replaced
// by the real header when stbl/mac/attn/module.mk exists.
#pragma once
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::attn {

struct Attn;  // every layer's attention weights and caches: window rings, compressed KV and index keys of the kv / index
              // source layers, compressor state, the candidate blocks; the undo log of the last forward

Attn *load(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);
void unload(Attn *a);
size_t resident_bytes(const Attn *a);  // weights
size_t cache_bytes(const Attn *a);     // caches at ctx

// Layer il at positions pos0 .. pos0 + n - 1: acts.xn -> acts.sub, writing this layer's caches for those positions
// (position j sees positions <= pos0 + j only). With n > 1 every overwrite (window slot, compressor slot) is logged first,
// for rollback. Everything on the GPU (the indexer's top-512 and the candidate blocks included): no host round trip.
void forward(Attn *a, Step &s, int il, int pos0, int n, const Acts &acts);
// Keep the first `keep` positions of the last forward (pos0 .. pos0 + keep - 1): its logged overwrites of the later ones
// are undone by work encoded into s.
void rollback(Attn *a, Step &s, int keep);
void reset(Attn *a);  // position 0: nothing kept

// The sequence's attention state at pos positions (what positions >= pos need): its size, and its bytes.
size_t state_bytes(const Attn *a, int pos);
bool save(const Attn *a, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Attn *a, int pos, const uint8_t *src, size_t len, std::string &err);

}  // namespace stbl::mac::attn
