// STUB of stbl/mac/engram/engram.h: the interface the engine expects of the Engram module (docs/mac/engine.md). Replaced
// by the real header when stbl/mac/engram/module.mk exists.
#pragma once
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::engram {

struct Engram;  // the token map and history, the n-gram hashing, the SSD tables' reader (and its row cache), the gating
                // weights, the rows of the current forward in a GPU-visible buffer

Engram *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);
void close(Engram *e);
size_t resident_bytes(const Engram *e);
bool has(const Engram *e, int il);  // layer il has Engram (1 and 14)

// Host, at the start of a forward at pos0: appends the tokens to the history, hashes the n-grams and starts the row reads of
// every Engram layer (threads; returns at once).
void begin(Engram *e, const int *tokens, int n, int pos0);
// Host: until begin's rows are in their GPU buffer (false with err).
bool rows_ready(Engram *e, uint64_t timeout_ns, std::string &err);
// GPU: layer il's Engram on acts.h (before the layer's attention half), from the rows begin read.
void apply(Engram *e, Step &s, int il, const Acts &acts, int n);

void rollback(Engram *e, int pos);  // the history back to pos positions
void reset(Engram *e);
size_t state_bytes(const Engram *e, int pos);
bool save(const Engram *e, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Engram *e, int pos, const uint8_t *src, size_t len, std::string &err);

}  // namespace stbl::mac::engram
