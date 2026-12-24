// stbl/mac/attn: the attention of DeepSeek-V4.1-Flash on Metal, as the engine calls it (docs/mac/engine.md; this is
// the interface of its stub, stbl/mac/engine/stubs/attn). What it computes: docs/mac/attn.md. The kernels and their
// lower-level host API: attn_core.h.
#pragma once
#include <cstdint>
#include <string>

#include "attn/attn_core.h"
#include "engine/types.h"

namespace stbl::mac::attn {

struct Attn;  // every layer's attention weights (resident, in the checkpoint's formats) and caches: window rings,
              // compressed KV and index keys of the kv source layers, the compressor's per-position state; all
              // addressed by position, so a rollback has nothing to undo

// Reads layers.<il>.attn.* of every layer 0 .. cfg.layers - 1 from the checkpoint into resident buffers, and sizes the
// caches for ctx positions. nullptr with err on a missing or unreadable tensor or a shape the kernels do not take.
Attn *load(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);
void unload(Attn *a);
size_t resident_bytes(const Attn *a);  // weights
size_t cache_bytes(const Attn *a);     // caches at ctx, RoPE tables and scratch

// Layer il at positions pos0 .. pos0 + n - 1 (n <= 16): acts.xn [n][dim] -> acts.sub [n][dim], writing this layer's
// caches for those positions (position j sees positions <= pos0 + j only). Encoded into s's (serial) compute encoder;
// everything on the GPU, the indexer's top-512 and the candidate blocks included. Layers must be run in order for each
// forward (kv / index source layers publish their compressed KV, index keys, picks and candidate blocks to the later
// ones). pos0 may not skip positions (pos0 <= the positions held).
void forward(Attn *a, Step &s, int il, int pos0, int n, const Acts &acts);
// Keep the first `keep` positions of the last forward. Nothing is encoded into s: the caches are addressed by
// position (window and compressor-state rings of 256 slots >= window + 16 rows), so the rows of the dropped positions
// are simply written again by the next forward, and none of them is read before that.
void rollback(Attn *a, Step &s, int keep);
void reset(Attn *a);  // position 0: nothing kept
// block's fp8_input (act_quant(acts.xn) per 32, written by block::attn_in): wq_a and wkv read it instead of quantizing
// acts.xn again. nil (the default): attn quantizes acts.xn itself, the same values.
void set_fp8_input(Attn *a, id<MTLBuffer> xq);

// The sequence's attention state at pos positions (what positions >= pos need): its size, and its bytes. The GPU must
// be idle (no forward in flight). Layout: docs/mac/attn.md, "State".
size_t state_bytes(const Attn *a, int pos);
bool save(const Attn *a, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Attn *a, int pos, const uint8_t *src, size_t len, std::string &err);

// For tests and other modules: the AttnConfig of a ModelCfg, and the tensors attention layer il of that config needs,
// read from checkpoint layer ckpt_layer into one new buffer (bytes: its size).
AttnConfig config_of(const ModelCfg &cfg);
// The kernels' module under an Attn: its caches (attn_window_cache, attn_comp_cache, attn_index_keys, attn_state_ring),
// attn_set_filled after writing them (the prefill), the pieces (attn_internal.h).
AttnModule *core(Attn *a);
bool read_layer(Ctx *c, st::Model *k, const AttnConfig &cfg, int il, int ckpt_layer, AttnLayerWeights &w, id<MTLBuffer> *buf,
                std::string &err);

}  // namespace stbl::mac::attn
