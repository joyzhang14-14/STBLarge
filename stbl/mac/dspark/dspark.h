// The DSpark drafter as the engine calls it (docs/mac/engine.md "What each module provides", docs/mac/dspark.md): the
// interface of the engine's stub, implemented over the drafter (drafter.h) and the protocol (protocol.h).
#pragma once
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::dspark {

struct Dspark;  // its 3 blocks (attention with 128-slot windows, MoE of 128 experts top 3 resident, shared expert),
                // main_proj / main_norm, the Markov head, its calibration; the main positions' captured target-layer inputs
                // not yet in the windows (a ring by position)

// The dynamic-verification rule of stbl_draft_auto (core/spec.cu DraftRule): verify seconds ~ a + s * positions; draft_s
// the caller's draft seconds.
struct Rule {
    double a = 0, s = 0, draft_s = 0;
};

// Loads its weights (m.ckpt: mtp.*, head.weight of which it makes its FP8 copy, and embed.weight unless m.block is loaded:
// then the block module's table, block::embed_buffer; DSPARK_OWN_EMBED=1 keeps a copy anyway) onto m.ctx's device; its draft command buffers go to m.ctx->queue. DSPARK_SYNTHETIC=<seed>: random weights at the real shapes instead (bring-up
// without the shards). Its experts are resident (7.2 GB): it does not use the expert store.
Dspark *load(const Modules &m, std::string &err);
void close(Dspark *d);
size_t resident_bytes(const Dspark *d);
int block(const Dspark *d);  // dspark_block_size (5)
bool is_target(const Dspark *d, int il);  // layers 37 .. 39

// GPU, during the main forward: at a target layer, the attention half's input (mean of the hc copies of acts.h) of the n
// positions, into the feature ring at the drafter's current position.
void capture(Dspark *d, Step &s, int il, const Acts &acts, int n);
// The same from any buffer of streams ([n][hc][dim] at byte offset off) for positions pos0 .. pos0 + n - 1, n <= 136: for
// a layer-wise prefill (only its last 128 positions matter), followed by forwarded(pos0, n_total).
void capture_rows(Dspark *d, Step &s, int il, id<MTLBuffer> h, size_t off, int pos0, int n);
// The main forward of positions pos0 .. pos0 + n - 1 completed; then keep of them stay (rollback).
void forwarded(Dspark *d, int pos0, int n);
void rollback(Dspark *d, int keep);
void reset(Dspark *d);

// stbl_draft / stbl_draft_auto: the drafts after `token` (the greedy token following position pos - 1), runs its own
// command buffers (its windows flushed first with the kept positions). rule null: the whole block (n drafts); else the
// drafts the rule verifies, their count (ids -1 / conf NaN past them). n: 0 the block, or up to kMaxPos - 1.
// Returns -1 with err on error.
int draft(Dspark *d, int token, int pos, int n, const Rule *rule, int *ids, float *conf, std::string &err);
// The rule's round ended with `kept` drafts accepted (stbl_rollback after a stbl_draft_auto): the round's rate prices.
void round_end(Dspark *d, int verified, int kept);
void stats(const Dspark *d, uint64_t *hits, uint64_t *misses);  // its experts are resident: 0, 0

// The sequence's drafter state at pos: the windows (flushed first) and the rule's prices.
size_t state_bytes(const Dspark *d, int pos);
bool save(const Dspark *d, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Dspark *d, int pos, const uint8_t *src, size_t len, std::string &err);

}  // namespace stbl::mac::dspark
