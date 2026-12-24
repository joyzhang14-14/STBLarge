// STUB of stbl/mac/dspark/dspark.h: the interface the engine expects of the DSpark drafter (docs/mac/engine.md). Replaced
// by the real header when stbl/mac/dspark/module.mk exists.
#pragma once
#include <cstdint>
#include <string>

#include "engine/types.h"

namespace stbl::mac::dspark {

struct Dspark;  // its 3 blocks (attention with 128-slot windows, MoE of 128 experts top 3 through the expert store's groups
                // layers .. layers + 2, shared expert), main_proj / main_norm, the Markov head, its calibration; the main
                // positions' captured target-layer inputs not yet in the windows

// The dynamic-verification rule of stbl_draft_auto (core/spec.cu DraftRule): verify seconds ~ a + s * positions; draft_s
// the caller's draft seconds.
struct Rule {
    double a = 0, s = 0, draft_s = 0;
};

// Loads its weights. m is the model's own Modules (it lives as long as the model): the drafter may keep &m and reach
// m.experts through it later (the store opens after the drafter, so that the cache is sized with the drafter resident).
Dspark *load(const Modules &m, std::string &err);
void close(Dspark *d);
size_t resident_bytes(const Dspark *d);
int block(const Dspark *d);  // dspark_block_size (5)
bool is_target(const Dspark *d, int il);  // layers 37 .. 39

// GPU, during the main forward: at a target layer, the attention half's input (mean of the hc copies) of the n positions.
void capture(Dspark *d, Step &s, int il, const Acts &acts, int n);
// The main forward of positions pos0 .. pos0 + n - 1 completed; then keep of them stay (rollback).
void forwarded(Dspark *d, int pos0, int n);
void rollback(Dspark *d, int keep);
void reset(Dspark *d);

// stbl_draft / stbl_draft_auto: the drafts after `token` (the greedy token following position pos - 1), runs its own
// command buffers (its windows flushed first with the kept positions). rule null: the whole block (n drafts); else the
// drafts the rule verifies, their count (ids -1 / conf NaN past them). n: 0 the block, or up to kMaxPos.
int draft(Dspark *d, int token, int pos, int n, const Rule *rule, int *ids, float *conf, std::string &err);
// The rule's round ended with `kept` drafts accepted (stbl_rollback after a stbl_draft_auto): its online calibration.
void round_end(Dspark *d, int verified, int kept);
void stats(const Dspark *d, uint64_t *hits, uint64_t *misses);

size_t state_bytes(const Dspark *d, int pos);
bool save(const Dspark *d, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Dspark *d, int pos, const uint8_t *src, size_t len, std::string &err);

}  // namespace stbl::mac::dspark
