// STUB of stbl/mac/prefill/prefill.h: the interface the engine expects of the prompt path (docs/mac/engine.md). Replaced
// by the real header when stbl/mac/prefill/module.mk exists.
#pragma once
#include <string>

#include "engine/types.h"

namespace stbl::mac::prefill {

struct Prefill;  // batched GEMM scratch, chunking, the experts grouped by expert across a chunk

Prefill *open(const Modules &m, int ctx, std::string &err);
void close(Prefill *p);
int min_tokens(const Prefill *p);  // below it the engine feeds the prompt as forwards of 8 positions

// Positions pos0 .. pos0 + n - 1, layer by layer over chunks, each position's result as the forwards of 8 would give it
// (the caches, the Engram history and the drafter's windows written as they would). logits: the last position's [vocab]
// when not null. Returns the greedy token after the last position, or -1 with err.
int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err);

}  // namespace stbl::mac::prefill
