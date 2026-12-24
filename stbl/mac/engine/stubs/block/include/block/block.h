// STUB of stbl/mac/block/block.h: the interface the engine expects of the block module (docs/mac/engine.md). Replaced by
// the real header when stbl/mac/block/module.mk exists. Every encode call adds work to the step s (core's Step: its open encoder, or its command buffer for a pass of its own) and
// neither commits nor waits; n is the forward's positions (1 .. kMaxPos), rows j of the Acts buffers.
#pragma once
#include <string>

#include "engine/types.h"

namespace stbl::mac::block {

struct Block;  // its weights (per layer: hc_fn / hc_scale / hc_base x2, attn / ffn norms, router gate and bias, the
               // shared expert; the embedding, the final hc and norm, the output head and its FP8 screening copy) and its
               // own scratch (the hc mixes pre / post / comb that a layer's halves share)

Block *load(Ctx *c, st::Model *k, const ModelCfg &cfg, std::string &err);
void unload(Block *b);
size_t resident_bytes(const Block *b);

// The tokens' embeddings into every hc copy of acts.h; the mHC pre-mix one-hot.
void embed(Block *b, Step &s, const Acts &a, int n);
// Layer il's attention half, in: mHC mixes of acts.h (Sinkhorn), hc_pre, RMSNorm -> acts.xn.
void attn_in(Block *b, Step &s, int il, const Acts &a, int n);
// ... out: hc_post of acts.sub into acts.res; the FFN half's mixes, hc_pre, RMSNorm -> acts.xn.
void attn_out(Block *b, Step &s, int il, const Acts &a, int n);
// The router of layer il on acts.xn: sqrtsoftplus scores, top-k of score + bias (noaux_tc), weights score / sum * 1.5 ->
// r.ids, r.w for every position. On the GPU: the host does not see the scores.
void router(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
// Layer il_next's router on this layer's acts.xn (the "router-based prediction"): its top `top` per position, interleaved
// by rank without repeats -> r.guess (count first). For prefetching only: nothing computed from it enters the output.
void guess(Block *b, Step &s, int il_next, const Acts &a, int n, const Route &r, int top);
// The shared expert on acts.xn -> acts.shared.
void shared(Block *b, Step &s, int il, const Acts &a, int n);
// The MoE's sum: acts.shared + the routed rows acts.routed[j][0 .. topk) in rank order, then hc_post into acts.h (the
// layer's output stream).
void combine(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
// After the last layer: hc_pre with the final mixes and the output norm -> acts.xn.
void final_norm(Block *b, Step &s, const Acts &a, int n);
// The output head on acts.xn. full: acts.logits [n][vocab] from the BF16 head. Otherwise screened (has_screen): the
// FP8 copy's scores, the candidates within its error bound re-scored on the BF16 rows -> acts.top (the greedy token and its
// exact logit, bit for bit the full head's), with a fallback to full when a row has too many candidates (screened_ok).
void head(Block *b, Step &s, const Acts &a, int n, bool full);
bool has_screen(const Block *b);
bool screened_ok(const Block *b, int n);  // after the command buffer completed: false when a row needs the full head

}  // namespace stbl::mac::block
