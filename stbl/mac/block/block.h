// stbl/mac/block/block.h: the block module as the engine calls it (docs/mac/engine.md section 6; the engine's expected
// header, ~/src/external/mac-dsv41-shared/engine/expected/block/block.h, declares these exactly). Everything of a layer
// outside attention, the routed experts' compute and Engram: mHC, the norms, the router, the shared expert, the MoE sum,
// the embedding and the output head. The kernels and their math: kernels.h; notes: docs/mac/block.md.
//
// Every encode call adds work to the step s (core's Step: its open compute encoder, step_encoder(s)) and neither commits
// nor waits; n is the forward's positions (1 .. kMaxPos), rows j of the Acts buffers. Within one call the dispatches are
// ordered (a barrier between dependent ones when the encoder is concurrent); between calls, a serial encoder orders them,
// a concurrent one needs the engine's barrier where a call reads what an earlier one wrote.
#pragma once
#include <string>

#include "engine/types.h"

namespace stbl::mac::block {

struct Block;  // its weights (per layer: hc_fn / hc_scale / hc_base x2, attn / ffn norms, router gate and bias, the
               // shared expert; the embedding, the final norm, the output head and its FP8 screening copy) and its own
               // state between calls of one forward (pre_mix, the halves' pre / post / comb, the FP8 copy of xn)

// Loads every layer's block weights, the embedding, norm.weight and head.weight from the checkpoint into shared buffers,
// compiles the kernels (block/block.metal from stbl_mac_metal_sources) and builds the head's screening copy (unless
// STBL_MAC_HEAD_SCREEN=0). nullptr and err on a missing tensor, a dtype or shape other than the checkpoint's, or a failed
// compile.
Block *load(Ctx *c, st::Model *k, const ModelCfg &cfg, std::string &err);
void unload(Block *b);
size_t resident_bytes(const Block *b);

// The tokens' embeddings (acts.tokens) into every hc copy of acts.h; the mHC pre-mix one-hot.
void embed(Block *b, Step &s, const Acts &a, int n);
// Layer il's attention half, in: mHC mixes of acts.h (Sinkhorn), hc_pre with pre_mix, attn_norm -> acts.xn (and
// fp8_input(b): act_quant(acts.xn) per 32, the attention's FP8 linears' input).
void attn_in(Block *b, Step &s, int il, const Acts &a, int n);
// ... out: hc_post of acts.sub into acts.res; the FFN half's mixes, hc_pre, ffn_norm -> acts.xn (and fp8_input(b)).
void attn_out(Block *b, Step &s, int il, const Acts &a, int n);
// The router of layer il on acts.xn: sqrtsoftplus scores, top-k of score + bias (noaux_tc; ties to the lower expert as the
// CUDA engine's top_k), weights score / (sum in rank order + 1e-20) * 1.5 -> r.ids, r.w ([kMaxPos][kMaxTopk], rank order)
// for every position. On the GPU: the host does not see the scores.
void router(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
// Layer il_next's router on this layer's acts.xn (the "router-based prediction"): its top `top` (<= 16) per position,
// interleaved by rank without repeats (interleave_topk) -> r.guess (count first, at most kMaxGuess). For prefetching only:
// nothing computed from it enters the output. il_next past the last layer: count 0.
void guess(Block *b, Step &s, int il_next, const Acts &a, int n, const Route &r, int top);
// The shared expert on acts.xn (its FP8 copy from attn_out) -> acts.shared, by linear's kernels (shared_gate_up, gemv).
void shared(Block *b, Step &s, int il, const Acts &a, int n);
// The MoE's sum: acts.shared + the routed rows acts.routed[j][0 .. topk) (weights applied, BF16 values), added in ascending
// expert id as the official MoE.forward does (STBL_MAC_MOE_SUM=rank: in rank order, as the CUDA engine), rounded to BF16,
// then hc_post into acts.h (the layer's output stream).
void combine(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
// After the last layer: hc_pre with the final pre_mix and the output norm -> acts.xn.
void final_norm(Block *b, Step &s, const Acts &a, int n);
// The output head on acts.xn. full: acts.logits [n][vocab] from the BF16 head (linear's GEMV), and acts.top its argmax.
// Otherwise screened (has_screen): the FP8 copy's scores (linear's FP8 GEMV), the candidates within the certified error
// bound re-scored on their BF16 rows -> acts.top: the greedy token and its logit, the argmax of the BF16 head evaluated in
// this module's row arithmetic (dot_bf16_row), for any candidate count, in the same pass. The full head's logits (linear's
// summation order) equal those to FP32 rounding: the tokens agree unless two logits are within about 1e-6 relative.
// Screened at every n by default (STBL_MAC_SCREEN_ROWS=k: only up to k rows).
void head(Block *b, Step &s, const Acts &a, int n, bool full);
bool has_screen(const Block *b);
// After the command buffer completed: always true (every candidate count is handled on the GPU); the candidate counts of
// the last screened head are in screen_counts.
bool screened_ok(const Block *b, int n);

// ---- beyond the engine's expected interface ----
// act_quant(acts.xn) per 32 as FP8 values (floats [kMaxPos][dim]) after attn_in / attn_out: the official linear()'s input
// to an FP8 or FP4 weight, so the attention's and the routed experts' linears need not quantize xn again.
id<MTLBuffer> fp8_input(const Block *b);

// The stall-time guess of layer il + 1 (the CUDA engine's STBL_SPEC_PF, core/moe_guess.cu spec_launch): while layer il
// waits for its missing experts, the next layer's front half runs on layer il's output without them, and its router's
// top experts are read ahead. use_spec(b, true) points the calls below at a second set of state and scratch, so the
// guess leaves untouched everything the forward reads after the wait; use_spec(b, false) points them back.
void use_spec(Block *b, bool on);
// set 1's FP8 copy of acts.xn (the attention's input in the guess)
id<MTLBuffer> spec_fp8_input(const Block *b);
// sa.h = layer il's output from the forward's state (a.res, a.shared, set 0's FFN mixes) and sa.routed (the forward's
// routed rows with the missing experts' rows zeroed, made by the caller); set 1's pre mix = set 0's. Ends the open
// encoder of s (a blit pass).
void spec_combine(Block *b, Step &s, int il, const Acts &a, const Acts &sa, int n, const Route &r);
// embed.weight as loaded (BF16 [vocab][dim], row t at byte t * dim * 2, offset 0): the drafter's embedding is the same
// tensor, so dspark can bind this buffer instead of a copy of its own. Lives until unload.
id<MTLBuffer> embed_buffer(const Block *b);  // nil when the table is not resident (embed_rows)
// The BF16 embedding rows of tokens[0 .. n - 1] (n <= 64) in a staging buffer at byte offset *off, row j at
// *off + j * dim * 2. Valid until 15 more calls; for the drafter when embed_buffer is nil.
id<MTLBuffer> embed_rows(Block *b, const int *tokens, int n, size_t *off);
// int32 [kMaxPos]: the candidate count of each row of the last screened head.
id<MTLBuffer> screen_counts(const Block *b);

}  // namespace stbl::mac::block
