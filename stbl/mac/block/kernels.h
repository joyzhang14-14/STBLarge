// stbl/mac/block/kernels.h: the block module's kernels (block.h is the engine's interface on top of them).
// Everything of a DeepSeek-V4.1 layer outside attention, the routed experts' compute and Engram, on Metal,
// for decode (1 row) and verify (2..16 rows): mHC (hyper-connections, Sinkhorn), RMSNorm, the router, the shared expert,
// the combine of the routed outputs into the residual, the embedding and the output head (logits, argmax, top-k, and the
// certified screen that finds the argmax without the full BF16 head). docs/mac/block.md: math references, accuracy, timings.
//
// Conventions (docs/mac/PLAN.md "Interfaces"):
// - Every encode function records dispatches into the compute encoder it is handed; it never commits or waits. A function
//   with several dependent dispatches puts a buffer barrier between them when the encoder is concurrent (a serial encoder
//   orders them itself). Its first dispatch gets none: in a concurrent encoder the caller puts a barrier
//   (memoryBarrierWithScope:MTLBarrierScopeBuffers) before a call that reads what earlier work wrote, and may leave it out
//   between independent calls (the router and the shared expert both read only xn / xq: they can overlap).
// - Activations are FP32 [n][...] row-major. Like the official implementation (whose activations are BF16) and the CUDA
//   engine, the values stored at BF16 points are BF16-rounded floats: the stream h, hc_pre's output, the norms' outputs,
//   the shared expert's projections and SwiGLU, the MoE output.
// - Weights stay in the checkpoint's bytes: BF16 (uint16 words), FP8 E4M3 with UE8M0 32x32 scales, FP32 (mHC).
// - n (rows) is 1 .. 16. A row's result does not depend on n or on the other rows (bit for bit).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

struct BlkCfg {  // the checkpoint's text_config values that the block uses
    int dim = 5120, hc = 4, sinkhorn_iters = 20;
    float norm_eps = 1e-20f, hc_eps = 1e-6f;
    int experts = 384, topk = 6;
    float route_scale = 1.5f;
    int inter = 2304;
    float swiglu_limit = 10.f;
    int vocab = 129280;
};
constexpr int kBlkMaxRows = 16;

#ifdef __OBJC__

struct BlkBuf {  // a range of an MTLBuffer: the tensor starts `off` bytes in (16-byte aligned for weights and activations)
    id<MTLBuffer> b = nil;
    size_t off = 0;
};
struct BlkFp8 {  // an FP8 linear: E4M3 weight [rows][k], UE8M0 scales [rows / 32][k / 32] (checkpoint layout)
    BlkBuf w, s;
    int rows = 0, k = 0;
};
struct BlkHeadScreen {  // blk_head_screen_build's copy of the output head: E4M3 [V][dim], UE8M0 [V][dim / 32], bound [V]
    id<MTLBuffer> q = nil, s = nil, cb = nil;
    int rows = 0, k = 0;
};

struct BlkKernels;  // the compiled pipelines

// Compiles the kernels (block.metal, embedded at build time) on dev. nullptr and *err on failure.
BlkKernels *blk_create(id<MTLDevice> dev, const BlkCfg &cfg, char *err, size_t err_len);
void blk_destroy(BlkKernels *k);
const BlkCfg &blk_cfg(const BlkKernels *k);

// ---- embedding ----
// h[p][j][:] = embed[tok[p]] (BF16 -> FP32) for each of the hc copies; pre_mix[p] = (1, 0, 0, 0) (make_identity_pre_mix).
// tok: int32 [n] in a buffer (so a token picked on the GPU feeds the next step without the host).
void blk_embed(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf table, BlkBuf tok, BlkBuf h, BlkBuf pre_mix, int n);

// ---- mHC ----
// Block.hc_mixes + hc_split_sinkhorn: from the stream x [n][hc][dim] and one layer half's hc_fn [24][hc*dim] (FP32),
// hc_scale [3], hc_base [24]: pre [n][hc], post [n][hc], comb [n][hc][hc]. scratch: blk_hc_scratch_bytes(n).
size_t blk_hc_scratch_bytes(int n);
void blk_hc_mixes(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf fn, BlkBuf scale, BlkBuf base, BlkBuf pre,
                  BlkBuf post, BlkBuf comb, BlkBuf scratch, int n);
// Block.hc_pre then RMSNorm (attn_norm / ffn_norm / the final norm, weight BF16 [dim]): xn [n][dim]. t0: hc_pre's own
// output [n][dim] when its b is not nil.
void blk_hc_pre_norm(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre, BlkBuf norm_w, BlkBuf xn, BlkBuf t0,
                     int n);
// One layer half's mHC front in 2 dispatches (what the layer runs; the three functions above do the same in 3 and stay for
// tests and other callers): the new mixes of x (fn, scale, base -> pre_out, post, comb, as blk_hc_mixes) and
// xn = RMSNorm(hc_pre(x, pre_in)) (as blk_hc_pre_norm, the sum of squares added in another order). pre_in is the previous
// half's pre (pre_mix at layer 0); pre_out may be the same buffer. t0, xq optional (b nil: not written): hc_pre's output,
// and act_quant(xn) per 32 (the FP8 input of the shared expert and of the routed experts' gate/up: the ffn side's xq can
// go to blk_linear_fp8 and the experts module directly). dim % 1024 == 0. scratch: blk_hc_front_scratch_bytes(n).
size_t blk_hc_front_scratch_bytes(const BlkKernels *k, int n);
void blk_hc_front(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre_in, BlkBuf fn, BlkBuf scale, BlkBuf base,
                  BlkBuf norm_w, BlkBuf pre_out, BlkBuf post, BlkBuf comb, BlkBuf xn, BlkBuf t0, BlkBuf xq, BlkBuf scratch, int n);
// Block.hc_pre alone: t0 [n][dim].
void blk_hc_pre(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre, BlkBuf t0, int n);
// Block.hc_post: out [n][hc][dim] from the sublayer output sub [n][dim] and the stream before it res [n][hc][dim].
// out must not alias res.
void blk_hc_post(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf sub, BlkBuf res, BlkBuf post, BlkBuf comb, BlkBuf out,
                 int n);
// RMSNorm alone (x [n][dim], weight BF16 [dim]).
void blk_rms_norm(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf w, BlkBuf out, int n);

// ---- MoE: router, shared expert, combine ----
// Gate.forward: scores [n][E] = sqrt(softplus(xn . gate_w)) (gate_w BF16 [E][dim], FP32 arithmetic), then per row the top
// `topk` of scores + bias (bias FP32 [E]; ties to the lower expert), ids int32 [n][topk] best first, weights FP32 [n][topk]
// = s / (sum of the topk scores in rank order + 1e-20) * route_scale. All three buffers are readable by the host after
// the command buffer completes (the experts module streams ids).
// ld: the ids / weights row stride in elements (0: topk; the engine's Route rows are kMaxTopk long).
void blk_router(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf bias, BlkBuf scores,
                BlkBuf ids, BlkBuf weights, int n, int ld = 0);
// The next layer's router on this xn (gate_w, bias: layer il + 1's) for prefetching: each row's top `top` (<= 16) of
// score + bias, then interleaved by rank without repeats (the CUDA engine's interleave_topk): guess int32 [1 + maxg],
// the count first. scores: [n][E] scratch.
void blk_guess(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf bias, BlkBuf scores, BlkBuf guess,
               int n, int top, int maxg);
// Only the scores (when the host routes, or a look-ahead router).
void blk_router_scores(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf scores, int n);

// The official linear() on an FP8 weight, the one function the `linear` module's kernels replace: xq is the input after
// blk_act_quant (FP8 values per 32, as floats); y [n][rows], BF16-rounded when round_out (fp8_gemm's BF16 output).
// Two weights with the same k in one dispatch when w1 is given (rows > 0): y0 from w0, y1 from w1.
void blk_linear_fp8(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkFp8 &w0, BlkBuf y0, const BlkFp8 *w1, BlkBuf y1,
                    BlkBuf xq, int n, bool round_out);
// act_quant(x, 32, "ue8m0") and back to values: xq [count] (count % 32 == 0). With u.b set: the input is first
// bf16(silu(min(x, limit)) * clamp(u, +-limit)) (the shared expert's SwiGLU).
void blk_act_quant(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf u, BlkBuf xq, int count);
// The shared expert, Expert.forward with FP8 w1, w3, w2: out [n][dim] (BF16 values). scratch: blk_shared_scratch_bytes(n).
// xq: act_quant(xn) already made (blk_hc_front's xq): then xn is not read and one dispatch is saved.
size_t blk_shared_scratch_bytes(const BlkKernels *k, int n);
void blk_shared_expert(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, const BlkFp8 &w1, const BlkFp8 &w3,
                       const BlkFp8 &w2, BlkBuf out, BlkBuf scratch, int n, BlkBuf xq = BlkBuf{});
// MoE.forward's sum and the layer's hc_post in one pass: y = bf16((routed outputs added in ascending expert id from 0) +
// shared) with routed [n][K][dim] (row p's slot s from expert ids[p][s], each output already weighted and BF16 as the
// experts module gives it), then out = hc_post(y, res, post, comb). y_out: y itself when its b is not nil. as_given: add
// the routed outputs in slot order instead (the CUDA engine's rank order).
// ld: slots per row of routed and ids (0: K; the engine's are kMaxTopk).
void blk_moe_combine_post(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf routed, BlkBuf ids, int K, BlkBuf shared,
                          BlkBuf res, BlkBuf post, BlkBuf comb, BlkBuf out, BlkBuf y_out, int n, bool as_given = false, int ld = 0);

// ---- output head ----
// The final hidden: blk_hc_pre_norm(h, pre_mix, norm.weight) gives xn. logits [n][V] = xn . head (BF16 [V][dim], FP32).
void blk_head_logits(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf head, BlkBuf logits, int n);
// Argmax of rows values per row (lowest index on ties): out_ids int32 [n], out_vals FP32 [n]. scratch:
// blk_argmax_scratch_bytes(n).
size_t blk_argmax_scratch_bytes(int n);
void blk_argmax(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf vals, int rows, BlkBuf out_ids, BlkBuf out_vals, BlkBuf scratch,
                int n);
// Top kk (1 .. 64) per row, best first (ties: lower index first): vals_out FP32 [n][kk], ids_out int32 [n][kk].
size_t blk_topk_scratch_bytes(int n, int kk);
void blk_topk(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf vals, int rows, int kk, BlkBuf vals_out, BlkBuf ids_out,
              BlkBuf scratch, int n);

// The certified screen (the CUDA engine's STBL_HEAD_SCREEN, core/head_screen.cu + ops/head_screen.cu): an FP8 copy q of
// the BF16 head (E4M3 with UE8M0 32 x 32 tile scales: the checkpoint's FP8 layout) and per row a bound
// cb >= |w - q| + gamma (|w| + |q|), gamma covering any FP32 evaluation order of a k-term dot product. Per position z = q . x, |x|; L = max_r (z_r - cb_r |x|); the candidates are the rows with
// z_r + cb_r |x| >= L; their exact values (blk_head_logits' arithmetic, bit for bit) give the argmax, which is therefore
// the full head's argmax (ties to the lower row) whatever the candidates. Past `cap` candidates the kernel computes every
// row (exact, slower). out_ids int32 [n], out_vals FP32 [n] (the argmax and its value); counts int32 [n] the candidates
// per row (more than cap: that row was computed in full) when counts.b is set.
// Build once (its own command buffer on queue, waited): q V*dim bytes, s (V/32)*(dim/32), cb V*4.
bool blk_head_screen_build(BlkKernels *k, id<MTLCommandQueue> q, BlkBuf head, BlkHeadScreen *hs, char *err, size_t err_len);
size_t blk_head_screen_scratch_bytes(const BlkHeadScreen &hs, int n, int cap);
void blk_head_screen(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkHeadScreen &hs, BlkBuf head, BlkBuf xn, BlkBuf out_ids,
                     BlkBuf out_vals, BlkBuf counts, BlkBuf scratch, int n, int cap = 4096);
// The same after the FP8 pass: z [n][V] = q . xn computed by the caller (linear's FP8 GEMV on hs.q / hs.s, a Matrix in the
// checkpoint's FP8 layout); the bound covers any FP32 summation order. z may be the start of scratch.
void blk_head_screen_z(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkHeadScreen &hs, BlkBuf head, BlkBuf xn, BlkBuf z,
                       BlkBuf out_ids, BlkBuf out_vals, BlkBuf counts, BlkBuf scratch, int n, int cap = 4096);

#endif  // __OBJC__

// ---- host-side routing (plain C++) ----
// The router's selection on the host from scores [E] (the CUDA engine's top_k: stable top k of s + bias, ties to the lower
// index) and weights (sum in rank order, w = s / (sum + 1e-20) * scale): exactly what blk_router computes on the GPU.
inline void blk_route_host(const float *s, const float *bias, int E, int K, float scale, int *ids, float *w) {
    for (int t = 0; t < K; t++) {
        int best = -1;
        float bv = 0.f;
        for (int e = 0; e < E; e++) {
            bool taken = false;
            for (int q = 0; q < t; q++) taken |= ids[q] == e;
            if (taken) continue;
            const float v = s[e] + bias[e];
            if (best < 0 || v > bv) best = e, bv = v;
        }
        ids[t] = best;
    }
    float sum = 0.f;
    for (int t = 0; t < K; t++) sum += s[ids[t]];
    for (int t = 0; t < K; t++) {
        float v = s[ids[t]];
        v /= sum + 1e-20f;
        v *= scale;
        w[t] = v;
    }
}
