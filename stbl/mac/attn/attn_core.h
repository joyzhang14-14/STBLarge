// stbl/mac/attn: the attention of DeepSeek-V4.1-Flash on Metal (decode: 1 row; speculative verify: 2 to 16 rows).
//
// What it computes is the official inference/model.py Attention (with Compressor, Indexer, select_candidate_blocks and
// kernel.py's act_quant / fp4_act_quant / sparse_attn), as the CUDA engine runs it in
// stbl/models/deepseek_v41/attn_dsa.cu. See docs/mac/attn.md.
//
// Use from Objective-C++ (.mm): the buffer types are Metal's.
//
//   AttnConfig c = attn_config_default();
//   AttnModule *m = attn_create(device, c, max_ctx);           // kernels, caches, scratch
//   attn_set_layer(m, il, weights_of_layer_il);                // every layer 0 .. layers - 1
//   per step: for each layer in order:
//       attn_encode(m, enc, il, pos, n, x, x_off, out, out_off);  // x, out: [n][hidden] float
//   after a verify that kept only the first k rows: attn_rollback(m, pos + k)
//
// The encoder must be serial (the default computeCommandEncoder): the dispatches of a layer depend on each other
// and on earlier layers (shared compressed KV, index keys, picks and candidate blocks).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
#import <Metal/Metal.h>

struct AttnConfig {
    int layers = 40;
    int hidden = 5120;
    int heads = 64, head_dim = 512, rope = 64;
    int q_rank = 1280, o_rank = 1024, o_groups = 8;
    int window = 128;
    float eps = 1e-20f;
    std::vector<int> ratio;          // compress_ratios[layer]: 0 none, 1, 2
    std::vector<int> kv_source;      // kv_source_layer_ids
    std::vector<int> index_source;   // index_source_layer_ids
    int idx_heads = 32, idx_dim = 128, index_topk = 512;
    int cand_layer = 20, cand_blocks = 2048, cand_block = 8;  // cand_layer < 0: no candidate blocks
    double rope_theta = 10000, comp_rope_theta = 160000;
    double yarn_orig = 65536, yarn_factor = 16, beta_fast = 32, beta_slow = 1;
    int max_rows = 16;               // rows of one call (verify width)
};
AttnConfig attn_config_default();    // DeepSeek-V4.1-Flash-1214's text_config

enum AttnDType { ATTN_NONE = 0, ATTN_FP8 = 1, ATTN_BF16 = 2, ATTN_F32 = 3, ATTN_E8M0 = 4 };
struct AttnTensor {
    id<MTLBuffer> buf = nil;
    size_t off = 0;                  // bytes; 8-byte aligned (safetensors data are)
    AttnDType dt = ATTN_NONE;
};
// One layer's tensors as the checkpoint stores them (layers.<il>.attn.*). FP8 weights come with their UE8M0 scales
// [ceil(rows / 32)][k / 32].
struct AttnLayerWeights {
    AttnTensor wq_a, wq_a_s, wq_b, wq_b_s, wkv, wkv_s, wo_a, wo_a_s, wo_b, wo_b_s;  // FP8 + scales
    AttnTensor q_norm, kv_norm;      // BF16 (or F32)
    AttnTensor sinks;                // attn_sink F32 [heads]
    // kv source layers (compressor.*, indexer.wk / k_norm)
    AttnTensor c_wkv, c_wgate;       // BF16 or F32 [head_dim][hidden]; wgate only for ratio > 1
    AttnTensor c_norm;               // [head_dim]
    AttnTensor i_wk, i_k_norm;       // BF16 [idx_dim][head_dim], [idx_dim]
    // index source layers (indexer.wq_b, weights_proj)
    AttnTensor i_wq_b, i_wq_b_s;     // FP8 [idx_heads * idx_dim][q_rank]
    AttnTensor i_proj;               // BF16 [idx_heads][hidden]
};

struct AttnModule;

AttnModule *attn_create(id<MTLDevice> dev, const AttnConfig &c, int max_ctx);
void attn_destroy(AttnModule *m);
void attn_set_layer(AttnModule *m, int layer, const AttnLayerWeights &w);

// Rows j = 0 .. n - 1 at positions pos + j (n <= max_rows, pos + n <= max_ctx): x [n][hidden] float (bf16 values,
// the attention input after attn_norm), out [n][hidden] float (bf16 values). Writes the layer's caches at positions
// pos .. pos + n - 1. Row j's result is what a decode of position pos + j computes after rows 0 .. j - 1.
void attn_encode(AttnModule *m, id<MTLComputeCommandEncoder> enc, int layer, int pos, int n, id<MTLBuffer> x,
                 size_t x_off, id<MTLBuffer> out, size_t out_off, id<MTLBuffer> xq = nil, size_t xq_off = 0);
// xq (optional): act_quant(x) per 32 already computed (block's fp8_input, the same official act_quant of the same rows):
// wq_a and wkv read it instead of a quantization here.

// Every cache is addressed by absolute position, and no row of a position at or after pos is read by a later
// position before being written again, so going back to pos needs no copy: the next call just passes pos. This
// records it and checks that the caller's positions agree.
void attn_rollback(AttnModule *m, int pos);
// The rows a call may take (default max_rows, at most 16 at create): the prompt pass raises it to 128 while it runs (its
// scratch, not counted in attn_resident_bytes) and sets it back. More than 16 rows: n a multiple of 16; each row's
// result is what the calls of 16 rows give it (the projections run as their 16-row calls would, see linear::gemv).
// Not while command buffers that use the scratch are in flight.
void attn_set_rows(AttnModule *m, int rows);
void attn_set_skip(AttnModule *m, int bits);  // debugging: 1 skips the compressor, 2 the candidate blocks
// The caches hold positions 0 .. pos - 1 (written by the prefill, or garbage for a timing run): the next call may start
// at pos.
void attn_set_filled(AttnModule *m, int pos);

// Bytes the caches take per token of context (all layers), and the fixed bytes (window rings, state rings, scratch).
size_t attn_kv_bytes_per_token(const AttnConfig &c);
size_t attn_resident_bytes(const AttnModule *m);

// The pieces, for tests and for other modules (each encodes into enc).
struct AttnBuf { id<MTLBuffer> buf; size_t off; };

// Projections of calls of more than 16 rows through another kernel (the prompt pass's matrix-unit GEMM trial,
// STBL_MAC_PREFILL_MM): called with attn_linear's arguments; returns false to leave the projection to the linear module.
// Not the linear module's sum order: other bits. Unset (the default): the linear module for all.
using AttnGemm = std::function<bool(id<MTLComputeCommandEncoder> e, const AttnTensor &w, const AttnTensor &s, int rows, int k,
                                    int groups, AttnBuf x, size_t xstride, AttnBuf y, size_t ystride, int n, bool round_out)>;
void attn_set_gemm(AttnModule *m, AttnGemm g);
// y[n][rows] = W x (W FP8 with scales, BF16 or F32; x already FP8-quantized for FP8 W); groups > 1: block-diagonal
// (group g's rows read x[g * k ..]). The one place the projections go through: the linear module's GEMVs.
void attn_linear(AttnModule *m, id<MTLComputeCommandEncoder> enc, const AttnTensor &w, const AttnTensor &s, int rows,
                 int k, int groups, AttnBuf x, size_t xstride, AttnBuf y, size_t ystride, int n, bool round_out);
void attn_act_quant_fp8(AttnModule *m, id<MTLComputeCommandEncoder> enc, AttnBuf src, AttnBuf dst, int count);

// Accessors for the caches (tests, prefill): bf16 bits.
// window ring of layer il: [ring][head_dim], row of position p at slot p % ring
id<MTLBuffer> attn_window_cache(AttnModule *m, int layer, int *ring);
// compressed KV [max_ctx / ratio + 1][head_dim] and index keys [..][idx_dim] of a kv source layer (row p / ratio)
id<MTLBuffer> attn_comp_cache(AttnModule *m, int layer);
id<MTLBuffer> attn_index_keys(AttnModule *m, int layer);
// the picks of the last index source layer encoded: [max_rows][index_topk] int32
id<MTLBuffer> attn_picks(AttnModule *m);
// The candidate-block flags of the last call's rows (one byte per block, attn_keep_stride bytes a row, a multiple of 16):
// written at cand_layer, read by the index sources after it. A layer-wise prefill keeps them per position (prefill.mm).
id<MTLBuffer> attn_keep(AttnModule *m);
size_t attn_keep_stride(const AttnModule *m);
// the compressor's per-position state of a kv source with ratio > 1: [ring][head_dim] f32 wkv and wgate outputs, the
// row of position p at p % ring (nil otherwise)
void attn_state_ring(AttnModule *m, int layer, id<MTLBuffer> *kv, id<MTLBuffer> *score);
const AttnConfig &attn_config(const AttnModule *m);
int attn_max_ctx(const AttnModule *m);
int attn_held(const AttnModule *m, int layer);  // positions the layer's caches hold (the next forward starts at most here)
