// stbl/mac/attn: the pieces attn_encode chains, exposed for the unit tests (tests/mac/attn) and for the prefill module.
#pragma once
#include "attn_core.h"

enum { ATTN_QM_NONE = 0, ATTN_QM_FP8 = 1, ATTN_QM_FP4_32 = 2, ATTN_QM_FP4_16 = 3 };  // quantization after RoPE
enum { ATTN_ST_INPLACE = 0, ATTN_ST_RING = 1, ATTN_ST_COMP = 2 };                  // where the result goes

// rms_norm of n rows of dim (x, y contiguous [n][dim]); ratio_gate > 0: only rows with (pos0 + j + 1) % ratio == 0.
// yq: also act_quant(y) (FP8 per 32) there (dim a multiple of 256).
void attn_rms_norm(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> y, const AttnTensor &w,
                   int dim, int n, int pos0, int ratio_gate, id<MTLBuffer> yq = nil, size_t xoff = 0, int xstride = 0);
// RoPE on the last rope dims of each of `heads` rows of `width` (x [n][heads][width]) at position pos0 + j + pos_shift
// (table: compressed-theta YaRN when ratio_table != 0, else plain), bf16, then qmode, then the store:
// ATTN_ST_INPLACE: x; ATTN_ST_RING: cache row (pos % ring); ATTN_ST_COMP: cache row pos / cache_ratio, only rows whose
// group completes. norm (heads == 1): RMSNorm with that weight first (write_back: the normed row back into x).
void attn_rope_quant(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, int ratio_table, int heads, int width,
                     int pos0, int pos_shift, int inverse, int qmode, int smode, id<MTLBuffer> cache, int cache_ratio,
                     uint32_t cstride, int n, const AttnTensor *norm = nullptr, bool write_back = false, size_t xoff = 0,
                     int xstride = 0);
// Indexer scores of rows j (n = (pos0 + j + 1) / ratio keys each) into score [j][sstride].
void attn_index_score(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> q, id<MTLBuffer> keys, id<MTLBuffer> w,
                      id<MTLBuffer> score, size_t sstride, int pos0, int ratio, int n);
// Candidate blocks (keep [j][kstride]) and top-k picks ([j][pstride]) of the score rows.
void attn_cand_blocks(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> score, size_t sstride, id<MTLBuffer> keep,
                      size_t kstride, int pos0, int ratio, int n);
void attn_index_topk(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> score, size_t sstride, id<MTLBuffer> keep,
                     size_t kstride, bool use_mask, id<MTLBuffer> picks, size_t pstride, int pos0, int ratio, int n);
// Sparse attention of rows j: q [n][heads][head_dim] -> out, over the window ring of `win` (positions pos0 + j - window
// + 1 .. pos0 + j) and the picked rows of comp (ratio > 0); out has its RoPE removed and is FP8 per 32 (wo_a's input).
void attn_sparse(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> q, id<MTLBuffer> win, id<MTLBuffer> comp,
                 id<MTLBuffer> picks, const AttnTensor &sinks, id<MTLBuffer> out, int pos0, int ratio, int n);
