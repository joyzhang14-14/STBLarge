// The prefill module (stbl/mac/prefill): the prompt path's batched kernels on the checkpoint's stored formats, and the
// grouping of a chunk's routed (position, expert) pairs by expert. docs/mac/prefill.md has the design, the measurements
// and the orchestration plan of a chunk.
//
// Every encode function encodes into the compute encoder it is handed and neither commits nor waits. Buffers are
// MTLBuffer + byte offset (shared storage). Activations FP32 unless named; weights stay in their stored bytes.
#pragma once
#include "pf_ctx.h"

#include <cstdint>
#include <vector>

namespace stbl::mac::prefill {

struct PfBuf {
    id<MTLBuffer> buf = nil;
    size_t off = 0;
};

// ---- activations ----
// The official act_quant(x, 32, ue8m0) of n values (n % 32 == 0, blocks of 32 consecutive values): qb gets the quantized
// values as BF16 (exact), qf (if buf != nil) the same values as FP32.
void pf_act_quant_fp8(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf x, PfBuf qb, PfBuf qf, size_t n);

// ---- dense GEMM: y[m][g * y_gn + n] = sum_k x[m][g * x_gk + k] * W[g * N + n][k], m < M, n < N, g < groups ----
enum PfXType { PF_X_BF16 = 0, PF_X_F16 = 1, PF_X_F32 = 2 };
enum PfWType { PF_W_FP8 = 0, PF_W_BF16 = 1 };  // FP8 E4M3 with [rows/32][K/32] UE8M0 scales; BF16
struct PfGemm {
    PfBuf x, w, scale, y;
    PfXType xt = PF_X_BF16;
    PfWType wt = PF_W_FP8;
    int M = 0, N = 0, K = 0;  // N % 64 == 0 not needed (rows past N read the last row, are not stored); K % 64 == 0
    int ldx = 0, ldy = 0;     // 0: K * groups, N * groups
    int groups = 1, x_gk = 0, y_gn = 0;  // grouped products (wo_a: 8 groups of 1,024 rows on 4,096 inputs each)
    bool round_out = false;   // outputs rounded to BF16
    const char *tile = nullptr;  // "128x64", "64x64", "32x64", "256x64", "128x128"; null: chosen from M
};
// X must hold values exact in its type for the product to be exact: FP8-quantized activations in BF16 for FP8 weights
// (pf_act_quant_fp8); BF16 activations for BF16 weights. PF_X_F32 runs the matrix units on FP32 activations (see
// docs/mac/prefill.md for its precision).
void pf_gemm(PfCtx &c, id<MTLComputeCommandEncoder> enc, const PfGemm &g);

// ---- routed experts ----
// A chunk's routes grouped by expert (host side; deterministic: pairs of an expert in position order).
struct PfExpertBatch {
    int topk = 6;
    std::vector<int> expert;  // the batch's experts, ascending
    std::vector<int> q0, cnt;  // entry e: pair rows q0[e] .. q0[e] + cnt[e] - 1
    std::vector<int> xi;       // pair row q -> position j
    std::vector<int> yi;       // pair row q -> output row j * topk + r
    std::vector<float> wt;     // pair row q -> routing weight
    int widest = 0;            // max cnt
};
// ids / weights: [n][topk] (the router's top-k, row-major). Only experts with at least one pair appear.
PfExpertBatch pf_group_routes(const int *ids, const float *weights, int n, int topk, int n_experts);

// Where an expert's matrices are inside its slot (byte offsets from the slot's start): codes and scales of w1 (gate),
// w3 (up), w2 (down). pf_slot_layout_packed() is the layout of the checkpoint's six tensors back to back in that order.
struct PfSlotLayout {
    uint64_t seg[6];
    uint64_t bytes;
};
PfSlotLayout pf_slot_layout_packed(int D, int I);
// The checkpoint's own order, one expert as two preads (core/FORMATS.md): codes w1, w2, w3, then scales w1, w2, w3.
PfSlotLayout pf_slot_layout_checkpoint(int D, int I);

struct PfExperts {
    // xg and midq hold Q rows and 256 rows of padding after them (any values): a tile reads past an expert's last row
    // (its outputs there are not stored)
    PfBuf xg;     // gathered activations [Q + 256][D] BF16 (FP8-quantized), Q = number of pairs
    PfBuf slots;  // the slot buffer
    PfBuf off;    // [ne] uint64: byte offset of entry e's slot in `slots`
    PfBuf q0, cnt, yi;  // [ne], [ne], [Q] int32
    PfBuf wt;     // [Q] float
    PfBuf gu;     // [Q][2 I] BF16 scratch: gate (columns < I) and up (the GEMMs round their outputs to BF16)
    PfBuf mid;    // optional (buf nil: not written): [Q][I] FP32, the SwiGLU output before act_quant (for tests)
    PfBuf midq;   // [Q + 256][I] BF16 (mid FP8-quantized)
    PfBuf eo;     // [n * topk][D] BF16: every pair's output at row j * topk + r
    int ne = 0, Q = 0, widest = 0, D = 5120, I = 2304;
    float limit = 10.f;
    PfSlotLayout lay{};
    // the row tiles (pf_expert_tiles): items [n_items] int2 (entry, first row), sorted by tile class; class c (rows 32,
    // 64, 128, 256) is items cls[c] .. cls[c + 1] - 1
    PfBuf items;
    int cls[5] = {0, 0, 0, 0, 0};
};
// The row tiles of a batch: each expert's rows in tiles of 256, the rest in the smallest tile that holds it (each
// tile decodes the expert's weights once, so the fewest tiles that cover the rows). force_rows (32 / 64 / 128 / 256):
// every tile that size instead.
void pf_expert_tiles(const std::vector<int> &cnt, std::vector<int> &items, int cls[5], int force_rows = 0);
// gate/up (one product over w1 and w3 rows), SwiGLU (+ routing weight) fused with act_quant, down into eo. Three
// dispatches, with memory barriers between them.
void pf_experts(PfCtx &c, id<MTLComputeCommandEncoder> enc, const PfExperts &e);
// xg[q] = x[xi[q]] (BF16 rows of k values; k % 4 == 0)
void pf_gather_rows(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf x, PfBuf xi, PfBuf xg, int rows, int k);
// out[j] = bf16(sum_r eo[j * topk + r] + shared[j]) for n positions of dim values
void pf_moe_sum(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf eo, PfBuf shared, PfBuf out, int n, int topk, int dim);

}  // namespace stbl::mac::prefill
