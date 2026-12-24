// stbl/mac/linear/linear.h: the matrix-vector kernels of decode (1 row) and of the speculative verify (2 to 16 rows) on
// the checkpoint's stored formats (FP8 E4M3 with 32x32 UE8M0 scales, FP4 E2M1 with 1x32 UE8M0 scales, BF16, F32), and
// the routed / shared expert kernels (gate + up + SwiGLU + FP8 act quant fused; down). See docs/mac/linear.md.
//
// Every function encodes into the compute encoder it is handed; nothing commits or waits. Activations are FP32. A
// "row" of an activation buffer is one token (position); "columns" in the kernels' sense are those rows.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

// The engine's types (Step, ModelCfg, Acts, Route) when the engine module is on the include path (the library build;
// linear's own tests may build without it): then routed(), the call the engine makes, is declared.
#if defined(__OBJC__) && __has_include("engine/types.h")
#include "engine/types.h"
#define LINEAR_HAS_ENGINE 1
#else
#define LINEAR_HAS_ENGINE 0
#endif

namespace stbl::mac::linear {

enum class Fmt : int { FP8 = 0, FP4 = 1, BF16 = 2, F32 = 3 };

constexpr int kMaxCols = 16;  // input rows per job (verify of up to 16 positions)
// Up to this many columns (the engine's widest forward), every kernel computes each column in the order of the
// one-column (decode) kernel: the row-dot kernels with decode's lanes per row (G), whatever the column count, RS or NSG.
// So a position's values do not depend on how many positions its forward has (docs/mac/linear.md, "Row-count
// independence"). Beyond it (the prompt pass's wider calls) the faster simdgroup-matrix and matmul2d kernels are used.
constexpr int kExactCols = 8;

// One matrix applied to ncol input rows (the job table of lin_gemv / lin_gate_up; layout shared with linear.metal).
// Column c reads x[xrow[c] * x_stride + xoff ..] and writes y[yrow[c] * y_stride + yoff + r] (gate/up: mid[yrow[c] *
// mid_stride + r]); weight[c] is its routing weight (gate/up only; 1 for the shared expert). woff / soff: byte offsets
// of the matrix's codes / scales in the bound weight / scale buffers (an expert: its cache slot's offset, both).
// A job with ncol 0 is skipped, so a table can be sized for the most experts and filled on the GPU.
struct Job {
    uint64_t woff = 0, soff = 0;
    uint32_t ncol = 0, yoff = 0, xoff = 0, rows = 0;  // rows: 0 = the call's
    uint32_t xrow[kMaxCols] = {};
    uint32_t yrow[kMaxCols] = {};
    float weight[kMaxCols] = {};
};
static_assert(sizeof(Job) == 224, "Job layout is shared with linear.metal");

// Where the three matrices of a routed expert sit in its cache slot (byte offsets from the slot's start; codes 16-byte
// aligned). Default: the checkpoint's own order, so that a slot is the expert's two preads (docs/mac/core.md): the codes
// of w1, w2, w3 (17,694,720 B), then the scales of w1, w2, w3 (1,105,920 B); 18,800,640 B. cuda(): the CUDA engine's
// slot (experts.cu expert_srcs): w1 codes, w1 scales, w3 codes, w3 scales, w2 codes, w2 scales.
struct ExpertLayout {
    uint64_t w1 = 0, w2 = 5898240, w3 = 11796480, s1 = 17694720, s2 = 18063360, s3 = 18432000;
    uint64_t slot = 18800640;
    int dim = 5120, inter = 2304;
    // The expert store's slot (experts/layout.h SlotOffsets, docs/mac/experts.md): w1 | w2 | w3 codes, a 16 KiB gap
    // (room for the page-aligned pread's overhang), then s1 | s2 | s3. What routed() reads.
    static ExpertLayout store(uint64_t slot_bytes = 18825216) {
        ExpertLayout l;
        l.w1 = 0, l.w2 = 5898240, l.w3 = 11796480, l.s1 = 17711104, l.s2 = 18079744, l.s3 = 18448384;
        l.slot = slot_bytes;
        return l;
    }
    static ExpertLayout cuda() {
        ExpertLayout l;
        l.w1 = 0, l.s1 = 5898240, l.w3 = 6266880, l.s3 = 12165120, l.w2 = 12533760, l.s2 = 18432000;
        return l;
    }
};

// A kernel configuration. Row-dot kernel (mma 0): G lane groups per simdgroup (each 32 / G lanes over the blocks of a
// row), RS rows per group, NSG simdgroups per threadgroup. Simdgroup-matrix kernel (mma 1, 2+ columns): RS row tiles of 8
// per threadgroup, NSG simdgroups splitting k. 0 (mma -1) = the built-in choice for the shape.
struct Cfg {
    int g = 0, rs = 0, nsg = 0, mma = -1;
};

#ifdef __OBJC__
struct Buf {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0;
};

// A weight matrix as stored: codes w ([rows][k] FP8 / BF16 / F32, [rows][k / 2] FP4) and scales s (FP8:
// [ceil(rows / 32)][k / 32]; FP4: [rows][k / 32]; none for BF16 / F32). k % 32 == 0; w at least 8-byte aligned (so a
// shard's mmap can be read in place: test_linear checks that an 8-byte aligned matrix gives the same bits), s any.
struct Matrix {
    Fmt fmt = Fmt::FP8;
    Buf w, s;
    int rows = 0, k = 0;
};

class Linear {
public:
    // Compiles nothing yet: kernels are built on first use (or by prepare()); the source is linear.metal, embedded.
    bool init(id<MTLDevice> dev, std::string *err = nullptr);

    // y[c][yoff + r] = sum_k W[r][k] x[c][k] for c < ncol (1..16, or a multiple of 16: each output then has the bits the
    // 16-column call of its group of 16 gives it), r < rows; x row c at x + c * x_stride floats, y row
    // c at y + c * y_stride floats. round_bf16: outputs rounded to BF16 (the official GEMMs' output dtype).
    void gemv(id<MTLComputeCommandEncoder> enc, const Matrix &m, Buf x, int x_stride, Buf y, int y_stride, int ncol,
              bool round_bf16, Cfg cfg = {});

    // A block-diagonal matrix (wo_a): groups of rows_per_group rows each read their own input slice: rows
    // g * rows_per_group .. of output row c read x[c * x_stride + g * group_x_stride ..] (k values each).
    void gemv_grouped(id<MTLComputeCommandEncoder> enc, const Matrix &m, int rows_per_group, int group_x_stride, Buf x,
                      int x_stride, Buf y, int y_stride, int ncol, bool round_bf16, Cfg cfg = {});

    // The general form: njobs jobs (in a buffer, e.g. filled on the GPU) of one shape, codes at wbuf + w_base + job.woff,
    // scales at sbuf + s_base + job.soff. max_ncol bounds every job's ncol (it picks the kernel). x_by_yrow: column c
    // reads x row yrow[c] instead of xrow[c].
    void gemv_jobs(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                   uint64_t s_base, Buf jobs, int njobs, int max_ncol, Buf x, int x_stride, Buf y, int y_stride,
                   bool round_bf16, Cfg cfg = {}, bool x_by_yrow = false);

    // Several matrices of one format and k that read the same input rows (wq_a + wkv; compressor wkv + wgate; shared w1
    // + w3 ...), in one dispatch: y[i] = m[i] x as gemv would give each (at most 18 matrices).
    void gemv_multi(id<MTLComputeCommandEncoder> enc, const Matrix *m, const Buf *y, const int *y_stride, int nm, Buf x,
                    int x_stride, int ncol, bool round_bf16, Cfg cfg = {});

    // Routed experts, gate + up + SwiGLU + weight + FP8 quant: for each job (an expert slot at slots + job.woff) and
    // column c: mid[yrow[c]][0 .. inter) = act_quant_fp8(bf16(silu(min(bf16(w1 x), limit)) *
    // clamp(bf16(w3 x), -limit, limit) * weight[c])), x row xrow[c] of x (stride dim). debug_gu (optional): the
    // unrounded w1 x, w3 x sums at [yrow][2][inter].
    // indirect (optional): the threadgroup grid from a buffer (MTLDispatchThreadgroupsIndirectArguments: inter / 32,
    // the jobs, 1), so that a job table built on the GPU sets its own count.
    void expert_gate_up(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                        int max_ncol, Buf x, Buf mid, float limit, Buf debug_gu = {}, Cfg cfg = {}, Buf indirect = {});
    // Routed experts, down: y[yrow[c]][0 .. dim) = bf16(w2 mid[yrow[c]]) (mid stride inter, y stride dim). indirect:
    // as above, x = ceil(dim / rows_per_threadgroup(resolve(FP4, dim, inter, max_ncol, njobs, cfg))).
    void expert_down(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                     int max_ncol, Buf mid, Buf y, Cfg cfg = {}, Buf indirect = {});

    // The job tables of a layer's routed experts, built on the GPU from its routing (one dispatch): pairs (j < n, k <
    // topk) of w / hit / slot ([.][kt] float / int32 / int32); pass 0 the pairs with hit != 0, pass 1 the others; the
    // pairs of one slot are one job (the expert read once), column (j, k) reading xq row j and writing row j kt + k.
    // Jobs of big_min or more columns (big_min > 0) go to jobs_big, the others to jobs_small (each n topk jobs of room);
    // ind (48 bytes) gets the indirect grids for expert_gate_up / expert_down of the two tables: offsets 0 / 12
    // (small), 24 / 36 (big), with dn_small / dn_big the down kernels' x. quant: also xq = act_quant_fp8(x), n rows of
    // dim. n topk <= 256. mid_min > 0: jobs of mid_min .. big_min - 1 columns go to jobs_mid instead, with their grids
    // at ind offsets 48 / 60 (72 bytes; dn_mid the down kernel's x).
    void expert_jobs(id<MTLComputeCommandEncoder> enc, Buf w, Buf hit, Buf slot, int n, int topk, int kt, int pass,
                     uint64_t expert_bytes, int big_min, Buf jobs_small, Buf jobs_big, Buf ind, int gu_x, int dn_small,
                     int dn_big, Buf x, Buf xq, int dim, bool quant, int mid_min = 0, Buf jobs_mid = {}, int dn_mid = 0);

    // The shared expert (FP8 w1 / w3 [inter][dim], w2 [dim][inter]) on ncol input rows: mid as expert_gate_up with
    // weight 1 (then gemv(w2, mid, round_bf16 = true) gives its output). scratch (ncol * 2 * inter floats, optional):
    // from 3 rows, gate and up go through gemv_multi into it (BF16-rounded) and a SwiGLU + quant dispatch follows, which
    // fills the GPU better than the fused kernel's inter / 32 threadgroups; the values are the same. debug_gu: the fused
    // kernel's unrounded sums (ignored on the scratch path, whose scratch holds the rounded ones).
    void shared_gate_up(id<MTLComputeCommandEncoder> enc, const Matrix &w1, const Matrix &w3, Buf x, int x_stride,
                        Buf mid, int mid_stride, int ncol, float limit, Buf debug_gu = {}, Cfg cfg = {},
                        Buf scratch = {});

    // SwiGLU + FP8 act quant of gate / up sums gu [ncol][2][inter] (weight 1): the gate/up kernels' epilogue alone.
    void swiglu_quant(id<MTLComputeCommandEncoder> enc, Buf gu, int inter, Buf mid, int mid_stride, int ncol, float limit);

    // act_quant(x, 32, ue8m0) quantize-dequantize as the official kernel (in place when src == dst): per 32 values
    // s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) * s). n % 32 == 0.
    void act_quant_fp8(id<MTLComputeCommandEncoder> enc, Buf src, Buf dst, int n);

    // Peak read bandwidth probe (bytes % 64 == 0); variant 0: 16 B per thread and step, 1: 64 B, 2: 128 B.
    void bw_read(id<MTLComputeCommandEncoder> enc, Buf src, uint64_t bytes, Buf sink, int threads, int variant = 0);

    // Builds the kernels the model's shapes use (so that decode never compiles); returns false on a compile error.
    bool prepare(std::string *err = nullptr);

    // The configuration gemv picks for a shape.
    static Cfg pick(Fmt fmt, int rows, int k, int ncol, int njobs = 1);
    static Cfg pick_gate_up(Fmt fmt, int ncol);
    // The row-dot kernel's lanes-per-row split G of decode (one column) for a shape: the order every column count up to
    // kExactCols keeps.
    static int decode_g(Fmt fmt, int k);
    // Fast mode (FastScope, per thread): pick / pick_gate_up and the shared expert's path choose as before row-count
    // independence, for speed only (the simdgroup-matrix kernels from 3 columns, whose order depends on the column count).
    // For work whose bits do not reach the model's tokens through a row-count dependence: the layer-wise prompt pass
    // (stbl/mac/prefill: its state stays bit for bit what it was), the draft head (drafts only change speed) and the
    // output head's FP8 screening pass (block: the winner is re-scored exactly). Forwards (stbl_step_n) run with it off.
    static void set_fast_mode(bool on);
    static bool fast_mode();
    struct FastScope {
        bool prev;
        FastScope() : prev(fast_mode()) { set_fast_mode(true); }
        ~FastScope() { set_fast_mode(prev); }
    };
    // cfg with its zero fields filled as gemv / gemv_jobs fill them, and the output rows one threadgroup covers.
    static Cfg resolve(Fmt fmt, int rows, int k, int max_ncol, int njobs, Cfg cfg);
    static int rows_per_threadgroup(const Cfg &c);
    static int cols_instance(int ncol);  // the row-dot kernel's compiled column count: 1, 2, 3, 4, 6, 8, 12, 16
    static bool mma_ok(Fmt fmt, int k);  // whether the simdgroup-matrix kernel takes the shape (k % 64; FP4 k % 128)

    // A pipeline by kernel kind ("gemv" / "gate_up": G, RS, NC; "mma": RS, NC = column tiles), format (compiled on
    // first use; nil on error).
    id<MTLComputePipelineState> pipeline(const char *kind, Fmt fmt, int g, int rs, int nc, std::string *err = nullptr);

private:
    void encode_gemv(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                     uint64_t s_base, Buf jobs, const void *inline_jobs, int njobs, int max_ncol, Buf x, int x_stride,
                     Buf y, int y_stride, bool round_bf16, bool x_by_yrow, Cfg cfg, Buf indirect = {});
    void encode_gemv_wide(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                          uint64_t s_base, const void *inline_jobs, int njobs, int ncol, Buf x, int x_stride, Buf y,
                          int y_stride, bool round_bf16, bool x_by_yrow, Cfg cfg, Buf indirect);
    id<MTLDevice> dev_ = nil;
    id<MTLComputePipelineState> act_quant_ = nil, swiglu_ = nil, prep_ = nil, bw_ = nil, bw4_ = nil, bw8_ = nil;
    struct Impl;
    Impl *impl_ = nullptr;
};

// ---- the routed experts as the engine calls them (docs/mac/engine.md) ----------------------------------------------------
// One layer's routed experts for n <= 16 positions, from the expert store's slots (pool, expert_bytes apart; each slot
// in the store's layout, ExpertLayout::store(): w1 | w2 | w3 codes, 16 KiB on, s1 | s2 | s3): for every (j, k) with k < topk
// whose pair belongs to this pass (pass 0: hit != 0; pass 1: the others, their slot written by then),
// out row j kt + k = bf16(w2 act_quant_fp8(bf16(silu(min(bf16(w1 xq_j), limit)) * clamp(bf16(w3 xq_j), +-limit) *
// w[j][k]))), xq_j = act_quant_fp8(xn row j); w / hit / slot are [.][kt] (float / int32 / int32). Each expert is read
// once per pass (its positions are one job). Four dispatches (n <= 2) or six: the job tables (built on the GPU), then
// gate/up and down for the jobs of 1-2 positions and for those of 3+.
ExpertLayout expert_layout(int dim, int inter, size_t expert_bytes);  // the store's layout at this stride (5120 x 2304)
void routed_encode(id<MTLComputeCommandEncoder> e, int dim, int inter, float limit, int kt, id<MTLBuffer> pool,
                   size_t expert_bytes, int topk, id<MTLBuffer> xn, id<MTLBuffer> out, int n, id<MTLBuffer> w,
                   id<MTLBuffer> hit, id<MTLBuffer> slot, int pass);
#if LINEAR_HAS_ENGINE
// The engine's call: routed_encode on step_encoder(s) with cfg's dim, inter, swiglu_limit, kt = kMaxTopk, xn = acts.xn,
// out = acts.routed, w / hit / slot = r's.
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass);
#endif
#endif

}  // namespace stbl::mac::linear
