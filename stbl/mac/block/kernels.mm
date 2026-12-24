// stbl/mac/block/kernels.mm: the host side of the kernels in block.metal (API and math: kernels.h).
#import "kernels.h"

#include <stdio.h>
#include <string.h>

#include <string>



namespace {

enum Pipe {
    P_EMBED,
    P_HC_DOT,
    P_HC_SINKHORN,
    P_HC_PRE_NORM,
    P_RMS_NORM,
    P_HC_POST,
    P_GEMV_BF16,
    P_ROUTER_TOPK,
    P_ACT_QUANT,
    P_GEMV_FP8,
    P_ARGMAX_PART,
    P_ARGMAX_FIN,
    P_TOPK_PART,
    P_HEAD_QUANT,
    P_HEAD_Z,
    P_SCREEN_LO,
    P_SCREEN_SELECT,
    P_SCREEN_ROWS,
    P_SCREEN_FIN,
    P_ROUTER_SCORES,
    P_HC_FINISH,
    P_GUESS,
    P_HEAD_BOUND,
    P_COUNT
};
const char *kPipeNames[P_COUNT] = {"blk_embed",       "blk_hc_dot",       "blk_hc_sinkhorn", "blk_hc_pre_norm", "blk_rms_norm",
                                   "blk_hc_post",     "blk_gemv_bf16",    "blk_router_topk", "blk_act_quant",   "blk_gemv_fp8",
                                   "blk_argmax_part", "blk_argmax_fin",   "blk_topk_part",   "blk_head_quant",  "blk_head_z",
                                   "blk_screen_lo",   "blk_screen_select", "blk_screen_rows",
                                   "blk_screen_fin", "blk_router_scores", "blk_hc_finish", "blk_guess", "blk_head_bound"};

constexpr int kHcChunk = 1024;   // columns per blk_hc_dot threadgroup
constexpr int kArgParts = 128;   // blk_argmax_part chunks per row
constexpr int kTopkParts = 64;   // blk_topk_part chunks per row
constexpr int kScreenParts = 64; // blk_screen_lo chunks per row
constexpr int kScreenRowParts = 256;  // blk_screen_rows threadgroups per row (the past-the-cap case reads every row)
constexpr size_t kAlign = 256;

size_t up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

}  // namespace

// The modules' Metal sources as text (the engine's engine/embed_metal.py table; this module's own Makefile makes one with
// just block.metal for its tests).
struct StblMetalSource {
    const char *name, *text;
};
extern "C" const StblMetalSource stbl_mac_metal_sources[];

struct BlkKernels {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> p[P_COUNT][5];  // [pipe][row bucket 1, 2, 4, 8, 16] (the same pipeline unless specialised)
    BlkCfg c;
};

namespace {

void set_err(char *err, size_t len, const std::string &s) {
    if (err && len) snprintf(err, len, "%s", s.c_str());
}

// the pipelines specialised by row count (function constant NPB: their per-row loops unrolled)
bool by_rows(int p) { return p == P_HC_DOT || p == P_GEMV_BF16 || p == P_GEMV_FP8 || p == P_HEAD_Z || p == P_ROUTER_SCORES; }
int bucket(int n) { return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : n <= 8 ? 3 : 4; }

// a buffer barrier when the encoder runs dispatches concurrently (a serial encoder orders them itself)
void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
// a dispatch's start: pipeline (for n rows). dep: it reads what the function's previous dispatch wrote (barrier first).
// A function's first dispatch has none: ordering it after the caller's work is the caller's (block.h).
void begin(BlkKernels *k, id<MTLComputeCommandEncoder> enc, Pipe p, int n = 16, bool dep = false) {
    if (dep) barrier(enc);
    [enc setComputePipelineState:k->p[p][bucket(n)]];
}
void buf(id<MTLComputeCommandEncoder> enc, BlkBuf b, int i) { [enc setBuffer:b.b offset:b.off atIndex:i]; }
template <class T>
void val(id<MTLComputeCommandEncoder> enc, const T &v, int i) {
    [enc setBytes:&v length:sizeof(T) atIndex:i];
}
// a stand-in for an optional buffer argument the kernel does not read
BlkBuf or_any(BlkBuf b, BlkBuf any) { return b.b ? b : any; }
BlkBuf at(BlkBuf b, size_t bytes) { return {b.b, b.off + bytes}; }
void tgs(id<MTLComputeCommandEncoder> enc, int x, int y, int threads) {
    [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

void check_n(int n) {
    if (n < 1 || n > kBlkMaxRows) {
        fprintf(stderr, "block: n = %d rows out of 1..%d\n", n, kBlkMaxRows);
        abort();
    }
}

}  // namespace

BlkKernels *blk_create(id<MTLDevice> dev, const BlkCfg &cfg, char *err, size_t err_len) {
    if (cfg.hc != 4 || cfg.dim > 5120 || cfg.dim % 256 || cfg.experts > 512 || cfg.topk > 8 || cfg.inter % 32) {
        set_err(err, err_len, "block: shape not covered (hc 4, dim <= 5120 and % 256, experts <= 512, topk <= 8)");
        return nullptr;
    }
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError *e = nil;
    const char *src = nullptr;
    for (const StblMetalSource *m = stbl_mac_metal_sources; m->name; m++)
        if (!strcmp(m->name, "block/block.metal")) src = m->text;
    if (!src) {
        set_err(err, err_len, "block: block/block.metal is not in stbl_mac_metal_sources (module.mk's MAC_METAL)");
        return nullptr;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&e];
    if (!lib) {
        set_err(err, err_len, std::string("block.metal: ") + e.localizedDescription.UTF8String);
        return nullptr;
    }
    BlkKernels *k = new BlkKernels;
    k->dev = dev;
    k->c = cfg;
    for (int i = 0; i < P_COUNT; i++)
        for (int b = 0; b < 5; b++) {
            if (b > 0 && !by_rows(i)) {
                k->p[i][b] = k->p[i][0];
                continue;
            }
            NSString *name = [NSString stringWithUTF8String:kPipeNames[i]];
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            const int np = by_rows(i) ? 1 << b : kBlkMaxRows;
            [cv setConstantValue:&np type:MTLDataTypeInt atIndex:0];
            id<MTLFunction> f = [lib newFunctionWithName:name constantValues:cv error:&e];
            k->p[i][b] = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!k->p[i][b]) {
                set_err(err, err_len, std::string("block: pipeline ") + kPipeNames[i] + (e ? std::string(": ") + e.localizedDescription.UTF8String : ""));
                delete k;
                return nullptr;
            }
        }
    return k;
}

void blk_destroy(BlkKernels *k) { delete k; }
const BlkCfg &blk_cfg(const BlkKernels *k) { return k->c; }

void blk_embed(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf table, BlkBuf tok, BlkBuf h, BlkBuf pre_mix, int n) {
    check_n(n);
    begin(k, enc, P_EMBED);
    buf(enc, table, 0), buf(enc, tok, 1), buf(enc, h, 2), buf(enc, pre_mix, 3), val(enc, k->c.dim, 4);
    [enc dispatchThreads:MTLSizeMake(k->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

size_t blk_hc_scratch_bytes(int n) { return up((size_t)n * 25 * 32 * 4); }

void blk_hc_mixes(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf fn, BlkBuf scale, BlkBuf base, BlkBuf pre,
                  BlkBuf post, BlkBuf comb, BlkBuf scratch, int n) {
    check_n(n);
    const int len = k->c.hc * k->c.dim, nch = (len + kHcChunk - 1) / kHcChunk, mix = (2 + k->c.hc) * k->c.hc;
    begin(k, enc, P_HC_DOT, n);
    buf(enc, x, 0), buf(enc, fn, 1), buf(enc, scratch, 2), val(enc, len, 3), val(enc, n, 4);
    buf(enc, x, 5), buf(enc, x, 6), buf(enc, x, 7), val(enc, k->c.dim, 8);  // the hc_pre row is not dispatched
    tgs(enc, nch, mix + 1, 256);
    begin(k, enc, P_HC_SINKHORN, 16, true);
    buf(enc, scratch, 0), buf(enc, scale, 1), buf(enc, base, 2), buf(enc, pre, 3), buf(enc, post, 4), buf(enc, comb, 5);
    val(enc, len, 6), val(enc, nch, 7), val(enc, k->c.sinkhorn_iters, 8), val(enc, k->c.norm_eps, 9), val(enc, k->c.hc_eps, 10);
    tgs(enc, n, 1, 32);
}

size_t blk_hc_front_scratch_bytes(const BlkKernels *k, int n) {
    return blk_hc_scratch_bytes(n) + up((size_t)n * 8 * 4) + up((size_t)n * k->c.dim * 4);
}
void blk_hc_front(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre_in, BlkBuf fn, BlkBuf scale, BlkBuf base,
                  BlkBuf norm_w, BlkBuf pre_out, BlkBuf post, BlkBuf comb, BlkBuf xn, BlkBuf t0, BlkBuf xq, BlkBuf scratch, int n) {
    check_n(n);
    const BlkCfg &c = k->c;
    if (c.dim % 1024 || c.dim / 1024 > 8) {
        fprintf(stderr, "block: blk_hc_front needs dim %% 1024 == 0, dim <= 8192\n");
        abort();
    }
    const int len = c.hc * c.dim, nch = (len + kHcChunk - 1) / kHcChunk, mix = (2 + c.hc) * c.hc, flags = xq.b ? 1 : 0;
    const BlkBuf part = scratch, part2 = at(scratch, blk_hc_scratch_bytes(n)), tb = t0.b ? t0 : at(part2, up((size_t)n * 8 * 4));
    begin(k, enc, P_HC_DOT, n);
    buf(enc, x, 0), buf(enc, fn, 1), buf(enc, part, 2), val(enc, len, 3), val(enc, n, 4);
    buf(enc, pre_in, 5), buf(enc, tb, 6), buf(enc, part2, 7), val(enc, c.dim, 8);
    tgs(enc, nch, mix + 2, 256);
    begin(k, enc, P_HC_FINISH, 16, true);
    buf(enc, part, 0), buf(enc, scale, 1), buf(enc, base, 2), buf(enc, pre_out, 3), buf(enc, post, 4), buf(enc, comb, 5);
    val(enc, len, 6), val(enc, nch, 7), val(enc, c.sinkhorn_iters, 8), val(enc, c.norm_eps, 9), val(enc, c.hc_eps, 10);
    buf(enc, tb, 11), buf(enc, part2, 12), buf(enc, norm_w, 13), buf(enc, xn, 14), buf(enc, or_any(xq, xn), 15), val(enc, c.dim, 16);
    val(enc, flags, 17);
    tgs(enc, 1 + c.dim / 1024, n, 256);
}

static void hc_pre_norm(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre, BlkBuf norm_w, BlkBuf xn,
                        BlkBuf t0, int n, int flags) {
    check_n(n);
    begin(k, enc, P_HC_PRE_NORM);
    buf(enc, x, 0), buf(enc, pre, 1), buf(enc, or_any(norm_w, x), 2), buf(enc, or_any(xn, x), 3), buf(enc, or_any(t0, x), 4);
    val(enc, k->c.dim, 5), val(enc, k->c.norm_eps, 6), val(enc, flags, 7);
    tgs(enc, n, 1, 256);
}
void blk_hc_pre_norm(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre, BlkBuf norm_w, BlkBuf xn, BlkBuf t0,
                     int n) {
    hc_pre_norm(k, enc, x, pre, norm_w, xn, t0, n, t0.b ? 1 : 0);
}
void blk_hc_pre(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf pre, BlkBuf t0, int n) {
    hc_pre_norm(k, enc, x, pre, BlkBuf{}, BlkBuf{}, t0, n, 3);
}

void blk_rms_norm(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf w, BlkBuf out, int n) {
    check_n(n);
    begin(k, enc, P_RMS_NORM);
    buf(enc, x, 0), buf(enc, w, 1), buf(enc, out, 2), val(enc, k->c.dim, 3), val(enc, k->c.norm_eps, 4);
    tgs(enc, n, 1, 256);
}

static void hc_post(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf sub, BlkBuf res, BlkBuf post, BlkBuf comb, BlkBuf out,
                    BlkBuf routed, BlkBuf ids, BlkBuf shared, int K, BlkBuf y, int flags, int n, int ld = 0) {
    check_n(n);
    begin(k, enc, P_HC_POST);
    buf(enc, or_any(sub, res), 0), buf(enc, res, 1), buf(enc, post, 2), buf(enc, comb, 3), buf(enc, out, 4), val(enc, k->c.dim, 5);
    buf(enc, or_any(routed, res), 6), buf(enc, or_any(ids, res), 7), buf(enc, or_any(shared, res), 8), val(enc, K, 9);
    buf(enc, or_any(y, res), 10), val(enc, flags, 11), val(enc, ld, 12);
    [enc dispatchThreads:MTLSizeMake(k->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void blk_hc_post(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf sub, BlkBuf res, BlkBuf post, BlkBuf comb, BlkBuf out,
                 int n) {
    hc_post(k, enc, sub, res, post, comb, out, BlkBuf{}, BlkBuf{}, BlkBuf{}, 0, BlkBuf{}, 0, n);
}
void blk_moe_combine_post(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf routed, BlkBuf ids, int K, BlkBuf shared,
                          BlkBuf res, BlkBuf post, BlkBuf comb, BlkBuf out, BlkBuf y_out, int n, bool as_given, int ld) {
    if (ld == 0) ld = K;
    if (K < 1 || K > 8 || ld < K) {
        fprintf(stderr, "block: combine of %d routed outputs (1..8), %d slots\n", K, ld);
        abort();
    }
    hc_post(k, enc, BlkBuf{}, res, post, comb, out, routed, ids, shared, K, y_out, (y_out.b ? 1 : 0) | (as_given ? 2 : 0), n, ld);
}

static void gemv_bf16(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf W, BlkBuf x, BlkBuf y, int rows, int kk, int n,
                      int mode) {
    check_n(n);
    const int rr = 1;  // rows per simdgroup (block.metal RR)
    if (rows % rr || kk % 256) {
        fprintf(stderr, "block: BF16 GEMV shape not covered\n");
        abort();
    }
    begin(k, enc, P_GEMV_BF16, n);
    buf(enc, W, 0), buf(enc, x, 1), buf(enc, y, 2), val(enc, rows, 3), val(enc, kk, 4), val(enc, n, 5), val(enc, mode, 6);
    tgs(enc, (rows / rr + 7) / 8, 1, 256);
}

void blk_router_scores(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf scores, int n) {
    check_n(n);
    const int rows = k->c.experts, kk = k->c.dim;
    if (kk % 1024) {
        fprintf(stderr, "block: router k %% 1024\n");
        abort();
    }
    begin(k, enc, P_ROUTER_SCORES, n);
    buf(enc, gate_w, 0), buf(enc, xn, 1), buf(enc, scores, 2), val(enc, rows, 3), val(enc, kk, 4), val(enc, n, 5);
    tgs(enc, (rows + 1) / 2, 1, 256);
}
void blk_router(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf bias, BlkBuf scores, BlkBuf ids,
                BlkBuf weights, int n, int ld) {
    if (ld == 0) ld = k->c.topk;
    blk_router_scores(k, enc, xn, gate_w, scores, n);
    begin(k, enc, P_ROUTER_TOPK, 16, true);
    buf(enc, scores, 0), buf(enc, bias, 1), buf(enc, ids, 2), buf(enc, weights, 3);
    val(enc, k->c.experts, 4), val(enc, k->c.topk, 5), val(enc, k->c.route_scale, 6), val(enc, ld, 7);
    tgs(enc, n, 1, 32);
}

void blk_guess(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf gate_w, BlkBuf bias, BlkBuf scores, BlkBuf guess,
               int n, int top, int maxg) {
    if (top < 1 || top > 16) {
        fprintf(stderr, "block: guess top %d (1..16)\n", top);
        abort();
    }
    blk_router_scores(k, enc, xn, gate_w, scores, n);
    begin(k, enc, P_GUESS, 16, true);
    buf(enc, scores, 0), buf(enc, bias, 1), buf(enc, guess, 2), val(enc, k->c.experts, 3), val(enc, top, 4), val(enc, n, 5);
    val(enc, maxg, 6);
    tgs(enc, 1, 1, 32 * n);
}

void blk_act_quant(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf x, BlkBuf u, BlkBuf xq, int count) {
    const int nblk = count / 32, mode = u.b ? 1 : 0;
    begin(k, enc, P_ACT_QUANT);
    buf(enc, x, 0), buf(enc, xq, 1), val(enc, nblk, 2), buf(enc, or_any(u, x), 3), val(enc, mode, 4), val(enc, k->c.swiglu_limit, 5);
    [enc dispatchThreads:MTLSizeMake((size_t)nblk * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void blk_linear_fp8(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkFp8 &w0, BlkBuf y0, const BlkFp8 *w1, BlkBuf y1,
                    BlkBuf xq, int n, bool round_out) {
    check_n(n);
    const int rows1 = w1 ? w1->rows : 0, ro = round_out ? 1 : 0;
    if (w0.k % 32 || w0.rows % 32 || (w1 && (w1->k != w0.k || w1->rows % 32))) {
        fprintf(stderr, "block: FP8 linear shape not covered\n");
        abort();
    }
    begin(k, enc, P_GEMV_FP8, n);
    buf(enc, w0.w, 0), buf(enc, w0.s, 1), buf(enc, w1 ? w1->w : w0.w, 2), buf(enc, w1 ? w1->s : w0.s, 3), buf(enc, xq, 4);
    buf(enc, y0, 5), buf(enc, w1 ? y1 : y0, 6), val(enc, w0.rows, 7), val(enc, rows1, 8), val(enc, w0.k, 9), val(enc, n, 10);
    val(enc, ro, 11);
    tgs(enc, (w0.rows + rows1 + 7) / 8, 1, 256);
}

size_t blk_shared_scratch_bytes(const BlkKernels *k, int n) {
    return up((size_t)n * k->c.dim * 4) + 3 * up((size_t)n * k->c.inter * 4);
}
void blk_shared_expert(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, const BlkFp8 &w1, const BlkFp8 &w3,
                       const BlkFp8 &w2, BlkBuf out, BlkBuf scratch, int n, BlkBuf xq_in) {
    const BlkCfg &c = k->c;
    const BlkBuf xq = xq_in.b ? xq_in : scratch, g = at(scratch, up((size_t)n * c.dim * 4)), u = at(g, up((size_t)n * c.inter * 4)),
                 mq = at(u, up((size_t)n * c.inter * 4));
    if (!xq_in.b) blk_act_quant(k, enc, xn, BlkBuf{}, xq, n * c.dim), barrier(enc);
    blk_linear_fp8(k, enc, w1, g, &w3, u, xq, n, true);
    barrier(enc);
    blk_act_quant(k, enc, g, u, mq, n * c.inter);
    barrier(enc);
    blk_linear_fp8(k, enc, w2, out, nullptr, BlkBuf{}, mq, n, true);
}

void blk_head_logits(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf xn, BlkBuf head, BlkBuf logits, int n) {
    gemv_bf16(k, enc, head, xn, logits, k->c.vocab, k->c.dim, n, 0);
}

size_t blk_argmax_scratch_bytes(int n) { return up((size_t)n * kArgParts * 8); }
void blk_argmax(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf vals, int rows, BlkBuf out_ids, BlkBuf out_vals, BlkBuf scratch,
                int n) {
    check_n(n);
    begin(k, enc, P_ARGMAX_PART);
    buf(enc, vals, 0), buf(enc, scratch, 1), val(enc, rows, 2);
    tgs(enc, kArgParts, n, 256);
    begin(k, enc, P_ARGMAX_FIN, 16, true);
    buf(enc, scratch, 0), buf(enc, out_ids, 1), val(enc, kArgParts, 2), buf(enc, out_vals, 3);
    tgs(enc, n, 1, 32);
}

size_t blk_topk_scratch_bytes(int n, int kk) { return 2 * up((size_t)n * kTopkParts * kk * 4); }
void blk_topk(BlkKernels *k, id<MTLComputeCommandEncoder> enc, BlkBuf vals, int rows, int kk, BlkBuf vals_out, BlkBuf ids_out,
              BlkBuf scratch, int n) {
    check_n(n);
    if (kk < 1 || kk > 64) {
        fprintf(stderr, "block: top %d (1..64)\n", kk);
        abort();
    }
    const BlkBuf pv = scratch, pi = at(scratch, up((size_t)n * kTopkParts * kk * 4));
    int merge = 0;
    begin(k, enc, P_TOPK_PART);
    buf(enc, vals, 0), buf(enc, vals, 1), buf(enc, pv, 2), buf(enc, pi, 3), val(enc, rows, 4), val(enc, kk, 5), val(enc, merge, 6);
    tgs(enc, kTopkParts, n, 256);
    merge = 1;
    const int mrows = kTopkParts * kk;
    begin(k, enc, P_TOPK_PART, 16, true);
    buf(enc, pv, 0), buf(enc, pi, 1), buf(enc, vals_out, 2), buf(enc, ids_out, 3), val(enc, mrows, 4), val(enc, kk, 5), val(enc, merge, 6);
    tgs(enc, 1, n, 256);
}

bool blk_head_screen_build(BlkKernels *k, id<MTLCommandQueue> q, BlkBuf head, BlkHeadScreen *hs, char *err, size_t err_len) {
    const int V = k->c.vocab, D = k->c.dim;
    if (V % 32 || D % 32) {
        set_err(err, err_len, "block: head screen needs vocab and dim % 32");
        return false;
    }
    hs->rows = V, hs->k = D;
    hs->q = [k->dev newBufferWithLength:(size_t)V * D options:MTLResourceStorageModeShared];
    hs->s = [k->dev newBufferWithLength:(size_t)(V / 32) * (D / 32) options:MTLResourceStorageModeShared];
    hs->cb = [k->dev newBufferWithLength:(size_t)V * 4 options:MTLResourceStorageModeShared];
    if (!hs->q || !hs->s || !hs->cb) {
        set_err(err, err_len, "block: head screen buffers");
        return false;
    }
    // gamma: any FP32 evaluation of a k-term dot product (any order, any blocking, products rounded or fused; the GEMV of
    // the full head, the FP8 pass, whether this module's or linear's row-dot or simdgroup-matrix kernels) is within
    // gamma_m sum |w_i x_i| of the exact one with m = k + 1 (Higham 3.1); m = k + 64 leaves room. sum |w_i x_i| <= |w| |x|.
    const double m = D + 64, u = 1.0 / (1 << 24);
    const float gamma = (float)(m * u / (1 - m * u) * 1.01);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    begin(k, enc, P_HEAD_QUANT);
    buf(enc, head, 0), [enc setBuffer:hs->q offset:0 atIndex:1], [enc setBuffer:hs->s offset:0 atIndex:2], val(enc, D, 3);
    tgs(enc, D / 32, V / 32, 256);
    begin(k, enc, P_HEAD_BOUND, 16, true);
    buf(enc, head, 0), [enc setBuffer:hs->q offset:0 atIndex:1], [enc setBuffer:hs->s offset:0 atIndex:2];
    [enc setBuffer:hs->cb offset:0 atIndex:3], val(enc, V, 4), val(enc, D, 5), val(enc, gamma, 6);
    tgs(enc, (V + 7) / 8, 1, 256);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        set_err(err, err_len, "block: head screen build failed");
        return false;
    }
    return true;
}

size_t blk_head_screen_scratch_bytes(const BlkHeadScreen &hs, int n, int cap) {
    return up((size_t)n * hs.rows * 4) + up((size_t)n * kScreenParts * 4) + up((size_t)n * 4) + up((size_t)n * 4) +
           up((size_t)n * cap * 4) + up((size_t)n * kScreenRowParts * 8);
}
void blk_head_screen(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkHeadScreen &hs, BlkBuf head, BlkBuf xn, BlkBuf out_ids,
                     BlkBuf out_vals, BlkBuf counts, BlkBuf scratch, int n, int cap) {
    check_n(n);
    begin(k, enc, P_HEAD_Z, n);
    [enc setBuffer:hs.q offset:0 atIndex:0], [enc setBuffer:hs.s offset:0 atIndex:1], buf(enc, xn, 2), buf(enc, scratch, 3);
    val(enc, hs.rows, 4), val(enc, hs.k, 5), val(enc, n, 6);
    tgs(enc, (hs.rows + 7) / 8, 1, 256);
    barrier(enc);
    blk_head_screen_z(k, enc, hs, head, xn, scratch, out_ids, out_vals, counts, scratch, n, cap);
}
void blk_head_screen_z(BlkKernels *k, id<MTLComputeCommandEncoder> enc, const BlkHeadScreen &hs, BlkBuf head, BlkBuf xn, BlkBuf z,
                       BlkBuf out_ids, BlkBuf out_vals, BlkBuf counts, BlkBuf scratch, int n, int cap) {
    check_n(n);
    const int V = hs.rows, D = hs.k;
    const BlkBuf part = at(scratch, up((size_t)n * V * 4)), xnorm = at(part, up((size_t)n * kScreenParts * 4)),
                 count0 = at(xnorm, up((size_t)n * 4)), cand = at(count0, up((size_t)n * 4)), rpart = at(cand, up((size_t)n * cap * 4));
    const BlkBuf count = counts.b ? counts : count0;
    begin(k, enc, P_SCREEN_LO);  // also zeroes the counts
    buf(enc, z, 0), [enc setBuffer:hs.cb offset:0 atIndex:1], buf(enc, xn, 2), buf(enc, part, 3), buf(enc, xnorm, 4);
    val(enc, V, 5), val(enc, D, 6), buf(enc, count, 7);
    tgs(enc, kScreenParts, n, 256);
    begin(k, enc, P_SCREEN_SELECT, 16, true);
    buf(enc, z, 0), [enc setBuffer:hs.cb offset:0 atIndex:1], buf(enc, xnorm, 2), buf(enc, part, 3), buf(enc, cand, 4);
    buf(enc, count, 5), val(enc, V, 6), val(enc, kScreenParts, 7), val(enc, cap, 8);
    [enc dispatchThreads:MTLSizeMake(64 * 256, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    begin(k, enc, P_SCREEN_ROWS, 16, true);
    buf(enc, head, 0), buf(enc, xn, 1), buf(enc, cand, 2), buf(enc, count, 3), buf(enc, rpart, 4), val(enc, V, 5), val(enc, D, 6);
    val(enc, cap, 7);
    tgs(enc, kScreenRowParts, n, 256);
    begin(k, enc, P_SCREEN_FIN, 16, true);
    buf(enc, rpart, 0), buf(enc, out_ids, 1), buf(enc, out_vals, 2), val(enc, kScreenRowParts, 3);
    tgs(enc, n, 1, 32);
}
