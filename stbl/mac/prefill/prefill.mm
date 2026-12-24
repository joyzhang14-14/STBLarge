// The layer-wise prefill (prefill.h; docs/mac/prefill.md "The pass"). A prompt of n positions runs layer by layer; within
// a layer, in passes of at most P positions (STBL_MAC_PREFILL_PASS, default 4096) in position order: the layer's dense part
// for the pass's positions, then its routed experts grouped by expert, each computed for all the pass's positions that
// route to it. Each position gets what the forwards of 8 give it, up to the order of FP32 additions inside matrix
// products (docs/mac/prefill.md "Arithmetic"); the order of the loops (layers outer, passes inner) changes no position's
// arithmetic: the same kernels on the same pass-sized batches as with passes outer.
//
//   embedding of all n positions into H (the residual streams, kept for the whole prompt), pre_mix one-hot
//   per layer il:
//     the store pins all of layer il + 1's experts and starts reading the missing ones behind any demand read
//     (read-ahead, prompts of STBL_MAC_PREFILL_AHEAD = 1024 positions or more)
//     per pass:
//       A (one command buffer): [Engram il] for 16-row chunks in position order: mHC front (attn half) -> attention
//         (attn_encode: its caches written for those positions) ; then for 16-row chunks: hc_post, mHC front (ffn half),
//         router ; the shared expert over the pass (pf_gemm). Committed and waited for: the host needs the routes.
//       host: the routes grouped by expert; the store pins every expert of the pass (hits) and reads the misses; waits
//         for the reads. The pins are kept for the layer's later passes (experts::keep), so each of the layer's experts is
//         read at most once per prompt (the cache could not hold every layer's experts from one pass to the next).
//       B (one command buffer): the experts in batches (gather, gate/up, SwiGLU + quant, down to BF16 rows per (position,
//         rank)); the MoE sum + hc_post per 16 rows (block's kernel, ascending expert id as block::combine). Waited for.
//     the layer's pins go (experts::release).
//   after the last layer: hc_pre + norm of the last position and block::head -> logits, greedy token.
//
// What carries from one layer to the next is kept for all n positions: H, PRE (hc_pre's mix), PICKS and KEEP (below),
// Engram's rows (read for the whole prompt at the start). The rest is one pass's scratch.
//
// The attention runs attn_encode 16 rows at a time (its caches, picks and window ring are written as a verify of those
// rows would). Layers that read the last index source's picks get them per position from PICKS (the module keeps only
// the last call's 16 rows). The candidate-block flags that cand_layer writes are likewise kept per position (KEEP) once
// the prompt passes cand_blocks * cand_block (16,384) positions, where not every block is a candidate, and put back
// before each later index source's call of the same rows.
#include "prefill.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "attn/attn.h"
#include "attn/attn_core.h"
#include "block/block.h"
#include "block/kernels.h"
#include "dspark/dspark.h"
#include "engram/engram.h"
#include "experts/experts.h"
#include "experts/layout.h"
#include "linear/linear.h"
#include "pf_ane.h"
#include "pf_kernels.h"

namespace stbl::mac::prefill {

namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

long env_long(const char *k, long d) {
    const char *v = getenv(k);
    return v && *v ? atol(v) : d;
}

constexpr int kRows = 16;  // rows of one attn_encode / blk_* call

// A tensor mapped read-only from its shard (no copy: the page cache holds it), wrapped as a Metal buffer.
struct Mapped {
    void *base = nullptr;
    size_t len = 0;
    id<MTLBuffer> buf = nil;
    size_t off = 0;  // the tensor's first byte in buf
};

struct LayerW {
    // block's small weights, copied (16-byte aligned for blk_*)
    id<MTLBuffer> afn, asc, abase, ffn, fsc, fbase, anorm, fnorm, gate, bias;
    id<MTLBuffer> bias_vl;  // the image positions' router bias (ffn.gate.bias_vl), nil when the checkpoint has none
    // the shared expert, mapped (FP8 codes and scales; pf_gemm takes 8-byte aligned weights)
    PfBuf w1, s1, w3, s3, w2, s2;
};

struct Pass;  // one run's buffers

}  // namespace

struct Prefill {
    Modules md;
    ModelCfg cfg;
    Ctx *c = nullptr;
    PfCtx k;
    BlkKernels *bk = nullptr;
    std::vector<LayerW> L;
    std::vector<Mapped> maps;
    id<MTLBuffer> onorm = nil;
    // Engram (layers 1, 14): its weights' qk (the module's), wkv mapped, and its layout
    std::vector<int> eng_layer;  // model layer -> Engram layer index (-1)
    std::vector<id<MTLBuffer>> eng_qk;
    std::vector<PfBuf> eng_wkv, eng_wkv_s;
    const std::atomic<int64_t> *cancel = nullptr;  // set_cancel
    int ctx = 0, pass_max = 4096, min_tokens = 64, rows_cap = 16384, ahead_min = 1024;
    bool rank_sum = false;
    int verbose = 0;  // STBL_MAC_PREFILL_VERBOSE: 1 the run's times, 2 also per layer
    // the store's protocol on synthetic routes (rows of distinct experts)
    Route rr;
    // timing of the last run (seconds): host (dense, reads, experts), GPU (g_a dense, g_b experts), e_a the dense command
    // buffers' encoding on the host (with the waits for Engram's rows)
    double t_a = 0, t_read = 0, t_b = 0, t_total = 0, g_a = 0, e_a = 0, g_b = 0;
    // the ANE path (STBL_MAC_ANE=1, pf_ane.h): the dense projections on the Neural Engine; nullptr: off (the default)
    std::unique_ptr<PfAne> ane;
    int ane_min = 0;  // helper mode: prompts (stbl_prefill calls) of at least this many tokens start the helper
    ~Prefill() {
        ane.reset();
        for (Mapped &m : maps) {
            m.buf = nil;
            if (m.base) munmap(m.base, m.len);
        }
        if (bk) blk_destroy(bk);
    }
};

namespace {

id<MTLBuffer> read_copy(Prefill *p, const std::string &name) {
    const st::Tensor &t = p->md.ckpt->need(name);
    id<MTLBuffer> b = ctx_alloc(p->c, t.nbytes, name.c_str());
    std::string e;
    if (!p->md.ckpt->read(t, buf_ptr(b), 0, t.nbytes, &e)) throw std::runtime_error("prefill: " + name + ": " + e);
    return b;
}

PfBuf map_tensor(Prefill *p, const std::string &name) {
    const st::Tensor &t = p->md.ckpt->need(name);
    const size_t pg = page_size(), a0 = t.offset / pg * pg, a1 = (t.offset + t.nbytes + pg - 1) / pg * pg;
    Mapped m;
    m.len = a1 - a0;
    m.base = mmap(nullptr, m.len, PROT_READ, MAP_SHARED, p->md.ckpt->fd(t.shard), (off_t)a0);
    if (m.base == MAP_FAILED) throw std::runtime_error("prefill: mmap " + name);
    m.buf = ctx_wrap(p->c, m.base, m.len, name.c_str());
    if (!m.buf) {
        munmap(m.base, m.len);
        throw std::runtime_error("prefill: wrapping " + name + " as a Metal buffer failed");
    }
    m.off = t.offset - a0;
    p->maps.push_back(m);
    return PfBuf{m.buf, m.off};
}

BlkBuf BB(id<MTLBuffer> b, size_t off = 0) { return BlkBuf{b, off}; }
PfBuf PB(id<MTLBuffer> b, size_t off = 0) { return PfBuf{b, off}; }

void copy_u32(Prefill *p, id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, uint32_t n) {
    [e setComputePipelineState:pf_pipe(p->k, "pf_copy_u32")];
    [e setBuffer:src offset:so atIndex:0];
    [e setBuffer:dst offset:dof atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void convert(Prefill *p, id<MTLComputeCommandEncoder> e, const char *kname, id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof,
             uint32_t n) {
    [e setComputePipelineState:pf_pipe(p->k, kname)];
    [e setBuffer:src offset:so atIndex:0];
    [e setBuffer:dst offset:dof atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void barrier(id<MTLComputeCommandEncoder> e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

bool has(const std::vector<int> &v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

namespace {
std::string ane_dir() {
    const char *d = getenv("STBL_MAC_ANE_DIR");
    return d && *d ? std::string(d) : std::string(getenv("HOME") ? getenv("HOME") : "") + "/models-ane/dsv41/S512-fp16";
}
bool ane_wob_gpu() {
    const char *wob = getenv("STBL_MAC_ANE_WOB");
    return wob && !strcmp(wob, "gpu");
}
// the models in a helper process (the default with STBL_MAC_ANE=1; STBL_MAC_ANE_HELPER=0: in this process, for good)
bool ane_helper() { return env_long("STBL_MAC_ANE", 0) != 0 && env_long("STBL_MAC_ANE_HELPER", 1) != 0 && !ane_wob_gpu(); }
}  // namespace

double ane_bytes(int layers) {
    if (env_long("STBL_MAC_ANE", 0) == 0 || ane_helper()) return 0;
    return ane_model_bytes(layers);
}

double ane_tail_bytes(int layers) { return ane_helper() ? ane_model_bytes(layers) : 0; }

double ane_model_bytes(int layers) {
    if (const char *g = getenv("STBL_MAC_ANE_GIB"); g && *g) return atof(g) * 1073741824.0;
    double files = 0;
    const std::string dir = ane_dir();
    for (int il = 0; il < layers; il++)
        for (const char *k : {"attn_in", ane_wob_gpu() ? "attn_oa" : "attn_out", "shared"}) {
            const std::string m = dir + "/L" + std::to_string(il) + "_" + k + ".aimodel";
            NSArray<NSString *> *names = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(m.c_str()) error:nil];
            for (NSString *f : names) {
                NSDictionary *at = [[NSFileManager defaultManager] attributesOfItemAtPath:[@(m.c_str()) stringByAppendingPathComponent:f] error:nil];
                files += (double)[at fileSize];
            }
        }
    return 1.25 * files;
}

Prefill *open(const Modules &m, int ctx, std::string &err) {
    err.clear();
    const char *want = getenv("STBL_MAC_PREFILL");
    if (want && want[0] == '0') return nullptr;  // forwards of 8
    if (!m.ctx || !m.ckpt || !m.cfg || !m.block || !m.attn || !m.experts || !m.acts) return nullptr;
    auto p = std::make_unique<Prefill>();
    try {
        p->md = m;
        p->cfg = *m.cfg;
        p->c = m.ctx;
        p->ctx = ctx;
        p->pass_max = (int)std::max(16L, env_long("STBL_MAC_PREFILL_PASS", 4096)) / kRows * kRows;
        p->min_tokens = (int)std::max(1L, env_long("STBL_MAC_PREFILL_MIN", 64));
        p->rows_cap = (int)std::max(1024L, env_long("STBL_MAC_PREFILL_ROWS", 16384));
        p->verbose = (int)env_long("STBL_MAC_PREFILL_VERBOSE", 0);
        p->ahead_min = (int)env_long("STBL_MAC_PREFILL_AHEAD", 1024);
        const char *sm = getenv("STBL_MAC_MOE_SUM");
        p->rank_sum = sm && !strcmp(sm, "rank");
        const ModelCfg &c = p->cfg;
        if (c.dim != 5120 || c.inter != 2304 || c.topk > kMaxTopk || c.hc != 4) {
            err = "prefill: the pass is written for DeepSeek-V4.1-Flash's shapes";
            return nullptr;
        }
        if (!pf_ctx_init_with(p->k, m.ctx->dev, m.ctx->queue, &err)) return nullptr;
        BlkCfg bc;
        bc.dim = c.dim, bc.hc = c.hc, bc.sinkhorn_iters = c.sinkhorn, bc.norm_eps = c.eps, bc.hc_eps = c.hc_eps;
        bc.experts = c.experts, bc.topk = c.topk, bc.route_scale = c.route_scale, bc.inter = c.inter, bc.swiglu_limit = c.swiglu_limit;
        bc.vocab = c.vocab;
        char eb[512] = {0};
        if (!(p->bk = blk_create(m.ctx->dev, bc, eb, sizeof eb))) {
            err = std::string("prefill: block kernels: ") + eb;
            return nullptr;
        }
        p->L.resize(c.layers);
        for (int il = 0; il < c.layers; il++) {
            LayerW &l = p->L[il];
            const std::string b = "layers." + std::to_string(il) + ".";
            l.afn = read_copy(p.get(), b + "hc_attn_fn"), l.asc = read_copy(p.get(), b + "hc_attn_scale"), l.abase = read_copy(p.get(), b + "hc_attn_base");
            l.ffn = read_copy(p.get(), b + "hc_ffn_fn"), l.fsc = read_copy(p.get(), b + "hc_ffn_scale"), l.fbase = read_copy(p.get(), b + "hc_ffn_base");
            l.anorm = read_copy(p.get(), b + "attn_norm.weight"), l.fnorm = read_copy(p.get(), b + "ffn_norm.weight");
            l.gate = read_copy(p.get(), b + "ffn.gate.weight"), l.bias = read_copy(p.get(), b + "ffn.gate.bias");
            if (const st::Tensor *t = m.ckpt->find(b + "ffn.gate.bias_vl"); t && t->nbytes == (uint64_t)c.experts * 4)
                l.bias_vl = read_copy(p.get(), b + "ffn.gate.bias_vl");
            l.w1 = map_tensor(p.get(), b + "ffn.shared_experts.w1.weight"), l.s1 = map_tensor(p.get(), b + "ffn.shared_experts.w1.scale");
            l.w3 = map_tensor(p.get(), b + "ffn.shared_experts.w3.weight"), l.s3 = map_tensor(p.get(), b + "ffn.shared_experts.w3.scale");
            l.w2 = map_tensor(p.get(), b + "ffn.shared_experts.w2.weight"), l.s2 = map_tensor(p.get(), b + "ffn.shared_experts.w2.scale");
        }
        p->onorm = read_copy(p.get(), "norm.weight");
        if (env_long("STBL_MAC_ANE", 0) != 0) {  // opt in: other arithmetic (FP16 on the ANE), docs/mac/ane.md
            const int rows = (int)env_long("STBL_MAC_ANE_ROWS", 512);
            std::string ae;
            if (ane_helper()) {
                p->ane.reset(pf_ane_open_helper(ane_dir(), c.layers, rows, p->pass_max, m.ctx->dev, ae));
                // below this, the GPU path: starting the helper (its models' load, 0.4-2.3 s) and the expert cache's tail
                // (refilled from the SSD in decode) cost more than the ANE saves (about 1 ms a token)
                p->ane_min = (int)std::max(1L, env_long("STBL_MAC_ANE_MIN", 4096));
            } else
                p->ane.reset(pf_ane_open(ane_dir(), c.layers, rows, ane_wob_gpu(), ae));
            if (!p->ane) throw std::runtime_error("prefill: STBL_MAC_ANE=1 but " + ae);
        }
        p->eng_layer.assign(c.layers, -1);
        if (m.engram) {
            for (size_t li = 0; li < c.engram_layers.size(); li++) {
                const int id = c.engram_layers[li];
                if (id < 0 || id >= c.layers) continue;
                p->eng_layer[id] = (int)li;
                engram::LayerWeights w = engram::load_layer_weights(m.ctx, *m.ckpt, id);  // its qk; wkv mapped below
                p->eng_qk.push_back(w.qk);
                const std::string b = "layers." + std::to_string(id) + ".engram.";
                p->eng_wkv.push_back(map_tensor(p.get(), b + "wkv.weight"));
                p->eng_wkv_s.push_back(map_tensor(p.get(), b + "wkv.scale"));
            }
        }
        // the synthetic route the store resolves: rows of up to topk distinct experts
        const int rows = (c.experts + c.topk - 1) / c.topk + 1;
        p->rr.ids = ctx_alloc(m.ctx, (size_t)rows * kMaxTopk * 4), p->rr.w = ctx_alloc(m.ctx, (size_t)rows * kMaxTopk * 4);
        p->rr.hit = ctx_alloc(m.ctx, (size_t)rows * kMaxTopk * 4), p->rr.slot = ctx_alloc(m.ctx, (size_t)rows * kMaxTopk * 4);
        p->rr.miss = ctx_alloc(m.ctx, (size_t)(1 + rows * kMaxTopk) * 4), p->rr.guess = ctx_alloc(m.ctx, (size_t)(1 + kMaxGuess) * 4);
        buf_as<int>(p->rr.guess)[0] = 0;
    } catch (const std::exception &e) {
        err = e.what();
        return nullptr;
    }
    return p.release();
}

void close(Prefill *p) {
    if (p) ane_release(p);
    delete p;
}

bool ane_release(Prefill *p) {
    if (!p || !p->ane || !pf_ane_running(p->ane.get())) return false;
    pf_ane_stop(p->ane.get());
    std::string e;
    if (experts::shed_on(p->md.experts) && !experts::shed(p->md.experts, false, e))
        fprintf(stderr, "stbl: ane: the expert cache's tail: %s\n", e.c_str());
    return true;
}

int min_tokens(const Prefill *p) { return p ? p->min_tokens : 0x7fffffff; }

PfCtx *kernels(Prefill *p) { return p ? &p->k : nullptr; }

bool has_bias_vl(const Prefill *p) {
    if (!p || p->L.empty()) return false;
    for (const LayerW &l : p->L)
        if (!l.bias_vl) return false;
    return true;
}
void set_cancel(Prefill *p, const std::atomic<int64_t> *flag) {
    if (p) p->cancel = flag;
}

// The run stops here when stbl_cancel was called (a line: where, and how long after the call).
void check_cancel(const Prefill *p, int il, int q0p, int n) {
    const int64_t t = p->cancel ? p->cancel->load(std::memory_order_relaxed) : 0;
    if (!t) return;
    const double ms = (std::chrono::steady_clock::now().time_since_epoch().count() - t) / 1e6;
    fprintf(stderr, "stbl: prefill cancelled at layer %d, position %d of %d, %.0f ms after stbl_cancel\n", il, q0p, n, ms);
    throw std::runtime_error("cancelled");
}

namespace {

// One pass's buffers: positions pos0 .. pos0 + P - 1 of the run.
struct Bufs {
    int P = 0;
    size_t Hoff = 0;  // H's first byte in its buffer (the expert pool's borrowed slots, or its own)
    id<MTLBuffer> H, RES, XN, XQ, XQB, SUB, SHARED, GU, MIDQ, EO, RT, IDS, W, PRE, APRE, APOST, ACOMB, FPOST, FCOMB, PICKS, front_scr,
        scores, dead, ekv, ex, exb;
    // experts' batch scratch
    int qcap = 0;
    id<MTLBuffer> xg, gu, midq, q0, cnt, off, yi, wt, items;
};

// H (the residual streams), PRE (hc_pre's mix) and PICKS (the last index source's picks) carry state from one layer to
// the next, so they hold all N positions of the run; the rest is one pass's scratch.
Bufs make_bufs(Prefill *p, int P, int N, int qcap, bool engram, id<MTLBuffer> hbuf, size_t hoff) {
    const ModelCfg &c = p->cfg;
    Ctx *x = p->c;
    const size_t D = c.dim, H = (size_t)c.hc * D, I = c.inter, K = c.topk;
    Bufs b;
    b.P = P;
    auto A = [&](size_t bytes) { return ctx_alloc(x, std::max<size_t>(bytes, 16)); };
    if (hbuf)
        b.H = hbuf, b.Hoff = hoff;
    else
        b.H = A((size_t)N * H * 4);
    b.RES = A(P * H * 4), b.XN = A(P * D * 4), b.XQ = A(P * D * 4), b.XQB = A(P * D * 2), b.SUB = A(P * D * 4);
    b.SHARED = A(P * D * 4), b.GU = A(P * 2 * I * 4), b.MIDQ = A((P + 256) * I * 2), b.EO = A(P * K * D * 2), b.RT = A(kRows * K * D * 4);
    b.IDS = A(P * K * 4), b.W = A(P * K * 4);
    b.PRE = A((size_t)N * c.hc * 4), b.APRE = A(P * c.hc * 4), b.APOST = A(P * c.hc * 4), b.ACOMB = A(P * c.hc * c.hc * 4);
    b.FPOST = A(P * c.hc * 4), b.FCOMB = A(P * c.hc * c.hc * 4);
    b.PICKS = A((size_t)N * c.index_topk * 4);
    b.front_scr = A(blk_hc_front_scratch_bytes(p->bk, kRows));
    b.scores = A((size_t)kRows * c.experts * 4);
    b.qcap = qcap;
    b.xg = A(((size_t)qcap + 256) * D * 2), b.gu = A((size_t)qcap * 2 * I * 2), b.midq = A(((size_t)qcap + 256) * I * 2);
    b.q0 = A(c.experts * 4), b.cnt = A(c.experts * 4), b.off = A(c.experts * 8), b.yi = A((size_t)qcap * 4), b.wt = A((size_t)qcap * 4);
    b.items = A((size_t)(qcap / 32 + 2 * c.experts + 8) * 8);
    if (engram) {
        b.dead = A(P);  // zero: no image positions
        const int EC = std::min(P, 512);
        b.ex = A((size_t)EC * 24 * 256 * 4), b.exb = A((size_t)EC * 24 * 256 * 2), b.ekv = A((size_t)EC * (c.hc + 1) * D * 4);
    }
    return b;
}

}  // namespace

int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err, const Images *img) {
    const auto t_run = clk::now();
    // the prompt pass keeps its kernels of before row-count independence (linear.h FastScope): its state as it was
    const linear::Linear::FastScope fast_kernels;
    // the cache keeps each layer's most used experts of the prompt (STBL_PROMPT_KEEP=0: the plain eviction rule)
    static const bool keep_hot = !getenv("STBL_PROMPT_KEEP") || atoi(getenv("STBL_PROMPT_KEEP")) != 0;
    struct PromptMode {
        experts::Store *x;
        PromptMode(experts::Store *s, bool on) : x(on ? s : nullptr) { if (x) experts::prompt(x, true); }
        ~PromptMode() { if (x) experts::prompt(x, false); }
    } prompt_mode(p->md.experts, keep_hot);
    try {
        const ModelCfg &c = p->cfg;
        Modules &md = p->md;
        Ctx *cx = p->c;
        const AttnConfig &ac = attn_config(attn::core(md.attn));
        AttnModule *am = attn::core(md.attn);
        const int cand_lim = ac.cand_layer >= 0 ? ac.cand_blocks * ac.cand_block : 1 << 30;
        // past cand_lim positions not every block is a candidate: the flags cand_layer writes for each 16-row call are kept
        // per position for the pass (KEEP) and put back before the later index sources' calls of the same rows
        const bool masks = ac.cand_layer >= 0 && pos0 + n > cand_lim;
        const size_t ks = attn_keep_stride(am);
        id<MTLBuffer> KEEP = nil;
        if (pos0 + n > p->ctx) throw std::runtime_error("prefill: context full");
        // image positions (stbl_dsv_prefill): vl[j] the image row of position j or -1; dead[j] 1 at image positions
        const bool vis = img && img->n > 0;
        std::vector<int> vl;
        std::vector<uint8_t> dead;
        if (vis) {
            if (!img->emb || !img->pos) throw std::runtime_error("prefill: null image buffers");
            if (!has_bias_vl(p)) throw std::runtime_error("prefill: the checkpoint has no ffn.gate.bias_vl in every layer");
            vl.assign(n, -1), dead.assign(n, 0);
            for (int k = 0; k < img->n; k++) {
                const int j = img->pos[k];
                if (j < 0 || j >= n) throw std::runtime_error("prefill: image position out of range");
                if (k > 0 && j <= img->pos[k - 1]) throw std::runtime_error("prefill: image positions must be strictly ascending");
                vl[j] = k, dead[j] = 1;
            }
        }
        const size_t D = c.dim, HS = (size_t)c.hc * D, I = c.inter;
        const int K = c.topk, E = c.experts;
        const PfSlotLayout lay{{experts::SlotOffsets::w1, experts::SlotOffsets::s1, experts::SlotOffsets::w3, experts::SlotOffsets::s3,
                                experts::SlotOffsets::w2, experts::SlotOffsets::s2},
                               experts::kSlotBytes};
        p->t_a = p->t_read = p->t_b = 0;
        // the ANE for this run: in-process, always; the helper, when it runs already (a prompt in pieces) or the prompt
        // is long enough: the cache's tail goes back to the system first, so that the helper's models fit under the cap
        PfAne *ane = p->ane && (!p->ane->helper || pf_ane_running(p->ane.get()) || n >= p->ane_min) ? p->ane.get() : nullptr;
        if (ane && ane->helper && !pf_ane_running(ane)) {
            Step s0 = step_begin(cx);  // nothing in flight reads the tail's slots
            step_wait(s0);
            std::string e;
            if (!experts::shed(md.experts, true, e)) throw std::runtime_error("prefill: ANE: the expert cache's tail: " + e);
            if (!pf_ane_start(ane, e)) {
                std::string e2;
                experts::shed(md.experts, false, e2);
                throw std::runtime_error("prefill: " + e);
            }
        }
        if (ane) {
            PfAne *A = ane;
            A->t_busy = A->busy[0] = A->busy[1] = A->busy[2] = 0;
            A->drain();  // a run stopped by an error or a cancel: its queued ANE calls finished, its error cleared
            A->w_front = A->w_att = A->w_ffn = A->w_shwait = 0;
        }
        p->g_a = p->e_a = p->g_b = 0;
        // Engram: a reader of our own for the whole run (its history the engine's up to pos0), every row read now
        std::unique_ptr<engram::RowReader> er;
        engram::Runner *eng = md.engram ? engram::runner(md.engram) : nullptr;
        id<MTLBuffer> estage = nil;
        const int EC = 512;  // positions per Engram slot
        std::vector<int> eslot;
        if (eng) {
            const engram::Layout &EL = eng->reader().layout();
            engram::IoOptions io;
            io.max_pos = EC, io.slots = (n + EC - 1) / EC;
            io.threads = (int)env_long("STBL_ENGRAM_THREADS", 64);
            io.layer_major = true;  // layer by layer: the first Engram layer needs its rows of all n positions first
            std::vector<engram::TableSrc> T;
            for (int id : EL.layer_ids) T.push_back(engram::find_table(*md.ckpt, id));
            estage = ctx_alloc(cx, engram::RowReader::stage_bytes(EL, io));
            er = std::make_unique<engram::RowReader>(EL, T, io, (uint8_t *)buf_ptr(estage));
            std::vector<int64_t> hist = eng->reader().history();
            if ((int)hist.size() < pos0) throw std::runtime_error("prefill: Engram history shorter than the position");
            hist.resize(pos0);
            er->set_history(hist);
            for (int j = 0; j < n; j += EC) eslot.push_back(er->prepare(tokens + j, pos0 + j, std::min(EC, n - j), vis ? dead.data() + j : nullptr));
        }
        const int Pmax = std::min(p->pass_max, ((n + kRows - 1) / kRows) * kRows);
        // H, the residual streams of all n positions (80 KB each), lives in slots borrowed from the expert cache while the
        // run lasts (STBL_MAC_PREFILL_BORROW=0: its own buffer): the engine's memory stays what the cache was sized for.
        static const bool borrow_h = env_long("STBL_MAC_PREFILL_BORROW", 1) != 0;
        const size_t h_bytes = (size_t)n * HS * 4;
        // On any exit (an error included): once the queue's command buffers are done, every layer's pins go (a layer's
        // kept pins and the read-ahead's would otherwise stay) and the borrowed slots go back.
        struct Cleanup {
            experts::Store *x;
            Ctx *cx;
            int layers;
            AttnModule *am;
            bool borrowed = false;
            ~Cleanup() {
                Step s = step_begin(cx);  // after the earlier command buffers on the one queue
                step_wait(s);
                for (int il = 0; il < layers; il++) experts::release(x, il);
                if (borrowed) experts::give_back(x);
                if (getenv("STBL_DEBUG_ACQUIRE")) fprintf(stderr, "prefill debug: end: %s\n", experts::debug_state(x).c_str());
                try {
                    attn_set_gemm(am, nullptr);
                    attn_set_rows(am, kRows);  // the decode's scratch back
                } catch (...) {
                }
            }
        } cleanup{md.experts, cx, c.layers, am};
        // the attention's calls: up to STBL_MAC_PREFILL_ATTN_ROWS rows (default 128, at most 256 - window; 16: as decode)
        static const int arows_env = (int)std::max(16L, env_long("STBL_MAC_PREFILL_ATTN_ROWS", 128)) / kRows * kRows;
        const int arows = std::min(arows_env, 256 - ac.window) / kRows * kRows;
        {
            Step s0 = step_begin(cx);  // nothing in flight uses the attention's scratch
            step_wait(s0);
            attn_set_rows(am, arows);
        }
        // Trial, off by default (STBL_MAC_PREFILL_MM=1): the attention's FP8 projections on the matrix units (pf_gemm,
        // inputs in BF16: exact for FP8-quantized values). Another sum order than the linear module's: other bits.
        static const bool mm_trial = env_long("STBL_MAC_PREFILL_MM", 0) != 0;
        if (ane) pf_ane_bufs(ane, cx->dev, std::min(p->pass_max, ((n + kRows - 1) / kRows) * kRows));
        if (mm_trial || ane) {
            const size_t xb_bytes = (size_t)arows * ac.heads * ac.head_dim * 2;  // the widest input: o, heads x head_dim
            id<MTLBuffer> xb = mm_trial ? ctx_alloc(cx, xb_bytes) : nil;
            Prefill *pp = p;
            attn_set_gemm(am, [pp, xb, xb_bytes, ane](id<MTLComputeCommandEncoder> e, const AttnTensor &w, const AttnTensor &sc, int rows, int k,
                                                 int groups, AttnBuf x, size_t xstride, AttnBuf y, size_t ystride, int n, bool round_out) {
                // the ANE path: the projections the ANE computed for the pass's rows are copied in (wq_a, wkv, wq_b); o is
                // copied out for the ANE's wo_a + wo_b after the attention (wo_a), whose output it writes (wo_b: nothing here)
                if (ane && w.dt == ATTN_FP8) {
                    const PfAne::Chunk &C = ane->ch.at(ane->row0 / ane->S);  // a call stays within one chunk
                    const int r0 = ane->row0 % ane->S;
                    auto rows_conv = [&](const char *kn, id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, uint32_t cols,
                                         uint32_t sst, uint32_t dst_st) {
                        [e setComputePipelineState:pf_pipe(pp->k, kn)];
                        [e setBuffer:src offset:so atIndex:0];
                        [e setBuffer:dst offset:dof atIndex:1];
                        const uint32_t a4[4] = {(uint32_t)n, cols, sst, dst_st};
                        [e setBytes:a4 length:16 atIndex:2];
                        [e dispatchThreads:MTLSizeMake((size_t)n * cols, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier(e);
                    };
                    if (groups == 1 && k == 5120 && rows == 1280) {
                        rows_conv("pf_rows_f16_to_f32", C.QA, (size_t)r0 * 1280 * 2, y.buf, y.off, 1280, 1280, (uint32_t)ystride);
                        return true;
                    }
                    if (groups == 1 && k == 5120 && rows == 512) {
                        rows_conv("pf_rows_f16_to_f32", C.KV, (size_t)r0 * 512 * 2, y.buf, y.off, 512, 512, (uint32_t)ystride);
                        return true;
                    }
                    if (groups == 1 && k == 1280 && rows == 32768) {
                        rows_conv("pf_rows_f16_to_f32", C.Q, (size_t)r0 * 32768 * 2, y.buf, y.off, 32768, 32768, (uint32_t)ystride);
                        return true;
                    }
                    if (groups == 8 && k == 4096 && rows == 8192) {
                        rows_conv("pf_rows_f32_to_f16", x.buf, x.off, C.OH, (size_t)r0 * 32768 * 2, 32768, (uint32_t)xstride, 32768);
                        ane->ocap = std::max(ane->ocap, ane->row0 + n);
                        return true;
                    }
                    if (groups == 1 && k == 8192 && rows == 5120) {  // wo_b: the ANE's (attn_out), or the GPU's after the attention
                        ane->wob_w = w, ane->wob_sc = sc, ane->wob_round = round_out;
                        return true;
                    }
                }
                if (!xb || w.dt != ATTN_FP8 || xstride != (size_t)k * groups || (size_t)n * xstride * 2 > xb_bytes) return false;
                convert(pp, e, "pf_f32_to_bf16", x.buf, x.off, xb, 0, (uint32_t)((size_t)n * xstride));
                barrier(e);
                PfGemm g;
                g.x = PB(xb), g.w = PfBuf{w.buf, w.off}, g.scale = PfBuf{sc.buf, sc.off}, g.y = PfBuf{y.buf, y.off};
                g.M = n, g.K = k, g.N = rows / groups, g.groups = groups, g.x_gk = k, g.y_gn = rows / groups;
                g.ldx = (int)xstride, g.ldy = (int)ystride, g.round_out = round_out;
                pf_gemm(pp->k, e, g);
                barrier(e);
                return true;
            });
        }
        int64_t h_off = -1;
        id<MTLBuffer> h_buf = nil;
        const int borrow_slots = (int)((h_bytes + experts::expert_bytes(md.experts, 0) - 1) / experts::expert_bytes(md.experts, 0));
        if (borrow_h && experts::slots(md.experts) - borrow_slots >= 3 * E + 64 && (h_off = experts::borrow(md.experts, h_bytes, &h_buf)) >= 0)
            cleanup.borrowed = true;
        Bufs b = make_bufs(p, Pmax, n, std::min(p->rows_cap, Pmax * K), eng != nullptr, h_off >= 0 ? h_buf : nil,
                           h_off >= 0 ? (size_t)h_off : 0);
        const st::Tensor &emb = md.ckpt->need("embed.weight");
        // image positions: the Engram gate skips them (the run's mask; text only: b.dead, all zero)
        id<MTLBuffer> dead_all = nil;
        if (vis && eng) {
            dead_all = ctx_alloc(cx, (size_t)n + 16);
            memcpy(buf_ptr(dead_all), dead.data(), (size_t)n);
        }
        // the router of rows j0 .. j0 + r - 1 of the pass at q0p: image rows with bias_vl, each run of one kind a call
        auto route = [&](id<MTLComputeCommandEncoder> e, const LayerW &l, int q0p, int j0, int r) {
            for (int a = 0; a < r;) {
                const bool im = vis && dead[q0p + j0 + a];
                int z = a + 1;
                while (vis && z < r && (dead[q0p + j0 + z] != 0) == im) z++;
                if (!vis) z = r;
                blk_router(p->bk, e, BB(b.XN, (size_t)(j0 + a) * D * 4), BB(l.gate), BB(im ? l.bias_vl : l.bias), BB(b.scores),
                           BB(b.IDS, (size_t)(j0 + a) * K * 4), BB(b.W, (size_t)(j0 + a) * K * 4), z - a, K);
                a = z;
            }
        };
        if (masks) KEEP = ctx_alloc(cx, (size_t)n * ks + 64);
        // A layer's pins stay for all its passes (released once at its end), so that each of its experts is read at most
        // once per prompt; the next layer's experts are pinned and read ahead while this one computes. Both need about two
        // layers' experts pinned at once; a smaller cache keeps the old protocol (pins per pass, no read-ahead).
        const bool persist = experts::slots(md.experts) - (h_off >= 0 ? borrow_slots : 0) >= 3 * E + 64;
        const bool ahead = persist && n >= p->ahead_min;
        // Shorter prompts route only part of a layer's experts (685 tokens: about 250 of 384), so reading all of the next
        // layer's ahead wastes the SSD (and its unrouted pins filled the cache). Instead the next layer's router on this
        // layer's FFN input guesses them (decode's router-based prediction, over all the prompt's rows): read as
        // cancellable guesses behind this layer's own reads, while this layer's experts and the next layer's dense part
        // compute. Only what is cached changes, never a value (STBL_MAC_PREFILL_GUESS=0: off).
        static const bool guess_env = env_long("STBL_MAC_PREFILL_GUESS", 1) != 0;
        const bool guess_ahead = guess_env && !ahead;
        id<MTLBuffer> gids = guess_ahead ? ctx_alloc(cx, (size_t)Pmax * K * 4) : nil, gw = guess_ahead ? ctx_alloc(cx, (size_t)Pmax * K * 4) : nil;
        std::vector<int32_t> guess_list;
        std::vector<int32_t> all_ids(E);
        for (int i = 0; i < E; i++) all_ids[i] = i;
        if (ahead) experts::pin_ahead(md.experts, 0, all_ids.data(), E);
        // embedding rows (host reads), then every hc copy, a pass's rows at a time; pre_mix one-hot
        {
            id<MTLBuffer> erow = ctx_alloc(cx, (size_t)Pmax * D * 2);
            for (int q0p = 0; q0p < n; q0p += Pmax) {
                check_cancel(p, -1, q0p, n);  // (-1: the embedding)
                const int P = std::min(Pmax, n - q0p);
                for (int j = 0; j < P; j++) {
                    if (vis && vl[q0p + j] >= 0) {  // an image position: its embedding from the vision tower
                        memcpy((uint8_t *)buf_ptr(erow) + (size_t)j * D * 2, img->emb + (size_t)vl[q0p + j] * D, D * 2);
                        continue;
                    }
                    std::string e;
                    if (!md.ckpt->read(emb, (uint8_t *)buf_ptr(erow) + (size_t)j * D * 2, (uint64_t)tokens[q0p + j] * D * 2, D * 2, &e))
                        throw std::runtime_error("prefill: embedding: " + e);
                }
                Step s = step_begin(cx);
                id<MTLComputeCommandEncoder> e = step_encoder(s);
                [e setComputePipelineState:pf_pipe(p->k, "pf_embed_rows")];
                [e setBuffer:erow offset:0 atIndex:0];
                [e setBuffer:b.H offset:b.Hoff + (size_t)q0p * HS * 4 atIndex:1];
                const uint32_t a3[4] = {(uint32_t)P, (uint32_t)c.hc, (uint32_t)D, 0};
                [e setBytes:a3 length:16 atIndex:2];
                [e dispatchThreads:MTLSizeMake((size_t)P * HS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                step_wait(s);  // erow is refilled for the next pass's rows
            }
            float *pm = buf_as<float>(b.PRE);
            for (int j = 0; j < n; j++)
                for (int h = 0; h < c.hc; h++) pm[j * c.hc + h] = h == 0 ? 1.f : 0.f;
        }
        int greedy = -1;
        std::vector<double> lv(7, 0.0);  // verbose 2: the totals at the previous layer's end
        static const bool prof = env_long("STBL_MAC_PREFILL_PROF", 0) != 0;
        double prof_part[5] = {0, 0, 0, 0, 0};
        std::vector<double> prof_attn(c.layers, 0.0);
        for (int il = 0; il < c.layers; il++) {
            const LayerW &l = p->L[il];
            const int ratio = ac.ratio[il];
            const bool idx_src = ratio && has(ac.index_source, il);
            // the next layer's experts read behind this layer's demand reads
            if (ahead && il + 1 < c.layers) experts::pin_ahead(md.experts, il + 1, all_ids.data(), E);
            for (int q0p = 0; q0p < n; q0p += Pmax) {  // passes, in position order
                check_cancel(p, il, q0p, n);
                const int P = std::min(Pmax, n - q0p), ppos = pos0 + q0p;
                const size_t oH = b.Hoff + (size_t)q0p * HS * 4, oPRE = (size_t)q0p * c.hc * 4, oPK = (size_t)q0p * ac.index_topk * 4,
                             oKP = (size_t)q0p * ks;
                const auto ta = clk::now();
                Step s = step_begin(cx);
                id<MTLComputeCommandEncoder> e = step_encoder(s);
                // STBL_MAC_PREFILL_PROF=1: the dense step cut into command buffers by part (slow; for the GPU time of each)
                auto cut = [&](int part) {
                    if (!prof) return;
                    step_wait(s);
                    const double g = s.cb.GPUEndTime - s.cb.GPUStartTime;
                    prof_part[part] += g;
                    if (part == 2) prof_attn[il] += g;
                    s = step_begin(cx);
                    e = step_encoder(s);
                };
                // Engram on the layer's input streams
                if (eng && p->eng_layer[il] >= 0) {
                    const int li = p->eng_layer[il];
                    engram::Kernels &EK = eng->kernels();
                    for (int j0 = 0; j0 < P; j0 += EC) {  // the pass's positions in the reader's slots of EC
                        const int gj = q0p + j0, slot = eslot[gj / EC], jn = std::min(EC, P - j0);
                        std::string we;
                        if (!er->wait_for(slot, li, 60000000000ull, we)) throw std::runtime_error("prefill: Engram rows: " + we);
                        const int js = gj % EC;
                        const uint8_t *st0 = (const uint8_t *)buf_ptr(estage);
                        for (int j = 0; j < jn; j++)
                            EK.rows_quant(e, estage, (size_t)(er->staged(slot, li, js + j) - st0), b.ex, (size_t)j * 24 * 256 * 4, 24);
                        barrier(e);
                        convert(p, e, "pf_f32_to_bf16", b.ex, 0, b.exb, 0, (uint32_t)(jn * 24 * 256));
                        barrier(e);
                        PfGemm g;
                        g.x = PB(b.exb), g.w = p->eng_wkv[li], g.scale = p->eng_wkv_s[li], g.y = PB(b.ekv);
                        g.M = jn, g.N = (c.hc + 1) * (int)D, g.K = 24 * 256, g.round_out = true;
                        pf_gemm(p->k, e, g);
                        barrier(e);
                        EK.gate(e, b.H, oH + (size_t)j0 * HS * 4, b.ekv, 0, p->eng_qk[li], dead_all ? dead_all : b.dead,
                                dead_all ? (size_t)(q0p + j0) : 0, jn, c.eps);
                        barrier(e);
                    }
                }
                cut(0);
                // dspark: the target layers' input streams of the run's last 128 positions
                if (md.dspark && dspark::is_target(md.dspark, il)) {
                    const int first = std::max(q0p, n - 128);
                    if (first < q0p + P) dspark::capture_rows(md.dspark, s, il, b.H, b.Hoff + (size_t)first * HS * 4, pos0 + first, q0p + P - first);
                    e = step_encoder(s);
                }
                if (!ane) {
                // attention half in position order: calls of up to arows rows (whole 16s; a last part under 16 rows on its
                // own), each row computed as in calls of 16 (attn_set_rows); mHC front 16 rows at a time
                for (int j0 = 0; j0 < P;) {
                    int r = std::min(arows, P - j0);
                    if (r > kRows) r = r / kRows * kRows;
                    for (int k0 = j0; k0 < j0 + r; k0 += kRows) {
                        const int rk = std::min(kRows, j0 + r - k0);
                        blk_hc_front(p->bk, e, BB(b.H, oH + (size_t)k0 * HS * 4), BB(b.PRE, oPRE + (size_t)k0 * c.hc * 4), BB(l.afn),
                                     BB(l.asc), BB(l.abase), BB(l.anorm), BB(b.APRE, (size_t)k0 * c.hc * 4), BB(b.APOST, (size_t)k0 * c.hc * 4),
                                     BB(b.ACOMB, (size_t)k0 * c.hc * c.hc * 4), BB(b.XN, (size_t)k0 * D * 4), BlkBuf{}, BlkBuf{},
                                     BB(b.front_scr), rk);
                    }
                    if (ratio && !idx_src)  // this layer reads the last index source's picks of these positions
                        copy_u32(p, e, b.PICKS, oPK + (size_t)j0 * ac.index_topk * 4, attn_picks(am), 0, (uint32_t)(r * ac.index_topk));
                    if (masks && idx_src && il > ac.cand_layer)
                        copy_u32(p, e, KEEP, oKP + (size_t)j0 * ks, attn_keep(am), 0, (uint32_t)((size_t)r * ks / 4));
                    cut(1);
                    attn_encode(am, e, il, ppos + j0, r, b.XN, (size_t)j0 * D * 4, b.SUB, (size_t)j0 * D * 4);
                    cut(2);
                    if (masks && idx_src && il == ac.cand_layer)
                        copy_u32(p, e, attn_keep(am), 0, KEEP, oKP + (size_t)j0 * ks, (uint32_t)((size_t)r * ks / 4));
                    if (idx_src)
                        copy_u32(p, e, attn_picks(am), 0, b.PICKS, oPK + (size_t)j0 * ac.index_topk * 4, (uint32_t)(r * ac.index_topk));
                    j0 += r;
                }
                // FFN half's front and the router, 16 rows at a time
                for (int j0 = 0; j0 < P; j0 += kRows) {
                    const int r = std::min(kRows, P - j0);
                    blk_hc_post(p->bk, e, BB(b.SUB, (size_t)j0 * D * 4), BB(b.H, oH + (size_t)j0 * HS * 4), BB(b.APOST, (size_t)j0 * c.hc * 4),
                                BB(b.ACOMB, (size_t)j0 * c.hc * c.hc * 4), BB(b.RES, (size_t)j0 * HS * 4), r);
                    blk_hc_front(p->bk, e, BB(b.RES, (size_t)j0 * HS * 4), BB(b.APRE, (size_t)j0 * c.hc * 4), BB(l.ffn), BB(l.fsc), BB(l.fbase),
                                 BB(l.fnorm), BB(b.PRE, oPRE + (size_t)j0 * c.hc * 4), BB(b.FPOST, (size_t)j0 * c.hc * 4),
                                 BB(b.FCOMB, (size_t)j0 * c.hc * c.hc * 4), BB(b.XN, (size_t)j0 * D * 4), BlkBuf{}, BB(b.XQ, (size_t)j0 * D * 4),
                                 BB(b.front_scr), r);
                    route(e, l, q0p, j0, r);
                    if (guess_ahead && il + 1 < c.layers)
                        blk_router(p->bk, e, BB(b.XN, (size_t)j0 * D * 4), BB(p->L[il + 1].gate), BB(p->L[il + 1].bias), BB(b.scores),
                                   BB(gids, (size_t)j0 * K * 4), BB(gw, (size_t)j0 * K * 4), r, K);
                }
                cut(3);
                // the shared expert over the pass
                convert(p, e, "pf_f32_to_bf16", b.XQ, 0, b.XQB, 0, (uint32_t)((size_t)P * D));
                barrier(e);
                {
                    PfGemm g;
                    g.x = PB(b.XQB), g.M = P, g.K = (int)D, g.N = (int)I, g.ldy = 2 * (int)I, g.round_out = true;
                    g.w = l.w1, g.scale = l.s1, g.y = PB(b.GU);
                    pf_gemm(p->k, e, g);
                    g.w = l.w3, g.scale = l.s3, g.y = PB(b.GU, I * 4);
                    pf_gemm(p->k, e, g);
                    barrier(e);
                    [e setComputePipelineState:pf_pipe(p->k, "pf_swiglu_quant_f32")];
                    [e setBuffer:b.GU offset:0 atIndex:0];
                    [e setBuffer:b.MIDQ offset:0 atIndex:1];
                    uint32_t lim;
                    memcpy(&lim, &c.swiglu_limit, 4);
                    const uint32_t sp[4] = {(uint32_t)P, (uint32_t)I, (uint32_t)(2 * I), lim};
                    [e setBytes:sp length:16 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((size_t)P * I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier(e);
                    PfGemm g2;
                    g2.x = PB(b.MIDQ), g2.M = P, g2.K = (int)I, g2.N = (int)D, g2.round_out = true;
                    g2.w = l.w2, g2.scale = l.s2, g2.y = PB(b.SHARED);
                    pf_gemm(p->k, e, g2);
                }
                step_wait(s);
                if (prof) prof_part[4] += s.cb.GPUEndTime - s.cb.GPUStartTime;
                } else {
                    // The ANE path: mHC front of all the pass's rows, then the attention in chunks of S rows: the ANE's
                    // attn_in of chunk c + 1 and attn_out of chunk c - 1 run while the GPU attends chunk c (the projections
                    // copied in and o out by the hook above). Then the FFN front and the router on the GPU; the shared
                    // expert on the ANE while the GPU runs the routed experts.
                    const int S = ane->S, nch = (P + S - 1) / S;
                    auto rows_conv = [&](id<MTLComputeCommandEncoder> e2, const char *kn, id<MTLBuffer> src, size_t so, id<MTLBuffer> dst,
                                         size_t dof, uint32_t rows, uint32_t cols) {
                        [e2 setComputePipelineState:pf_pipe(p->k, kn)];
                        [e2 setBuffer:src offset:so atIndex:0];
                        [e2 setBuffer:dst offset:dof atIndex:1];
                        const uint32_t a4[4] = {rows, cols, cols, cols};
                        [e2 setBytes:a4 length:16 atIndex:2];
                        [e2 dispatchThreads:MTLSizeMake((size_t)rows * cols, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier(e2);
                    };
                    for (int k0 = 0; k0 < P; k0 += kRows) {
                        const int rk = std::min(kRows, P - k0);
                        blk_hc_front(p->bk, e, BB(b.H, oH + (size_t)k0 * HS * 4), BB(b.PRE, oPRE + (size_t)k0 * c.hc * 4), BB(l.afn),
                                     BB(l.asc), BB(l.abase), BB(l.anorm), BB(b.APRE, (size_t)k0 * c.hc * 4), BB(b.APOST, (size_t)k0 * c.hc * 4),
                                     BB(b.ACOMB, (size_t)k0 * c.hc * c.hc * 4), BB(b.XN, (size_t)k0 * D * 4), BlkBuf{}, BlkBuf{},
                                     BB(b.front_scr), rk);
                    }
                    for (int ch = 0; ch < nch; ch++)
                        rows_conv(e, "pf_rows_f32_to_f16", b.XN, (size_t)ch * S * D * 4, ane->ch[ch].XH, 0, (uint32_t)std::min(S, P - ch * S), (uint32_t)D);
                    step_wait(s);
                    const auto tw1 = clk::now();
                    ane->w_front += std::chrono::duration<double>(tw1 - ta).count();
                    p->g_a += s.cb.GPUEndTime - s.cb.GPUStartTime;
                    ane->n_in = 0, ane->n_out = 0, ane->n_sh = 0, ane->ocap = 0;
                    PfAne *A = ane;
                    const int lay = il;
                    // STBL_MAC_ANE_WOB=gpu: wo_b of chunk c on the GPU (pf_gemm, BF16 input from the ANE's wo_a output),
                    // encoded with the attention of chunk c + 2 (by then the ANE has finished chunk c's wo_a)
                    auto enc_wob = [&](id<MTLComputeCommandEncoder> e3, int c, int rend) {
                        const int r0 = c * S, rr = std::min(S, rend - r0);
                        rows_conv(e3, "pf_rows_f16_to_bf16", A->ch[c].LOW, 0, A->LOWB, (size_t)r0 * 8192 * 2, (uint32_t)rr, 8192u);
                        PfGemm g;
                        g.x = PB(A->LOWB, (size_t)r0 * 8192 * 2), g.w = PfBuf{A->wob_w.buf, A->wob_w.off};
                        g.scale = PfBuf{A->wob_sc.buf, A->wob_sc.off}, g.y = PB(b.SUB, (size_t)r0 * D * 4);
                        g.M = rr, g.K = 8192, g.N = D, g.groups = 1, g.x_gk = 8192, g.y_gn = D;
                        g.ldx = 8192, g.ldy = D, g.round_out = A->wob_round;
                        pf_gemm(p->k, e3, g);
                        barrier(e3);
                    };
                    constexpr int kWobLag = 2;
                    A->submit([A, lay] { pf_ane_attn_in(A, lay, 0); A->n_in++; });  // chunk 0
                    for (int ch = 0; ch < nch; ch++) {
                        if (ch + 1 < nch) A->submit([A, lay, ch] { pf_ane_attn_in(A, lay, ch + 1); A->n_in++; });
                        A->wait(A->n_in, ch + 1);
                        Step sc = step_begin(cx);
                        id<MTLComputeCommandEncoder> e2 = step_encoder(sc);
                        const int c0 = ch * S, c1 = std::min(P, c0 + S);
                        for (int j0 = c0; j0 < c1;) {
                            int r = std::min(arows, c1 - j0);
                            if (r > kRows) r = r / kRows * kRows;
                            if (ratio && !idx_src)
                                copy_u32(p, e2, b.PICKS, oPK + (size_t)j0 * ac.index_topk * 4, attn_picks(am), 0, (uint32_t)(r * ac.index_topk));
                            if (masks && idx_src && il > ac.cand_layer)
                                copy_u32(p, e2, KEEP, oKP + (size_t)j0 * ks, attn_keep(am), 0, (uint32_t)((size_t)r * ks / 4));
                            A->row0 = j0;  // read by the hook while this call encodes
                            attn_encode(am, e2, il, ppos + j0, r, b.XN, (size_t)j0 * D * 4, b.SUB, (size_t)j0 * D * 4);
                            if (masks && idx_src && il == ac.cand_layer)
                                copy_u32(p, e2, attn_keep(am), 0, KEEP, oKP + (size_t)j0 * ks, (uint32_t)((size_t)r * ks / 4));
                            if (idx_src)
                                copy_u32(p, e2, attn_picks(am), 0, b.PICKS, oPK + (size_t)j0 * ac.index_topk * 4, (uint32_t)(r * ac.index_topk));
                            j0 += r;
                        }
                        if (A->wob_gpu && ch >= kWobLag) {
                            A->wait(A->n_out, ch - kWobLag + 1);
                            enc_wob(e2, ch - kWobLag, P);  // a chunk before the last: all its calls went through the hook
                        }
                        step_commit(sc);
                        id<MTLCommandBuffer> cbc = sc.cb;
                        A->submit([A, lay, ch, cbc] {
                            [cbc waitUntilCompleted];
                            A->g_att += cbc.GPUEndTime - cbc.GPUStartTime;
                            pf_ane_attn_out(A, lay, ch);
                            A->n_out++;
                        });
                    }
                    A->wait(A->n_out, nch);
                    const auto tw2 = clk::now();
                    A->w_att += std::chrono::duration<double>(tw2 - tw1).count();
                    p->g_a += A->g_att, A->g_att = 0;
                    s = step_begin(cx);
                    e = step_encoder(s);
                    const int orows = std::min(A->ocap, P);
                    if (!A->wob_gpu) {
                        for (int ch = 0; ch * S < orows; ch++)
                            rows_conv(e, "pf_rows_f16_to_f32", A->ch[ch].YH, 0, b.SUB, (size_t)ch * S * D * 4, (uint32_t)std::min(S, orows - ch * S), (uint32_t)D);
                    } else {  // wo_b on the GPU: the last chunks (the others went with the attention)
                        // rows past ocap: the attention's last call had at most 16 rows, so it ran its own projections
                        for (int ch = std::max(0, nch - kWobLag); ch < nch && ch * S < orows; ch++) enc_wob(e, ch, orows);
                    }
                // FFN half's front and the router, 16 rows at a time
                for (int j0 = 0; j0 < P; j0 += kRows) {
                    const int r = std::min(kRows, P - j0);
                    blk_hc_post(p->bk, e, BB(b.SUB, (size_t)j0 * D * 4), BB(b.H, oH + (size_t)j0 * HS * 4), BB(b.APOST, (size_t)j0 * c.hc * 4),
                                BB(b.ACOMB, (size_t)j0 * c.hc * c.hc * 4), BB(b.RES, (size_t)j0 * HS * 4), r);
                    blk_hc_front(p->bk, e, BB(b.RES, (size_t)j0 * HS * 4), BB(b.APRE, (size_t)j0 * c.hc * 4), BB(l.ffn), BB(l.fsc), BB(l.fbase),
                                 BB(l.fnorm), BB(b.PRE, oPRE + (size_t)j0 * c.hc * 4), BB(b.FPOST, (size_t)j0 * c.hc * 4),
                                 BB(b.FCOMB, (size_t)j0 * c.hc * c.hc * 4), BB(b.XN, (size_t)j0 * D * 4), BlkBuf{}, BB(b.XQ, (size_t)j0 * D * 4),
                                 BB(b.front_scr), r);
                    route(e, l, q0p, j0, r);
                    if (guess_ahead && il + 1 < c.layers)
                        blk_router(p->bk, e, BB(b.XN, (size_t)j0 * D * 4), BB(p->L[il + 1].gate), BB(p->L[il + 1].bias), BB(b.scores),
                                   BB(gids, (size_t)j0 * K * 4), BB(gw, (size_t)j0 * K * 4), r, K);
                }
                    convert(p, e, "pf_f32_to_bf16", b.XQ, 0, b.XQB, 0, (uint32_t)((size_t)P * D));  // the routed experts' input
                    for (int ch = 0; ch < nch; ch++)
                        rows_conv(e, "pf_rows_f32_to_f16", b.XN, (size_t)ch * S * D * 4, A->ch[ch].FH, 0, (uint32_t)std::min(S, P - ch * S), (uint32_t)D);
                    step_wait(s);
                    A->w_ffn += since(tw2);
                    for (int ch = 0; ch < nch; ch++) A->submit([A, lay, ch] { pf_ane_shared(A, lay, ch); A->n_sh++; });
                }
                p->t_a += since(ta);
                p->g_a += s.cb.GPUEndTime - s.cb.GPUStartTime, p->e_a += s.cpu_commit - s.cpu_t0;
                // the layer's experts: grouped, pinned / read once, computed in batches of rows
                const auto tr = clk::now();
                PfExpertBatch eb = pf_group_routes(buf_as<int>(b.IDS), buf_as<float>(b.W), P, K, E);
                const int ne = (int)eb.expert.size();
                std::vector<int> slot_of(E, -1);
                // pin them in groups the cache can hold at once (normally all; a small cache: several rounds)
                const int cap_e = std::max(K, std::min(ne, experts::slots(md.experts) - 16));
                std::vector<id<MTLBuffer>> hold;  // the batches' small arrays, alive until their command buffer is done
                auto encode_experts = [&](int e0, int e1, Step &sb) {  // entries e0 .. e1 - 1 of eb, slots known
                    id<MTLComputeCommandEncoder> ee = step_encoder(sb);
                    int a = e0;
                    while (a < e1) {  // sub-batches of at most qcap pair rows
                        int z = a, rows = 0;
                        while (z < e1 && (z == a || rows + eb.cnt[z] <= b.qcap)) rows += eb.cnt[z], z++;
                        if (rows > b.qcap) throw std::runtime_error("prefill: an expert has more pair rows than the scratch");
                        const int qa = eb.q0[a], nb = z - a;
                        std::vector<int> q0(nb), cnt(nb);
                        std::vector<uint64_t> offs(nb);
                        for (int i = 0; i < nb; i++)
                            q0[i] = eb.q0[a + i] - qa, cnt[i] = eb.cnt[a + i],
                            offs[i] = (uint64_t)slot_of[eb.expert[a + i]] * experts::expert_bytes(md.experts, il);
                        std::vector<int> items;
                        PfExperts ex;
                        pf_expert_tiles(cnt, items, ex.cls);
                        // the batch's small arrays at fresh offsets: earlier batches of this buffer may still be running
                        id<MTLBuffer> ab = ctx_alloc(cx, (size_t)nb * 16 + (size_t)rows * 8 + items.size() * 4 + 64);
                        uint8_t *ap = (uint8_t *)buf_ptr(ab);
                        size_t o_q0 = 0, o_cnt = o_q0 + nb * 4, o_off = (o_cnt + nb * 4 + 7) / 8 * 8, o_yi = o_off + nb * 8, o_wt = o_yi + rows * 4,
                               o_it = (o_wt + rows * 4 + 7) / 8 * 8;
                        memcpy(ap + o_q0, q0.data(), nb * 4), memcpy(ap + o_cnt, cnt.data(), nb * 4), memcpy(ap + o_off, offs.data(), nb * 8);
                        memcpy(ap + o_yi, eb.yi.data() + qa, rows * 4), memcpy(ap + o_wt, eb.wt.data() + qa, rows * 4);
                        memcpy(ap + o_it, items.data(), items.size() * 4);
                        id<MTLBuffer> xib = ctx_alloc(cx, (size_t)rows * 4);
                        memcpy(buf_ptr(xib), eb.xi.data() + qa, rows * 4);
                        hold.push_back(ab), hold.push_back(xib);
                        pf_gather_rows(p->k, ee, PB(b.XQB), PB(xib), PB(b.xg), rows, (int)D);
                        barrier(ee);
                        ex.xg = PB(b.xg), ex.slots = PB(experts::pool(md.experts)), ex.off = PB(ab, o_off), ex.q0 = PB(ab, o_q0),
                        ex.cnt = PB(ab, o_cnt), ex.yi = PB(ab, o_yi), ex.wt = PB(ab, o_wt), ex.items = PB(ab, o_it);
                        ex.gu = PB(b.gu), ex.midq = PB(b.midq), ex.eo = PB(b.EO);
                        ex.ne = nb, ex.Q = rows, ex.widest = 0, ex.D = (int)D, ex.I = (int)I, ex.limit = c.swiglu_limit, ex.lay = lay;
                        use_reach(ee, experts::pool(md.experts));  // the pool's other slot buffers, reached through it
                        pf_experts(p->k, ee, ex);
                        barrier(ee);
                        a = z;
                    }
                };
                Step sb = step_begin(cx);
                for (int g0 = 0; g0 < ne; g0 += cap_e) {
                    const int g1 = std::min(ne, g0 + cap_e);
                    if (g0 > 0) {  // the previous round's slots are still pinned and read by the GPU: finish it first
                        step_wait(sb);
                        sb = step_begin(cx);
                    }
                    int *ri = buf_as<int>(p->rr.ids);
                    const int rows = (g1 - g0 + K - 1) / K;
                    for (int i = 0; i < rows * K; i++) {
                        const int q = std::min(g0 + i, g1 - 1);
                        ri[(i / K) * kMaxTopk + i % K] = eb.expert[q];
                    }
                    p->rr.group = il;
                    const int pend = experts::resolve(md.experts, rows, p->rr);
                    if (getenv("STBL_DEBUG_ACQUIRE")) {
                        int64_t st3[3];
                        experts::idle(md.experts, st3);
                        fprintf(stderr, "prefill debug: layer %d pass %d experts %d pend %d pinned %lld reading %lld\n", il, q0p, g1 - g0, pend,
                                (long long)st3[0], (long long)st3[1]);
                    }
                    if (pend < 0) throw std::runtime_error("prefill: the expert cache could not pin the layer's experts");
                    if (guess_ahead && il + 1 < c.layers && g0 == 0 && q0p + P >= n) {  // the next layer's guesses, most routed first
                        std::vector<int> cnt_e(E, 0);
                        const int32_t *gi = buf_as<int32_t>(gids);
                        for (int i = 0; i < P * K; i++)
                            if (gi[i] >= 0 && gi[i] < E) cnt_e[gi[i]]++;
                        guess_list.clear();
                        for (int x = 0; x < E; x++)
                            if (cnt_e[x]) guess_list.push_back(x);
                        std::stable_sort(guess_list.begin(), guess_list.end(), [&](int a2, int b2) { return cnt_e[a2] > cnt_e[b2]; });
                        const int started = experts::prefetch_all(md.experts, il + 1, guess_list.data(), (int)guess_list.size());
                        if (getenv("STBL_DEBUG_ACQUIRE"))
                            fprintf(stderr, "prefill debug: layer %d guesses %zu started %d\n", il + 1, guess_list.size(), started);
                    }
                    if (keep_hot) {  // the prompt's later passes weigh more (decode uses what the recent text used): a pass ending d
                        // positions before the prompt's end counts exp(-d / 1024) (STBL_PROMPT_RECENT; 0: all alike). Layers outer,
                        // the cache otherwise kept the whole prompt's experts alike, and decode after 15.8K / 22K-token prompts
                        // missed more (forced rounds: 17.73 / 17.37 tok/s, with this 18.23 / 18.74, the passes-outer order 18.36 / 18.60)
                        static const double span = getenv("STBL_PROMPT_RECENT") ? atof(getenv("STBL_PROMPT_RECENT")) : 1024;
                        const float sc = span > 0 ? (float)std::exp(-(double)(n - (q0p + P)) / span) : 1.f;
                        experts::prompt_counts(md.experts, il, eb.expert.data() + g0, eb.cnt.data() + g0, g1 - g0, sc);
                    }
                    const int *rs = buf_as<int>(p->rr.slot);
                    for (int i = 0; i < rows * K; i++) slot_of[ri[(i / K) * kMaxTopk + i % K]] = rs[(i / K) * kMaxTopk + i % K];
                    std::string we;
                    if (pend > 0 && !experts::wait(md.experts, il, 60000000000ull, we, p->cancel)) {
                        if (we == "cancelled") check_cancel(p, il, q0p, n);
                        throw std::runtime_error("prefill: experts: " + we);
                    }
                    encode_experts(g0, g1, sb);
                }
                p->t_read += since(tr);
                // the ANE path: the experts' command buffer goes now; the MoE sum follows in its own once the ANE's shared
                // expert is done
                Step sb2;
                Step *sbs = &sb;
                if (ane) {
                    step_commit(sb);
                    const auto tw3 = clk::now();
                    ane->wait(ane->n_sh, (P + ane->S - 1) / ane->S);
                    ane->w_shwait += since(tw3);
                    sb2 = step_begin(cx);
                    sbs = &sb2;
                    id<MTLComputeCommandEncoder> ee = step_encoder(sb2);
                    for (int ch = 0; ch * ane->S < P; ch++) {
                        const uint32_t rws = (uint32_t)std::min(ane->S, P - ch * ane->S);
                        [ee setComputePipelineState:pf_pipe(p->k, "pf_rows_f16_to_f32")];
                        [ee setBuffer:ane->ch[ch].SH offset:0 atIndex:0];
                        [ee setBuffer:b.SHARED offset:(size_t)ch * ane->S * D * 4 atIndex:1];
                        const uint32_t a4[4] = {rws, (uint32_t)D, (uint32_t)D, (uint32_t)D};
                        [ee setBytes:a4 length:16 atIndex:2];
                        [ee dispatchThreads:MTLSizeMake((size_t)rws * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier(ee);
                }
                // the MoE sum and hc_post, 16 rows at a time
                {
                    id<MTLComputeCommandEncoder> ee = step_encoder(*sbs);
                    for (int j0 = 0; j0 < P; j0 += kRows) {
                        const int r = std::min(kRows, P - j0);
                        convert(p, ee, "pf_bf16_to_f32", b.EO, (size_t)j0 * K * D * 2, b.RT, 0, (uint32_t)((size_t)r * K * D));
                        barrier(ee);
                        blk_moe_combine_post(p->bk, ee, BB(b.RT), BB(b.IDS, (size_t)j0 * K * 4), K, BB(b.SHARED, (size_t)j0 * D * 4),
                                             BB(b.RES, (size_t)j0 * HS * 4), BB(b.FPOST, (size_t)j0 * c.hc * 4),
                                             BB(b.FCOMB, (size_t)j0 * c.hc * c.hc * 4), BB(b.H, oH + (size_t)j0 * HS * 4), BlkBuf{}, r, p->rank_sum, K);
                        barrier(ee);
                    }
                }
                const auto tb = clk::now();
                step_wait(sb);  // the store's pins of this layer go only once the GPU is past its experts
                p->g_b += sb.cb.GPUEndTime - sb.cb.GPUStartTime;
                if (ane) {
                    step_wait(sb2);
                    p->g_b += sb2.cb.GPUEndTime - sb2.cb.GPUStartTime;
                }
                if (persist)
                    experts::keep(md.experts, il);  // kept for the layer's later passes
                else
                    experts::release(md.experts, il);
                hold.clear();
                p->t_b += since(tb);
            }
            if (persist) experts::release(md.experts, il);  // the GPU is past every pass of the layer
            if (p->verbose >= 2) {
                const double w = since(t_run);
                fprintf(stderr, "stbl: prefill layer %d GPU dense %.3f experts %.3f | wall %.3f dense %.3f encoding %.3f reads %.3f experts %.3f\n", il,
                        p->g_a - lv[0], p->g_b - lv[1], w - lv[2], p->t_a - lv[3], p->e_a - lv[4], p->t_read - lv[5], p->t_b - lv[6]);
                lv = {p->g_a, p->g_b, w, p->t_a, p->e_a, p->t_read, p->t_b};
            }
        }
        {  // the head on the last position
            Step s = step_begin(cx);
            id<MTLComputeCommandEncoder> e = step_encoder(s);
            blk_hc_pre_norm(p->bk, e, BB(b.H, b.Hoff + (size_t)(n - 1) * HS * 4), BB(b.PRE, (size_t)(n - 1) * c.hc * 4), BB(p->onorm), BB(md.acts->xn),
                            BlkBuf{}, 1);
            block::head(md.block, s, *md.acts, 1, true);
            step_wait(s);
            if (logits) memcpy(logits, buf_ptr(md.acts->logits), sizeof(float) * c.vocab);
            greedy = buf_as<int>(md.acts->top)[0];
            // measuring (STBL_MAC_PREFILL_DUMP=file, STBL_MAC_PREFILL_DUMP_STRIDE=k, default 32): the logits of every k-th
            // position of the prompt and of the last, appended as {int32 pos, vocab x FP16}, to compare two paths
            // position by position (scripts/ane/compare_logits.py). Nothing is changed for the run.
            if (const char *dp = getenv("STBL_MAC_PREFILL_DUMP"); dp && *dp) {
                const int stride = (int)std::max(1L, env_long("STBL_MAC_PREFILL_DUMP_STRIDE", 32));
                FILE *f = fopen(dp, "ab");
                if (!f) throw std::runtime_error(std::string("prefill: cannot write ") + dp);
                std::vector<_Float16> h(c.vocab);
                for (int j = stride - 1; j < n; j = (j == n - 1) ? n : std::min(n - 1, j + stride)) {
                    Step s2 = step_begin(cx);
                    id<MTLComputeCommandEncoder> e2 = step_encoder(s2);
                    blk_hc_pre_norm(p->bk, e2, BB(b.H, b.Hoff + (size_t)j * HS * 4), BB(b.PRE, (size_t)j * c.hc * 4), BB(p->onorm), BB(md.acts->xn),
                                    BlkBuf{}, 1);
                    block::head(md.block, s2, *md.acts, 1, true);
                    step_wait(s2);
                    const float *lg = buf_as<float>(md.acts->logits);
                    for (int v = 0; v < c.vocab; v++) h[v] = (_Float16)lg[v];
                    const int32_t pj = pos0 + j;
                    fwrite(&pj, 4, 1, f);
                    fwrite(h.data(), 2, c.vocab, f);
                }
                fclose(f);
            }
        }
        if (prof) {
            fprintf(stderr, "stbl: prefill profile (GPU s): Engram %.3f, attention front %.3f, attention %.3f, ffn front + router %.3f, shared expert %.3f\n",
                    prof_part[0], prof_part[1], prof_part[2], prof_part[3], prof_part[4]);
            for (int il = 0; il < c.layers; il++) fprintf(stderr, "stbl: prefill profile layer %d attention %.3f\n", il, prof_attn[il]);
        }
        if (er) {  // the engine's Engram history continues from the prompt
            eng->reader().set_history(er->history());
        }
        if (md.dspark) dspark::forwarded(md.dspark, pos0, n);
        p->t_total = since(t_run);
        if (p->verbose)
            fprintf(stderr, "stbl: prefill %d positions in %.3f s (%.1f tok/s): dense %.3f s, experts' reads %.3f s, experts' compute %.3f s\n", n,
                    p->t_total, n / p->t_total, p->t_a, p->t_read, p->t_b);
        if (p->verbose)
            fprintf(stderr, "stbl: prefill GPU: dense %.3f s (host encoding and Engram waits %.3f s), experts %.3f s\n", p->g_a, p->e_a, p->g_b);
        if (p->verbose && ane) {
            PfAne *A = ane;
            fprintf(stderr, "stbl: prefill ANE: busy %.3f s (attn_in %.3f, attn_out %.3f, shared %.3f) | wall: mHC front %.3f, attention %.3f, FFN front %.3f, waits for shared %.3f\n",
                    A->t_busy, A->busy[0], A->busy[1], A->busy[2], A->w_front, A->w_att, A->w_ffn, A->w_shwait);
        }
        return greedy;
    } catch (const std::exception &e) {
        err = e.what();
        return -1;
    }
}

}  // namespace stbl::mac::prefill
