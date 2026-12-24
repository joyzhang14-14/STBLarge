// stbl/mac/block/block.mm: the engine's interface of the block module (block.h) on the kernels (kernels.h).
#import "block/block.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#import "block/kernels.h"
#include "linear/linear.h"

namespace stbl::mac::block {

namespace {

struct Layer {
    id<MTLBuffer> afn, asc, abase, ffn, fsc, fbase;  // hc_attn_*, hc_ffn_* (FP32)
    id<MTLBuffer> anorm, fnorm;                      // attn_norm, ffn_norm (BF16)
    id<MTLBuffer> gate, bias;                        // ffn.gate.weight (BF16 [E][dim]), ffn.gate.bias (FP32 [E])
    BlkFp8 w1, w3, w2;                               // ffn.shared_experts (FP8 E4M3, UE8M0 32x32)
};

// The screen's candidate list holds every row (cap = vocab): re-scoring a candidate reads its 10 KB BF16 row, so even
// tens of thousands of candidates cost less than the full head's 1.3 GB, and the past-the-cap path (every row) never runs.

BlkBuf B(id<MTLBuffer> b, size_t off = 0) { return BlkBuf{b, off}; }

}  // namespace

struct Block {
    Ctx *c = nullptr;
    BlkKernels *k = nullptr;
    linear::Linear lin;  // the dense GEMVs: shared expert, full head, the screen's FP8 pass (docs/mac/linear.md)
    bool own_kernels = false;  // STBL_MAC_BLOCK_OWN=1: this module's own GEMVs instead (comparison, debugging)
    ModelCfg cfg;
    std::vector<Layer> L;
    id<MTLBuffer> embed, onorm, head;
    // The embedding off the GPU (default; STBL_MAC_EMBED_RESIDENT=1: the whole table resident, 1.32 GB): each call's rows
    // are copied into a ring of small staging sets, from a host cache of rows the checkpoint fills (embed_rows)
    struct EmbedRows {
        st::Model *ck = nullptr;
        const st::Tensor *t = nullptr;
        id<MTLBuffer> stage = nil, idx = nil;  // kSets sets of kRows rows; idx: 0 .. kRows - 1
        int next = 0;
        std::vector<uint16_t> pool;           // host rows, kCache of them
        std::unordered_map<int, int> where;   // token -> row of pool
        std::mutex mu;
        static constexpr int kSets = 16, kRows = 64, kCache = 8192;
    } er;
    BlkHeadScreen hs;
    bool screen = false, rank_sum = false;
    // the forward's state between calls, and scratch
    // the forward's per-layer state (written in one call, read in a later one) and the scratch of those calls: set 0 for
    // the forward, set 1 for the stall-time guess of the next layer (spec_begin), so that the guess never overwrites
    // what the forward's later calls read (fpost / fcomb / xq / pre_mix cross layer il's expert wait)
    struct Scr {
        id<MTLBuffer> pre_mix, attn_pre, apost, acomb, fpost, fcomb, xq, front_scr, shared_scr, scores, gscores;
    } set[2];
    Scr *s = &set[0];
    id<MTLBuffer> argmax_scr, screen_scr, counts, mid, gu, z;
    size_t bytes = 0;
    // screened head for n up to this (STBL_MAC_SCREEN_ROWS), the full head above: with linear's FP8 pass the screen is the
    // faster at every n (1.2 / 1.5 ms against 2.4 / 2.6 ms at 1 / 8 rows; real decode states leave 1 candidate at the median,
    // 642 at most in 155 steps); with this module's own GEMVs (STBL_MAC_BLOCK_OWN=1) only up to 4 rows
    int screen_max_rows = kBlkMaxRows;
    bool screen_log = false;  // STBL_MAC_SCREEN_LOG=1: each screened head's candidate counts to stderr (screened_ok)
    int last_n = 0;           // the last head call's rows and whether it was screened
    bool last_screened = false;
};

namespace {

// A tensor of the checkpoint into a new shared buffer (the read itself deferred to `reads`, run in parallel at the end).
struct Loader {
    Block *b;
    st::Model *m;
    std::string err;
    struct Read {
        const st::Tensor *t;
        id<MTLBuffer> buf;
    };
    std::vector<Read> reads;
    id<MTLBuffer> get(const std::string &name, st::DType dt, std::initializer_list<int64_t> shape) {
        if (!err.empty()) return nil;
        const st::Tensor *t = m->find(name);
        if (!t) {
            err = "block: tensor " + name + " not in the checkpoint";
            return nil;
        }
        if (t->dtype != dt || t->shape != std::vector<int64_t>(shape)) {
            err = "block: tensor " + name + ": " + st::dtype_name(t->dtype) + " of another shape than expected";
            return nil;
        }
        if (!m->readable(*t)) {
            err = "block: tensor " + name + " is in a shard not complete yet";
            return nil;
        }
        id<MTLBuffer> buf = ctx_alloc(b->c, t->nbytes, name.c_str());
        if (!buf) {
            err = "block: no memory for " + name;
            return nil;
        }
        b->bytes += buf.length;
        reads.push_back({t, buf});
        return buf;
    }
    bool run() {
        if (!err.empty()) return false;
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        std::string e1;
        std::vector<std::thread> th;
        for (int i = 0; i < 8; i++)
            th.emplace_back([&] {
                for (size_t j; (j = next++) < reads.size();) {
                    std::string e;
                    if (!m->read(*reads[j].t, reads[j].buf.contents, 0, UINT64_MAX, &e) && !bad.exchange(true)) e1 = e;
                }
            });
        for (auto &x : th) x.join();
        if (bad) err = "block: read failed: " + e1;
        return !bad;
    }
};

id<MTLBuffer> scratch(Block *b, size_t bytes) {
    id<MTLBuffer> x = ctx_alloc(b->c, bytes ? bytes : 16);
    b->bytes += x.length;
    return x;
}

}  // namespace

Block *load(Ctx *c, st::Model *k, const ModelCfg &cfg, std::string &err) {
    if (cfg.hc != 4 || cfg.dim != 5120 || cfg.topk > kMaxTopk || cfg.experts > 512 || cfg.scoring != "sqrtsoftplus" ||
        (cfg.topk_method != "noaux_tc" && !cfg.topk_method.empty()) || cfg.shared_experts != 1) {
        err = "block: a configuration other than DeepSeek-V4.1-Flash's (hc 4, dim 5120, sqrtsoftplus, noaux_tc, 1 shared expert)";
        return nullptr;
    }
    Block *b = new Block;
    b->c = c, b->cfg = cfg;
    BlkCfg kc;
    kc.dim = cfg.dim, kc.hc = cfg.hc, kc.sinkhorn_iters = cfg.sinkhorn, kc.norm_eps = cfg.eps, kc.hc_eps = cfg.hc_eps;
    kc.experts = cfg.experts, kc.topk = cfg.topk, kc.route_scale = cfg.route_scale, kc.inter = cfg.inter;
    kc.swiglu_limit = cfg.swiglu_limit, kc.vocab = cfg.vocab;
    char e[1024];
    b->k = blk_create(c->dev, kc, e, sizeof e);
    if (!b->k) {
        err = e;
        delete b;
        return nullptr;
    }
    {
        std::string le;
        if (!b->lin.init(c->dev, &le)) {
            err = "block: linear: " + le;
            unload(b);
            return nullptr;
        }
    }
    const int64_t D = cfg.dim, M = (2 + cfg.hc) * cfg.hc, HD = (int64_t)cfg.hc * cfg.dim, E = cfg.experts, I = cfg.inter, V = cfg.vocab;
    Loader ld{b, k, {}, {}};
    using st::DType;
    b->L.resize(cfg.layers);
    for (int il = 0; il < cfg.layers; il++) {
        Layer &l = b->L[il];
        const std::string p = "layers." + std::to_string(il) + ".";
        l.afn = ld.get(p + "hc_attn_fn", DType::F32, {M, HD}), l.asc = ld.get(p + "hc_attn_scale", DType::F32, {3});
        l.abase = ld.get(p + "hc_attn_base", DType::F32, {M});
        l.ffn = ld.get(p + "hc_ffn_fn", DType::F32, {M, HD}), l.fsc = ld.get(p + "hc_ffn_scale", DType::F32, {3});
        l.fbase = ld.get(p + "hc_ffn_base", DType::F32, {M});
        l.anorm = ld.get(p + "attn_norm.weight", DType::BF16, {D}), l.fnorm = ld.get(p + "ffn_norm.weight", DType::BF16, {D});
        l.gate = ld.get(p + "ffn.gate.weight", DType::BF16, {E, D}), l.bias = ld.get(p + "ffn.gate.bias", DType::F32, {E});
        const std::string s = p + "ffn.shared_experts.";
        l.w1 = {B(ld.get(s + "w1.weight", DType::F8_E4M3, {I, D})), B(ld.get(s + "w1.scale", DType::F8_E8M0, {I / 32, D / 32})), (int)I, (int)D};
        l.w3 = {B(ld.get(s + "w3.weight", DType::F8_E4M3, {I, D})), B(ld.get(s + "w3.scale", DType::F8_E8M0, {I / 32, D / 32})), (int)I, (int)D};
        l.w2 = {B(ld.get(s + "w2.weight", DType::F8_E4M3, {D, I})), B(ld.get(s + "w2.scale", DType::F8_E8M0, {D / 32, I / 32})), (int)D, (int)I};
    }
    if (const char *r = getenv("STBL_MAC_EMBED_RESIDENT"); r && atoi(r)) {
        b->embed = ld.get("embed.weight", DType::BF16, {V, D});
    } else {
        b->embed = nil;
        b->er.ck = k, b->er.t = k->find("embed.weight");
        if (!b->er.t) {
            err = "block: tensor embed.weight not in the checkpoint";
            unload(b);
            return nullptr;
        }
        if (b->er.t->dtype != DType::BF16 || b->er.t->nbytes != (uint64_t)V * D * 2) {
            err = "block: unexpected embed.weight";
            unload(b);
            return nullptr;
        }
        b->er.stage = scratch(b, (size_t)Block::EmbedRows::kSets * Block::EmbedRows::kRows * D * 2);
        b->er.idx = scratch(b, Block::EmbedRows::kRows * 4);
        for (int i = 0; i < Block::EmbedRows::kRows; i++) ((int *)b->er.idx.contents)[i] = i;
        b->er.pool.resize((size_t)Block::EmbedRows::kCache * D);
    }
    b->onorm = ld.get("norm.weight", DType::BF16, {D});
    b->head = ld.get("head.weight", DType::BF16, {V, D});
    if (!ld.run()) {
        err = ld.err;
        unload(b);
        return nullptr;
    }
    const char *sm = getenv("STBL_MAC_MOE_SUM");
    b->rank_sum = sm && !strcmp(sm, "rank");
    const char *hsv = getenv("STBL_MAC_HEAD_SCREEN");
    if (!hsv || !hsv[0] || atoi(hsv)) {
        if (!blk_head_screen_build(b->k, c->queue, B(b->head), &b->hs, e, sizeof e)) {
            err = e;
            unload(b);
            return nullptr;
        }
        b->screen = true;
        b->bytes += b->hs.q.length + b->hs.s.length + b->hs.cb.length;
    }
    if (const char *o = getenv("STBL_MAC_BLOCK_OWN")) b->own_kernels = atoi(o) != 0;
    if (b->own_kernels) b->screen_max_rows = 4;
    if (const char *r = getenv("STBL_MAC_SCREEN_ROWS")) b->screen_max_rows = atoi(r);
    if (const char *l = getenv("STBL_MAC_SCREEN_LOG")) b->screen_log = atoi(l) != 0;
    // linear's kernels for this module's shapes, built now so that no forward compiles (the FP8 head copy's shape is not
    // in linear's prepare(); the shared expert's and the BF16 head's are)
    {
        std::string le;
        if (!b->lin.prepare(&le)) {
            err = "block: linear prepare: " + le;
            unload(b);
            return nullptr;
        }
        const linear::Linear::FastScope fast;  // the screening pass's choice (head() below)
        for (int nc : {1, 2, 3, 4, 6, 8, 12, 16}) {
            const linear::Cfg q = linear::Linear::pick(linear::Fmt::FP8, (int)V, (int)D, nc);
            if (q.mma == 3 ? !b->lin.pipeline("xmma", linear::Fmt::FP8, q.g, q.nsg, q.rs, &le)
                : q.mma ? !b->lin.pipeline("mma", linear::Fmt::FP8, 0, q.rs, nc > 8 ? 2 : 1, &le)
                      : !b->lin.pipeline("gemv", linear::Fmt::FP8, q.g, q.rs, nc, &le)) {
                err = "block: linear: " + le;
                unload(b);
                return nullptr;
            }
        }
    }
    const int P = kMaxPos;
    b->mid = scratch(b, (size_t)P * I * 4), b->gu = scratch(b, (size_t)P * 2 * I * 4), b->z = scratch(b, (size_t)P * V * 4);
    for (Block::Scr &x : b->set) {
        x.pre_mix = scratch(b, P * 16), x.attn_pre = scratch(b, P * 16), x.apost = scratch(b, P * 16), x.fpost = scratch(b, P * 16);
        x.acomb = scratch(b, P * 64), x.fcomb = scratch(b, P * 64), x.xq = scratch(b, (size_t)P * D * 4);
        x.front_scr = scratch(b, blk_hc_front_scratch_bytes(b->k, P)), x.shared_scr = scratch(b, blk_shared_scratch_bytes(b->k, P));
        x.scores = scratch(b, (size_t)P * E * 4), x.gscores = scratch(b, (size_t)P * E * 4);
    }
    b->argmax_scr = scratch(b, blk_argmax_scratch_bytes(P)), b->counts = scratch(b, P * 4);
    b->screen_scr = b->screen ? scratch(b, blk_head_screen_scratch_bytes(b->hs, P, cfg.vocab)) : nil;
    return b;
}

void unload(Block *b) {
    if (!b) return;
    blk_destroy(b->k);
    delete b;
}

size_t resident_bytes(const Block *b) { return b->bytes; }

static id<MTLComputeCommandEncoder> enc(Step &s) { return step_encoder(s); }

id<MTLBuffer> embed_rows(Block *b, const int *tokens, int n, size_t *off) {
    auto &r = b->er;
    if (!r.t) throw std::runtime_error("block: the embedding is resident (embed_buffer)");
    if (n > Block::EmbedRows::kRows) throw std::runtime_error("block: embed_rows: more rows than a staging set");
    const size_t D = b->cfg.dim, rb = D * 2;
    std::lock_guard<std::mutex> g(r.mu);
    const int set = r.next;
    r.next = (r.next + 1) % Block::EmbedRows::kSets;
    *off = (size_t)set * Block::EmbedRows::kRows * rb;
    uint8_t *dst = (uint8_t *)r.stage.contents + *off;
    for (int j = 0; j < n; j++) {
        const int tok = tokens[j];
        if (tok < 0 || tok >= b->cfg.vocab) throw std::runtime_error("block: embed_rows: token out of range");
        auto it = r.where.find(tok);
        int row;
        if (it != r.where.end()) {
            row = it->second;
        } else {
            if ((int)r.where.size() >= Block::EmbedRows::kCache) r.where.clear();  // full: start over (an answer uses few)
            row = (int)r.where.size();
            std::string e;
            if (!r.ck->read(*r.t, r.pool.data() + (size_t)row * D, (uint64_t)tok * rb, rb, &e))
                throw std::runtime_error("block: embedding row: " + e);
            r.where[tok] = row;
        }
        memcpy(dst + (size_t)j * rb, r.pool.data() + (size_t)row * D, rb);
    }
    return r.stage;
}

void embed(Block *b, Step &s, const Acts &a, int n) {
    if (b->embed) return blk_embed(b->k, enc(s), B(b->embed), B(a.tokens), B(a.h), B(b->s->pre_mix), n);
    size_t off = 0;
    id<MTLBuffer> rows = embed_rows(b, (const int *)a.tokens.contents, n, &off);
    blk_embed(b->k, enc(s), BlkBuf{rows, off}, B(b->er.idx), B(a.h), B(b->s->pre_mix), n);
}

void attn_in(Block *b, Step &s, int il, const Acts &a, int n) {
    const Layer &l = b->L[il];
    blk_hc_front(b->k, enc(s), B(a.h), B(b->s->pre_mix), B(l.afn), B(l.asc), B(l.abase), B(l.anorm), B(b->s->attn_pre), B(b->s->apost),
                 B(b->s->acomb), B(a.xn), BlkBuf{}, B(b->s->xq), B(b->s->front_scr), n);
}

void attn_out(Block *b, Step &s, int il, const Acts &a, int n) {
    const Layer &l = b->L[il];
    id<MTLComputeCommandEncoder> e = enc(s);
    blk_hc_post(b->k, e, B(a.sub), B(a.h), B(b->s->apost), B(b->s->acomb), B(a.res), n);
    if (e.dispatchType == MTLDispatchTypeConcurrent) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    // the FFN half's pre goes to pre_mix: the next layer's attention half (or the final norm) takes it
    blk_hc_front(b->k, e, B(a.res), B(b->s->attn_pre), B(l.ffn), B(l.fsc), B(l.fbase), B(l.fnorm), B(b->s->pre_mix), B(b->s->fpost),
                 B(b->s->fcomb), B(a.xn), BlkBuf{}, B(b->s->xq), B(b->s->front_scr), n);
}

void router(Block *b, Step &s, int il, const Acts &a, int n, const Route &r) {
    const Layer &l = b->L[il];
    blk_router(b->k, enc(s), B(a.xn), B(l.gate), B(l.bias), B(b->s->scores), B(r.ids), B(r.w), n, kMaxTopk);
}

void guess(Block *b, Step &s, int il_next, const Acts &a, int n, const Route &r, int top) {
    if (il_next < 0 || il_next >= (int)b->L.size() || top < 1) {
        // nothing to guess: count 0, written now by the host (no kernel of this forward writes this Route's guess)
        ((int *)r.guess.contents)[0] = 0;
        return;
    }
    const Layer &l = b->L[il_next];
    blk_guess(b->k, enc(s), B(a.xn), B(l.gate), B(l.bias), B(b->s->gscores), B(r.guess), n, std::min(top, 16), kMaxGuess);
}

static linear::Matrix M8(const BlkFp8 &w) {
    linear::Matrix m;
    m.fmt = linear::Fmt::FP8, m.w = {w.w.b, w.w.off}, m.s = {w.s.b, w.s.off}, m.rows = w.rows, m.k = w.k;
    return m;
}

void shared(Block *b, Step &s, int il, const Acts &a, int n) {
    const Layer &l = b->L[il];
    id<MTLComputeCommandEncoder> e = enc(s);
    if (b->own_kernels) {
        blk_shared_expert(b->k, e, B(a.xn), l.w1, l.w3, l.w2, B(a.shared), B(b->s->shared_scr), n, B(b->s->xq));
        return;
    }
    // linear's: gate + up + SwiGLU + FP8 quant on the FP8 copy of xn (attn_out's), then w2 with BF16 output
    const int D = b->cfg.dim, I = b->cfg.inter;
    b->lin.shared_gate_up(e, M8(l.w1), M8(l.w3), {b->s->xq, 0}, D, {b->mid, 0}, I, n, b->cfg.swiglu_limit, {}, {}, {b->gu, 0});
    if (e.dispatchType == MTLDispatchTypeConcurrent) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    b->lin.gemv(e, M8(l.w2), {b->mid, 0}, I, {a.shared, 0}, D, n, true);
}

void combine(Block *b, Step &s, int il, const Acts &a, int n, const Route &r) {
    blk_moe_combine_post(b->k, enc(s), B(a.routed), B(r.ids), b->cfg.topk, B(a.shared), B(a.res), B(b->s->fpost), B(b->s->fcomb), B(a.h),
                         BlkBuf{}, n, b->rank_sum, kMaxTopk);
}

void final_norm(Block *b, Step &s, const Acts &a, int n) {
    blk_hc_pre_norm(b->k, enc(s), B(a.h), B(b->s->pre_mix), B(b->onorm), B(a.xn), BlkBuf{}, n);
}

void head(Block *b, Step &s, const Acts &a, int n, bool full) {
    id<MTLComputeCommandEncoder> e = enc(s);
    const BlkBuf ids = B(a.top), vals = B(a.top, (size_t)kMaxPos * 4);
    const bool conc = e.dispatchType == MTLDispatchTypeConcurrent;
    const int V = b->cfg.vocab, D = b->cfg.dim;
    b->last_n = n;
    b->last_screened = !(full || !b->screen || n > b->screen_max_rows);
    if (!b->last_screened) {
        if (b->own_kernels) {
            blk_head_logits(b->k, e, B(a.xn), B(b->head), B(a.logits), n);
        } else {
            linear::Matrix h;
            h.fmt = linear::Fmt::BF16, h.w = {b->head, 0}, h.rows = V, h.k = D;
            b->lin.gemv(e, h, {a.xn, 0}, D, {a.logits, 0}, V, n, false);
        }
        if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        blk_argmax(b->k, e, B(a.logits), V, ids, vals, B(b->argmax_scr), n);
        return;
    }
    if (b->own_kernels) {
        blk_head_screen(b->k, e, b->hs, B(b->head), B(a.xn), ids, vals, B(b->counts), B(b->screen_scr), n, V);
        return;
    }
    // the FP8 pass by linear's GEMV on the screening copy (the checkpoint's FP8 layout), then this module's bound,
    // candidates and exact re-score
    linear::Matrix q;
    q.fmt = linear::Fmt::FP8, q.w = {b->hs.q, 0}, q.s = {b->hs.s, 0}, q.rows = V, q.k = D;
    {
        const linear::Linear::FastScope fast;  // any order: the bound holds for every order, the winner is re-scored
        b->lin.gemv(e, q, {a.xn, 0}, D, {b->z, 0}, V, n, false);
    }
    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    blk_head_screen_z(b->k, e, b->hs, B(b->head), B(a.xn), B(b->z), ids, vals, B(b->counts), B(b->screen_scr), n, V);
}

bool has_screen(const Block *b) { return b->screen; }
bool screened_ok(const Block *b, int n) {
    if (b->screen_log && b->last_screened) {
        fprintf(stderr, "block: head screen candidates:");
        for (int j = 0; j < b->last_n; j++) fprintf(stderr, " %d", ((const int *)b->counts.contents)[j]);
        fprintf(stderr, "\n");
    }
    return true;
}
id<MTLBuffer> embed_buffer(const Block *b) { return b->embed; }
id<MTLBuffer> fp8_input(const Block *b) { return b->set[0].xq; }

void use_spec(Block *b, bool on) { b->s = &b->set[on ? 1 : 0]; }

id<MTLBuffer> spec_fp8_input(const Block *b) { return b->set[1].xq; }

void spec_combine(Block *b, Step &s, int il, const Acts &a, const Acts &sa, int n, const Route &r) {
    (void)il;
    const Block::Scr &m = b->set[0], &g = b->set[1];
    // layer il's output with the missing experts' rows zeroed (sa.routed, the caller's copy): the forward's res, shared
    // and FFN mixes (set 0, read only); the next attention half's pre mix copied into set 1
    id<MTLCommandBuffer> cb = step_cmdbuf(s);
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:m.pre_mix sourceOffset:0 toBuffer:g.pre_mix destinationOffset:0 size:m.pre_mix.length];
    [be endEncoding];
    blk_moe_combine_post(b->k, enc(s), B(sa.routed), B(r.ids), b->cfg.topk, B(a.shared), B(a.res), B(m.fpost), B(m.fcomb), B(sa.h),
                         BlkBuf{}, n, b->rank_sum, kMaxTopk);
}
id<MTLBuffer> screen_counts(const Block *b) { return b->counts; }

}  // namespace stbl::mac::block
