// stbl/mac/attn: the engine's interface (attn.h) on the kernels' host API (attn_core.h).
#include "attn/attn.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>


namespace stbl::mac::attn {

struct Attn {
    Ctx *ctx = nullptr;
    AttnModule *m = nullptr;
    std::vector<id<MTLBuffer>> wbuf;  // one per layer: its tensors, 256-byte aligned
    size_t wbytes = 0;
    int last_pos0 = 0, last_n = 0;
    id<MTLBuffer> xq = nil;  // block's fp8_input
};

AttnConfig config_of(const ModelCfg &c) {
    AttnConfig a;
    a.layers = c.layers, a.hidden = c.dim, a.heads = c.heads, a.head_dim = c.head_dim, a.rope = c.rope_dim;
    a.q_rank = c.q_rank, a.o_rank = c.o_rank, a.o_groups = c.o_groups, a.window = c.window, a.eps = c.eps;
    if ((int)c.ratio.size() < c.layers) throw std::runtime_error("compress_ratios shorter than the layers");
    a.ratio.assign(c.ratio.begin(), c.ratio.begin() + c.layers);
    for (int s : c.kv_source) if (s < c.layers) a.kv_source.push_back(s);
    for (int s : c.index_source) if (s < c.layers) a.index_source.push_back(s);
    a.idx_heads = c.index_heads, a.idx_dim = c.index_dim, a.index_topk = c.index_topk;
    a.cand_layer = c.cand_layer < c.layers ? c.cand_layer : -1, a.cand_blocks = c.cand_blocks, a.cand_block = c.cand_block;
    a.rope_theta = c.rope_theta, a.comp_rope_theta = c.comp_rope_theta;
    a.yarn_orig = c.yarn_orig, a.yarn_factor = c.yarn_factor, a.beta_fast = c.yarn_beta_fast, a.beta_slow = c.yarn_beta_slow;
    a.max_rows = 16;
    return a;
}

static AttnDType dtype_of(st::DType t) {
    switch (t) {
    case st::DType::F8_E4M3: return ATTN_FP8;
    case st::DType::F8_E8M0: return ATTN_E8M0;
    case st::DType::BF16: return ATTN_BF16;
    case st::DType::F32: return ATTN_F32;
    default: return ATTN_NONE;
    }
}

// One layer's tensors read into one buffer.
struct Want {
    AttnTensor *dst;
    std::string name;
    std::vector<int64_t> shape;
    std::vector<AttnDType> types;
};

static id<MTLBuffer> load_layer(Ctx *ctx, st::Model *k, const AttnConfig &c, int il, int ckpt_layer, AttnLayerWeights &w) {
    const std::string b = "layers." + std::to_string(ckpt_layer) + ".attn.";
    const int64_t hd = c.head_dim, qd = (int64_t)c.heads * hd, lo = (int64_t)c.o_groups * c.o_rank, H = c.hidden;
    auto sc = [](int64_t r, int64_t k) { return std::vector<int64_t>{(r + 31) / 32, k / 32}; };
    const std::vector<AttnDType> F8{ATTN_FP8}, E8{ATTN_E8M0}, NORM{ATTN_BF16, ATTN_F32}, DENSE{ATTN_BF16, ATTN_F32}, F32{ATTN_F32};
    std::vector<Want> want = {
        {&w.wq_a, b + "wq_a.weight", {c.q_rank, H}, F8},        {&w.wq_a_s, b + "wq_a.scale", sc(c.q_rank, H), E8},
        {&w.wq_b, b + "wq_b.weight", {qd, c.q_rank}, F8},       {&w.wq_b_s, b + "wq_b.scale", sc(qd, c.q_rank), E8},
        {&w.wkv, b + "wkv.weight", {hd, H}, F8},                {&w.wkv_s, b + "wkv.scale", sc(hd, H), E8},
        {&w.wo_a, b + "wo_a.weight", {lo, qd / c.o_groups}, F8}, {&w.wo_a_s, b + "wo_a.scale", sc(lo, qd / c.o_groups), E8},
        {&w.wo_b, b + "wo_b.weight", {H, lo}, F8},              {&w.wo_b_s, b + "wo_b.scale", sc(H, lo), E8},
        {&w.q_norm, b + "q_norm.weight", {c.q_rank}, NORM},     {&w.kv_norm, b + "kv_norm.weight", {hd}, NORM},
        {&w.sinks, b + "attn_sink", {c.heads}, F32}};
    const int r = c.ratio[il];
    const bool kv = std::count(c.kv_source.begin(), c.kv_source.end(), il) > 0;
    const bool idx = r && std::count(c.index_source.begin(), c.index_source.end(), il) > 0;
    if (kv) {
        want.push_back({&w.c_wkv, b + "compressor.wkv.weight", {hd, H}, DENSE});
        want.push_back({&w.c_norm, b + "compressor.norm.weight", {hd}, NORM});
        if (r > 1) want.push_back({&w.c_wgate, b + "compressor.wgate.weight", {hd, H}, DENSE});
        if (idx) {
            want.push_back({&w.i_wk, b + "indexer.wk.weight", {c.idx_dim, hd}, DENSE});
            want.push_back({&w.i_k_norm, b + "indexer.k_norm.weight", {c.idx_dim}, NORM});
        }
    }
    if (idx) {
        const int64_t iq = (int64_t)c.idx_heads * c.idx_dim;
        want.push_back({&w.i_wq_b, b + "indexer.wq_b.weight", {iq, c.q_rank}, F8});
        want.push_back({&w.i_wq_b_s, b + "indexer.wq_b.scale", sc(iq, c.q_rank), E8});
        want.push_back({&w.i_proj, b + "indexer.weights_proj.weight", {c.idx_heads, H}, DENSE});
    }
    std::vector<const st::Tensor *> ts;
    size_t total = 0;
    for (const Want &x : want) {
        const st::Tensor &t = k->need(x.name);
        if (t.shape != x.shape) throw std::runtime_error(x.name + ": unexpected shape");
        const AttnDType dt = dtype_of(t.dtype);
        if (std::find(x.types.begin(), x.types.end(), dt) == x.types.end())
            throw std::runtime_error(x.name + ": unexpected dtype " + st::dtype_name(t.dtype));
        if (!k->readable(t)) throw std::runtime_error(x.name + ": its shard is not complete");
        ts.push_back(&t);
        total += (t.nbytes + 255) & ~(size_t)255;
    }
    id<MTLBuffer> buf = ctx_alloc(ctx, total, ("attn layer " + std::to_string(ckpt_layer)).c_str());
    if (!buf) throw std::runtime_error("allocation of the layer's weights failed");
    size_t off = 0;
    for (size_t i = 0; i < want.size(); i++) {
        std::string e;
        if (!k->read(*ts[i], (uint8_t *)[buf contents] + off, 0, UINT64_MAX, &e)) throw std::runtime_error(want[i].name + ": " + e);
        *want[i].dst = AttnTensor{buf, off, dtype_of(ts[i]->dtype)};
        off += (ts[i]->nbytes + 255) & ~(size_t)255;
    }
    return buf;
}

bool read_layer(Ctx *c, st::Model *k, const AttnConfig &cfg, int il, int ckpt_layer, AttnLayerWeights &w, id<MTLBuffer> *buf,
                std::string &err) {
    try {
        *buf = load_layer(c, k, cfg, il, ckpt_layer, w);
        return true;
    } catch (const std::exception &e) {
        err = std::string("attn: ") + e.what();
        return false;
    }
}

Attn *load(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err) {
    auto *a = new Attn();
    a->ctx = c;
    try {
        const AttnConfig ac = config_of(cfg);
        a->m = attn_create(c->dev, ac, ctx);
        for (int il = 0; il < ac.layers; il++) {
            AttnLayerWeights w;
            id<MTLBuffer> b = load_layer(c, k, ac, il, il, w);
            a->wbuf.push_back(b);
            a->wbytes += [b length];
            attn_set_layer(a->m, il, w);
        }
        return a;
    } catch (const std::exception &e) {
        err = std::string("attn: ") + e.what();
        unload(a);
        return nullptr;
    }
}

void unload(Attn *a) {
    if (!a) return;
    if (a->m) attn_destroy(a->m);
    delete a;
}

size_t resident_bytes(const Attn *a) { return a->wbytes; }
AttnModule *core(Attn *a) { return a->m; }
size_t cache_bytes(const Attn *a) { return attn_resident_bytes(a->m); }

void forward(Attn *a, Step &s, int il, int pos0, int n, const Acts &acts) {
    attn_encode(a->m, step_encoder(s), il, pos0, n, acts.xn, 0, acts.sub, 0, a->xq, 0);
    a->last_pos0 = pos0, a->last_n = n;
}

void rollback(Attn *a, Step &, int keep) {
    if (keep < 0 || keep > a->last_n) throw std::runtime_error("attn: rollback keeps more than the last forward had");
    attn_rollback(a->m, a->last_pos0 + keep);
    a->last_n = keep;
}

void set_fp8_input(Attn *a, id<MTLBuffer> xq) { a->xq = xq; }

void reset(Attn *a) {
    attn_set_filled(a->m, 0);
    a->last_pos0 = 0, a->last_n = 0;
}

// ---- state -------------------------------------------------------------------------------------------------------------
// Header (7 x int32): magic 'ATN1', version 1, pos, layers, head_dim, idx_dim, window. Then per layer, in order: the
// window rows of positions max(0, pos - window) .. pos - 1 (bf16 [head_dim] each); on kv source layers with ratio r the
// compressed rows 0 .. pos / r - 1 (bf16 [head_dim]) and their index keys (bf16 [idx_dim]), and with r > 1 the
// compressor state of the open group, positions pos - pos % r .. pos - 1 (f32 [head_dim] wkv, then f32 [head_dim] wgate).

static constexpr int32_t kMagic = 0x314e5441;  // "ATN1"

template <class F>
static void walk(const Attn *a, int pos, F f) {  // f(buffer, byte offset, bytes) for every piece, in order
    AttnModule *m = a->m;
    const AttnConfig &c = attn_config(m);
    const size_t hd = c.head_dim;
    for (int il = 0; il < c.layers; il++) {
        int ring = 0;
        id<MTLBuffer> win = attn_window_cache(m, il, &ring);
        for (int p = std::max(0, pos - c.window); p < pos; p++) f(win, (size_t)(p % ring) * hd * 2, hd * 2);
        if (id<MTLBuffer> comp = attn_comp_cache(m, il)) {
            const int r = c.ratio[il];
            id<MTLBuffer> keys = attn_index_keys(m, il);
            for (int g = 0; g < pos / r; g++) {
                f(comp, (size_t)g * hd * 2, hd * 2);
                if (keys) f(keys, (size_t)g * c.idx_dim * 2, (size_t)c.idx_dim * 2);
            }
            id<MTLBuffer> skv = nil, ssc = nil;
            attn_state_ring(m, il, &skv, &ssc);
            if (skv)
                for (int p = pos - pos % r; p < pos; p++) {
                    f(skv, (size_t)(p % ring) * hd * 4, hd * 4);
                    f(ssc, (size_t)(p % ring) * hd * 4, hd * 4);
                }
        }
    }
}

size_t state_bytes(const Attn *a, int pos) {
    size_t n = 7 * 4;
    walk(a, pos, [&](id<MTLBuffer>, size_t, size_t len) { n += len; });
    return n;
}

bool save(const Attn *a, int pos, uint8_t *dst, size_t cap, std::string &err) {
    const AttnConfig &c = attn_config(a->m);
    if (pos < 0 || pos > attn_held(a->m, 0)) return err = "attn: save at a position the caches do not hold", false;
    if (cap < state_bytes(a, pos)) return err = "attn: state buffer too small", false;
    const int32_t h[7] = {kMagic, 1, pos, c.layers, c.head_dim, c.idx_dim, c.window};
    memcpy(dst, h, sizeof h);
    size_t o = sizeof h;
    walk(a, pos, [&](id<MTLBuffer> b, size_t off, size_t len) {
        memcpy(dst + o, (const uint8_t *)[b contents] + off, len);
        o += len;
    });
    return true;
}

bool restore(Attn *a, int pos, const uint8_t *src, size_t len, std::string &err) {
    const AttnConfig &c = attn_config(a->m);
    int32_t h[7];
    if (len < sizeof h) return err = "attn: state too short", false;
    memcpy(h, src, sizeof h);
    if (h[0] != kMagic || h[1] != 1 || h[2] != pos || h[3] != c.layers || h[4] != c.head_dim || h[5] != c.idx_dim || h[6] != c.window)
        return err = "attn: state of another shape or position", false;
    if (pos > attn_max_ctx(a->m)) return err = "attn: state longer than the context", false;
    if (len != state_bytes(a, pos)) return err = "attn: state of the wrong size", false;
    size_t o = sizeof h;
    walk(a, pos, [&](id<MTLBuffer> b, size_t off, size_t n) {
        memcpy((uint8_t *)[b contents] + off, src + o, n);
        o += n;
    });
    attn_set_filled(a->m, pos);
    a->last_pos0 = pos, a->last_n = 0;
    return true;
}

}  // namespace stbl::mac::attn
