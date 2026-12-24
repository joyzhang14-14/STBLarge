// stbl/mac/attn: the kernels' host side (attn_core.h). See docs/mac/attn.md.
#include "attn_core.h"
#include "attn_internal.h"
#include "linear/linear.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

// The library's embedded Metal sources (stbl/mac/engine/embed_metal.py; the tests' Makefile makes the same table).
struct StblMetalSource { const char *name, *text; };
extern "C" const StblMetalSource stbl_mac_metal_sources[];

namespace {

// Must match the structs of attn.metal.
struct RopeQuantArgs {
    uint32_t heads, width, rope, xstride;
    int32_t pos0, pos_shift, inverse, qmode, smode;
    uint32_t ring;
    int32_t ratio;
    uint32_t cstride;
    int32_t norm;
    float eps;
    int32_t wbf16, write_back;
};
struct NormArgs {
    uint32_t dim, xstride, ystride;
    float eps;
    int32_t wbf16, pos0, ratio, fp8;
};
struct CompArgs {
    uint32_t width;
    int32_t pos0, ratio;
    uint32_t ring;
    float eps;
    int32_t wbf16;
    uint32_t rope;
};
struct IdxArgs {
    uint32_t heads, dim;
    int32_t pos0, ratio;
    uint32_t sstride;
    float wscale;
    uint32_t steps;
};
struct TkArgs {
    int32_t pos0, ratio;
    uint32_t sstride, k, pstride;
    int32_t use_mask;
    uint32_t block, kstride, cand_k;
    int32_t mode;
    uint32_t cstride;
};
struct AttnArgs {
    uint32_t heads, d, rope;
    int32_t pos0;
    uint32_t window, ring;
    int32_t ratio;
    uint32_t topk, pstride, lmax;
    float scale;
};
enum { QM_NONE = 0, QM_FP8 = 1, QM_FP4_32 = 2, QM_FP4_16 = 3 };
enum { ST_INPLACE = 0, ST_RING = 1, ST_COMP = 2 };

constexpr int kRing = 256;  // window and compressor state rings: slots by position (>= window + max_rows)
constexpr int kMaxList = 640;  // k_attn_out's threadgroup list

// The official precompute_freqs_cis in fp32 (YaRN when orig > 0): [ctx][rope / 2][cos, sin].
std::vector<float> rope_table(int dim, int ctx, double orig, double base, double factor, double fast, double slow) {
    std::vector<float> freqs(dim / 2);
    for (int i = 0; i < dim / 2; i++) freqs[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
    if (orig > 0) {
        auto corr = [&](double rot) { return dim * log(orig / (rot * 2 * M_PI)) / (2 * log(base)); };
        const int low = std::max((int)floor(corr(fast)), 0), high = std::min((int)ceil(corr(slow)), dim - 1);
        const float span = (float)std::max((double)(high - low), 1e-3);
        for (int i = 0; i < dim / 2; i++) {
            const float ramp = std::min(std::max(((float)i - (float)low) / span, 0.f), 1.f);
            const float smooth = 1 - ramp;
            freqs[i] = freqs[i] / (float)factor * (1 - smooth) + freqs[i] * smooth;
        }
    }
    std::vector<float> t((size_t)ctx * dim);
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < dim / 2; i++) {
            const float a = (float)p * freqs[i];
            t[((size_t)p * (dim / 2) + i) * 2] = cosf(a);
            t[((size_t)p * (dim / 2) + i) * 2 + 1] = sinf(a);
        }
    return t;
}

bool has(const std::vector<int> &v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

struct AttnLayerState {
    AttnLayerWeights w;
    bool set = false;
    id<MTLBuffer> win = nil;                  // [kRing][head_dim] bf16
    id<MTLBuffer> comp = nil, idxk = nil;     // kv sources: [max_ctx / ratio + 1][head_dim], [..][idx_dim] bf16
    id<MTLBuffer> skv = nil, ssc = nil;       // kv sources with ratio > 1: [kRing][head_dim] f32
    int next_pos = 0;
};

struct AttnModule {
    id<MTLDevice> dev;
    AttnConfig c;
    int max_ctx;
    std::map<std::string, id<MTLComputePipelineState>> ps;
    id<MTLBuffer> rope_plain, rope_comp;
    std::vector<AttnLayerState> L;
    std::vector<int> owner;  // the kv source whose caches layer il reads (-1: none)
    // scratch [max_rows][...]
    id<MTLBuffer> xq, qkv, qr, qrq, q, ckg, lat, ik, iq, iw, iscore, picks, keep, asc, o, low, lowq;
    size_t kv_off = 0, cg_off = 0;  // kvs after qa in qkv; cg after ck in ckg (one output buffer for gemv_multi)
    int skip_writes = 0;  // attn_set_skip (debugging the engine's stall-time guess): 1 the compressor, 2 the candidate blocks
    stbl::mac::linear::Linear lin;
    id<MTLBuffer> tk_hist, tk_sel, tk_cnt;
    id<MTLBuffer> apart, aden;  // attention: [rows][4][heads][head_dim] partial sums, [rows][heads] denominators  // top-k: [rows][65536] histogram (kept zero), [rows][2] threshold, chunk counts
    size_t sstride, kstride, lmax, cstride;
    size_t resident = 0;
    AttnGemm gemm;  // attn_set_gemm
};

static id<MTLBuffer> mk(AttnModule *m, size_t bytes) {
    id<MTLBuffer> b = [m->dev newBufferWithLength:std::max(bytes, (size_t)16) options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("attn: buffer allocation failed");
    memset([b contents], 0, [b length]);
    m->resident += [b length];
    return b;
}

AttnConfig attn_config_default() {
    AttnConfig c;
    c.ratio = {0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    c.kv_source = {2, 8, 14, 20};
    c.index_source = {2, 8, 14, 20, 24, 28, 32, 36};
    return c;
}

size_t attn_kv_bytes_per_token(const AttnConfig &c) {
    double b = 0;
    for (int s : c.kv_source)
        if (s < c.layers && c.ratio[s]) b += (double)(c.head_dim + (has(c.index_source, s) ? c.idx_dim : 0)) * 2 / c.ratio[s];
    return (size_t)llround(b);
}
size_t attn_resident_bytes(const AttnModule *m) { return m->resident; }

// The scratch of calls of up to R rows ([R][...]): attn_create's (counted in attn_resident_bytes) and attn_set_rows'.
static void alloc_scratch(AttnModule *m, int rows) {
    const AttnConfig &c = m->c;
    const int max_ctx = m->max_ctx;
    const size_t R = rows, qd = (size_t)c.heads * c.head_dim;
    m->xq = mk(m, R * c.hidden * 4);
    m->kv_off = R * c.q_rank * 4;
    m->qkv = mk(m, 2 * m->kv_off), m->qr = mk(m, R * c.q_rank * 4), m->qrq = mk(m, R * c.q_rank * 4);
    m->q = mk(m, R * qd * 4), m->o = mk(m, R * qd * 4);
    m->cg_off = R * c.head_dim * 4;
    m->ckg = mk(m, 2 * m->cg_off);
    m->lat = mk(m, R * c.head_dim * 4), m->ik = mk(m, R * c.idx_dim * 4);
    m->iq = mk(m, R * c.idx_heads * c.idx_dim * 4), m->iw = mk(m, R * c.idx_heads * 4);
    m->sstride = (size_t)max_ctx + 8;
    m->iscore = mk(m, R * m->sstride * 4);
    m->picks = mk(m, R * c.index_topk * 4);
    m->kstride = ((size_t)max_ctx / std::max(c.cand_block, 1) + 16 + 15) / 16 * 16;  // a multiple of 16 bytes: rows copy as words
    m->keep = mk(m, R * m->kstride);
    m->tk_hist = mk(m, R * 65536 * 4), m->tk_sel = mk(m, R * 2 * 4);
    m->cstride = (size_t)max_ctx / 1024 + 2;
    m->tk_cnt = mk(m, R * m->cstride * 2 * 4);
    m->lmax = ((size_t)c.window + c.index_topk + 63) / 64 * 64;  // k_attn_pv reads blocks of 64
    m->asc = mk(m, R * c.heads * m->lmax * 4);
    m->apart = mk(m, R * 10 * qd * 4), m->aden = mk(m, R * c.heads * 4);
    m->low = mk(m, R * c.o_groups * c.o_rank * 4), m->lowq = mk(m, R * c.o_groups * c.o_rank * 4);
}

AttnModule *attn_create(id<MTLDevice> dev, const AttnConfig &c, int max_ctx) {
    if ((int)c.ratio.size() < c.layers) throw std::runtime_error("attn: compress ratios shorter than the layers");
    if (c.max_rows > 16 || c.max_rows < 1 || c.window + c.max_rows > kRing) throw std::runtime_error("attn: rows");
    if (c.window + c.index_topk > kMaxList) throw std::runtime_error("attn: window + index_topk > 640");
    if (c.head_dim != 512 || c.heads != 64 || c.idx_heads != 32 || c.idx_dim != 128)
        throw std::runtime_error("attn: shapes the kernels do not take");
    auto *m = new AttnModule();
    m->dev = dev;
    m->c = c;
    m->max_ctx = max_ctx;
    // kernels
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    const char *text = nullptr;
    for (const StblMetalSource *e = stbl_mac_metal_sources; e->name; e++) {
        const std::string n = e->name;
        if (n == "attn/attn.metal" || (n.size() > 16 && n.compare(n.size() - 16, 16, "/attn/attn.metal") == 0)) text = e->text;
    }
    if (!text) throw std::runtime_error("attn: attn/attn.metal is not among the embedded Metal sources");
    NSString *src = [NSString stringWithUTF8String:text];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) throw std::runtime_error(std::string("attn: metal compile: ") + [[err localizedDescription] UTF8String]);
    std::vector<std::string> names = {"k_act_quant_fp8", "k_rope_quant", "k_rms_norm", "k_comp_finish",
                                      "k_index_score", "k_index_score4", "k_tk_hist", "k_tk_select", "k_tk_count", "k_tk_emit",
                                      "k_attn_scores", "k_attn_scores64", "k_attn_soft", "k_attn_pv", "k_attn_comb"};
    for (const std::string &ks : names) {
        const char *k = ks.c_str();
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:k]];
        if (!f) throw std::runtime_error(std::string("attn: no kernel ") + k);
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) throw std::runtime_error(std::string("attn: pipeline ") + k);
        m->ps[k] = p;
    }
    {  // the projections' kernels (built now, so that a decode never compiles)
        std::string e;
        if (!m->lin.init(dev, &e) || !m->lin.prepare(&e)) throw std::runtime_error("attn: linear: " + e);
    }
    // rope tables
    const auto tp = rope_table(c.rope, max_ctx, 0, c.rope_theta, 1, 0, 0);
    const auto tc = rope_table(c.rope, max_ctx, c.yarn_orig, c.comp_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow);
    m->rope_plain = mk(m, tp.size() * 4), m->rope_comp = mk(m, tc.size() * 4);
    memcpy([m->rope_plain contents], tp.data(), tp.size() * 4);
    memcpy([m->rope_comp contents], tc.data(), tc.size() * 4);
    // caches
    m->L.resize(c.layers);
    m->owner.assign(c.layers, -1);
    for (int il = 0; il < c.layers; il++) {
        AttnLayerState &l = m->L[il];
        l.win = mk(m, (size_t)kRing * c.head_dim * 2);
        for (int s : c.kv_source) if (s <= il) m->owner[il] = s;
        const int r = c.ratio[il];
        if (r && m->owner[il] < 0) throw std::runtime_error("attn: a compressed layer before any kv source");
        if (r && c.ratio[m->owner[il]] != r) throw std::runtime_error("attn: a layer and its kv source differ in ratio");
        if (has(c.kv_source, il)) {
            if (!r) throw std::runtime_error("attn: a kv source without compression");
            const size_t rows = (size_t)max_ctx / r + 1;
            l.comp = mk(m, rows * c.head_dim * 2);
            if (has(c.index_source, il)) l.idxk = mk(m, rows * c.idx_dim * 2);
            if (r > 1) l.skv = mk(m, (size_t)kRing * c.head_dim * 4), l.ssc = mk(m, (size_t)kRing * c.head_dim * 4);
        }
        if (r) {  // the picks this layer reads come from the latest index source, with the same ratio
            int src = -1;
            for (int s : c.index_source) if (s <= il) src = s;
            if (src < 0 || c.ratio[src] != r) throw std::runtime_error("attn: picks from a layer of another ratio");
            if (has(c.index_source, il) && !has(c.kv_source, m->owner[il]))
                throw std::runtime_error("attn: index source without index keys");
        }
    }
    alloc_scratch(m, c.max_rows);
    return m;
}


void attn_destroy(AttnModule *m) { delete m; }

void attn_set_gemm(AttnModule *m, AttnGemm g) { m->gemm = std::move(g); }

void attn_set_rows(AttnModule *m, int rows) {
    if (rows == m->c.max_rows) return;
    if (rows < 1 || m->c.window + rows > kRing) throw std::runtime_error("attn: rows");
    const size_t resident = m->resident;
    m->c.max_rows = rows;
    alloc_scratch(m, rows);  // the old scratch goes with its last reference
    m->resident = resident;
}

void attn_set_layer(AttnModule *m, int layer, const AttnLayerWeights &w) {
    m->L.at(layer).w = w;
    m->L[layer].set = true;
}

id<MTLBuffer> attn_window_cache(AttnModule *m, int layer, int *ring) {
    if (ring) *ring = kRing;
    return m->L.at(layer).win;
}
id<MTLBuffer> attn_comp_cache(AttnModule *m, int layer) { return m->L.at(layer).comp; }
id<MTLBuffer> attn_index_keys(AttnModule *m, int layer) { return m->L.at(layer).idxk; }
id<MTLBuffer> attn_picks(AttnModule *m) { return m->picks; }
id<MTLBuffer> attn_keep(AttnModule *m) { return m->keep; }
size_t attn_keep_stride(const AttnModule *m) { return m->kstride; }
void attn_state_ring(AttnModule *m, int layer, id<MTLBuffer> *kv, id<MTLBuffer> *score) {
    *kv = m->L.at(layer).skv, *score = m->L.at(layer).ssc;
}
const AttnConfig &attn_config(const AttnModule *m) { return m->c; }
int attn_max_ctx(const AttnModule *m) { return m->max_ctx; }
int attn_held(const AttnModule *m, int layer) { return m->L.at(layer).next_pos; }

void attn_set_skip(AttnModule *m, int bits) { m->skip_writes = bits; }

void attn_rollback(AttnModule *m, int pos) {
    for (auto &l : m->L) l.next_pos = std::min(l.next_pos, pos);
}

void attn_set_filled(AttnModule *m, int pos) {
    for (auto &l : m->L) l.next_pos = pos;
}

// ---- encoding helpers ------------------------------------------------------------------------------------------------

static void set_ps(AttnModule *m, id<MTLComputeCommandEncoder> e, const std::string &k) { [e setComputePipelineState:m->ps.at(k)]; }

void attn_act_quant_fp8(AttnModule *m, id<MTLComputeCommandEncoder> e, AttnBuf src, AttnBuf dst, int count) {
    set_ps(m, e, "k_act_quant_fp8");
    const uint32_t n = (uint32_t)count;
    [e setBuffer:src.buf offset:src.off atIndex:0];
    [e setBuffer:dst.buf offset:dst.off atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static stbl::mac::linear::Matrix matrix(const AttnTensor &w, const AttnTensor &s, int rows, int k) {
    namespace L = stbl::mac::linear;
    L::Matrix mx;
    mx.fmt = w.dt == ATTN_FP8 ? L::Fmt::FP8 : w.dt == ATTN_BF16 ? L::Fmt::BF16 : w.dt == ATTN_F32 ? L::Fmt::F32 : (L::Fmt)-1;
    if ((int)mx.fmt < 0 || !w.buf) throw std::runtime_error("attn: linear weight missing or of an unknown type");
    if (w.dt == ATTN_FP8 && !s.buf) throw std::runtime_error("attn: FP8 weight without scales");
    mx.w = L::Buf{w.buf, w.off};
    if (s.buf) mx.s = L::Buf{s.buf, s.off};
    mx.rows = rows, mx.k = k;
    return mx;
}

// The projections: the linear module's GEMVs (docs/mac/linear.md), FP8 inputs already quantized.
void attn_linear(AttnModule *m, id<MTLComputeCommandEncoder> e, const AttnTensor &w, const AttnTensor &s, int rows, int k,
                 int groups, AttnBuf x, size_t xstride, AttnBuf y, size_t ystride, int n, bool round_out) {
    namespace L = stbl::mac::linear;
    if (n < 1 || (n > 16 && n % 16) || k % 32) throw std::runtime_error("attn: linear shape");
    if (n > 16 && m->gemm && m->gemm(e, w, s, rows, k, groups, x, xstride, y, ystride, n, round_out)) return;
    const L::Matrix mx = matrix(w, s, rows, k);
    if (groups > 1)
        m->lin.gemv_grouped(e, mx, rows / groups, k, L::Buf{x.buf, x.off}, (int)xstride, L::Buf{y.buf, y.off}, (int)ystride, n,
                            round_out);
    else
        m->lin.gemv(e, mx, L::Buf{x.buf, x.off}, (int)xstride, L::Buf{y.buf, y.off}, (int)ystride, n, round_out);
}

// Two matrices on the same input (wq_a + wkv; compressor wkv + wgate): one dispatch when they share a weight buffer,
// a scale buffer and the output buffer (the checkpoint loader puts a layer's tensors in one buffer), else two.
void attn_linear2(AttnModule *m, id<MTLComputeCommandEncoder> e, const AttnTensor &w1, const AttnTensor &s1, int rows1,
                  const AttnTensor &w2, const AttnTensor &s2, int rows2, int k, AttnBuf x, size_t xstride, AttnBuf y1,
                  size_t ys1, AttnBuf y2, size_t ys2, int n, bool round_out) {
    namespace L = stbl::mac::linear;
    const bool hook = n > 16 && m->gemm && w1.dt == ATTN_FP8 && w2.dt == ATTN_FP8;  // the trial takes FP8 projections
    if (!hook && w1.buf == w2.buf && s1.buf == s2.buf && w1.dt == w2.dt && y1.buf == y2.buf) {
        const L::Matrix mx[2] = {matrix(w1, s1, rows1, k), matrix(w2, s2, rows2, k)};
        const L::Buf yb[2] = {L::Buf{y1.buf, y1.off}, L::Buf{y2.buf, y2.off}};
        const int ys[2] = {(int)ys1, (int)ys2};
        m->lin.gemv_multi(e, mx, yb, ys, 2, L::Buf{x.buf, x.off}, (int)xstride, n, round_out);
        return;
    }
    attn_linear(m, e, w1, s1, rows1, k, 1, x, xstride, y1, ys1, n, round_out);
    attn_linear(m, e, w2, s2, rows2, k, 1, x, xstride, y2, ys2, n, round_out);
}

void attn_rms_norm(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> y, const AttnTensor &w,
                   int dim, int n, int pos0, int ratio_gate, id<MTLBuffer> yq, size_t xoff, int xstride) {
    if (yq && dim % 256) throw std::runtime_error("attn: rms_norm with FP8 output needs dim % 256 == 0");
    set_ps(m, e, "k_rms_norm");
    NormArgs a{(uint32_t)dim, (uint32_t)(xstride ? xstride : dim), (uint32_t)dim, m->c.eps, w.dt == ATTN_BF16 ? 1 : 0, pos0, ratio_gate, yq ? 1 : 0};
    [e setBuffer:x offset:xoff atIndex:0];
    [e setBuffer:y offset:0 atIndex:1];
    [e setBuffer:w.buf offset:w.off atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e setBuffer:(yq ? yq : y) offset:0 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void attn_rope_quant(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, int ratio_table, int heads, int width,
                     int pos0, int pos_shift, int inverse, int qmode, int smode, id<MTLBuffer> cache, int cache_ratio,
                     uint32_t cstride, int n, const AttnTensor *norm, bool write_back, size_t xoff, int xstride) {
    if (norm && heads != 1) throw std::runtime_error("attn: rope_quant with a norm takes one row per position");
    set_ps(m, e, "k_rope_quant");
    RopeQuantArgs a{(uint32_t)heads, (uint32_t)width, (uint32_t)m->c.rope, (uint32_t)(xstride ? xstride : heads * width), pos0,
                    pos_shift, inverse,
                    qmode, smode, (uint32_t)kRing, cache_ratio, cstride, norm ? 1 : 0, m->c.eps,
                    norm && norm->dt == ATTN_BF16 ? 1 : 0, write_back ? 1 : 0};
    [e setBuffer:x offset:xoff atIndex:0];
    [e setBuffer:(ratio_table ? m->rope_comp : m->rope_plain) offset:0 atIndex:1];
    [e setBuffer:(cache ? cache : x) offset:(cache ? 0 : xoff) atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    if (norm) [e setBuffer:norm->buf offset:norm->off atIndex:4];
    else [e setBuffer:x offset:xoff atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(heads, n, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

static AttnBuf B(id<MTLBuffer> b, size_t off = 0) { return AttnBuf{b, off}; }

void attn_index_score(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> q, id<MTLBuffer> keys, id<MTLBuffer> w,
                      id<MTLBuffer> score, size_t sstride, int pos0, int ratio, int n) {
    const AttnConfig &c = m->c;
    const int maxn = (pos0 + n) / ratio;
    if (maxn <= 0) return;
    // 16-key steps per threadgroup: enough threadgroups to fill the GPU (about 320), each reading q once
    const int steps = std::max(1, std::min(8, maxn / (16 * 320)));
    IdxArgs ia{(uint32_t)c.idx_heads, (uint32_t)c.idx_dim, pos0, ratio, (uint32_t)sstride,
               (float)(1.0 / sqrt((double)c.idx_dim) / sqrt((double)c.idx_heads)), (uint32_t)steps};
    // more rows than this (the prompt pass): 4 rows a threadgroup (the same scores)
    static const int r4_min = [] { const char *v = getenv("STBL_MAC_INDEX_SCORE4_ROWS"); return v && *v ? atoi(v) : 17; }();
    const bool r4 = r4_min > 0 && n >= r4_min;
    set_ps(m, e, r4 ? "k_index_score4" : "k_index_score");
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:keys offset:0 atIndex:1];
    [e setBuffer:w offset:0 atIndex:2];
    [e setBuffer:score offset:0 atIndex:3];
    [e setBytes:&ia length:sizeof ia atIndex:4];
    const uint32_t nr = (uint32_t)n;
    [e setBytes:&nr length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((maxn + 16 * steps - 1) / (16 * steps), r4 ? (n + 3) / 4 : n, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// The four top-k dispatches (attn.metal, "top-k") for rows j at positions pos0 + j: picks (mode 0) or keep flags (1).
static void topk(AttnModule *m, id<MTLComputeCommandEncoder> e, int mode, id<MTLBuffer> score, size_t sstride,
                 id<MTLBuffer> keep_in, id<MTLBuffer> keep_out, size_t kstride, bool use_mask, id<MTLBuffer> picks, size_t pstride,
                 int pos0, int ratio, int n) {
    const AttnConfig &c = m->c;
    const uint32_t k = mode ? (uint32_t)c.cand_blocks : (uint32_t)c.index_topk, block = (uint32_t)std::max(c.cand_block, 1);
    TkArgs ta{pos0, ratio, (uint32_t)sstride, k, (uint32_t)pstride, use_mask ? 1 : 0, block, (uint32_t)kstride,
              (uint32_t)c.cand_blocks, mode, (uint32_t)m->cstride};
    const int ns = (pos0 + n) / ratio, nmax = mode ? (ns + (int)block - 1) / (int)block : ns;
    if (nmax <= 0) return;
    if (nmax > (int)k) {
        set_ps(m, e, "k_tk_hist");
        [e setBuffer:score offset:0 atIndex:0];
        [e setBuffer:keep_in offset:0 atIndex:1];
        [e setBuffer:m->tk_hist offset:0 atIndex:2];
        [e setBytes:&ta length:sizeof ta atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((nmax + 4095) / 4096, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    set_ps(m, e, "k_tk_select");
    [e setBuffer:m->tk_hist offset:0 atIndex:0];
    [e setBuffer:m->tk_sel offset:0 atIndex:1];
    [e setBytes:&ta length:sizeof ta atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    const int chunks = (nmax + 1023) / 1024;
    if (chunks > 1) {
        set_ps(m, e, "k_tk_count");
        [e setBuffer:score offset:0 atIndex:0];
        [e setBuffer:keep_in offset:0 atIndex:1];
        [e setBuffer:m->tk_sel offset:0 atIndex:2];
        [e setBuffer:m->tk_cnt offset:0 atIndex:3];
        [e setBytes:&ta length:sizeof ta atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(chunks, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    set_ps(m, e, "k_tk_emit");
    [e setBuffer:score offset:0 atIndex:0];
    [e setBuffer:keep_in offset:0 atIndex:1];
    [e setBuffer:m->tk_sel offset:0 atIndex:2];
    [e setBuffer:m->tk_cnt offset:0 atIndex:3];
    [e setBuffer:(picks ? picks : m->picks) offset:0 atIndex:4];
    [e setBuffer:(keep_out ? keep_out : m->keep) offset:0 atIndex:5];
    [e setBytes:&ta length:sizeof ta atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(chunks, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void attn_cand_blocks(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> score, size_t sstride, id<MTLBuffer> keep,
                      size_t kstride, int pos0, int ratio, int n) {
    topk(m, e, 1, score, sstride, keep, keep, kstride, false, nil, 0, pos0, ratio, n);
}

void attn_index_topk(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> score, size_t sstride, id<MTLBuffer> keep,
                     size_t kstride, bool use_mask, id<MTLBuffer> picks, size_t pstride, int pos0, int ratio, int n) {
    topk(m, e, 0, score, sstride, keep, keep, kstride, use_mask, picks, pstride, pos0, ratio, n);
}

void attn_sparse(AttnModule *m, id<MTLComputeCommandEncoder> e, id<MTLBuffer> q, id<MTLBuffer> win, id<MTLBuffer> comp,
                 id<MTLBuffer> picks, const AttnTensor &sinks, id<MTLBuffer> out, int pos, int ratio, int n) {
    const AttnConfig &c = m->c;
    const int hd = c.head_dim, last = pos + n - 1;
    const int cnt = std::min(c.window, last + 1) + (ratio ? std::min(c.index_topk, (last + 1) / ratio) : 0);
    AttnArgs aa{(uint32_t)c.heads, (uint32_t)hd, (uint32_t)c.rope, pos, (uint32_t)c.window, (uint32_t)kRing, ratio,
                (uint32_t)c.index_topk, (uint32_t)c.index_topk, (uint32_t)m->lmax, (float)(1.0 / sqrt((double)hd))};
    // more rows than this (the prompt pass): 64 entries a threadgroup (the same scores; fewer threadgroups, which decode's
    // few rows would leave the GPU short of)
    static const int s64_min = [] { const char *v = getenv("STBL_MAC_ATTN_SCORES64_ROWS"); return v && *v ? atoi(v) : 17; }();
    const bool s64 = s64_min > 0 && n >= s64_min;
    set_ps(m, e, s64 ? "k_attn_scores64" : "k_attn_scores");
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:win offset:0 atIndex:1];
    [e setBuffer:comp offset:0 atIndex:2];
    [e setBuffer:picks offset:0 atIndex:3];
    [e setBuffer:m->asc offset:0 atIndex:4];
    [e setBytes:&aa length:sizeof aa atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(s64 ? (cnt + 63) / 64 : (cnt + 7) / 8, 1, n) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    set_ps(m, e, "k_attn_soft");
    [e setBuffer:m->asc offset:0 atIndex:0];
    [e setBuffer:sinks.buf offset:sinks.off atIndex:1];
    [e setBuffer:m->aden offset:0 atIndex:2];
    [e setBytes:&aa length:sizeof aa atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(c.heads / 4, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    set_ps(m, e, "k_attn_pv");
    [e setBuffer:m->asc offset:0 atIndex:0];
    [e setBuffer:win offset:0 atIndex:1];
    [e setBuffer:comp offset:0 atIndex:2];
    [e setBuffer:picks offset:0 atIndex:3];
    [e setBuffer:m->apart offset:0 atIndex:4];
    [e setBytes:&aa length:sizeof aa atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(hd / 64, (cnt + 63) / 64, n) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    set_ps(m, e, "k_attn_comb");
    [e setBuffer:m->apart offset:0 atIndex:0];
    [e setBuffer:m->aden offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBytes:&aa length:sizeof aa atIndex:3];
    [e setBuffer:(ratio ? m->rope_comp : m->rope_plain) offset:0 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(c.heads, n, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
}

// ---- one layer -------------------------------------------------------------------------------------------------------

void attn_encode(AttnModule *m, id<MTLComputeCommandEncoder> e, int il, int pos, int n, id<MTLBuffer> x, size_t x_off,
                 id<MTLBuffer> out, size_t out_off, id<MTLBuffer> xq_in, size_t xq_off) {
    const AttnConfig &c = m->c;
    AttnLayerState &l = m->L.at(il);
    const AttnLayerWeights &w = l.w;
    if (!l.set) throw std::runtime_error("attn: layer weights not set");
    if (n < 1 || n > c.max_rows || pos < 0 || pos + n > m->max_ctx) throw std::runtime_error("attn: rows or positions out of range");
    if (pos > l.next_pos) throw std::runtime_error("attn: positions skipped (" + std::to_string(pos) + " after " + std::to_string(l.next_pos) + ")");
    l.next_pos = pos + n;
    const int ratio = c.ratio[il], hd = c.head_dim;
    const size_t qd = (size_t)c.heads * hd;
    const bool kv_src = has(c.kv_source, il), idx_src = ratio && has(c.index_source, il);
    AttnLayerState &own = ratio ? m->L[m->owner[il]] : l;

    // q and the window KV (official Attention.forward, _window_kv)
    AttnBuf xq{xq_in, xq_off};  // act_quant(x): the caller's (block's fp8_input) or here
    if (!xq_in) {
        attn_act_quant_fp8(m, e, B(x, x_off), B(m->xq), n * c.hidden);
        xq = B(m->xq);
    }
    // qa and kvs in one buffer, rows of q_rank floats each (gemv_multi's one output stride)
    attn_linear2(m, e, w.wq_a, w.wq_a_s, c.q_rank, w.wkv, w.wkv_s, hd, c.hidden, xq, c.hidden, B(m->qkv), c.q_rank,
                 B(m->qkv, m->kv_off), c.q_rank, n, true);
    attn_rms_norm(m, e, m->qkv, m->qr, w.q_norm, c.q_rank, n, pos, 0, m->qrq);  // qr, and its FP8 copy for wq_b
    attn_rope_quant(m, e, m->qkv, ratio, 1, hd, pos, 0, 0, QM_FP8, ST_RING, l.win, 0, hd, n, &w.kv_norm, false, m->kv_off,
                    c.q_rank);
    attn_linear(m, e, w.wq_b, w.wq_b_s, (int)qd, c.q_rank, 1, B(m->qrq), c.q_rank, B(m->q), qd, n, true);
    attn_rope_quant(m, e, m->q, ratio, c.heads, hd, pos, 0, 0, QM_NONE, ST_INPLACE, nil, 0, 0, n, nullptr, false);

    if (ratio) {
        if (kv_src && !(m->skip_writes & 1)) {  // Compressor: the latent of every completed group, before RoPE, in lat; RoPE + FP4 into the cache
            if (ratio > 1)
                attn_linear2(m, e, w.c_wkv, AttnTensor{}, hd, w.c_wgate, AttnTensor{}, hd, c.hidden, B(x, x_off), c.hidden,
                             B(m->ckg), hd, B(m->ckg, m->cg_off), hd, n, false);
            else
                attn_linear(m, e, w.c_wkv, AttnTensor{}, hd, c.hidden, 1, B(x, x_off), c.hidden, B(m->ckg), hd, n, true);
            CompArgs ca{(uint32_t)hd, pos, ratio, (uint32_t)kRing, c.eps, w.c_norm.dt == ATTN_BF16 ? 1 : 0, (uint32_t)c.rope};
            set_ps(m, e, "k_comp_finish");
            [e setBuffer:m->ckg offset:0 atIndex:0];
            [e setBuffer:m->ckg offset:m->cg_off atIndex:1];
            [e setBuffer:(l.skv ? l.skv : m->ckg) offset:0 atIndex:2];
            [e setBuffer:(l.ssc ? l.ssc : m->ckg) offset:0 atIndex:3];
            [e setBuffer:m->lat offset:0 atIndex:4];
            [e setBuffer:l.comp offset:0 atIndex:5];
            [e setBuffer:w.c_norm.buf offset:w.c_norm.off atIndex:6];
            [e setBuffer:m->rope_comp offset:0 atIndex:7];
            [e setBytes:&ca length:sizeof ca atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
            if (idx_src) {  // Indexer: index keys from the latent before its RoPE
                attn_linear(m, e, w.i_wk, AttnTensor{}, c.idx_dim, hd, 1, B(m->lat), hd, B(m->ik), c.idx_dim, n, true);
                attn_rope_quant(m, e, m->ik, ratio, 1, c.idx_dim, pos, 1 - ratio, 0, QM_FP4_32, ST_COMP, l.idxk, ratio, c.idx_dim, n,
                                &w.i_k_norm, false);
            }
        }
        if (idx_src) {  // Indexer: this layer's scores over the owner's keys, candidate blocks, top-k picks
            const int iqd = c.idx_heads * c.idx_dim;
            attn_linear(m, e, w.i_wq_b, w.i_wq_b_s, iqd, c.q_rank, 1, B(m->qrq), c.q_rank, B(m->iq), iqd, n, true);
            attn_rope_quant(m, e, m->iq, ratio, c.idx_heads, c.idx_dim, pos, 0, 0, QM_FP4_32, ST_INPLACE, nil, 0, 0, n, nullptr, false);
            attn_linear(m, e, w.i_proj, AttnTensor{}, c.idx_heads, c.hidden, 1, B(x, x_off), c.hidden, B(m->iw), c.idx_heads, n, true);
            if ((pos + n) / ratio > 0) {
                attn_index_score(m, e, m->iq, own.idxk, m->iw, m->iscore, m->sstride, pos, ratio, n);
                if (il == c.cand_layer && !(m->skip_writes & 2)) attn_cand_blocks(m, e, m->iscore, m->sstride, m->keep, m->kstride, pos, ratio, n);
                attn_index_topk(m, e, m->iscore, m->sstride, m->keep, m->kstride, c.cand_layer >= 0 && il > c.cand_layer,
                                m->picks, c.index_topk, pos, ratio, n);
            }
        }
    }

    // sparse attention over the window and the picked compressed rows (official sparse_attn), then o's RoPE removed
    // and FP8 per 32
    attn_sparse(m, e, m->q, l.win, ratio ? own.comp : l.win, m->picks, w.sinks, m->o, pos, ratio, n);

    // output: grouped wo_a (block-diagonal einsum), FP8, wo_b
    const int lo = c.o_groups * c.o_rank;
    attn_linear(m, e, w.wo_a, w.wo_a_s, lo, (int)qd / c.o_groups, c.o_groups, B(m->o), qd, B(m->low), lo, n, true);
    attn_act_quant_fp8(m, e, B(m->low), B(m->lowq), n * lo);
    attn_linear(m, e, w.wo_b, w.wo_b_s, c.hidden, lo, 1, B(m->lowq), lo, B(out, out_off), c.hidden, n, true);
}
