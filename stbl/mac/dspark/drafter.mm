// The DSpark drafter on Metal: load (checkpoint or synthetic), the window flush, the blocks, the draft head and the draft
// round. See dspark.h and docs/mac/dspark.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "drafter.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
#include <stdexcept>
#include <thread>

#include "formats.h"
#include "linear/linear.h"
#include "st_reader.h"

#ifndef DSPARK_METAL_SRC
#define DSPARK_METAL_SRC "stbl/mac/dspark/dspark.metal"
#endif

namespace stbl::mac::dspark {

namespace {

using clk = std::chrono::steady_clock;
double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

// Linear weights as stored: FP8 E4M3 [R][K] with UE8M0 scales [ceil(R/32)][K/32], or BF16 [R][K].
struct Lin {
    id<MTLBuffer> w = nil, s = nil;
    int R = 0, K = 0, type = 0;  // 1 BF16, 2 FP8
};

struct Block {
    id<MTLBuffer> hc_fn[2], hc_scale[2], hc_base[2], norm[2];
    id<MTLBuffer> sinks, q_norm, kv_norm, gate_bias;
    Lin wq_a, wq_b, wkv, wo_a, wo_b, gate, sh1, sh3, sh2;
    id<MTLBuffer> experts;  // [experts][slot]
    id<MTLBuffer> win;      // [window][head_dim]
};

// one expert slot as linear's routed kernels read it (linear::expert_layout, the expert store's slot): the codes of w1,
// w2, w3, a 16 KiB gap, then their scales; the slot's stride is the store's (18,825,216 bytes)
struct SlotLayout {
    uint64_t w1, w1s, w3, w3s, w2, w2s, bytes;
    explicit SlotLayout(const Config &c) {
        const linear::ExpertLayout l = linear::ExpertLayout::store();
        if (c.dim != l.dim || c.inter != l.inter) throw std::runtime_error("dspark: the expert slot is for 5120 x 2304");
        w1 = l.w1, w2 = l.w2, w3 = l.w3, w1s = l.s1, w2s = l.s2, w3s = l.s3, bytes = l.slot;
    }
};

struct GemvArgs {
    uint32_t R, K, n, xs, ys, grp, round_out, pad;
};
constexpr size_t kGroupInts = 1 + (size_t)8 * 8 * 10;  // a block's expert groups: the count, then 10 ints a group (dspark.metal)
struct ExpArgs {
    uint64_t slot, w1, w1s, w3, w3s, w2, w2s;
    uint32_t dim, inter, K, P;
    float limit, pad0;
};
struct RopeArgs {
    uint32_t xs, heads, width, rope, inverse, n;
};
struct HcArgs {
    uint32_t hc, dim, iters, n;
    float norm_eps, hc_eps, pad0, pad1;
};
struct MeanArgs {
    uint32_t hc, dim, t, T, row0, n, rows, pad;
};
struct ScreenArgs {
    uint32_t rows, k, nparts, pad;
    float c, pad0, pad1, pad2;
};
struct AttnArgs {
    uint32_t heads, d, nwin, n;
    float scale, pad0, pad1, pad2;
};

// splitmix64
inline uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
struct Rng {
    uint64_t s;
    uint64_t next() { return s = mix64(s); }
    float uni() { return (next() >> 40) * (1.0f / 16777216.0f); }
    float normal() { return (uni() + uni() + uni() + uni() - 2.0f) * 1.7320508f; }
};

template <class F>
void parallel_for(size_t n, F f) {
    const unsigned T = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; t++)
        th.emplace_back([&, t] {
            for (size_t i = t; i < n; i += T) f(i);
        });
    for (auto &x : th) x.join();
}

}  // namespace

struct Drafter::Impl {
    Config c;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> ps;
    size_t resident = 0;
    // the linear module's kernels for every weight-heavy product (DSPARK_OWN=1: this module's own, for comparison)
    linear::Linear lin;
    bool own = false;
    // DSPARK_STREAM=1: the routed experts come from `server` (the engine's expert store); a block's routing then ends the
    // command buffer (cur_cb, run_blocks's), the host serves the ids, and a new one continues
    bool stream = false;
    ExpertServer *server = nullptr;
    id<MTLCommandBuffer> __strong *cur_cb = nullptr;
    std::vector<id<MTLBuffer>> sslot_b;  // each block's slots in the server's pool [kMaxPos][topk]
    std::vector<id<MTLBuffer>> rids_b, rwts_b;  // each block's routing (linear's routed reads them from offset 0)

    std::vector<Block> B;
    Lin main_proj, head8;
    id<MTLBuffer> main_norm, norm_last, mk_embed, mk_head, embed;
    size_t embed_off = 0;  // bytes (a shared table's place in its buffer)
    Drafter::EmbedRows embed_rows;  // no table: each call's rows from the engine (set_embed_rows)
    bool rows_mode = false;
    id<MTLBuffer> eidx;  // 0 .. 63: the staged rows' indices
    bool embed_shared = false;
    std::vector<float> conf_w;
    std::unique_ptr<SlotLayout> slot;

    // activations (shared storage), [kMaxPos] rows
    id<MTLBuffer> h, res, t0, xn, xq, sub, pre_mix, pre_alt, post, comb, part;
    id<MTLBuffer> qa, qr, kvt, kvs, qq, o, low;
    id<MTLBuffer> scores, rids, rwts, groups, ones, shscr, xqm, gsh, ush, midsh, mid, eo, shout;
    id<MTLBuffer> logits, mkcache, emb, top2, pick, toks, cs, cs_f, slots_f, mh, mx, ctxs, biases;
    int ctx = 0;

    // positions: pos (the target's), ds_pos (windows written below it), the last forward's first position and rows.
    // The target features are a ring of ring_rows rows by position (p % ring_rows): the window's positions and a forward's,
    // so that forwards with no draft between them (a prefill in forwards of 8) leave their rows for the next flush.
    int pos = 0, ds_pos = 0, batch_pos0 = 0, batch_n = 0, ring_rows = 0;
    DraftCalib cal;
    RuleState rule{cal};
    RuleSwitches sw;
    RoundEnd rend;
    DraftTiming tm;
    int last_n = 0;

    // the Markov bias cache (STBL_DS_MK_CACHE=1, the CUDA recipe's default): the bias of the last rank / 2 context tokens
    int mk_cap = 0;
    std::vector<int> mk_slot, mk_tok;
    std::vector<uint64_t> mk_used;
    uint64_t mk_clock = 0, mk_hits = 0, mk_misses = 0;

    // ---- setup -----------------------------------------------------------------------------------------
    // metal: the kernels' source text (the engine's embedded copy), or empty: the file (DSPARK_METAL, else the build's path)
    void init_metal(id<MTLDevice> d, id<MTLCommandQueue> qq0, const std::string &metal) {
        dev = d ? d : MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("dspark: no Metal device");
        q = qq0 ? qq0 : [dev newCommandQueue];
        const char *src_path = getenv("DSPARK_METAL");
        const std::string src = !metal.empty() ? metal : read_file(src_path && src_path[0] ? src_path : DSPARK_METAL_SRC);
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (!lib) throw std::runtime_error(std::string("dspark: kernels: ") + [[err localizedDescription] UTF8String]);
        if (const char *v = getenv("DSPARK_RS"); v && v[0]) rs_fp8 = std::max(1, std::min(16, atoi(v)));
        if (const char *v = getenv("DSPARK_OWN"); v && v[0]) own = atoi(v) != 0;
        if (const char *v = getenv("DSPARK_HEAD_CFG"); v && v[0])
            sscanf(v, "%d,%d,%d,%d", &head_cfg.g, &head_cfg.rs, &head_cfg.nsg, &head_cfg.mma);
        std::string le;
        if (!lin.init(dev, &le) || !lin.prepare(&le)) throw std::runtime_error("dspark: linear: " + le);
        if (const char *v = getenv("DSPARK_RS16"); v && v[0]) rs_bf16 = std::max(1, std::min(16, atoi(v)));
        for (const char *k : {"gemv_fp8", "gemv_bf16", "expert_gate_up", "expert_down", "route_topk", "moe_sum", "swiglu", "act_quant",
                              "rms_norm", "rope", "hc_dot", "hc_split", "hc_pre", "hc_post", "embed", "hc_mean", "scatter_rows", "attn",
                              "argmax2", "markov_ctx", "quant_mx4", "ds_bound", "row_norm", "ds_lo", "ds_select", "ds_rows", "ds_reduce"}) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:k]];
            if (!f) throw std::runtime_error(std::string("dspark: no kernel ") + k);
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!p) throw std::runtime_error(std::string("dspark: pipeline ") + k);
            ps[k] = p;
        }
    }
    id<MTLBuffer> buf(size_t bytes, bool weights = true) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("dspark: cannot allocate " + std::to_string(bytes) + " bytes");
        if (weights) resident += bytes;
        return b;
    }
    id<MTLBuffer> fbuf(size_t n) { return buf(n * 4, false); }
    void alloc_state() {
        const size_t M = kMaxPos, D = c.dim, H = (size_t)c.hc * D, qd = (size_t)c.heads * c.head_dim;
        h = fbuf(M * H), res = fbuf(M * H), t0 = fbuf(M * D), xn = fbuf(M * D), xq = fbuf(M * std::max<size_t>(qd, (size_t)c.T() * D));
        sub = fbuf(M * D), pre_mix = fbuf(M * c.hc), pre_alt = fbuf(M * c.hc), post = fbuf(M * c.hc), comb = fbuf(M * c.hc * c.hc);
        part = fbuf(M * 32 * 16);
        qa = fbuf(M * c.q_rank), qr = fbuf(M * c.q_rank), kvt = fbuf(M * c.head_dim), kvs = fbuf(M * c.head_dim), qq = fbuf(M * qd);
        o = fbuf(M * qd), low = fbuf(M * c.o_groups * c.o_rank);
        scores = fbuf((size_t)c.blocks * M * c.experts), rids = fbuf((size_t)c.blocks * M * c.topk), rwts = fbuf((size_t)c.blocks * M * c.topk);
        ones = fbuf(M * c.topk), shscr = fbuf(M * 2 * c.inter);
        for (size_t i = 0; i < M * c.topk; i++) ((int *)[ones contents])[i] = 1;
        for (int b = 0; b < c.blocks; b++) rids_b.push_back(fbuf(M * c.topk)), rwts_b.push_back(fbuf(M * c.topk)), sslot_b.push_back(fbuf(M * c.topk));
        groups = fbuf((size_t)c.blocks * kGroupInts), xqm = fbuf(M * D), gsh = fbuf(M * c.inter), ush = fbuf(M * c.inter), midsh = fbuf(M * c.inter);
        mid = fbuf(M * c.topk * c.inter), eo = fbuf(M * c.topk * D), shout = fbuf(M * D);
        logits = fbuf(M * (size_t)c.vocab), emb = fbuf(c.rank), top2 = fbuf(M * 2), pick = fbuf(M), toks = fbuf(M), cs = fbuf(M * c.rope);
        cs_f = fbuf((size_t)c.window * c.rope), slots_f = fbuf(c.window), ctxs = fbuf(M * c.rank), biases = fbuf(M * (size_t)c.vocab);
        ring_rows = c.window + kMaxPos;
        mh = fbuf((size_t)ring_rows * c.T() * D), mx = fbuf(M * D);
        mk_cap = std::max(1, c.rank / 2);
        mkcache = buf((size_t)mk_cap * c.vocab * 4);
        mk_slot.assign(c.vocab, -1), mk_tok.assign(mk_cap, -1), mk_used.assign(mk_cap, 0);
        for (Block &b : B) {
            b.win = buf((size_t)c.window * c.head_dim * 4);
            memset([b.win contents], 0, (size_t)c.window * c.head_dim * 4);
        }
    }

    // ---- encoding helpers ---------------------------------------------------------------------------------
    id<MTLComputePipelineState> P(const char *k) { return ps.at(k); }
    int rs_fp8 = 4, rs_bf16 = 8;  // rows a simdgroup (DSPARK_RS / DSPARK_RS16 to try others)
    // gemv_fp8_np / gemv_bf16_np for np positions and rs rows a simdgroup, made at first use
    id<MTLComputePipelineState> PN(const char *k, int np, int rs) {
        const std::string key = std::string(k) + "#" + std::to_string(np) + "#" + std::to_string(rs);
        auto it = ps.find(key);
        if (it != ps.end()) return it->second;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        uint32_t a = (uint32_t)np, b = (uint32_t)rs;
        [cv setConstantValue:&a type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&b type:MTLDataTypeUInt atIndex:1];
        NSError *err = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:k] constantValues:cv error:&err];
        if (!f) throw std::runtime_error(std::string("dspark: no kernel ") + k);
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) throw std::runtime_error(std::string("dspark: pipeline ") + key);
        return ps[key] = p;
    }
    static void grid_tg(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, MTLSize tgs, NSUInteger threads) {
        [e setComputePipelineState:p];
        [e dispatchThreadgroups:tgs threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    static void grid_th(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, MTLSize n, NSUInteger tg = 256) {
        [e setComputePipelineState:p];
        [e dispatchThreads:n threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg, n.width), 1, 1)];
    }
    void act_quant(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo, uint32_t count) {
        [e setBuffer:x offset:xo * 4 atIndex:0];
        [e setBuffer:y offset:yo * 4 atIndex:1];
        [e setBytes:&count length:4 atIndex:2];
        [e setComputePipelineState:P("act_quant")];
        [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // y[j][r] (stride ys) = W x[j] (stride xs): the raw product (x already FP8-quantized for an FP8 weight)
    void gemv(id<MTLComputeCommandEncoder> e, const Lin &L, id<MTLBuffer> x, size_t xo, uint32_t xs, id<MTLBuffer> y, size_t yo, uint32_t ys,
              int n, bool round_out, uint32_t grp = 0) {
        if (!own) {
            linear::Matrix m;
            m.fmt = L.type == 2 ? linear::Fmt::FP8 : linear::Fmt::BF16;
            m.w = {L.w, 0}, m.s = {L.s, 0}, m.rows = L.R, m.k = L.K;
            if (grp) lin.gemv_grouped(e, m, (int)grp, L.K, {x, xo * 4}, (int)xs, {y, yo * 4}, (int)ys, n, round_out);
            else lin.gemv(e, m, {x, xo * 4}, (int)xs, {y, yo * 4}, (int)ys, n, round_out);
            return;
        }
        GemvArgs a{(uint32_t)L.R, (uint32_t)L.K, (uint32_t)n, xs, ys, grp, round_out ? 1u : 0u, 0};
        if (grp) a.K = (uint32_t)L.K;  // a group's columns: the weight's own (K) of the input row's grp-th part
        [e setBuffer:L.w offset:0 atIndex:0];
        [e setBuffer:x offset:xo * 4 atIndex:2];
        [e setBuffer:y offset:yo * 4 atIndex:3];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        if (L.type == 2) {
            [e setBuffer:L.s offset:0 atIndex:1];
            // rows a simdgroup: rs_fp8, fewer for a short matrix so that it still spreads over the GPU (128 threadgroups)
            int rs = grp && grp % rs_fp8 ? 1 : rs_fp8;
            while (rs > 1 && L.R / (8 * rs) < 128) rs /= 2;
            grid_tg(e, PN("gemv_fp8_np", n, rs), MTLSizeMake((L.R + 8 * rs - 1) / (8 * rs), 1, 1), 256);
        } else {
            grid_tg(e, PN("gemv_bf16_np", n, rs_bf16), MTLSizeMake((L.R + 8 * rs_bf16 - 1) / (8 * rs_bf16), 1, 1), 256);
        }
    }
    // The official linear(): FP8 weights take their input quantized to FP8 per 32 (power-of-two scales), the output BF16.
    // Every weight-heavy projection of the drafter goes through here (the `linear` module's kernels can replace it).
    void linear(id<MTLComputeCommandEncoder> e, const Lin &L, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo, int n, bool round_out = true) {
        const linear::Linear::FastScope fast;  // drafts change only the speed (linear.h)
        if (L.type == 2) {
            act_quant(e, x, xo, xq, 0, (uint32_t)(n * L.K));
            gemv(e, L, xq, 0, L.K, y, yo, L.R, n, round_out);
        } else {
            gemv(e, L, x, xo, L.K, y, yo, L.R, n, round_out);
        }
    }
    void rms(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, size_t xo, id<MTLBuffer> w, id<MTLBuffer> out, size_t oo, int rows, uint32_t dim) {
        [e setBuffer:x offset:xo * 4 atIndex:0];
        [e setBuffer:w offset:0 atIndex:1];
        [e setBuffer:out offset:oo * 4 atIndex:2];
        [e setBytes:&dim length:4 atIndex:3];
        [e setBytes:&c.eps length:4 atIndex:4];
        grid_tg(e, P("rms_norm"), MTLSizeMake(rows, 1, 1), 256);
    }
    void rope(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, uint32_t xs, uint32_t heads, int n, bool inverse, id<MTLBuffer> tab,
              int row0 = 0) {
        RopeArgs a{xs, heads, (uint32_t)c.head_dim, (uint32_t)c.rope, inverse ? 1u : 0u, (uint32_t)n};
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:tab offset:(size_t)row0 * c.rope * 4 atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        grid_th(e, P("rope"), MTLSizeMake(heads * c.rope / 2, n, 1));
    }
    // cos / sin of positions p0 .. p0 + n - 1 into cs: precompute_freqs_cis(64, base theta, no YaRN) in float32 as torch makes it
    void rope_table(id<MTLBuffer> tab, int p0, int n) {
        float *t = (float *)[tab contents];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < c.rope / 2; i++) {
                const float f = 1.0f / powf((float)c.rope_theta, (float)(2 * i) / (float)c.rope);
                const float ang = (float)(p0 + j) * f;
                t[j * c.rope + 2 * i] = (float)cos((double)ang), t[j * c.rope + 2 * i + 1] = (float)sin((double)ang);
            }
    }
    void hc_mixes(id<MTLComputeCommandEncoder> e, const Block &b, int site, id<MTLBuffer> pre, int n) {
        const uint32_t N = (uint32_t)c.hc * c.dim, mix = (uint32_t)(2 + c.hc) * c.hc;
        const uint32_t a4[4] = {N, mix, (uint32_t)n, 0};
        [e setBuffer:h offset:0 atIndex:0];
        [e setBuffer:b.hc_fn[site] offset:0 atIndex:1];
        [e setBuffer:part offset:0 atIndex:2];
        [e setBytes:a4 length:16 atIndex:3];
        grid_tg(e, P("hc_dot"), MTLSizeMake(mix + 1, 16, 1), 256);
        HcArgs ha{(uint32_t)c.hc, (uint32_t)c.dim, (uint32_t)c.sinkhorn, (uint32_t)n, c.eps, c.hc_eps, 0, 0};
        [e setBuffer:part offset:0 atIndex:0];
        [e setBuffer:b.hc_scale[site] offset:0 atIndex:1];
        [e setBuffer:b.hc_base[site] offset:0 atIndex:2];
        [e setBuffer:pre offset:0 atIndex:3];
        [e setBuffer:post offset:0 atIndex:4];
        [e setBuffer:comb offset:0 atIndex:5];
        [e setBytes:&ha length:sizeof(ha) atIndex:6];
        grid_tg(e, P("hc_split"), MTLSizeMake(n, 1, 1), 32);
    }
    void hc_pre(id<MTLComputeCommandEncoder> e, id<MTLBuffer> pre, int n) {
        const uint32_t a2[2] = {(uint32_t)c.hc, (uint32_t)c.dim};
        [e setBuffer:h offset:0 atIndex:0];
        [e setBuffer:pre offset:0 atIndex:1];
        [e setBuffer:t0 offset:0 atIndex:2];
        [e setBytes:a2 length:8 atIndex:3];
        grid_th(e, P("hc_pre"), MTLSizeMake(c.dim, n, 1));
    }
    void hc_post(id<MTLComputeCommandEncoder> e, int n) {  // res = post sub + comb^T h; then h <-> res
        const uint32_t a2[2] = {(uint32_t)c.hc, (uint32_t)c.dim};
        [e setBuffer:sub offset:0 atIndex:0];
        [e setBuffer:h offset:0 atIndex:1];
        [e setBuffer:post offset:0 atIndex:2];
        [e setBuffer:comb offset:0 atIndex:3];
        [e setBuffer:res offset:0 atIndex:4];
        [e setBytes:a2 length:8 atIndex:5];
        grid_th(e, P("hc_post"), MTLSizeMake(c.hc * c.dim, n, 1));
        std::swap(h, res);
    }

    // DSpark attention of the block's n rows at positions r0 .. r0 + n - 1 over the window's nwin slots: x = xn -> sub
    void attention(id<MTLComputeCommandEncoder> e, Block &b, int n, int nwin) {
        const size_t qd = (size_t)c.heads * c.head_dim;
        linear(e, b.wq_a, xn, 0, qa, 0, n);
        rms(e, qa, 0, b.q_norm, qr, 0, n, c.q_rank);
        linear(e, b.wkv, xn, 0, kvt, 0, n);
        rms(e, kvt, 0, b.kv_norm, kvs, 0, n, c.head_dim);
        rope(e, kvs, c.head_dim, 1, n, false, cs);
        act_quant(e, kvs, 0, kvs, 0, (uint32_t)(n * c.head_dim));
        linear(e, b.wq_b, qr, 0, qq, 0, n);
        rope(e, qq, (uint32_t)qd, c.heads, n, false, cs);
        AttnArgs a{(uint32_t)c.heads, (uint32_t)c.head_dim, (uint32_t)nwin, (uint32_t)n, (float)(1.0 / sqrt((double)c.head_dim)), 0, 0, 0};
        [e setBuffer:qq offset:0 atIndex:0];
        [e setBuffer:b.win offset:0 atIndex:1];
        [e setBuffer:kvs offset:0 atIndex:2];
        [e setBuffer:b.sinks offset:0 atIndex:3];
        [e setBuffer:o offset:0 atIndex:4];
        [e setBytes:&a length:sizeof(a) atIndex:5];
        grid_tg(e, P("attn"), MTLSizeMake(c.heads / 8, n, 1), 256);
        rope(e, o, (uint32_t)qd, c.heads, n, true, cs);
        act_quant(e, o, 0, o, 0, (uint32_t)(n * qd));
        // wo_a: block-diagonal over the o_groups (each group's o_rank rows read its heads' part of o)
        gemv(e, b.wo_a, o, 0, (uint32_t)qd, low, 0, (uint32_t)(c.o_groups * c.o_rank), n, true, (uint32_t)c.o_rank);
        linear(e, b.wo_b, low, 0, sub, 0, n);
    }
    // DSpark MoE: 128 experts top 3 and the shared expert, x = xn -> sub
    void moe(__strong id<MTLComputeCommandEncoder> &e, Block &b, int n) {
        const linear::Linear::FastScope fast;  // drafts change only the speed (linear.h)
        const size_t ro = (size_t)(&b - B.data()) * kMaxPos * c.topk * 4;  // each block's routing kept apart (tests read it)
        const size_t so = (size_t)(&b - B.data()) * kMaxPos * c.experts;
        gemv(e, b.gate, xn, 0, c.dim, scores, so, c.experts, n, false);
        const uint32_t a4[4] = {(uint32_t)c.experts, (uint32_t)c.topk, (uint32_t)n, 0};
        [e setBuffer:scores offset:so * 4 atIndex:0];
        [e setBuffer:b.gate_bias offset:0 atIndex:1];
        const int bi = (int)(&b - B.data());
        [e setBuffer:rids_b[bi] offset:0 atIndex:2];
        [e setBuffer:rwts_b[bi] offset:0 atIndex:3];
        [e setBytes:a4 length:16 atIndex:4];
        [e setBytes:&c.route_scale length:4 atIndex:5];
        const size_t go = (size_t)(&b - B.data()) * kGroupInts * 4;
        [e setBuffer:groups offset:go atIndex:6];
        grid_tg(e, P("route_topk"), MTLSizeMake(1, 1, 1), 32);
        (void)ro;
        if (!own) {
            // linear's routed experts on the resident slots (slot = expert id; all hits): each distinct expert read once,
            // gate + up + SwiGLU + weight + FP8 quant, then down, row j * topk + k of eo
            if (stream) {  // the routing on the host: end this command buffer, serve the ids, continue in a new one
                if (!server || !cur_cb) throw std::runtime_error("dspark: streamed experts without a server or a command buffer");
                [e endEncoding];
                [*cur_cb commit];
                [*cur_cb waitUntilCompleted];
                if ([*cur_cb status] == MTLCommandBufferStatusError) throw std::runtime_error("dspark: a block's command buffer failed");
                server->serve(bi, (const int *)[rids_b[bi] contents], n, c.topk, (int *)[sslot_b[bi] contents]);
                *cur_cb = [q commandBuffer];
                e = [*cur_cb computeCommandEncoder];
                linear::routed_encode(e, c.dim, c.inter, c.swiglu_limit, c.topk, server->pool(), server->stride(), c.topk, xn, eo, n,
                                      rwts_b[bi], ones, sslot_b[bi], 0);
            } else {
                linear::routed_encode(e, c.dim, c.inter, c.swiglu_limit, c.topk, b.experts, slot->bytes, c.topk, xn, eo, n, rwts_b[bi],
                                      ones, rids_b[bi], 0);
            }
            // the shared expert: gate + up + SwiGLU + FP8 quant on the quantized input, then down
            act_quant(e, xn, 0, xq, 0, (uint32_t)(n * c.dim));
            act_quant(e, xn, 0, xqm, 0, (uint32_t)(n * c.dim));  // (kept for the tests: the experts' input)
            auto mat = [](const Lin &L) {
                linear::Matrix m;
                m.fmt = linear::Fmt::FP8, m.w = {L.w, 0}, m.s = {L.s, 0}, m.rows = L.R, m.k = L.K;
                return m;
            };
            lin.shared_gate_up(e, mat(b.sh1), mat(b.sh3), {xq, 0}, c.dim, {midsh, 0}, c.inter, n, c.swiglu_limit, {}, {}, {shscr, 0});
            gemv(e, b.sh2, midsh, 0, c.inter, shout, 0, c.dim, n, true);
        } else {
        act_quant(e, xn, 0, xqm, 0, (uint32_t)(n * c.dim));
        const uint32_t P_ = (uint32_t)(n * c.topk);
        ExpArgs ea{slot->bytes, slot->w1, slot->w1s, slot->w3, slot->w3s, slot->w2, slot->w2s, (uint32_t)c.dim, (uint32_t)c.inter,
                   (uint32_t)c.topk, P_, c.swiglu_limit, 0};
        [e setBuffer:b.experts offset:0 atIndex:0];
        [e setBuffer:groups offset:go atIndex:1];
        [e setBuffer:rwts_b[bi] offset:0 atIndex:2];
        [e setBuffer:xqm offset:0 atIndex:3];
        [e setBuffer:mid offset:0 atIndex:4];
        [e setBytes:&ea length:sizeof(ea) atIndex:5];
        grid_tg(e, P("expert_gate_up"), MTLSizeMake((c.inter + 7) / 8, P_, 1), 256);
        act_quant(e, mid, 0, mid, 0, P_ * c.inter);  // (rebinds slots 0 .. 2)
        [e setBuffer:b.experts offset:0 atIndex:0];
        [e setBuffer:groups offset:go atIndex:1];
        [e setBytes:&ea length:sizeof(ea) atIndex:5];
        [e setBuffer:mid offset:0 atIndex:3];
        [e setBuffer:eo offset:0 atIndex:4];
        grid_tg(e, P("expert_down"), MTLSizeMake((c.dim + 7) / 8, P_, 1), 256);
        // the shared expert
        linear(e, b.sh1, xn, 0, gsh, 0, n);
        linear(e, b.sh3, xn, 0, ush, 0, n);
        const uint32_t cnt = (uint32_t)(n * c.inter);
        [e setBuffer:gsh offset:0 atIndex:0];
        [e setBuffer:ush offset:0 atIndex:1];
        [e setBuffer:midsh offset:0 atIndex:2];
        [e setBytes:&c.swiglu_limit length:4 atIndex:3];
        [e setBytes:&cnt length:4 atIndex:4];
        grid_th(e, P("swiglu"), MTLSizeMake(cnt, 1, 1));
        linear(e, b.sh2, midsh, 0, shout, 0, n);
        }
        const uint32_t s4[4] = {(uint32_t)c.dim, (uint32_t)c.topk, 0, 0};
        [e setBuffer:eo offset:0 atIndex:0];
        [e setBuffer:shout offset:0 atIndex:1];
        [e setBuffer:sub offset:0 atIndex:2];
        [e setBytes:s4 length:16 atIndex:3];
        grid_th(e, P("moe_sum"), MTLSizeMake(c.dim, n, 1));
    }

    // The windows of positions ds_pos .. pos - 1 from their feature rows (ring rows by position), up to 8 at a time and
    // never across the ring's end, each chunk with its own rope rows and ring slots (cs_f, slots_f), so that one command
    // buffer takes them all.
    int flush(id<MTLComputeCommandEncoder> e) {
        ds_pos = std::max(ds_pos, pos - c.window);  // older positions are out of every window
        if (ds_pos >= pos) return 0;
        const int total = pos - ds_pos;
        const size_t D = c.dim, TD = (size_t)c.T() * D;
        rope_table(cs_f, ds_pos, total);
        int *sl = (int *)[slots_f contents];
        for (int j = 0; j < total; j++) sl[j] = (ds_pos + j) % c.window;
        for (int a = 0; a < total;) {
            const int p0 = ds_pos + a, row = p0 % ring_rows, cnt = std::min({kMaxPos, total - a, ring_rows - row});
            // main_x = main_norm(main_proj(cat of the target layers' means))
            act_quant(e, mh, row * TD, xq, 0, (uint32_t)(cnt * TD));
            gemv(e, main_proj, xq, 0, (uint32_t)TD, mx, 0, (uint32_t)D, cnt, true);
            rms(e, mx, 0, main_norm, mx, 0, cnt, c.dim);  // in place: a row's threadgroup reads all of it before writing
            for (Block &b : B) {
                linear(e, b.wkv, mx, 0, kvt, 0, cnt);
                rms(e, kvt, 0, b.kv_norm, kvs, 0, cnt, c.head_dim);
                rope(e, kvs, c.head_dim, 1, cnt, false, cs_f, a);
                act_quant(e, kvs, 0, kvs, 0, (uint32_t)(cnt * c.head_dim));
                const uint32_t w = (uint32_t)c.head_dim;
                [e setBuffer:kvs offset:0 atIndex:0];
                [e setBuffer:b.win offset:0 atIndex:1];
                [e setBuffer:slots_f offset:(size_t)a * 4 atIndex:2];
                [e setBytes:&w length:4 atIndex:3];
                grid_th(e, P("scatter_rows"), MTLSizeMake(w, cnt, 1));
            }
            a += cnt;
        }
        ds_pos = pos;
        return total;
    }

    // the blocks of the n-position draft block after `token`, head input in xn, features in t0
    void blocks(__strong id<MTLComputeCommandEncoder> &e, int token, int n, int shift) {
        const int i = pos - 1, r0 = i + 1 + shift, nwin = std::min(c.window, i + 1);
        int *tk = (int *)[toks contents];
        for (int j = 0; j < n; j++) tk[j] = j == 0 ? token : c.noise;
        float *pm = (float *)[pre_mix contents];
        for (int j = 0; j < n; j++)
            for (int k = 0; k < c.hc; k++) pm[j * c.hc + k] = k == 0 ? 1.f : 0.f;
        rope_table(cs, r0, n);
        const uint32_t a2[2] = {(uint32_t)c.hc, (uint32_t)c.dim};
        if (rows_mode) {
            if (!embed_rows) throw std::runtime_error("dspark: no embedding rows (set_embed_rows)");
            size_t off = 0;
            id<MTLBuffer> rb = embed_rows(tk, n, &off);
            [e setBuffer:rb offset:off atIndex:0];
            [e setBuffer:eidx offset:0 atIndex:1];
        } else {
            [e setBuffer:embed offset:embed_off atIndex:0];
            [e setBuffer:toks offset:0 atIndex:1];
        }
        [e setBuffer:h offset:0 atIndex:2];
        [e setBytes:a2 length:8 atIndex:3];
        grid_th(e, P("embed"), MTLSizeMake(c.dim, n, 1));
        id<MTLBuffer> pmix = pre_mix, palt = pre_alt;
        for (Block &b : B) {
            hc_mixes(e, b, 0, palt, n);  // attention's pre (used by the FFN), post, comb
            hc_pre(e, pmix, n);
            rms(e, t0, 0, b.norm[0], xn, 0, n, c.dim);
            attention(e, b, n, nwin);
            hc_post(e, n);
            hc_mixes(e, b, 1, pmix, n);  // the FFN's pre: the next block's attention input mix
            hc_pre(e, palt, n);
            rms(e, t0, 0, b.norm[1], xn, 0, n, c.dim);
            moe(e, b, n);
            hc_post(e, n);
        }
        hc_pre(e, pmix, n);
        rms(e, t0, 0, norm_last, xn, 0, n, c.dim);
    }

    // ---- the Markov head --------------------------------------------------------------------------------
    void markov_row(int token, float *out) const {
        const uint16_t *t = (const uint16_t *)[mk_embed contents] + (size_t)token * c.rank;
        for (int d = 0; d < c.rank; d++) out[d] = bf16_to_f32(t[d]);
    }
    // the bias vector of the context token (cached: computed into its cache slot when missing); returns its float offset in
    // mkcache
    size_t bias_of(id<MTLComputeCommandEncoder> e, int token) {
        int s = mk_slot[token];
        if (s >= 0) {
            mk_hits++, mk_used[s] = ++mk_clock;
            return (size_t)s * c.vocab;
        }
        s = (int)(std::min_element(mk_used.begin(), mk_used.end()) - mk_used.begin());
        if (mk_tok[s] >= 0) mk_slot[mk_tok[s]] = -1;
        mk_tok[s] = token, mk_slot[token] = s, mk_used[s] = ++mk_clock, mk_misses++;
        float *em = (float *)[emb contents];
        markov_row(token, em);  // the host writes emb before this command buffer runs (one bias computed per command buffer)
        Lin L{mk_head, nil, c.vocab, c.rank, 1};
        gemv(e, L, emb, 0, c.rank, mkcache, (size_t)s * c.vocab, c.vocab, 1, false);
        return (size_t)s * c.vocab;
    }
    void argmax2(id<MTLComputeCommandEncoder> e, int k, size_t bias_off) {
        const uint32_t V = (uint32_t)c.vocab;
        [e setBuffer:logits offset:(size_t)k * c.vocab * 4 atIndex:0];
        [e setBuffer:mkcache offset:bias_off * 4 atIndex:1];
        [e setBuffer:pick offset:(size_t)k * 4 atIndex:2];
        [e setBuffer:top2 offset:(size_t)k * 8 atIndex:3];
        [e setBytes:&V length:4 atIndex:4];
        grid_tg(e, P("argmax2"), MTLSizeMake(1, 1, 1), 1024);
    }
    // draft k's pick on the device: its Markov context from the previous pick (or the round's token), the bias over the
    // vocabulary (the Markov head, BF16 [vocab][rank]), the argmax of logits + bias and the top two values
    void pick_dev(id<MTLComputeCommandEncoder> e, int k) {
        const uint32_t a2[2] = {(uint32_t)c.rank, (uint32_t)k};
        [e setBuffer:mk_embed offset:0 atIndex:0];
        [e setBuffer:toks offset:0 atIndex:1];
        [e setBuffer:pick offset:0 atIndex:2];
        [e setBuffer:ctxs offset:0 atIndex:3];
        [e setBytes:a2 length:8 atIndex:4];
        grid_th(e, P("markov_ctx"), MTLSizeMake(c.rank, 1, 1));
        Lin L{mk_head, nil, c.vocab, c.rank, 1};
        gemv(e, L, ctxs, (size_t)k * c.rank, c.rank, biases, (size_t)k * c.vocab, c.vocab, 1, false);
        if (screen) return screen_pick(e, k);
        const uint32_t V = (uint32_t)c.vocab;
        [e setBuffer:logits offset:(size_t)k * c.vocab * 4 atIndex:0];
        [e setBuffer:biases offset:(size_t)k * c.vocab * 4 atIndex:1];
        [e setBuffer:pick offset:(size_t)k * 4 atIndex:2];
        [e setBuffer:top2 offset:(size_t)k * 8 atIndex:3];
        [e setBytes:&V length:4 atIndex:4];
        grid_tg(e, P("argmax2"), MTLSizeMake(1, 1, 1), 1024);
    }
    // picks k0 .. k1 - 1 (with the head first when k0 == 0) in one command buffer; waits
    void picks(int n, int k0, int k1) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (k0 == 0) head(e, n);
        if (screen)
            for (int k = k0; k < k1; k++) ((int *)[scount contents])[k] = 0;  // (no GPU work in flight: written before the commit)
        for (int k = k0; k < k1; k++) pick_dev(e, k);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        tm.picks_gpu_us += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
    }
    // the draft head's MXFP4 screen (STBL_DS_SCREEN, default on; STBL_DS_SCREEN_C the window, default the calibration's 0.1)
    bool screen = true;
    float screen_c = 0.1f;
    id<MTLBuffer> q4, s4, cb, xnorm, spart, scand, sval, scount;
    static constexpr int kParts = 256;
    void build_screen() {
        const char *v = getenv("STBL_DS_SCREEN");
        screen = !v || !v[0] || atoi(v);
        if (const char *sc = getenv("STBL_DS_SCREEN_C"); sc && sc[0]) screen_c = (float)atof(sc);
        if (!screen) return;
        const size_t V = c.vocab, K = c.dim;
        q4 = buf(V * K / 2), s4 = buf(V * K / 32), cb = buf(V * 4);
        xnorm = fbuf(kMaxPos), spart = fbuf(2 * kParts), scand = fbuf(V), sval = fbuf(V), scount = fbuf(kMaxPos);
        id<MTLCommandBuffer> cbuf = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cbuf computeCommandEncoder];
        const uint32_t a2[2] = {(uint32_t)V, (uint32_t)K};
        [e setBuffer:head8.w offset:0 atIndex:0];
        [e setBuffer:head8.s offset:0 atIndex:1];
        [e setBuffer:q4 offset:0 atIndex:2];
        [e setBuffer:s4 offset:0 atIndex:3];
        [e setBytes:a2 length:8 atIndex:4];
        grid_th(e, P("quant_mx4"), MTLSizeMake(V * K, 1, 1));
        [e setBuffer:cb offset:0 atIndex:4];
        [e setBytes:a2 length:8 atIndex:5];
        grid_th(e, P("ds_bound"), MTLSizeMake(V * 32, 1, 1));
        [e endEncoding];
        [cbuf commit];
        [cbuf waitUntilCompleted];
    }
    // the screen's pick of draft k from A (logits row k), the bias row k, xq row k
    void screen_pick(id<MTLComputeCommandEncoder> e, int k) {
        ScreenArgs a{(uint32_t)c.vocab, (uint32_t)c.dim, (uint32_t)kParts, 0, screen_c, 0, 0, 0};
        auto common = [&] {
            [e setBuffer:logits offset:(size_t)k * c.vocab * 4 atIndex:0];
            [e setBuffer:biases offset:(size_t)k * c.vocab * 4 atIndex:1];
            [e setBuffer:cb offset:0 atIndex:2];
            [e setBuffer:xnorm offset:(size_t)k * 4 atIndex:3];
            [e setBuffer:spart offset:0 atIndex:4];
            [e setBytes:&a length:sizeof(a) atIndex:5];
        };
        common();
        grid_tg(e, P("ds_lo"), MTLSizeMake(kParts, 1, 1), 256);
        common();
        [e setBuffer:scand offset:0 atIndex:6];
        [e setBuffer:scount offset:(size_t)k * 4 atIndex:7];
        grid_tg(e, P("ds_select"), MTLSizeMake(kParts, 1, 1), 256);
        [e setBuffer:head8.w offset:0 atIndex:0];
        [e setBuffer:head8.s offset:0 atIndex:1];
        [e setBuffer:xq offset:(size_t)k * c.dim * 4 atIndex:2];
        [e setBuffer:biases offset:(size_t)k * c.vocab * 4 atIndex:3];
        [e setBuffer:scand offset:0 atIndex:4];
        [e setBuffer:scount offset:(size_t)k * 4 atIndex:5];
        [e setBuffer:sval offset:0 atIndex:6];
        [e setBytes:&a length:sizeof(a) atIndex:7];
        grid_tg(e, P("ds_rows"), MTLSizeMake(64, 1, 1), 256);
        [e setBuffer:sval offset:0 atIndex:0];
        [e setBuffer:scand offset:0 atIndex:1];
        [e setBuffer:scount offset:(size_t)k * 4 atIndex:2];
        [e setBuffer:pick offset:(size_t)k * 4 atIndex:3];
        [e setBuffer:top2 offset:(size_t)k * 8 atIndex:4];
        grid_tg(e, P("ds_reduce"), MTLSizeMake(1, 1, 1), 1024);
    }
    linear::Cfg head_cfg;  // DSPARK_HEAD_CFG=g,rs,nsg,mma: the draft head's kernel configuration (default: linear's pick)
    void head(id<MTLComputeCommandEncoder> e, int n, bool exact = false) {
        const linear::Linear::FastScope fast;  // drafts change only the speed (linear.h)
        act_quant(e, xn, 0, xq, 0, (uint32_t)(n * c.dim));
        if (screen && !exact) {  // the MXFP4 copy's scores A (half the FP8 copy's bytes) and |xq| of each row
            linear::Matrix m;
            m.fmt = linear::Fmt::FP4, m.w = {q4, 0}, m.s = {s4, 0}, m.rows = c.vocab, m.k = c.dim;
            lin.gemv(e, m, {xq, 0}, c.dim, {logits, 0}, c.vocab, n, false);
            const uint32_t k = (uint32_t)c.dim;
            [e setBuffer:xq offset:0 atIndex:0];
            [e setBuffer:xnorm offset:0 atIndex:1];
            [e setBytes:&k length:4 atIndex:2];
            grid_tg(e, P("row_norm"), MTLSizeMake(n, 1, 1), 256);
            return;
        }
        if (!own) {
            linear::Matrix m;
            m.fmt = linear::Fmt::FP8, m.w = {head8.w, 0}, m.s = {head8.s, 0}, m.rows = head8.R, m.k = head8.K;
            lin.gemv(e, m, {xq, 0}, c.dim, {logits, 0}, c.vocab, n, false, head_cfg);
            return;
        }
        gemv(e, head8, xq, 0, c.dim, logits, 0, c.vocab, n, false);
    }
    float confidence(int k, const float *ctxv) const {
        const float *x = (const float *)[t0 contents] + (size_t)k * c.dim;
        double s = 0;
        for (int d = 0; d < c.dim; d++) s += (double)conf_w[d] * x[d];
        for (int d = 0; d < c.rank; d++) s += (double)conf_w[c.dim + d] * ctxv[d];
        return (float)s;
    }

    void check_draft(int token, int n) {
        if (pos < 2) throw std::runtime_error("dspark: draft needs at least two positions");
        if (token < 0 || token >= c.vocab) throw std::runtime_error("dspark: token out of range");
        if (n < 1 || n > kMaxPos) throw std::runtime_error("dspark: bad draft block");
    }
    // the pending windows and the blocks in one command buffer; waits
    void run_blocks(int token, int n) {
        const auto t = clk::now();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        tm.flushed = flush(e);
        cur_cb = &cb;
        try {
            blocks(e, token, n, 0);
        } catch (...) {
            cur_cb = nullptr;
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (stream && server) server->release();
            throw;
        }
        cur_cb = nullptr;
        [e endEncoding];
        tm.encode_us = us_since(t);
        [cb commit];
        [cb waitUntilCompleted];
        if (stream && server) server->release();
        tm.blocks_us = us_since(t);
        tm.blocks_gpu_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
        last_n = n;
        static const char *tally_path = getenv("STBL_DSPARK_TALLY");  // measuring: each block's routed experts, counted
        if (tally_path && *tally_path) {
            static std::vector<uint64_t> tally;
            static uint64_t calls = 0;
            tally.resize((size_t)c.blocks * c.experts);
            for (int b = 0; b < c.blocks; b++) {
                const int *ids = (const int *)[rids_b[b] contents];
                for (int i = 0; i < n * c.topk; i++)
                    if (ids[i] >= 0 && ids[i] < c.experts) tally[(size_t)b * c.experts + ids[i]]++;
            }
            if (++calls % 50 == 0)
                if (FILE *f = fopen(tally_path, "w")) {
                    for (int b = 0; b < c.blocks; b++) {
                        for (int x = 0; x < c.experts; x++) fprintf(f, "%llu ", (unsigned long long)tally[(size_t)b * c.experts + x]);
                        fprintf(f, "\n");
                    }
                    fclose(f);
                }
        }
    }
    void flush_now() {
        if (ds_pos >= pos) return;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        flush(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
};

// ---- loading ------------------------------------------------------------------------------------------------

Config Config::from_json(const std::string &path) {
    const Json j = Json::parse(read_file(path));
    const Json *t = j.get("text_config") ? j.get("text_config") : &j;
    auto num = [&](const char *k) {
        const Json *v = t->get(k);
        if (!v || v->kind != Json::kNum) throw std::runtime_error(std::string("config.json: no ") + k);
        return v->num;
    };
    Config c;
    c.dim = (int)num("hidden_size"), c.vocab = (int)num("vocab_size"), c.heads = (int)num("num_attention_heads");
    c.head_dim = (int)num("head_dim"), c.rope = (int)num("qk_rope_head_dim"), c.q_rank = (int)num("q_lora_rank");
    c.o_rank = (int)num("o_lora_rank"), c.o_groups = (int)num("o_groups"), c.window = (int)num("sliding_window");
    c.inter = (int)num("moe_intermediate_size"), c.hc = (int)num("hc_mult"), c.sinkhorn = (int)num("hc_sinkhorn_iters");
    c.hc_eps = (float)num("hc_eps"), c.eps = (float)num("rms_norm_eps"), c.swiglu_limit = (float)num("swiglu_limit");
    c.route_scale = (float)num("routed_scaling_factor"), c.rope_theta = num("rope_theta");
    c.experts = (int)num("dspark_n_routed_experts"), c.topk = (int)num("dspark_num_experts_per_tok");
    c.blocks = (int)num("num_nextn_predict_layers"), c.block = (int)num("dspark_block_size");
    c.noise = (int)num("dspark_noise_token_id"), c.rank = (int)num("dspark_markov_rank");
    c.targets.clear();
    for (const Json &v : t->get("dspark_target_layer_ids")->arr) c.targets.push_back((int)v.num);
    const int layers = (int)num("num_hidden_layers");
    if (c.block < 1 || c.block + 1 > kMaxPos || c.targets.empty() || c.topk < 1 || c.topk > 8 || c.topk > c.experts || c.rank < 1)
        throw std::runtime_error("unexpected dspark_* config");
    for (int x : c.targets)
        if (x < 0 || x >= layers) throw std::runtime_error("dspark_target_layer_ids out of range");
    if (c.head_dim > 512 || c.hc > 4 || c.window + kMaxPos > 160) throw std::runtime_error("dspark: shape past the kernels' limits");
    return c;
}

Drafter::Drafter() : p_(new Impl) {}
Drafter::~Drafter() = default;

namespace {

// the checkpoint through a TensorSource (core's st::Model in the engine, the local reader in the tests)
struct Src {
    const TensorSource &s;
    SrcTensor need(const std::string &name) const {
        SrcTensor t;
        if (!s.find(name, t)) throw std::runtime_error("dspark: tensor " + name + " not found (or its shard incomplete)");
        return t;
    }
    void read(const SrcTensor &t, void *dst) const { s.read(t, 0, t.nbytes, dst); }
    void read_range(const SrcTensor &t, uint64_t off, uint64_t n, void *dst) const { s.read(t, off, n, dst); }
};

id<MTLBuffer> upload_raw(Drafter::Impl &I, const Src &f, const SrcTensor &t) {
    id<MTLBuffer> b = I.buf(t.nbytes);
    f.read(t, [b contents]);
    return b;
}
// a small F32 / BF16 vector as F32
id<MTLBuffer> upload_f32(Drafter::Impl &I, const Src &f, const std::string &name, size_t expect) {
    const SrcTensor &t = f.need(name);
    std::vector<uint8_t> raw(t.nbytes);
    f.read(t, raw.data());
    size_t n = t.dtype == "F32" ? t.nbytes / 4 : t.dtype == "BF16" ? t.nbytes / 2 : 0;
    if (!n || (expect && n != expect)) throw std::runtime_error("dspark: unexpected " + name + " (" + t.dtype + ")");
    id<MTLBuffer> b = I.buf(n * 4);
    float *o = (float *)[b contents];
    for (size_t i = 0; i < n; i++) {
        if (t.dtype == "F32") memcpy(o + i, raw.data() + 4 * i, 4);
        else o[i] = bf16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
    }
    return b;
}
Lin load_lin(Drafter::Impl &I, const Src &f, const std::string &name, int R, int K) {
    const SrcTensor &w = f.need(name + ".weight");
    if (w.shape.size() != 2 || w.shape[0] != R || w.shape[1] != K)
        throw std::runtime_error("dspark: unexpected shape of " + name);
    Lin L;
    L.R = R, L.K = K;
    L.w = upload_raw(I, f, w);
    if (w.dtype == "F8_E4M3") {
        L.type = 2;
        L.s = upload_raw(I, f, f.need(name + ".scale"));
    } else if (w.dtype == "BF16") {
        L.type = 1;
    } else {
        throw std::runtime_error("dspark: " + name + " is " + w.dtype);
    }
    return L;
}

// The draft output head: the CUDA engine's FP8 copy of the BF16 output head (32 x 32 tiles, UE8M0 scales, nearest even)
Lin quant_head(Drafter::Impl &I, const Src &f) {
    const Config &c = I.c;
    const SrcTensor &t = f.need("head.weight");
    if (t.dtype != "BF16" || t.nbytes != (uint64_t)c.vocab * c.dim * 2) throw std::runtime_error("dspark: unexpected head.weight");
    Lin L;
    L.R = c.vocab, L.K = c.dim, L.type = 2;
    L.w = I.buf((size_t)c.vocab * c.dim);
    L.s = I.buf((size_t)c.vocab / 32 * (c.dim / 32));
    uint8_t *q = (uint8_t *)[L.w contents], *s = (uint8_t *)[L.s contents];
    const int nt = c.dim / 32;
    parallel_for((size_t)c.vocab / 32, [&](size_t tr) {
        std::vector<uint16_t> rows((size_t)32 * c.dim);
        f.read_range(t, tr * 32 * c.dim * 2, (uint64_t)32 * c.dim * 2, rows.data());
        for (int tc = 0; tc < nt; tc++) {
            float amax = 0;
            for (int r = 0; r < 32; r++)
                for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(bf16_to_f32(rows[(size_t)r * c.dim + tc * 32 + k])));
            const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            uint32_t bits;
            memcpy(&bits, &sc, 4);
            s[tr * nt + tc] = (uint8_t)(bits >> 23);
            for (int r = 0; r < 32; r++)
                for (int k = 0; k < 32; k++) {
                    const float v = bf16_to_f32(rows[(size_t)r * c.dim + tc * 32 + k]) / sc;
                    q[(tr * 32 + r) * (size_t)c.dim + tc * 32 + k] = f32_to_e4m3(fminf(fmaxf(v, -448.f), 448.f));
                }
        }
    });
    return L;
}

// ---- synthetic weights at the real shapes -------------------------------------------------------------------
Lin syn_fp8(Drafter::Impl &I, uint64_t seed, int R, int K, float sd) {
    Lin L;
    L.R = R, L.K = K, L.type = 2;
    L.w = I.buf((size_t)R * K);
    const int rt = (R + 31) / 32, kt = K / 32;
    L.s = I.buf((size_t)rt * kt);
    uint8_t *q = (uint8_t *)[L.w contents], *s = (uint8_t *)[L.s contents];
    parallel_for((size_t)rt, [&](size_t tr) {
        Rng g{mix64(seed * 0x1234567ull + tr)};
        std::vector<float> v(32 * 32);
        for (int tc = 0; tc < kt; tc++) {
            float amax = 0;
            for (int i = 0; i < 1024; i++) v[i] = g.normal() * sd, amax = fmaxf(amax, fabsf(v[i]));
            const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            uint32_t bits;
            memcpy(&bits, &sc, 4);
            s[tr * kt + tc] = (uint8_t)(bits >> 23);
            for (int r = 0; r < 32 && (int)tr * 32 + r < R; r++)
                for (int k = 0; k < 32; k++) q[(tr * 32 + r) * (size_t)K + tc * 32 + k] = f32_to_e4m3(v[r * 32 + k] / sc);
        }
    });
    return L;
}
id<MTLBuffer> syn_bf16(Drafter::Impl &I, uint64_t seed, size_t n, float sd, float mean = 0) {
    id<MTLBuffer> b = I.buf(n * 2);
    uint16_t *p = (uint16_t *)[b contents];
    const size_t chunk = 1 << 16;
    parallel_for((n + chunk - 1) / chunk, [&](size_t ci) {
        Rng g{mix64(seed * 0x9876543ull + ci)};
        for (size_t i = ci * chunk; i < std::min(n, (ci + 1) * chunk); i++) p[i] = f32_to_bf16(mean + g.normal() * sd);
    });
    return b;
}
id<MTLBuffer> syn_f32(Drafter::Impl &I, uint64_t seed, size_t n, float sd, float mean = 0, bool bf = true) {
    id<MTLBuffer> b = I.buf(n * 4);
    float *p = (float *)[b contents];
    Rng g{mix64(seed)};
    for (size_t i = 0; i < n; i++) p[i] = mean + g.normal() * sd, p[i] = bf ? bf16r(p[i]) : p[i];
    return b;
}

}  // namespace

static void finish_setup(Drafter::Impl &I) {
    I.alloc_state();
    I.build_screen();
    // the position-specialized products a draft and a flush use, built now rather than at the first draft
    const auto t = clk::now();
    for (int n = 1; n <= kMaxPos; n++) {
        for (int rs = 1; rs <= I.rs_fp8; rs *= 2) I.PN("gemv_fp8_np", n, rs);
        I.PN("gemv_bf16_np", n, I.rs_bf16);
    }
    (void)t;
}

// One throwaway draft over zero features (the first GPU use of the weights' buffers costs about 0.13 s), then position 0
// and the rule's priors again.
static void warm_up(Drafter &d) {
    const Config &c = d.config();
    std::vector<float> mh((size_t)2 * c.T() * c.dim, 0.f);
    d.set_features(0, 2, mh.data());
    int ids[kMaxPos];
    float conf[kMaxPos];
    d.draft(0, ids, conf, c.block);
    d.reset();
}

std::unique_ptr<Drafter> Drafter::open(const std::string &dir, int ctx) {
    StDir st(dir);
    StDirSource src(st);
    return open(src, Config::from_json(dir + "/config.json"), ctx, nil, nil, "");
}

std::unique_ptr<Drafter> Drafter::open(const TensorSource &source, const Config &cfg, int ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const std::string &metal, id<MTLBuffer> embed, size_t embed_off, bool stream,
                                       bool embed_rows) {
    std::unique_ptr<Drafter> d(new Drafter());
    Impl &I = *d->p_;
    I.c = cfg;
    I.ctx = ctx;
    I.stream = stream;
    if (const char *v = getenv("DSPARK_STREAM"); v && v[0]) I.stream = atoi(v) != 0;
    I.init_metal(dev, q, metal);
    if (I.stream && I.own) throw std::runtime_error("dspark: DSPARK_STREAM needs the linear module's kernels (not DSPARK_OWN)");
    const Config &c = I.c;
    I.slot.reset(new SlotLayout(c));
    const Src f{source};
    const int qd = c.heads * c.head_dim;
    I.B.resize(c.blocks);
    for (int s = 0; s < c.blocks; s++) {
        Block &b = I.B[s];
        const std::string p = "mtp." + std::to_string(s) + ".";
        const char *site[2] = {"attn", "ffn"};
        const size_t mix = (size_t)(2 + c.hc) * c.hc;
        for (int k = 0; k < 2; k++) {
            b.hc_fn[k] = upload_f32(I, f, p + "hc_" + site[k] + "_fn", mix * c.hc * c.dim);
            b.hc_scale[k] = upload_f32(I, f, p + "hc_" + site[k] + "_scale", 3);
            b.hc_base[k] = upload_f32(I, f, p + "hc_" + site[k] + "_base", mix);
            b.norm[k] = upload_f32(I, f, p + site[k] + "_norm.weight", c.dim);
        }
        b.sinks = upload_f32(I, f, p + "attn.attn_sink", c.heads);
        b.q_norm = upload_f32(I, f, p + "attn.q_norm.weight", c.q_rank);
        b.kv_norm = upload_f32(I, f, p + "attn.kv_norm.weight", c.head_dim);
        b.wq_a = load_lin(I, f, p + "attn.wq_a", c.q_rank, c.dim);
        b.wq_b = load_lin(I, f, p + "attn.wq_b", qd, c.q_rank);
        b.wkv = load_lin(I, f, p + "attn.wkv", c.head_dim, c.dim);
        b.wo_a = load_lin(I, f, p + "attn.wo_a", c.o_groups * c.o_rank, qd / c.o_groups);
        if (b.wo_a.type != 2) throw std::runtime_error("dspark: wo_a is expected in FP8");
        b.wo_b = load_lin(I, f, p + "attn.wo_b", c.dim, c.o_groups * c.o_rank);
        b.gate = load_lin(I, f, p + "ffn.gate", c.experts, c.dim);
        if (b.gate.type != 1) throw std::runtime_error("dspark: the draft router is expected in BF16");
        b.gate_bias = upload_f32(I, f, p + "ffn.gate.bias", c.experts);
        b.sh1 = load_lin(I, f, p + "ffn.shared_experts.w1", c.inter, c.dim);
        b.sh3 = load_lin(I, f, p + "ffn.shared_experts.w3", c.inter, c.dim);
        b.sh2 = load_lin(I, f, p + "ffn.shared_experts.w2", c.dim, c.inter);
        // the routed experts, resident: [expert][slot] in one buffer per block (none when streamed)
        if (I.stream) continue;
        const SlotLayout &L = *I.slot;
        b.experts = I.buf((size_t)c.experts * L.bytes);
        uint8_t *base = (uint8_t *)[b.experts contents];
        const char *w[3] = {"w1", "w3", "w2"};
        const uint64_t at[3][2] = {{L.w1, L.w1s}, {L.w3, L.w3s}, {L.w2, L.w2s}};
        std::vector<std::string> errs(c.experts);
        parallel_for((size_t)c.experts, [&](size_t e) {
            try {
                for (int m = 0; m < 3; m++) {
                    const std::string n = p + "ffn.experts." + std::to_string(e) + "." + w[m];
                    const SrcTensor &tw = f.need(n + ".weight"), ts = f.need(n + ".scale");
                    const uint64_t codes = m < 2 ? (uint64_t)c.inter * c.dim / 2 : (uint64_t)c.dim * c.inter / 2;
                    if (tw.dtype != "I8" || ts.dtype != "F8_E8M0" || tw.nbytes != codes || ts.nbytes * 16 != codes)
                        throw std::runtime_error("dspark: unexpected expert tensor " + n);
                    f.read(tw, base + e * L.bytes + at[m][0]);
                    f.read(ts, base + e * L.bytes + at[m][1]);
                }
            } catch (const std::exception &x) {
                errs[e] = x.what();
            }
        });
        for (auto &x : errs)
            if (!x.empty()) throw std::runtime_error(x);
    }
    I.main_proj = load_lin(I, f, "mtp.0.main_proj", c.dim, c.T() * c.dim);
    I.main_norm = upload_f32(I, f, "mtp.0.main_norm.weight", c.dim);
    const std::string last = "mtp." + std::to_string(c.blocks - 1) + ".";
    I.norm_last = upload_f32(I, f, last + "norm.weight", c.dim);
    {
        const SrcTensor &me = f.need(last + "markov_head.embed.weight"), mh = f.need(last + "markov_head.head.weight");
        if (me.dtype != "BF16" || mh.dtype != "BF16" || me.nbytes != (uint64_t)c.vocab * c.rank * 2 || mh.nbytes != me.nbytes)
            throw std::runtime_error("dspark: unexpected Markov head");
        I.mk_embed = upload_raw(I, f, me), I.mk_head = upload_raw(I, f, mh);
    }
    {
        const SrcTensor &cw = f.need(last + "confidence_head.proj.weight");
        std::vector<uint8_t> raw(cw.nbytes);
        f.read(cw, raw.data());
        const size_t n = cw.dtype == "F32" ? cw.nbytes / 4 : cw.nbytes / 2;
        if (n != (size_t)c.dim + c.rank) throw std::runtime_error("dspark: unexpected confidence head");
        I.conf_w.resize(n);
        for (size_t i = 0; i < n; i++) {
            if (cw.dtype == "F32") memcpy(&I.conf_w[i], raw.data() + 4 * i, 4);
            else I.conf_w[i] = bf16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
        }
    }
    if (embed_rows) {  // no table: the engine's rows per call
        I.rows_mode = true;
        I.eidx = [I.dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 64; i++) ((int *)I.eidx.contents)[i] = i;
    } else if (embed) {  // the block module's table
        if ([embed length] < embed_off + (size_t)c.vocab * c.dim * 2) throw std::runtime_error("dspark: the shared embedding is too short");
        I.embed = embed, I.embed_off = embed_off, I.embed_shared = true;
    } else {
        const SrcTensor &em = f.need("embed.weight");
        if (em.dtype != "BF16" || em.nbytes != (uint64_t)c.vocab * c.dim * 2) throw std::runtime_error("dspark: unexpected embed.weight");
        I.embed = upload_raw(I, f, em);
    }
    I.head8 = quant_head(I, f);
    finish_setup(I);
    if (!I.stream && !I.rows_mode) warm_up(*d);  // streamed: the expert store opens after the drafter
    return d;
}

std::unique_ptr<Drafter> Drafter::synthetic(uint64_t seed, int ctx, const Config &cfg) { return synthetic(seed, ctx, cfg, nil, nil, ""); }

std::unique_ptr<Drafter> Drafter::synthetic(uint64_t seed, int ctx, const Config &cfg, id<MTLDevice> dev, id<MTLCommandQueue> q,
                                            const std::string &metal) {
    std::unique_ptr<Drafter> d(new Drafter());
    Impl &I = *d->p_;
    I.c = cfg;
    I.ctx = ctx;
    I.init_metal(dev, q, metal);
    const Config &c = I.c;
    I.slot.reset(new SlotLayout(c));
    const int qd = c.heads * c.head_dim;
    const size_t mix = (size_t)(2 + c.hc) * c.hc;
    uint64_t id = seed * 1000;
    I.B.resize(c.blocks);
    for (int s = 0; s < c.blocks; s++) {
        Block &b = I.B[s];
        for (int k = 0; k < 2; k++) {
            b.hc_fn[k] = syn_f32(I, ++id, mix * c.hc * c.dim, 1.0f / sqrtf((float)c.hc * c.dim), 0, false);
            b.hc_scale[k] = syn_f32(I, ++id, 3, 0.1f, 0.5f, false);
            b.hc_base[k] = syn_f32(I, ++id, mix, 0.5f, 0, false);
            b.norm[k] = syn_f32(I, ++id, c.dim, 0.1f, 1.0f);
        }
        b.sinks = syn_f32(I, ++id, c.heads, 1.0f, 0, false);
        b.q_norm = syn_f32(I, ++id, c.q_rank, 0.1f, 1.0f);
        b.kv_norm = syn_f32(I, ++id, c.head_dim, 0.1f, 1.0f);
        b.wq_a = syn_fp8(I, ++id, c.q_rank, c.dim, 1.0f / sqrtf((float)c.dim));
        b.wq_b = syn_fp8(I, ++id, qd, c.q_rank, 1.0f / sqrtf((float)c.q_rank));
        b.wkv = syn_fp8(I, ++id, c.head_dim, c.dim, 1.0f / sqrtf((float)c.dim));
        b.wo_a = syn_fp8(I, ++id, c.o_groups * c.o_rank, qd / c.o_groups, 1.0f / sqrtf((float)qd / c.o_groups));
        b.wo_b = syn_fp8(I, ++id, c.dim, c.o_groups * c.o_rank, 1.0f / sqrtf((float)c.o_groups * c.o_rank));
        b.gate.w = syn_bf16(I, ++id, (size_t)c.experts * c.dim, 1.0f / sqrtf((float)c.dim));
        b.gate.R = c.experts, b.gate.K = c.dim, b.gate.type = 1;
        b.gate_bias = syn_f32(I, ++id, c.experts, 0.05f, 0, false);
        b.sh1 = syn_fp8(I, ++id, c.inter, c.dim, 1.0f / sqrtf((float)c.dim));
        b.sh3 = syn_fp8(I, ++id, c.inter, c.dim, 1.0f / sqrtf((float)c.dim));
        b.sh2 = syn_fp8(I, ++id, c.dim, c.inter, 1.0f / sqrtf((float)c.inter));
        const SlotLayout &L = *I.slot;
        b.experts = I.buf((size_t)c.experts * L.bytes);
        uint8_t *base = (uint8_t *)[b.experts contents];
        const uint64_t bseed = ++id;
        parallel_for((size_t)c.experts * 6, [&](size_t t) {
            const size_t e = t / 6, part = t % 6;  // codes w1, scales w1, codes w3, scales w3, codes w2, scales w2
            const uint64_t cc = (uint64_t)c.inter * c.dim / 2, sc = cc / 16;
            const uint64_t off[6] = {L.w1, L.w1s, L.w3, L.w3s, L.w2, L.w2s}, len[6] = {cc, sc, cc, sc, cc, sc};
            uint8_t *p = base + e * L.bytes + off[part];
            const size_t n = len[part];
            Rng g{mix64(bseed * 7777 + t)};
            if (part % 2 == 0) {
                for (size_t i = 0; i < n; i += 8) {
                    const uint64_t v = g.next();
                    memcpy(p + i, &v, std::min<size_t>(8, n - i));
                }
            } else {
                const uint8_t sc = part < 4 ? 127 - 8 : 127 - 7;  // 2^-8 (K 5120), 2^-7 (K 2304): rows of about unit gain
                for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(sc + (int)(g.next() % 3) - 1);
            }
        });
    }
    I.main_proj = syn_fp8(I, ++id, c.dim, c.T() * c.dim, 1.0f / sqrtf((float)c.T() * c.dim));
    I.main_norm = syn_f32(I, ++id, c.dim, 0.1f, 1.0f);
    I.norm_last = syn_f32(I, ++id, c.dim, 0.1f, 1.0f);
    I.mk_embed = syn_bf16(I, ++id, (size_t)c.vocab * c.rank, 1.0f);
    I.mk_head = syn_bf16(I, ++id, (size_t)c.vocab * c.rank, 1.0f / sqrtf((float)c.rank));
    {
        Rng g{mix64(++id)};
        I.conf_w.resize((size_t)c.dim + c.rank);
        for (float &w : I.conf_w) w = bf16r(g.normal() / sqrtf((float)c.dim + c.rank));
    }
    I.embed = syn_bf16(I, ++id, (size_t)c.vocab * c.dim, 1.0f);
    I.head8 = syn_fp8(I, ++id, c.vocab, c.dim, 1.0f / sqrtf((float)c.dim));
    finish_setup(I);
    warm_up(*d);
    return d;
}

// ---- the interface -----------------------------------------------------------------------------------------

const Config &Drafter::config() const { return p_->c; }
DraftCalib &Drafter::calib() { return p_->cal; }
RuleState &Drafter::rule_state() { return p_->rule; }
RuleSwitches &Drafter::switches() { return p_->sw; }
const DraftTiming &Drafter::timing() const { return p_->tm; }
int Drafter::pos() const { return p_->pos; }
size_t Drafter::resident_bytes() const { return p_->resident; }
bool Drafter::streams() const { return p_->stream; }
void Drafter::set_server(ExpertServer *s) { p_->server = s; }
void Drafter::set_embed_rows(EmbedRows f) { p_->embed_rows = std::move(f); }
bool Drafter::shares_embedding() const { return p_->embed_shared; }
uint64_t Drafter::expert_slot_bytes() const { return p_->slot->bytes; }
Drafter::ExpertOffsets Drafter::expert_offsets() const {
    const SlotLayout &L = *p_->slot;
    return {L.w1, L.w1s, L.w3, L.w3s, L.w2, L.w2s, L.bytes};
}
const float *Drafter::confidence_weights() const { return p_->conf_w.data(); }
id<MTLDevice> Drafter::device() const { return p_->dev; }

void Drafter::encode_capture(id<MTLComputeCommandEncoder> enc, int t, id<MTLBuffer> hbuf, size_t off, int pos0, int n) {
    Impl &I = *p_;
    if (t < 0 || t >= I.c.T() || pos0 < 0 || n < 1 || n > I.ring_rows) throw std::runtime_error("dspark: bad capture");
    MeanArgs a{(uint32_t)I.c.hc, (uint32_t)I.c.dim, (uint32_t)t, (uint32_t)I.c.T(), (uint32_t)(pos0 % I.ring_rows), (uint32_t)n,
               (uint32_t)I.ring_rows, 0};
    [enc setBuffer:hbuf offset:off atIndex:0];
    [enc setBuffer:I.mh offset:0 atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    Impl::grid_th(enc, I.P("hc_mean"), MTLSizeMake(I.c.dim, n, 1));
}

void Drafter::set_features(int pos0, int n, const float *mhost) {
    Impl &I = *p_;
    const int keep = std::min(n, I.c.window);  // the window's positions of a longer forward
    const size_t TD = (size_t)I.c.T() * I.c.dim;
    float *ring = (float *)[I.mh contents];
    for (int j = n - keep; j < n; j++) memcpy(ring + (size_t)((pos0 + j) % I.ring_rows) * TD, mhost + (size_t)j * TD, TD * 4);
    forward_done(pos0, n);
}

void Drafter::forward_done(int pos0, int n) {
    Impl &I = *p_;
    if (n < 1 || pos0 < 0) throw std::runtime_error("dspark: bad forward");
    // kept positions not yet in the windows whose ring rows this forward overwrote, and that a window still reaches
    if (I.ds_pos < pos0 && pos0 + n - I.ring_rows > I.ds_pos && I.ds_pos >= pos0 + n - I.c.window)
        throw std::runtime_error("dspark: draft window has a gap at position " + std::to_string(I.ds_pos));
    I.batch_pos0 = pos0, I.batch_n = n;
    I.ds_pos = std::min(I.ds_pos, pos0);  // a forward over positions already in the windows rewrites them
    I.pos = pos0 + n;
}

void Drafter::flush() { p_->flush_now(); }

void Drafter::rollback(int p) {
    Impl &I = *p_;
    if (p < I.batch_pos0 || p > I.pos) throw std::runtime_error("dspark: bad rollback to " + std::to_string(p));
    I.pos = p;
    I.ds_pos = std::min(I.ds_pos, p);
}

void Drafter::sync(int p) {
    Impl &I = *p_;
    I.pos = I.ds_pos = I.batch_pos0 = p, I.batch_n = 0;
}

void Drafter::reset() {
    Impl &I = *p_;
    sync(0);
    I.rule.reset(I.cal);
    I.rend = RoundEnd();
}

void Drafter::round_end(int keep) { p_->rend.closed(p_->rule, keep, p_->c.block, now_seconds()); }

int Drafter::draft(int token, int *ids, float *conf, int n) {
    Impl &I = *p_;
    const Config &c = I.c;
    if (n == 0) n = c.block;
    I.check_draft(token, n);
    const auto t_start = clk::now();
    I.tm = DraftTiming();
    I.run_blocks(token, n);
    auto t = clk::now();
    // the output head of every row, then draft by draft the Markov bias of the token before it and the argmax, chained on
    // the GPU in one command buffer
    I.picks(n, 0, n);
    const int *pk = (const int *)[I.pick contents];
    float *ctxv = (float *)[I.ctxs contents];
    for (int k = 0; k < n; k++) ids[k] = pk[k];
    I.tm.head_us = us_since(t);
    I.tm.steps = n;
    I.tm.steps_us = us_since(t);
    for (int k = 0; k < n; k++) conf[k] = I.confidence(k, ctxv + (size_t)k * c.rank);
    I.tm.total_us = us_since(t_start);
    return n;
}

int Drafter::draft_auto(int token, int *ids, float *conf, const DraftRule &rule, int n) {
    Impl &I = *p_;
    const Config &c = I.c;
    if (n == 0) n = c.block;
    I.check_draft(token, n);
    const auto t_start = clk::now();
    const double t0s = now_seconds();
    I.tm = DraftTiming();
    I.run_blocks(token, n);
    const double blocks_s = now_seconds() - t0s;
    float *ctxv = (float *)[I.ctxs contents];
    int ctx_tok[kMaxPos];
    ctx_tok[0] = token;
    I.markov_row(token, ctxv);
    auto conf_fn = [&](int k) { return I.confidence(k, ctxv + (size_t)k * c.rank); };
    // the picks chain on the GPU: the head and picks 0 and 1 in one command buffer, the rest in a second one when the rule
    // reaches draft 2 (a pick the rule does not use costs its GPU time only, about 0.13 ms; a host round trip 0.15 ms)
    int done = 0;
    auto step_fn = [&](int k) {
        if (k >= done) {
            const auto th = clk::now();
            const int k1 = k == 0 ? std::min(n, 2) : n;
            I.picks(n, k, k1);
            if (k == 0) I.tm.head_us = us_since(th);
            done = k1;
        }
        const int id = ((const int *)[I.pick contents])[k];
        const float *tv = (const float *)[I.top2 contents] + 2 * k;
        if (k + 1 < n) ctx_tok[k + 1] = id, I.markov_row(id, ctxv + (size_t)(k + 1) * c.rank);
        return StepResult{id, (double)tv[0] - tv[1]};
    };
    const auto ts = clk::now();
    const RuleRound r = run_rule(I.rule, I.cal, I.sw, rule, n, c.block, blocks_s, conf_fn, step_fn, ids, conf, now_seconds);
    I.tm.steps = r.steps;
    I.tm.steps_us = us_since(ts);
    I.tm.total_us = us_since(t_start);
    I.rend.opened(t0s, r.nv);
    return r.nv;
}

std::vector<float> Drafter::last_features() const {
    const float *p = (const float *)[p_->t0 contents];
    return std::vector<float>(p, p + (size_t)p_->last_n * p_->c.dim);
}
std::vector<float> Drafter::last_head_input() const {
    const float *p = (const float *)[p_->xn contents];
    return std::vector<float>(p, p + (size_t)p_->last_n * p_->c.dim);
}
std::vector<float> Drafter::exact_logits(int rows) {
    Impl &I = *p_;
    id<MTLCommandBuffer> cbuf = [I.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cbuf computeCommandEncoder];
    I.head(e, I.last_n, true);
    [e endEncoding];
    [cbuf commit];
    [cbuf waitUntilCompleted];
    return last_logits(rows);
}
std::vector<int> Drafter::screen_counts() const {
    if (!p_->screen) return {};
    const int *c = (const int *)[p_->scount contents];
    return std::vector<int>(c, c + p_->last_n);
}
std::vector<float> Drafter::last_logits(int rows) const {
    const float *p = (const float *)[p_->logits contents];
    return std::vector<float>(p, p + (size_t)rows * p_->c.vocab);
}
std::vector<float> Drafter::last_top2() const {
    const float *p = (const float *)[p_->top2 contents];
    return std::vector<float>(p, p + 2 * kMaxPos);
}
std::vector<float> Drafter::markov_embed(int token) const {
    std::vector<float> v(p_->c.rank);
    p_->markov_row(token, v.data());
    return v;
}
std::vector<float> Drafter::markov_bias(int token) {
    Impl &I = *p_;
    id<MTLCommandBuffer> cb = [I.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    const size_t bo = I.bias_of(e, token);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float *p = (const float *)[I.mkcache contents] + bo;
    return std::vector<float>(p, p + I.c.vocab);
}
std::vector<float> Drafter::window(int b) const {
    const float *p = (const float *)[p_->B[b].win contents];
    return std::vector<float>(p, p + (size_t)p_->c.window * p_->c.head_dim);
}

std::vector<std::pair<std::string, double>> Drafter::profile(int n, int reps) {
    Impl &I = *p_;
    std::vector<std::pair<std::string, double>> out;
    auto time = [&](const char *what, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
        double best = 1e30;
        for (int t = 0; t < 3; t++) {
            id<MTLCommandBuffer> cb = [I.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int r = 0; r < reps; r++) f(e);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            best = std::min(best, ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6 / reps);
        }
        out.push_back({what, best});
    };
    Block &b = I.B[0];
    const size_t qd = (size_t)I.c.heads * I.c.head_dim;
    const int nwin = std::min(I.c.window, I.pos);
    time("blocks (whole pass, all 3)", [&](id<MTLComputeCommandEncoder> e) {
        id<MTLBuffer> h0 = I.h;
        I.blocks(e, 5, n, 0);
        if (I.h != h0) std::swap(I.h, I.res);
    });
    time("attention (1 block)", [&](id<MTLComputeCommandEncoder> e) { I.attention(e, b, n, nwin); });
    time("moe (1 block)", [&](id<MTLComputeCommandEncoder> e) { I.moe(e, b, n); });
    time("hc_mixes", [&](id<MTLComputeCommandEncoder> e) { I.hc_mixes(e, b, 0, I.pre_alt, n); });
    time("hc_dot only", [&](id<MTLComputeCommandEncoder> e) {
        const uint32_t N = (uint32_t)I.c.hc * I.c.dim, mix = (uint32_t)(2 + I.c.hc) * I.c.hc;
        const uint32_t a4[4] = {N, mix, (uint32_t)n, 0};
        [e setBuffer:I.h offset:0 atIndex:0];
        [e setBuffer:b.hc_fn[0] offset:0 atIndex:1];
        [e setBuffer:I.part offset:0 atIndex:2];
        [e setBytes:a4 length:16 atIndex:3];
        Impl::grid_tg(e, I.P("hc_dot"), MTLSizeMake(mix + 1, 16, 1), 256);
    });
    time("rms_norm 5 rows", [&](id<MTLComputeCommandEncoder> e) { I.rms(e, I.t0, 0, b.norm[0], I.xn, 0, n, I.c.dim); });
    time("hc_pre", [&](id<MTLComputeCommandEncoder> e) { I.hc_pre(e, I.pre_mix, n); });
    time("act_quant 5x5120", [&](id<MTLComputeCommandEncoder> e) { I.act_quant(e, I.xn, 0, I.xq, 0, (uint32_t)(n * I.c.dim)); });
    time("linear wq_a 1280x5120", [&](id<MTLComputeCommandEncoder> e) { I.linear(e, b.wq_a, I.xn, 0, I.qa, 0, n); });
    time("linear wkv 512x5120", [&](id<MTLComputeCommandEncoder> e) { I.linear(e, b.wkv, I.xn, 0, I.kvt, 0, n); });
    time("rope q", [&](id<MTLComputeCommandEncoder> e) { I.rope(e, I.qq, (uint32_t)qd, I.c.heads, n, false, I.cs); });
    time("linear wq_b 32768x1280", [&](id<MTLComputeCommandEncoder> e) { I.linear(e, b.wq_b, I.qr, 0, I.qq, 0, n); });
    time("linear wo_b 5120x8192", [&](id<MTLComputeCommandEncoder> e) { I.linear(e, b.wo_b, I.low, 0, I.sub, 0, n); });
    time("gemv wo_a 8x1024x4096", [&](id<MTLComputeCommandEncoder> e) {
        I.gemv(e, b.wo_a, I.o, 0, (uint32_t)qd, I.low, 0, (uint32_t)(I.c.o_groups * I.c.o_rank), n, true, (uint32_t)I.c.o_rank);
    });
    time("linear shared w1 2304x5120", [&](id<MTLComputeCommandEncoder> e) { I.linear(e, b.sh1, I.xn, 0, I.gsh, 0, n); });
    time("attn kernel", [&](id<MTLComputeCommandEncoder> e) {
        AttnArgs a{(uint32_t)I.c.heads, (uint32_t)I.c.head_dim, (uint32_t)nwin, (uint32_t)n, (float)(1.0 / sqrt((double)I.c.head_dim)), 0, 0, 0};
        [e setBuffer:I.qq offset:0 atIndex:0];
        [e setBuffer:b.win offset:0 atIndex:1];
        [e setBuffer:I.kvs offset:0 atIndex:2];
        [e setBuffer:b.sinks offset:0 atIndex:3];
        [e setBuffer:I.o offset:0 atIndex:4];
        [e setBytes:&a length:sizeof(a) atIndex:5];
        Impl::grid_tg(e, I.P("attn"), MTLSizeMake(I.c.heads / 8, n, 1), 256);
    });
    time("head 129280x5120 FP8", [&](id<MTLComputeCommandEncoder> e) { I.head(e, n); });
    time("markov bias 129280x256", [&](id<MTLComputeCommandEncoder> e) {
        Lin L{I.mk_head, nil, I.c.vocab, I.c.rank, 1};
        I.gemv(e, L, I.emb, 0, I.c.rank, I.mkcache, 0, I.c.vocab, 1, false);
    });
    time("argmax2 over the vocabulary", [&](id<MTLComputeCommandEncoder> e) { I.argmax2(e, 0, 0); });
    time("one chained pick (ctx, bias, argmax)", [&](id<MTLComputeCommandEncoder> e) { I.pick_dev(e, 1); });
    time("flush of 2 positions", [&](id<MTLComputeCommandEncoder> e) {
        I.ds_pos = I.pos - 2;
        I.flush(e);
    });
    return out;
}

std::vector<float> Drafter::debug(const std::string &b, size_t count) const {
    const Impl &I = *p_;
    const std::map<std::string, id<MTLBuffer>> m = {{"qa", I.qa}, {"qr", I.qr}, {"kvs", I.kvs}, {"q", I.qq}, {"o", I.o}, {"low", I.low},
                                                    {"sub", I.sub}, {"h", I.h}, {"scores", I.scores}, {"ids", I.rids}, {"wts", I.rwts},
                                                    {"mid", I.mid}, {"eo", I.eo}, {"shout", I.shout}, {"xq", I.xq}, {"xqm", I.xqm}, {"t0", I.t0},
                                                    {"xn", I.xn}, {"post", I.post}, {"comb", I.comb}, {"pre", I.pre_mix}, {"pre_alt", I.pre_alt}};
    if (b == "ids" || b == "wts") {  // [blocks][kMaxPos][topk]
        std::vector<float> out;
        for (int k = 0; k < I.c.blocks; k++) {
            const float *p = (const float *)[(b == "ids" ? I.rids_b[k] : I.rwts_b[k]) contents];
            out.insert(out.end(), p, p + (size_t)kMaxPos * I.c.topk);
        }
        out.resize(std::min(count, out.size()));
        return out;
    }
    id<MTLBuffer> x = m.at(b);
    const float *p = (const float *)[x contents];
    return std::vector<float>(p, p + std::min(count, (size_t)[x length] / 4));
}

void Drafter::set_window(int b, const float *rows) {
    memcpy([p_->B[b].win contents], rows, (size_t)p_->c.window * p_->c.head_dim * 4);
}

Drafter::Tensor Drafter::tensor(const std::string &name) const {
    const Impl &I = *p_;
    Tensor t;
    auto lin = [&](const Lin &L) {
        t.data = [L.w contents], t.scale = L.s ? [L.s contents] : nullptr, t.rows = L.R, t.cols = L.K, t.type = L.type;
    };
    auto f32 = [&](id<MTLBuffer> b, int n) { t.data = [b contents], t.rows = 1, t.cols = n, t.type = 0; };
    if (name == "head8") return lin(I.head8), t;
    if (name == "embed") return t.data = (const uint8_t *)[I.embed contents] + I.embed_off, t.rows = I.c.vocab, t.cols = I.c.dim, t.type = 1, t;
    if (name == "main_proj") return lin(I.main_proj), t;
    if (name == "main_norm") return f32(I.main_norm, I.c.dim), t;
    if (name == "norm") return f32(I.norm_last, I.c.dim), t;
    if (name == "markov.embed") return t.data = [I.mk_embed contents], t.rows = I.c.vocab, t.cols = I.c.rank, t.type = 1, t;
    if (name == "markov.head") return t.data = [I.mk_head contents], t.rows = I.c.vocab, t.cols = I.c.rank, t.type = 1, t;
    const size_t dot = name.find('.');
    if (dot == std::string::npos) throw std::runtime_error("dspark: no tensor " + name);
    const int b = atoi(name.c_str());
    if (b < 0 || b >= (int)I.B.size()) throw std::runtime_error("dspark: no tensor " + name);
    const Block &B = I.B[b];
    const std::string k = name.substr(dot + 1);
    const size_t mix = (size_t)(2 + I.c.hc) * I.c.hc;
    if (k == "hc_attn_fn") return f32(B.hc_fn[0], (int)(mix * I.c.hc * I.c.dim)), t;
    if (k == "hc_ffn_fn") return f32(B.hc_fn[1], (int)(mix * I.c.hc * I.c.dim)), t;
    if (k == "hc_attn_scale") return f32(B.hc_scale[0], 3), t;
    if (k == "hc_ffn_scale") return f32(B.hc_scale[1], 3), t;
    if (k == "hc_attn_base") return f32(B.hc_base[0], (int)mix), t;
    if (k == "hc_ffn_base") return f32(B.hc_base[1], (int)mix), t;
    if (k == "attn_norm") return f32(B.norm[0], I.c.dim), t;
    if (k == "ffn_norm") return f32(B.norm[1], I.c.dim), t;
    if (k == "attn_sink") return f32(B.sinks, I.c.heads), t;
    if (k == "q_norm") return f32(B.q_norm, I.c.q_rank), t;
    if (k == "kv_norm") return f32(B.kv_norm, I.c.head_dim), t;
    if (k == "gate_bias") return f32(B.gate_bias, I.c.experts), t;
    if (k == "wq_a") return lin(B.wq_a), t;
    if (k == "wq_b") return lin(B.wq_b), t;
    if (k == "wkv") return lin(B.wkv), t;
    if (k == "wo_a") return lin(B.wo_a), t;
    if (k == "wo_b") return lin(B.wo_b), t;
    if (k == "gate") return lin(B.gate), t;
    if (k == "sh1") return lin(B.sh1), t;
    if (k == "sh3") return lin(B.sh3), t;
    if (k == "sh2") return lin(B.sh2), t;
    if (k == "experts") return t.data = [B.experts contents], t.rows = I.c.experts, t.cols = (int)I.slot->bytes, t.type = 3, t;
    throw std::runtime_error("dspark: no tensor " + name);
}

}  // namespace stbl::mac::dspark
