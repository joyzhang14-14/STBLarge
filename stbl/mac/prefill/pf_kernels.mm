// The prefill module's host side: the context stand-in, pipeline choice and dispatch of prefill.metal's kernels, and the
// grouping of a chunk's routes by expert.
#include "pf_kernels.h"

#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stbl::mac::prefill {

namespace {
// The kernels' source: embedded at build time when the module's Makefile has made build/prefill.metal.inc, else read at
// load from prefill.metal next to this file (STBL_MAC_PREFILL_DIR overrides the directory).
#if __has_include("build/prefill.metal.inc")
const char *kEmbedded =
#include "build/prefill.metal.inc"
    ;
#else
const char *kEmbedded = nullptr;
#endif
struct StblMetalSource {
    const char *name, *text;
};
extern "C" const StblMetalSource stbl_mac_metal_sources[] __attribute__((weak));  // the engine library's table
std::string kernel_source(std::string *err) {
    if (&stbl_mac_metal_sources != nullptr)
        for (const StblMetalSource *e = stbl_mac_metal_sources; e->name; e++) {
            const std::string n = e->name;
            if (n.size() >= 21 && n.compare(n.size() - 21, 21, "prefill/prefill.metal") == 0) return e->text;
        }
    if (kEmbedded) return kEmbedded;
    std::string dir = getenv("STBL_MAC_PREFILL_DIR") ? getenv("STBL_MAC_PREFILL_DIR") : std::string(__FILE__);
    if (!getenv("STBL_MAC_PREFILL_DIR")) dir = dir.substr(0, dir.find_last_of('/'));
    FILE *f = fopen((dir + "/prefill.metal").c_str(), "rb");
    if (!f) {
        if (err) *err = "prefill: cannot open " + dir + "/prefill.metal";
        return "";
    }
    std::string s;
    char b[65536];
    for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
    fclose(f);
    return s;
}

// must match prefill.metal
struct GemmP {
    int M, N, K, ldx, ldy, x_gk, y_gn, round_out, ksc;
};
struct ExpP {
    int D, I;
    float limit;
    int pad;
    uint64_t seg[6];
};

void set(id<MTLComputeCommandEncoder> enc, PfBuf b, int i) { [enc setBuffer:b.buf offset:b.off atIndex:i]; }
}  // namespace

bool pf_ctx_init_with(PfCtx &c, id<MTLDevice> dev, id<MTLCommandQueue> q, std::string *err) {
    c.dev = dev, c.queue = q;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;
    o.mathMode = MTLMathModeSafe;  // no fast-math reassociation or flush of the explicit arithmetic
    o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError *e = nil;
    const std::string src = kernel_source(err);
    if (src.empty()) return false;
    c.lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    if (!c.lib) {
        if (err) *err = e ? [[e description] UTF8String] : "library compile failed";
        return false;
    }
    return true;
}

bool pf_ctx_init(PfCtx &c, std::string *err) {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) {
        if (err) *err = "no Metal device";
        return false;
    }
    return pf_ctx_init_with(c, d, [d newCommandQueue], err);
}

id<MTLComputePipelineState> pf_pipe(PfCtx &c, const std::string &name) {
    auto it = c.pipes.find(name);
    if (it != c.pipes.end()) return it->second;
    id<MTLFunction> f = [c.lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) throw std::runtime_error("prefill: no kernel " + name);
    NSError *e = nil;
    id<MTLComputePipelineState> p = [c.dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) throw std::runtime_error("prefill: pipeline " + name + ": " + (e ? [[e description] UTF8String] : "?"));
    c.pipes[name] = p;
    return p;
}

id<MTLBuffer> pf_buf(PfCtx &c, size_t n) { return [c.dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared]; }

void pf_act_quant_fp8(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf x, PfBuf qb, PfBuf qf, size_t n) {
    if (n == 0) return;
    if (n % 32) throw std::runtime_error("pf_act_quant_fp8: n % 32 != 0");
    [enc setComputePipelineState:pf_pipe(c, "pf_act_quant_fp8")];
    set(enc, x, 0), set(enc, qb, 1);
    if (qf.buf) set(enc, qf, 2);
    else set(enc, qb, 2);
    const uint32_t p[4] = {(uint32_t)n, 0, qf.buf ? 1u : 0u, 0};
    [enc setBytes:p length:16 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void tile_dims(const char *t, int &bm, int &bn, int &nsg) {
    std::string s = t;
    if (s == "128x64") bm = 128, bn = 64, nsg = 4;
    else if (s == "64x64") bm = 64, bn = 64, nsg = 4;
    else if (s == "32x64") bm = 32, bn = 64, nsg = 4;
    else if (s == "256x64") bm = 256, bn = 64, nsg = 8;
    else if (s == "128x128") bm = 128, bn = 128, nsg = 8;
    else throw std::runtime_error("prefill: unknown tile " + s);
}

void pf_gemm(PfCtx &c, id<MTLComputeCommandEncoder> enc, const PfGemm &g) {
    if (g.M <= 0) return;
    if (g.K % 64 || g.N <= 0) throw std::runtime_error("pf_gemm: K % 64 != 0 or N <= 0");
    const char *tile = g.tile;
    if (!tile) tile = g.M >= 1024 ? "256x64" : g.M > 64 ? "128x64" : g.M > 32 ? "64x64" : "32x64";
    int bm, bn, nsg;
    tile_dims(tile, bm, bn, nsg);
    static const char *xn[] = {"bf16", "f16", "f32"}, *wn[] = {"fp8", "bf16"};
    if (g.wt == PF_W_BF16 && g.xt == PF_X_F16) throw std::runtime_error("pf_gemm: f16 x bf16 not built");
    const std::string name = std::string("pf_gemm_") + xn[g.xt] + "_" + wn[g.wt] + "_" + tile;
    [enc setComputePipelineState:pf_pipe(c, name)];
    GemmP p{g.M, g.N, g.K, g.ldx ? g.ldx : g.K * g.groups, g.ldy ? g.ldy : g.N * g.groups, g.x_gk, g.y_gn, g.round_out ? 1 : 0, g.K / 32};
    set(enc, g.x, 0), set(enc, g.w, 1), set(enc, g.wt == PF_W_FP8 ? g.scale : g.w, 2), set(enc, g.y, 3);
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((g.N + bn - 1) / bn, (g.M + bm - 1) / bm, g.groups) threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
}

PfExpertBatch pf_group_routes(const int *ids, const float *weights, int n, int topk, int n_experts) {
    PfExpertBatch b;
    b.topk = topk;
    std::vector<int> count(n_experts, 0);
    for (int i = 0; i < n * topk; i++) {
        if (ids[i] < 0 || ids[i] >= n_experts) throw std::runtime_error("pf_group_routes: expert id out of range");
        count[ids[i]]++;
    }
    std::vector<int> start(n_experts, 0);
    int q = 0;
    for (int e = 0; e < n_experts; e++) {
        start[e] = q;
        if (count[e]) {
            b.expert.push_back(e), b.q0.push_back(q), b.cnt.push_back(count[e]);
            b.widest = std::max(b.widest, count[e]);
        }
        q += count[e];
    }
    b.xi.resize(q), b.yi.resize(q), b.wt.resize(q);
    for (int j = 0; j < n; j++)
        for (int r = 0; r < topk; r++) {
            const int e = ids[j * topk + r], at = start[e]++;
            b.xi[at] = j, b.yi[at] = j * topk + r, b.wt[at] = weights[j * topk + r];
        }
    return b;
}

PfSlotLayout pf_slot_layout_packed(int D, int I) {
    PfSlotLayout l;
    const uint64_t c13 = (uint64_t)I * D / 2, s13 = (uint64_t)I * D / 32, c2 = (uint64_t)D * I / 2, s2 = (uint64_t)D * I / 32;
    l.seg[0] = 0, l.seg[1] = c13, l.seg[2] = c13 + s13, l.seg[3] = 2 * c13 + s13, l.seg[4] = 2 * c13 + 2 * s13, l.seg[5] = 2 * c13 + 2 * s13 + c2;
    l.bytes = l.seg[5] + s2;
    return l;
}

PfSlotLayout pf_slot_layout_checkpoint(int D, int I) {
    PfSlotLayout l;
    const uint64_t c13 = (uint64_t)I * D / 2, s13 = (uint64_t)I * D / 32, c2 = (uint64_t)D * I / 2, s2 = (uint64_t)D * I / 32;
    l.seg[0] = 0, l.seg[4] = c13, l.seg[2] = c13 + c2;                         // codes w1, w2, w3
    l.seg[1] = 2 * c13 + c2, l.seg[5] = 2 * c13 + c2 + s13, l.seg[3] = 2 * c13 + c2 + s13 + s2;  // scales w1, w2, w3
    l.bytes = 2 * c13 + c2 + 2 * s13 + s2;
    return l;
}

void pf_gather_rows(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf x, PfBuf xi, PfBuf xg, int rows, int k) {
    if (rows <= 0) return;
    [enc setComputePipelineState:pf_pipe(c, "pf_gather_rows")];
    set(enc, x, 0), set(enc, xi, 1), set(enc, xg, 2);
    const uint32_t p[2] = {(uint32_t)k, (uint32_t)rows};
    [enc setBytes:p length:8 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(k / 4, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pf_expert_tiles(const std::vector<int> &cnt, std::vector<int> &items, int cls[5], int force_rows) {
    static const int rows[4] = {32, 64, 128, 256};
    std::vector<int> by[4];
    for (int e = 0; e < (int)cnt.size(); e++) {
        if (force_rows) {
            const int c = force_rows == 32 ? 0 : force_rows == 64 ? 1 : force_rows == 128 ? 2 : 3;
            for (int m = 0; m < cnt[e]; m += force_rows) by[c].push_back(e), by[c].push_back(m);
            continue;
        }
        int m = 0;
        for (; cnt[e] - m >= 256; m += 256) by[3].push_back(e), by[3].push_back(m);
        const int r = cnt[e] - m;
        if (r > 0) {
            const int c = r <= 32 ? 0 : r <= 64 ? 1 : r <= 128 ? 2 : 3;
            by[c].push_back(e), by[c].push_back(m);
        }
    }
    items.clear();
    for (int c = 0; c < 4; c++) {
        cls[c] = (int)items.size() / 2;
        items.insert(items.end(), by[c].begin(), by[c].end());
    }
    cls[4] = (int)items.size() / 2;
    (void)rows;
}

void pf_experts(PfCtx &c, id<MTLComputeCommandEncoder> enc, const PfExperts &e) {
    if (e.ne <= 0) return;
    static const char *tiles[4] = {"32x64", "64x64", "128x64", "256x64"};
    static const int nsgs[4] = {4, 4, 4, 8};
    ExpP p{e.D, e.I, e.limit, 0, {e.lay.seg[0], e.lay.seg[1], e.lay.seg[2], e.lay.seg[3], e.lay.seg[4], e.lay.seg[5]}};
    auto product = [&](const char *kind, PfBuf in, PfBuf out, int nout) {
        for (int t = 0; t < 4; t++) {
            const int n = e.cls[t + 1] - e.cls[t];
            if (!n) continue;
            [enc setComputePipelineState:pf_pipe(c, std::string("pf_exp_") + kind + "_" + tiles[t])];
            set(enc, in, 0), set(enc, e.slots, 1), set(enc, e.off, 2), set(enc, e.q0, 3), set(enc, e.cnt, 4), set(enc, e.yi, 5), set(enc, out, 6);
            [enc setBytes:&p length:sizeof p atIndex:7];
            set(enc, PfBuf{e.items.buf, e.items.off + (size_t)e.cls[t] * 8}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(nout / 64, n, 1) threadsPerThreadgroup:MTLSizeMake(32 * nsgs[t], 1, 1)];
        }
    };
    product("gu", e.xg, e.gu, 2 * e.I);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:pf_pipe(c, "pf_swiglu_quant")];
    set(enc, e.gu, 0), set(enc, e.wt, 1), set(enc, e.midq, 2), set(enc, e.mid.buf ? e.mid : e.gu, 3);
    uint32_t lim;
    memcpy(&lim, &e.limit, 4);
    const uint32_t sp[4] = {(uint32_t)e.Q, (uint32_t)e.I, e.mid.buf ? 1u : 0u, lim};
    [enc setBytes:sp length:16 atIndex:4];
    [enc dispatchThreads:MTLSizeMake((size_t)e.Q * e.I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    product("dn", e.midq, e.eo, e.D);
}

void pf_moe_sum(PfCtx &c, id<MTLComputeCommandEncoder> enc, PfBuf eo, PfBuf shared, PfBuf out, int n, int topk, int dim) {
    if (n <= 0) return;
    [enc setComputePipelineState:pf_pipe(c, "pf_moe_sum")];
    set(enc, eo, 0), set(enc, shared, 1), set(enc, out, 2);
    const uint32_t p[4] = {(uint32_t)n, (uint32_t)topk, (uint32_t)dim, 0};
    [enc setBytes:p length:16 atIndex:3];
    [enc dispatchThreads:MTLSizeMake((size_t)n * dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace stbl::mac::prefill
