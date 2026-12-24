// The vision tower on Metal (vision.h): weights, the encode's dispatches, the span's assembly.
#include "vision/vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "prefill/pf_kernels.h"

namespace stbl::mac::vision {

using prefill::PfBuf;
using prefill::PfGemm;

namespace {

struct StblMetalSource {
    const char *name, *text;
};
extern "C" const StblMetalSource stbl_mac_metal_sources[] __attribute__((weak));  // the engine library's table

// vision.metal: the library's embedded copy, else the file beside this source (STBL_MAC_VISION_DIR overrides)
std::string kernel_source(std::string &err) {
    if (&stbl_mac_metal_sources != nullptr)
        for (const StblMetalSource *e = stbl_mac_metal_sources; e->name; e++) {
            const std::string n = e->name;
            if (n.size() >= 19 && n.compare(n.size() - 19, 19, "vision/vision.metal") == 0) return e->text;
        }
    std::string dir = getenv("STBL_MAC_VISION_DIR") ? getenv("STBL_MAC_VISION_DIR") : std::string(__FILE__);
    if (!getenv("STBL_MAC_VISION_DIR")) dir = dir.substr(0, dir.find_last_of('/'));
    FILE *f = fopen((dir + "/vision.metal").c_str(), "rb");
    if (!f) {
        err = "vision: cannot open " + dir + "/vision.metal";
        return "";
    }
    std::string s;
    char b[65536];
    for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
    fclose(f);
    return s;
}

const char *kPrefixes[] = {"vision.", "aligner.", "image_start", "image_newline", "image_end"};
bool is_vision(const std::string &n) {
    for (const char *p : kPrefixes)
        if (n.rfind(p, 0) == 0) return true;
    return false;
}

struct Block {
    id<MTLBuffer> norm1, wqkv_w, wqkv_b, wo_w, wo_b, norm2, w1, w2;
};

PfBuf B(id<MTLBuffer> b, size_t off = 0) { return PfBuf{b, off}; }

}  // namespace

struct Vision {
    Ctx *cx = nullptr;
    prefill::PfCtx *pk = nullptr;  // pf_gemm
    prefill::PfCtx vk;             // vision.metal
    int L = 0, D = 0, H = 0, I = 0, P = 0, r = 0, O = 0, kin = 0, kp = 0;
    id<MTLBuffer> inv_freq, patch_w, patch_b, norm, a_w1, a_b1, a_w2, a_b2;
    std::vector<Block> blocks;
    std::vector<uint16_t> start, newline, end;
    size_t bytes = 0;
};

size_t weight_bytes(const st::Model &k, const ModelCfg &c) {
    if (!c.vision) return 0;
    size_t b = 0;
    for (const st::Tensor &t : k.tensors())
        if (is_vision(t.name)) b += t.nbytes;
    if (!b) return 0;
    const size_t kin = (size_t)3 * c.vis_patch * c.vis_patch, kp = (kin + 63) / 64 * 64;
    b += (size_t)c.vis_dim * (kp - kin) * 2;  // the padded patch embedding
    b += (size_t)c.vis_layers * 2 * c.vis_dim * 2 + c.vis_dim * 2;  // norms held in FP32 (stored BF16)
    return b;
}

size_t workspace_bytes(const ModelCfg &c) {
    const size_t r = c.vis_down, N = (size_t)std::max(1, c.vis_max_tokens) * r * r, Np = (N + 63) / 64 * 64;
    const size_t D = c.vis_dim, I = c.vis_inter, kin = (size_t)3 * c.vis_patch * c.vis_patch, kp = (kin + 63) / 64 * 64;
    const size_t vit = N * kin * 4 + N * kp * 2 + 2 * N * D * 2 + N * 3 * D * 4 + 3 * Np * D * 2 + N * D * 2 + N * 2 * I * 4 + N * I * 2;
    const size_t no = c.vis_max_tokens, O = c.dim;
    return vit + no * D * r * r * 2 + no * O * 4 + 2 * no * O * 2;
}

bool present(const st::Model &k, const ModelCfg &c, std::string &why) {
    if (!c.vision) {
        why = "config.json has no vision_config";
        return false;
    }
    std::vector<std::string> need = {"vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias", "vision.norm.weight",
                                     "aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias",
                                     "image_start", "image_newline", "image_end"};
    for (int i = 0; i < c.vis_layers; i++)
        for (const char *s : {"norm1.weight", "attn.wqkv.weight", "attn.wqkv.bias", "attn.wo.weight", "attn.wo.bias", "norm2.weight",
                              "mlp.w1.weight", "mlp.w2.weight"})
            need.push_back("vision.blocks." + std::to_string(i) + "." + s);
    for (const std::string &n : need)
        if (!k.find(n)) {
            why = "the checkpoint has no " + n;
            return false;
        }
    return true;
}

namespace {

// a BF16 tensor of `elems` values into a new buffer as stored
id<MTLBuffer> load_bf16(Vision *v, st::Model *k, const std::string &name, size_t elems) {
    const st::Tensor &t = k->need(name);
    if (t.dtype != st::DType::BF16 || (size_t)t.numel() != elems)
        throw std::runtime_error("vision: " + name + ": expected BF16 of " + std::to_string(elems) + " values");
    id<MTLBuffer> b = ctx_alloc(v->cx, t.nbytes, name.c_str());
    std::string e;
    if (!k->read(t, buf_ptr(b), 0, t.nbytes, &e)) throw std::runtime_error("vision: " + name + ": " + e);
    v->bytes += t.nbytes;
    return b;
}

// a BF16 or FP32 vector as FP32
id<MTLBuffer> load_f32(Vision *v, st::Model *k, const std::string &name, size_t elems) {
    const st::Tensor &t = k->need(name);
    if ((size_t)t.numel() != elems) throw std::runtime_error("vision: " + name + ": unexpected shape");
    id<MTLBuffer> b = ctx_alloc(v->cx, elems * 4, name.c_str());
    float *f = buf_as<float>(b);
    std::string e;
    if (t.dtype == st::DType::F32) {
        if (!k->read(t, f, 0, t.nbytes, &e)) throw std::runtime_error("vision: " + name + ": " + e);
    } else if (t.dtype == st::DType::BF16) {
        std::vector<uint16_t> h(elems);
        if (!k->read(t, h.data(), 0, t.nbytes, &e)) throw std::runtime_error("vision: " + name + ": " + e);
        for (size_t i = 0; i < elems; i++) {
            const uint32_t u = (uint32_t)h[i] << 16;
            memcpy(&f[i], &u, 4);
        }
    } else {
        throw std::runtime_error("vision: " + name + ": expected BF16 or F32");
    }
    v->bytes += elems * 4;
    return b;
}

std::vector<uint16_t> load_host(st::Model *k, const std::string &name, size_t elems) {
    const st::Tensor &t = k->need(name);
    if (t.dtype != st::DType::BF16 || (size_t)t.numel() != elems) throw std::runtime_error("vision: " + name + ": expected BF16");
    std::vector<uint16_t> h(elems);
    std::string e;
    if (!k->read(t, h.data(), 0, t.nbytes, &e)) throw std::runtime_error("vision: " + name + ": " + e);
    return h;
}

}  // namespace

Vision *open(Ctx *c, st::Model *k, const ModelCfg &cfg, prefill::PfCtx *pk, std::string &err) {
    try {
        if (!pk) throw std::runtime_error("vision: needs the prefill module's kernels (pf_gemm)");
        std::string why;
        if (!present(*k, cfg, why)) throw std::runtime_error("vision: " + why);
        const auto t0 = std::chrono::steady_clock::now();
        auto v = std::make_unique<Vision>();
        v->cx = c, v->pk = pk;
        v->L = cfg.vis_layers, v->D = cfg.vis_dim, v->H = cfg.vis_heads, v->I = cfg.vis_inter, v->P = cfg.vis_patch, v->r = cfg.vis_down;
        v->O = cfg.dim;
        if (v->D % v->H || v->D / v->H != 64) throw std::runtime_error("vision: the attention is written for head dim 64");
        if (v->D % 64 || v->I % 64 || v->O % 64) throw std::runtime_error("vision: dims must be multiples of 64");
        v->kin = 3 * v->P * v->P, v->kp = (v->kin + 63) / 64 * 64;
        // vision.metal
        {
            const std::string src = kernel_source(err);
            if (src.empty()) return nullptr;
            v->vk.dev = c->dev, v->vk.queue = c->queue;
            MTLCompileOptions *o = [MTLCompileOptions new];
            o.languageVersion = MTLLanguageVersion4_0;
            o.mathMode = MTLMathModeSafe;
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            NSError *e = nil;
            v->vk.lib = [c->dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
            if (!v->vk.lib) throw std::runtime_error(std::string("vision: vision.metal: ") + (e ? [[e description] UTF8String] : "compile failed"));
        }
        const int hd = v->D / v->H, rope = hd / 2, half = rope / 2;
        v->inv_freq = ctx_alloc(c, half * 4, "vision inv_freq");
        for (int i = 0; i < half; i++) buf_as<float>(v->inv_freq)[i] = 1.0f / powf(cfg.vis_theta, (2.0f * (float)i) / (float)rope);
        // the patch embedding padded from kin to kp inputs (zeros)
        {
            const std::vector<uint16_t> w = load_host(k, "vision.patch_embed.proj.weight", (size_t)v->D * v->kin);
            v->patch_w = ctx_alloc(c, (size_t)v->D * v->kp * 2, "vision patch_w");
            uint16_t *d = buf_as<uint16_t>(v->patch_w);
            memset(d, 0, (size_t)v->D * v->kp * 2);
            for (int i = 0; i < v->D; i++) memcpy(d + (size_t)i * v->kp, w.data() + (size_t)i * v->kin, (size_t)v->kin * 2);
            v->bytes += (size_t)v->D * v->kp * 2;
        }
        v->patch_b = load_bf16(v.get(), k, "vision.patch_embed.proj.bias", v->D);
        v->blocks.resize(v->L);
        for (int i = 0; i < v->L; i++) {
            const std::string p = "vision.blocks." + std::to_string(i) + ".";
            Block &b = v->blocks[i];
            const size_t D = v->D, I = v->I;
            b.norm1 = load_f32(v.get(), k, p + "norm1.weight", D);
            b.wqkv_w = load_bf16(v.get(), k, p + "attn.wqkv.weight", 3 * D * D);
            b.wqkv_b = load_bf16(v.get(), k, p + "attn.wqkv.bias", 3 * D);
            b.wo_w = load_bf16(v.get(), k, p + "attn.wo.weight", D * D);
            b.wo_b = load_bf16(v.get(), k, p + "attn.wo.bias", D);
            b.norm2 = load_f32(v.get(), k, p + "norm2.weight", D);
            b.w1 = load_bf16(v.get(), k, p + "mlp.w1.weight", 2 * I * D);
            b.w2 = load_bf16(v.get(), k, p + "mlp.w2.weight", D * I);
        }
        v->norm = load_f32(v.get(), k, "vision.norm.weight", v->D);
        const size_t ain = (size_t)v->D * v->r * v->r;
        v->a_w1 = load_bf16(v.get(), k, "aligner.w1.weight", (size_t)v->O * ain);
        v->a_b1 = load_bf16(v.get(), k, "aligner.w1.bias", v->O);
        v->a_w2 = load_bf16(v.get(), k, "aligner.w2.weight", (size_t)v->O * v->O);
        v->a_b2 = load_bf16(v.get(), k, "aligner.w2.bias", v->O);
        v->start = load_host(k, "image_start", v->O), v->newline = load_host(k, "image_newline", v->O), v->end = load_host(k, "image_end", v->O);
        v->bytes += 3 * (size_t)v->O * 2;
        fprintf(stderr, "stbl: vision tower loaded (%d blocks, %.1f MiB) in %.2f s\n", v->L, v->bytes / 1048576.0,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return v.release();
    } catch (const std::exception &e) {
        err = e.what();
        return nullptr;
    }
}

void close(Vision *v) { delete v; }

size_t resident_bytes(const Vision *v) { return v ? v->bytes : 0; }

namespace {

void barrier(id<MTLComputeCommandEncoder> e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

void dispatch1d(id<MTLComputeCommandEncoder> e, size_t n) {
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// y [M][N] FP32 = x [M][K] BF16 . w [N][K]^T BF16 (round_out: the outputs BF16-rounded, as cuBLAS's BF16 output)
void gemm(Vision *v, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y, int M, int N, int K,
          bool round_out = false) {
    PfGemm g;
    g.x = B(x), g.w = B(w), g.y = B(y);
    g.xt = prefill::PF_X_BF16, g.wt = prefill::PF_W_BF16;
    g.M = M, g.N = N, g.K = K, g.round_out = round_out;
    prefill::pf_gemm(*v->pk, e, g);
    barrier(e);
}

}  // namespace

void encode(Vision *v, const float *patches, int n_h, int n_w, const int *types, int n_span, uint16_t *out) {
    if (!v) throw std::runtime_error("vision: the tower is not open");
    if (!patches || !types || !out) throw std::runtime_error("vision: null buffer");
    if (n_h <= 0 || n_w <= 0 || n_h > 512 || n_w > 512) throw std::runtime_error("vision: invalid patch grid dimensions");
    const int N = n_h * n_w;
    if (N > 65536) throw std::runtime_error("vision: too many ViT patches (" + std::to_string(N) + ")");
    const int D = v->D, H = v->H, I = v->I, r = v->r, O = v->O, kin = v->kin, kp = v->kp;
    const int gh = (n_h + r - 1) / r, gw = (n_w + r - 1) / r, no = gh * gw;
    if (n_span <= 0) throw std::runtime_error("vision: empty image span");
    std::vector<int> row(n_span, -1);
    int cnt = 0;
    for (int s = 0; s < n_span; s++) {
        if (types[s] == kImage) row[s] = cnt++;
        else if (types[s] != kStart && types[s] != kNewLine && types[s] != kEnd)
            throw std::runtime_error("vision: invalid token type " + std::to_string(types[s]));
    }
    if (cnt != no)
        throw std::runtime_error("vision: IMAGE slot count (" + std::to_string(cnt) + ") != aligned grid (" + std::to_string(no) + ")");
    const int Np = (N + 63) / 64 * 64;
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        Ctx *c = v->cx;
        auto A = [&](size_t bytes) { return ctx_alloc(c, std::max<size_t>(bytes, 16), "vision scratch"); };
        id<MTLBuffer> pf = ctx_upload(c, patches, (size_t)N * kin * 4, "vision patches");
        id<MTLBuffer> pb = A((size_t)N * kp * 2), x = A((size_t)N * D * 2), xn = A((size_t)N * D * 2), y = A((size_t)N * 3 * D * 4);
        id<MTLBuffer> q = A((size_t)H * Np * 64 * 2), k = A((size_t)H * Np * 64 * 2), vv = A((size_t)H * Np * 64 * 2);
        id<MTLBuffer> gu = A((size_t)N * 2 * I * 4), mid = A((size_t)N * I * 2);
        memset(buf_ptr(q), 0, [q length]), memset(buf_ptr(k), 0, [k length]), memset(buf_ptr(vv), 0, [vv length]);  // rows past N
        const size_t ain = (size_t)D * r * r;
        id<MTLBuffer> unf = A((size_t)no * ain * 2), af = A((size_t)no * O * 4), a1 = A((size_t)no * O * 2), al = A((size_t)no * O * 2);
        auto pipe = [&](const char *n) { return prefill::pf_pipe(v->vk, n); };
        Step s = step_begin(c);
        id<MTLComputeCommandEncoder> e = step_encoder(s);
        // 1. patch embedding
        {
            [e setComputePipelineState:pipe("v_patches_bf16")];
            [e setBuffer:pf offset:0 atIndex:0];
            [e setBuffer:pb offset:0 atIndex:1];
            const uint32_t a[4] = {(uint32_t)N, (uint32_t)kin, (uint32_t)kp, 0};
            [e setBytes:a length:16 atIndex:2];
            dispatch1d(e, (size_t)N * kp);
            barrier(e);
            gemm(v, e, pb, v->patch_w, y, N, D, kp);
            [e setComputePipelineState:pipe("v_bias")];
            [e setBuffer:y offset:0 atIndex:0];
            [e setBuffer:v->patch_b offset:0 atIndex:1];
            [e setBuffer:x offset:0 atIndex:2];
            const uint32_t b[2] = {(uint32_t)N, (uint32_t)D};
            [e setBytes:b length:8 atIndex:3];
            dispatch1d(e, (size_t)N * D);
            barrier(e);
        }
        const float eps = 1e-6f;
        auto rmsnorm = [&](id<MTLBuffer> in, id<MTLBuffer> w, id<MTLBuffer> o) {
            [e setComputePipelineState:pipe("v_rmsnorm")];
            [e setBuffer:in offset:0 atIndex:0];
            [e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:o offset:0 atIndex:2];
            const uint32_t a[2] = {(uint32_t)N, (uint32_t)D};
            [e setBytes:a length:8 atIndex:3];
            [e setBytes:&eps length:4 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(e);
        };
        const float scale = (float)(1.0 / sqrt(64.0));
        const float sl2 = (float)((double)scale * 1.4426950408889634074);
        uint32_t sl2b;
        memcpy(&sl2b, &sl2, 4);
        // 2. the ViT blocks
        for (int l = 0; l < v->L; l++) {
            const Block &b = v->blocks[l];
            rmsnorm(x, b.norm1, xn);
            gemm(v, e, xn, b.wqkv_w, y, N, 3 * D, D);
            [e setComputePipelineState:pipe("v_qkv_rope")];
            [e setBuffer:y offset:0 atIndex:0];
            [e setBuffer:b.wqkv_b offset:0 atIndex:1];
            [e setBuffer:v->inv_freq offset:0 atIndex:2];
            [e setBuffer:q offset:0 atIndex:3];
            [e setBuffer:k offset:0 atIndex:4];
            [e setBuffer:vv offset:0 atIndex:5];
            const uint32_t qa[4] = {(uint32_t)n_h, (uint32_t)n_w, (uint32_t)H, (uint32_t)Np};
            [e setBytes:qa length:16 atIndex:6];
            [e dispatchThreads:MTLSizeMake(32, N, H) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            barrier(e);
            [e setComputePipelineState:pipe("v_attn")];
            [e setBuffer:q offset:0 atIndex:0];
            [e setBuffer:k offset:0 atIndex:1];
            [e setBuffer:vv offset:0 atIndex:2];
            [e setBuffer:xn offset:0 atIndex:3];
            const uint32_t aa[4] = {(uint32_t)N, (uint32_t)Np, (uint32_t)H, sl2b};
            [e setBytes:aa length:16 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(Np / 64, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(e);
            gemm(v, e, xn, b.wo_w, y, N, D, D);
            [e setComputePipelineState:pipe("v_bias_res")];
            [e setBuffer:y offset:0 atIndex:0];
            [e setBuffer:b.wo_b offset:0 atIndex:1];
            [e setBuffer:x offset:0 atIndex:2];
            const uint32_t ba[2] = {(uint32_t)N, (uint32_t)D};
            [e setBytes:ba length:8 atIndex:3];
            dispatch1d(e, (size_t)N * D);
            barrier(e);
            rmsnorm(x, b.norm2, xn);
            gemm(v, e, xn, b.w1, gu, N, 2 * I, D, true);
            [e setComputePipelineState:pipe("v_swiglu")];
            [e setBuffer:gu offset:0 atIndex:0];
            [e setBuffer:mid offset:0 atIndex:1];
            const uint32_t sa[2] = {(uint32_t)N, (uint32_t)I};
            [e setBytes:sa length:8 atIndex:2];
            dispatch1d(e, (size_t)N * I);
            barrier(e);
            gemm(v, e, mid, b.w2, y, N, D, I, true);
            [e setComputePipelineState:pipe("v_add_res")];
            [e setBuffer:y offset:0 atIndex:0];
            [e setBuffer:x offset:0 atIndex:1];
            const uint32_t nn = (uint32_t)((size_t)N * D);
            [e setBytes:&nn length:4 atIndex:2];
            dispatch1d(e, (size_t)N * D);
            barrier(e);
            if ((l & 7) == 7 && l + 1 < v->L) {  // a command buffer every 8 blocks (a long one trips the GPU's watchdog)
                step_commit(s);
                s = step_begin(c);
                e = step_encoder(s);
            }
        }
        // 3. the final norm, 4. the Aligner
        rmsnorm(x, v->norm, xn);
        {
            [e setComputePipelineState:pipe("v_unfold")];
            [e setBuffer:xn offset:0 atIndex:0];
            [e setBuffer:unf offset:0 atIndex:1];
            const uint32_t a[4] = {(uint32_t)n_h, (uint32_t)n_w, (uint32_t)D, (uint32_t)r};
            const uint32_t g[2] = {(uint32_t)gh, (uint32_t)gw};
            [e setBytes:a length:16 atIndex:2];
            [e setBytes:g length:8 atIndex:3];
            dispatch1d(e, (size_t)no * ain);
            barrier(e);
            gemm(v, e, unf, v->a_w1, af, no, O, (int)ain);
            [e setComputePipelineState:pipe("v_bias_gelu")];
            [e setBuffer:af offset:0 atIndex:0];
            [e setBuffer:v->a_b1 offset:0 atIndex:1];
            [e setBuffer:a1 offset:0 atIndex:2];
            const uint32_t b[2] = {(uint32_t)no, (uint32_t)O};
            [e setBytes:b length:8 atIndex:3];
            dispatch1d(e, (size_t)no * O);
            barrier(e);
            gemm(v, e, a1, v->a_w2, af, no, O, O);
            [e setComputePipelineState:pipe("v_bias")];
            [e setBuffer:af offset:0 atIndex:0];
            [e setBuffer:v->a_b2 offset:0 atIndex:1];
            [e setBuffer:al offset:0 atIndex:2];
            [e setBytes:b length:8 atIndex:3];
            dispatch1d(e, (size_t)no * O);
        }
        step_wait(s);
        if (s.cb.status == MTLCommandBufferStatusError)
            throw std::runtime_error(std::string("vision: GPU error: ") + (s.cb.error ? [[s.cb.error description] UTF8String] : "?"));
        // 5. the span: the delimiters and the aligned rows in order
        const uint16_t *alh = buf_as<const uint16_t>(al);
        for (int sp = 0; sp < n_span; sp++) {
            const uint16_t *src = types[sp] == kStart ? v->start.data() : types[sp] == kNewLine ? v->newline.data()
                                  : types[sp] == kEnd   ? v->end.data() : alh + (size_t)row[sp] * O;
            memcpy(out + (size_t)sp * O, src, (size_t)O * 2);
        }
    }
    if (getenv("STBL_VISION_VERBOSE"))
        fprintf(stderr, "stbl: vision: encoded %d x %d patches (%d tokens) in %.3f s\n", n_h, n_w, n_span,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace stbl::mac::vision
