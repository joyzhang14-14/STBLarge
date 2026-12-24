// tests/mac/core/test_real.mm: the real checkpoint through core end to end. Maps a whole shard (7.4 GB) and wraps the
// mapping as one no-copy MTLBuffer; the GPU dequantizes real tensors in place (tensor offsets are only 8-byte aligned,
// so kernels take byte offsets and read bytes): an FP8 E4M3 weight with its 32x32 UE8M0 block scales
// (layers.L.attn.wkv), and one routed expert's FP4 w1/w2/w3 with their 1x32 scales; compared bit for bit with a CPU
// decode of pread bytes. Skipped when the shard is absent. STBL_MODEL_DIR overrides the model dir.
#include "../../../stbl/mac/core/mac_ctx.h"
#include "../../../stbl/mac/core/safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace stbl::mac;

static int fails = 0;
#define CHECK(c, ...)                                                                                                   \
    do {                                                                                                                \
        if (!(c)) {                                                                                                     \
            if (fails < 10) fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__), fprintf(stderr, __VA_ARGS__),          \
                fprintf(stderr, "\n");                                                                                  \
            fails++;                                                                                                    \
        }                                                                                                               \
    } while (0)

static float cpu_e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
static float cpu_e8m0(uint8_t s) { return std::ldexp(1.0f, (int)s - 127); }
static float cpu_e2m1(unsigned c) {
    static const float t[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8) ? -t[c & 7] : t[c & 7];
}

static const char *kSrc = R"(
#include "formats.metal.h"
using namespace stbl_fmt;
struct P { ulong w_off, s_off; uint rows, cols, scale_cols, block_rows; };
// FP8 weight [rows][cols], UE8M0 scale [rows / block_rows][cols / 32] -> float
kernel void deq_fp8(device const uchar *shard [[buffer(0)]], device float *out [[buffer(1)]],
                    constant P &p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.cols || g.y >= p.rows) return;
    uchar w = shard[p.w_off + (ulong)g.y * p.cols + g.x];
    uchar s = shard[p.s_off + (ulong)(g.y / p.block_rows) * p.scale_cols + g.x / 32];
    out[(ulong)g.y * p.cols + g.x] = fp8_e4m3_to_float(w) * ue8m0_to_float(s);
}
// FP4 weight I8 [rows][cols / 2] (low nibble first), UE8M0 scale [rows][cols / 32] -> float
kernel void deq_fp4(device const uchar *shard [[buffer(0)]], device float *out [[buffer(1)]],
                    constant P &p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.cols / 2 || g.y >= p.rows) return;
    uchar b = shard[p.w_off + (ulong)g.y * (p.cols / 2) + g.x];
    float sc = ue8m0_to_float(shard[p.s_off + (ulong)g.y * p.scale_cols + (2 * g.x) / 32]);
    float2 v = fp4x2_to_float2(b);
    out[(ulong)g.y * p.cols + 2 * g.x] = v.x * sc;
    out[(ulong)g.y * p.cols + 2 * g.x + 1] = v.y * sc;
}
)";
struct P {
    uint64_t w_off, s_off;
    uint32_t rows, cols, scale_cols, block_rows;
};

int main() {
    const char *d = getenv("STBL_MODEL_DIR");
    const std::string dir = d && d[0] ? d : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
    st::Model m;
    std::string err;
    if (!m.open(dir, &err)) {
        printf("real: skipped (%s)\n", err.c_str());
        return 0;
    }
    const int L = 3;  // layer 3: its dense weights and its experts live in one shard
    const std::string wn = "layers." + std::to_string(L) + ".attn.wkv.weight";
    const st::Tensor *w = m.find(wn), *ws = m.find("layers.3.attn.wkv.scale");
    const st::Tensor *e[3] = {m.find("layers.3.ffn.experts.7.w1.weight"), m.find("layers.3.ffn.experts.7.w2.weight"),
                              m.find("layers.3.ffn.experts.7.w3.weight")};
    const st::Tensor *es[3] = {m.find("layers.3.ffn.experts.7.w1.scale"), m.find("layers.3.ffn.experts.7.w2.scale"),
                               m.find("layers.3.ffn.experts.7.w3.scale")};
    if (!w || !ws || !m.readable(*w) || !e[0] || !m.readable(*e[0])) {
        printf("real: skipped (layer 3 shard not complete)\n");
        return 0;
    }
    CHECK(w->shard == e[0]->shard, "layer 3 attention and experts in different shards");
    Ctx &c = ctx_default();
    const double t0 = now_s();
    const uint8_t *map = m.map_shard(w->shard);
    const size_t len = m.shards()[w->shard].file_size;
    id<MTLBuffer> sb = ctx_wrap(&c, (void *)map, len, "shard");
    const double t_wrap = now_s() - t0;
    CHECK(sb != nil, "wrapping a %zu-byte mmap failed (maxBufferLength %llu)", len,
          (unsigned long long)c.dev.maxBufferLength);
    if (!sb) return 1;
    id<MTLLibrary> lib = ctx_library_source(&c, "test_real", kSrc);

    // FP8 wkv [512][5120], scale [16][160]
    {
        P p{w->offset, ws->offset, (uint32_t)w->shape[0], (uint32_t)w->shape[1], (uint32_t)ws->shape[1], 32};
        const size_t n = (size_t)p.rows * p.cols;
        id<MTLBuffer> out = ctx_alloc(&c, n * 4);
        Step s = step_begin(&c);
        auto en = step_encoder(s);
        set_buffers(en, {sb, out});
        set_value(en, p, 2);
        en.label = @"deq_fp8";
        [en setComputePipelineState:ctx_pipeline(&c, lib, "deq_fp8")];
        [en dispatchThreads:MTLSizeMake(p.cols, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        step_run(s);
        std::vector<uint8_t> q(w->nbytes), sc(ws->nbytes);
        CHECK(m.read(*w, q.data()) && m.read(*ws, sc.data()), "pread");
        for (size_t i = 0; i < n; i++) {
            const size_t r = i / p.cols, col = i % p.cols;
            const float ref = cpu_e4m3(q[i]) * cpu_e8m0(sc[(r / 32) * p.scale_cols + col / 32]);
            CHECK(buf_as<float>(out)[i] == ref, "%s[%zu,%zu] gpu %g cpu %g", wn.c_str(), r, col, buf_as<float>(out)[i], ref);
        }
        printf("real: %s FP8 x 32x32 UE8M0, %zu values: %s\n", wn.c_str(), n, fails ? "FAIL" : "ok");
    }
    // FP4 expert 7: w1, w2, w3
    for (int k = 0; k < 3; k++) {
        P p{e[k]->offset, es[k]->offset, (uint32_t)e[k]->shape[0], (uint32_t)e[k]->shape[1] * 2,
            (uint32_t)es[k]->shape[1], 1};
        const size_t n = (size_t)p.rows * p.cols;
        id<MTLBuffer> out = ctx_alloc(&c, n * 4);
        Step s = step_begin(&c);
        auto en = step_encoder(s);
        set_buffers(en, {sb, out});
        set_value(en, p, 2);
        [en setComputePipelineState:ctx_pipeline(&c, lib, "deq_fp4")];
        [en dispatchThreads:MTLSizeMake(p.cols / 2, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        step_run(s);
        std::vector<uint8_t> q(e[k]->nbytes), sc(es[k]->nbytes);
        CHECK(m.read(*e[k], q.data()) && m.read(*es[k], sc.data()), "pread");
        int bad = 0;
        for (size_t i = 0; i < n; i++) {
            const size_t r = i / p.cols, col = i % p.cols;
            const uint8_t byte = q[r * (p.cols / 2) + col / 2];
            const float ref = cpu_e2m1((col & 1) ? byte >> 4 : byte & 15) * cpu_e8m0(sc[r * p.scale_cols + col / 32]);
            if (buf_as<float>(out)[i] != ref) bad++;
        }
        CHECK(bad == 0, "%s: %d mismatches", e[k]->name.c_str(), bad);
        printf("real: %s FP4 x 1x32 UE8M0, %zu values, GPU %.3f ms: %s\n", e[k]->name.c_str(), n, step_gpu_ms(s),
               bad ? "FAIL" : "ok");
    }
    printf("real: wrapped %.2f GB shard mmap as one MTLBuffer in %.2f ms (maxBufferLength %.1f GB): %s\n", len / 1e9,
           t_wrap * 1e3, c.dev.maxBufferLength / 1e9, fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
