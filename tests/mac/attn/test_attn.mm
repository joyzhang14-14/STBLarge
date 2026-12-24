// Tests of stbl/mac/attn against the CPU reference (ref.h, from the official model.py / kernel.py).
//   test_attn unit     every piece at the model's shapes on synthetic data
//   test_attn layers   a stack of 6 layers of every kind (ratio 0 / 2 / 1, kv and index sources, candidate blocks) over
//                      hundreds of positions, decode and verify rows with rollback
//   test_attn real     layer 1 of the checkpoint (when its shard is complete) against the reference
//   test_attn bench    µs per layer at decode, contexts 1K / 8K / 32K
#include "attn/attn.h"
#include "attn_internal.h"
#include "ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static int g_fail = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            printf("  FAIL: " __VA_ARGS__);      \
            printf("\n");                        \
            g_fail++;                            \
        }                                        \
    } while (0)

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;

// ---- helpers -----------------------------------------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    float uni() { return (float)((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float normal() {
        const float u1 = std::max(uni(), 1e-12f), u2 = uni();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }
};

static uint16_t bf16_bits(float x) {
    const float r = ref::bf16(x);
    uint32_t u;
    memcpy(&u, &r, 4);
    return (uint16_t)(u >> 16);
}
static float bf16_val(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static id<MTLBuffer> newbuf(size_t bytes) {
    id<MTLBuffer> b = [g_dev newBufferWithLength:std::max(bytes, (size_t)16) options:MTLResourceStorageModeShared];
    memset([b contents], 0, [b length]);
    return b;
}
template <class T>
static id<MTLBuffer> upload(const std::vector<T> &v) {
    id<MTLBuffer> b = newbuf(v.size() * sizeof(T));
    memcpy([b contents], v.data(), v.size() * sizeof(T));
    return b;
}
template <class F>
static double run_gpu(F f) {  // one command buffer; GPU ms
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    f(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("  command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
        g_fail++;
    }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Device utilization of the GPU (IOAccelerator's PerformanceStatistics), or -1
static int gpu_busy() {
    FILE *f = popen("ioreg -r -c IOAccelerator -d 1 | grep -o '\"Device Utilization %\"=[0-9]*' | head -1 | cut -d= -f2", "r");
    if (!f) return -1;
    int v = -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    pclose(f);
    return v;
}
// Wait (up to max_s) until the GPU looks idle; returns the last utilization seen.
static int wait_gpu_idle(double max_s = 600) {
    const double t0 = now_s();
    int u = gpu_busy();
    while (u > 15 && now_s() - t0 < max_s) {
        usleep(2000000);
        u = gpu_busy();
    }
    return u;
}

// relative L2 error and the share of elements that differ (bf16 values)
struct Cmp {
    double rel = 0, maxabs = 0;
    size_t ndiff = 0, n = 0;
};
static Cmp compare(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    Cmp c;
    c.n = n;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - b[i];
        num += d * d, den += (double)b[i] * b[i];
        c.maxabs = std::max(c.maxabs, std::fabs(d));
        if (a[i] != b[i]) c.ndiff++;
    }
    c.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return c;
}

// ---- synthetic weights in the checkpoint's formats -------------------------------------------------------------------

struct Gen {
    uint8_t lut[4096];  // E4M3 codes of N(0, 1) samples
    Gen() {
        Rng r(7);
        for (int i = 0; i < 4096; i++) {
            const float v = ref::e4m3_round(std::min(std::max(r.normal() * 2.0f, -448.f), 448.f));
            // encode v as E4M3
            uint8_t best = 0;
            for (int b = 0; b < 256; b++)
                if ((b & 0x7f) != 0x7f && ref::e4m3_value((uint8_t)b) == v) { best = (uint8_t)b; break; }
            lut[i] = best;
        }
    }
};
static Gen *g_gen;

static AttnTensor tensor(id<MTLBuffer> b, AttnDType dt) { return AttnTensor{b, 0, dt}; }

// FP8 [rows][k] with UE8M0 scales so that W x has about unit size for unit x
static void gen_fp8(Rng &r, int rows, int k, AttnTensor &w, AttnTensor &s, float gain = 1.0f) {
    id<MTLBuffer> wb = newbuf((size_t)rows * k);
    uint8_t *p = (uint8_t *)[wb contents];
    for (size_t i = 0; i < (size_t)rows * k; i += 8) {
        uint64_t v = r.next();
        for (int t = 0; t < 8 && i + t < (size_t)rows * k; t++) p[i + t] = g_gen->lut[(v >> (8 * t)) & 4095];
    }
    const int kb = k / 32, rb = (rows + 31) / 32;
    id<MTLBuffer> sb = newbuf((size_t)rb * kb);
    uint8_t *q = (uint8_t *)[sb contents];
    const int base = 127 - 1 - (int)std::lround(std::log2(std::sqrt((double)k) / gain));
    for (int i = 0; i < rb * kb; i++) q[i] = (uint8_t)(base + (int)(r.next() % 3) - 1);
    w = tensor(wb, ATTN_FP8), s = tensor(sb, ATTN_E8M0);
}
static AttnTensor gen_bf16(Rng &r, size_t n, float scale, float mean = 0.0f) {
    std::vector<uint16_t> v(n);
    for (auto &x : v) x = bf16_bits(mean + scale * r.normal());
    return tensor(upload(v), ATTN_BF16);
}
static AttnTensor gen_f32(Rng &r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto &x : v) x = lo + (hi - lo) * r.uni();
    return tensor(upload(v), ATTN_F32);
}

static ref::W ref_fp8(const AttnTensor &w, const AttnTensor &s, int rows, int k) {
    return ref::dequant_fp8((const uint8_t *)[w.buf contents] + w.off, (const uint8_t *)[s.buf contents] + s.off, rows, k);
}
static ref::W ref_dense(const AttnTensor &w, int rows, int k) {
    if (w.dt == ATTN_BF16) return ref::from_bf16((const uint16_t *)((const uint8_t *)[w.buf contents] + w.off), rows, k);
    return ref::from_f32((const float *)((const uint8_t *)[w.buf contents] + w.off), rows, k);
}
static std::vector<float> ref_vec(const AttnTensor &w, int n) {
    if (w.dt == ATTN_BF16) return ref::vec_bf16((const uint16_t *)((const uint8_t *)[w.buf contents] + w.off), n);
    const float *p = (const float *)((const uint8_t *)[w.buf contents] + w.off);
    return std::vector<float>(p, p + n);
}

static AttnLayerWeights gen_layer(const AttnConfig &c, int il, uint64_t seed) {
    Rng r(seed);
    AttnLayerWeights w;
    const int hd = c.head_dim, qd = c.heads * hd, lo = c.o_groups * c.o_rank;
    gen_fp8(r, c.q_rank, c.hidden, w.wq_a, w.wq_a_s);
    gen_fp8(r, qd, c.q_rank, w.wq_b, w.wq_b_s);
    gen_fp8(r, hd, c.hidden, w.wkv, w.wkv_s);
    gen_fp8(r, lo, qd / c.o_groups, w.wo_a, w.wo_a_s);
    gen_fp8(r, c.hidden, lo, w.wo_b, w.wo_b_s);
    w.q_norm = gen_bf16(r, c.q_rank, 0.2f, 1.0f);
    w.kv_norm = gen_bf16(r, hd, 0.2f, 1.0f);
    w.sinks = gen_f32(r, c.heads, -1.0f, 2.0f);
    const bool kv = std::count(c.kv_source.begin(), c.kv_source.end(), il) > 0;
    const bool idx = c.ratio[il] && std::count(c.index_source.begin(), c.index_source.end(), il) > 0;
    if (kv) {
        w.c_wkv = gen_bf16(r, (size_t)hd * c.hidden, 1.0f / std::sqrt((float)c.hidden));
        if (c.ratio[il] > 1) w.c_wgate = gen_bf16(r, (size_t)hd * c.hidden, 2.0f / std::sqrt((float)c.hidden));
        w.c_norm = gen_bf16(r, hd, 0.2f, 1.0f);
        w.i_wk = gen_bf16(r, (size_t)c.idx_dim * hd, 1.0f / std::sqrt((float)hd));
        w.i_k_norm = gen_bf16(r, c.idx_dim, 0.2f, 1.0f);
    }
    if (idx) {
        gen_fp8(r, c.idx_heads * c.idx_dim, c.q_rank, w.i_wq_b, w.i_wq_b_s);
        w.i_proj = gen_bf16(r, (size_t)c.idx_heads * c.hidden, 4.0f / std::sqrt((float)c.hidden));
    }
    return w;
}

static ref::LayerW *ref_layer(const AttnConfig &c, int il, const AttnLayerWeights &w) {
    auto *l = new ref::LayerW();
    const int hd = c.head_dim, qd = c.heads * hd, lo = c.o_groups * c.o_rank;
    l->wq_a = ref_fp8(w.wq_a, w.wq_a_s, c.q_rank, c.hidden);
    l->wq_b = ref_fp8(w.wq_b, w.wq_b_s, qd, c.q_rank);
    l->wkv = ref_fp8(w.wkv, w.wkv_s, hd, c.hidden);
    l->wo_a = ref_fp8(w.wo_a, w.wo_a_s, lo, qd / c.o_groups);
    l->wo_b = ref_fp8(w.wo_b, w.wo_b_s, c.hidden, lo);
    l->q_norm = ref_vec(w.q_norm, c.q_rank);
    l->kv_norm = ref_vec(w.kv_norm, hd);
    l->sinks = ref_vec(w.sinks, c.heads);
    if (w.c_wkv.buf) {
        l->c_wkv = ref_dense(w.c_wkv, hd, c.hidden);
        if (w.c_wgate.buf) l->c_wgate = ref_dense(w.c_wgate, hd, c.hidden);
        l->c_norm = ref_vec(w.c_norm, hd);
        l->i_wk = ref_dense(w.i_wk, c.idx_dim, hd);
        l->i_k_norm = ref_vec(w.i_k_norm, c.idx_dim);
    }
    if (w.i_wq_b.buf) {
        l->i_wq_b = ref_fp8(w.i_wq_b, w.i_wq_b_s, c.idx_heads * c.idx_dim, c.q_rank);
        l->i_proj = ref_dense(w.i_proj, c.idx_heads, c.hidden);
    }
    return l;
}

static ref::Cfg ref_cfg(const AttnConfig &c) {
    ref::Cfg r;
    r.hidden = c.hidden, r.heads = c.heads, r.head_dim = c.head_dim, r.rope = c.rope, r.q_rank = c.q_rank;
    r.o_rank = c.o_rank, r.o_groups = c.o_groups, r.window = c.window, r.eps = c.eps;
    r.ratio = c.ratio, r.kv_source = c.kv_source, r.index_source = c.index_source;
    r.idx_heads = c.idx_heads, r.idx_dim = c.idx_dim, r.index_topk = c.index_topk;
    r.cand_layer = c.cand_layer, r.cand_blocks = c.cand_blocks, r.cand_block = c.cand_block;
    r.rope_theta = c.rope_theta, r.comp_rope_theta = c.comp_rope_theta, r.yarn_orig = c.yarn_orig;
    r.yarn_factor = c.yarn_factor, r.beta_fast = c.beta_fast, r.beta_slow = c.beta_slow;
    return r;
}

static std::vector<float> rand_bf16_vec(Rng &r, size_t n, float scale = 1.0f) {
    std::vector<float> v(n);
    for (auto &x : v) x = ref::bf16(scale * r.normal());
    return v;
}

// ---- unit tests ----------------------------------------------------------------------------------------------------------

static void test_unit() {
    printf("== unit: pieces at the model's shapes\n");
    AttnConfig c = attn_config_default();
    const int ctx = 131072 + 64;
    AttnModule *m = attn_create(g_dev, c, ctx);
    Rng r(11);

    {  // act_quant FP8 per 32: deterministic arithmetic, every value must match
        const int n = 16 * 5120;
        std::vector<float> x(n);
        for (int i = 0; i < n; i++) x[i] = ref::bf16(r.normal() * std::exp2((float)((i / 32) % 40 - 20)));
        id<MTLBuffer> bx = upload(x), by = newbuf(n * 4);
        run_gpu([&](id<MTLComputeCommandEncoder> e) { attn_act_quant_fp8(m, e, {bx, 0}, {by, 0}, n); });
        ref::act_quant_fp8(x.data(), n);
        const Cmp cm = compare((float *)[by contents], x.data(), n);
        printf("  act_quant_fp8 [16][5120]: %zu of %zu differ\n", cm.ndiff, cm.n);
        CHECK(cm.ndiff == 0, "act_quant_fp8 differs");
    }
    {  // projections: FP8 (n = 1, 5, 16), grouped wo_a, BF16, F32; outputs not rounded: FP32 sums against FP64
        struct Case { const char *name; int rows, k, groups, n; AttnDType dt; };
        const Case cases[] = {{"wq_b fp8 n=1", 32768, 1280, 1, 1, ATTN_FP8}, {"wq_a fp8 n=5", 1280, 5120, 1, 5, ATTN_FP8},
                              {"wo_b fp8 n=16", 5120, 8192, 1, 16, ATTN_FP8}, {"wo_a fp8 grouped n=3", 8192, 4096, 8, 3, ATTN_FP8},
                              {"weights_proj bf16 n=4", 32, 5120, 1, 4, ATTN_BF16}, {"compressor f32 n=2", 512, 5120, 1, 2, ATTN_F32}};
        for (const Case &cs : cases) {
            AttnTensor w, s;
            const int kin = cs.k * cs.groups;
            if (cs.dt == ATTN_FP8) gen_fp8(r, cs.rows, cs.k, w, s);
            else if (cs.dt == ATTN_BF16) w = gen_bf16(r, (size_t)cs.rows * cs.k, 0.02f);
            else w = gen_f32(r, (size_t)cs.rows * cs.k, -0.02f, 0.02f);
            std::vector<float> x = rand_bf16_vec(r, (size_t)cs.n * kin);
            if (cs.dt == ATTN_FP8) ref::act_quant_fp8(x.data(), (int)x.size());
            id<MTLBuffer> bx = upload(x), by = newbuf((size_t)cs.n * cs.rows * 4);
            run_gpu([&](id<MTLComputeCommandEncoder> e) {
                attn_linear(m, e, w, s, cs.rows, cs.k, cs.groups, {bx, 0}, kin, {by, 0}, cs.rows, cs.n, false);
            });
            const ref::W rw = cs.dt == ATTN_FP8 ? ref_fp8(w, s, cs.rows, cs.k) : ref_dense(w, cs.rows, cs.k);
            double worst = 0;
            const float *y = (const float *)[by contents];
            const int rpg = cs.rows / cs.groups;
            for (int j = 0; j < cs.n; j++) {
                std::vector<double> want(cs.rows);
                double den = 0, num = 0;
                for (int i = 0; i < cs.rows; i++) {
                    const float *xr = x.data() + (size_t)j * kin + (size_t)(i / rpg) * cs.k;
                    double a = 0;
                    for (int t = 0; t < cs.k; t++) a += (double)rw.v[(size_t)i * cs.k + t] * xr[t];
                    num += (a - y[(size_t)j * cs.rows + i]) * (a - y[(size_t)j * cs.rows + i]), den += a * a;
                }
                worst = std::max(worst, std::sqrt(num / den));
            }
            printf("  linear %-24s rel err %.2e\n", cs.name, worst);
            CHECK(worst < 1e-5, "linear %s", cs.name);
        }
    }
    {  // RMSNorm
        const int n = 4, dim = 1280;
        std::vector<float> x = rand_bf16_vec(r, n * dim, 3.0f);
        AttnTensor w = gen_bf16(r, dim, 0.2f, 1.0f);
        id<MTLBuffer> bx = upload(x), by = newbuf(n * dim * 4);
        run_gpu([&](id<MTLComputeCommandEncoder> e) { attn_rms_norm(m, e, bx, by, w, dim, n, 0, 0); });
        std::vector<float> want;
        for (int j = 0; j < n; j++) {
            auto y = ref::rms_norm(x.data() + j * dim, ref_vec(w, dim), dim, 1e-20);
            want.insert(want.end(), y.begin(), y.end());
        }
        const Cmp cm = compare((float *)[by contents], want.data(), want.size());
        printf("  rms_norm [4][1280]: %zu of %zu differ (bf16), rel %.2e\n", cm.ndiff, cm.n, cm.rel);
        CHECK(cm.rel < 2e-3 && cm.ndiff * 100 < cm.n, "rms_norm");
    }
    {  // RoPE + quantization + stores, at positions near 0, 70K and 131K (both tables)
        struct Case { const char *name; int heads, width, qmode, smode, ratio_table, shift, inverse, cratio; };
        const Case cases[] = {{"q (64x512, none)", 64, 512, ATTN_QM_NONE, ATTN_ST_INPLACE, 1, 0, 0, 0},
                              {"kv (fp8, ring)", 1, 512, ATTN_QM_FP8, ATTN_ST_RING, 0, 0, 0, 0},
                              {"index q (32x128, fp4/32)", 32, 128, ATTN_QM_FP4_32, ATTN_ST_INPLACE, 1, 0, 0, 0},
                              {"latent (fp4/16 e4m3, comp r2)", 1, 512, ATTN_QM_FP4_16, ATTN_ST_COMP, 1, -1, 0, 2},
                              {"index key (fp4/32, comp r1)", 1, 128, ATTN_QM_FP4_32, ATTN_ST_COMP, 1, 0, 0, 1},
                              {"o (inverse, fp8)", 64, 512, ATTN_QM_FP8, ATTN_ST_INPLACE, 0, 0, 1, 0}};
        for (const Case &cs : cases)
            for (int pos0 : {0, 70001, 131060}) {
                const int n = 4, wd = cs.heads * cs.width;
                std::vector<float> x = rand_bf16_vec(r, (size_t)n * wd, 2.0f);
                id<MTLBuffer> bx = upload(x);
                id<MTLBuffer> cache = cs.smode == ATTN_ST_INPLACE ? nil : newbuf((size_t)(ctx + 1) * cs.width * 2);
                int ring = 0;
                (void)attn_window_cache(m, 0, &ring);
                run_gpu([&](id<MTLComputeCommandEncoder> e) {
                    attn_rope_quant(m, e, bx, cs.ratio_table, cs.heads, cs.width, pos0, cs.shift, cs.inverse, cs.qmode, cs.smode,
                                    cache, cs.cratio, cs.width, n);
                });
                size_t diff = 0, tot = 0, big = 0;
                for (int j = 0; j < n; j++) {
                    const int pos = pos0 + j;
                    if (cs.smode == ATTN_ST_COMP && (pos + 1) % cs.cratio) continue;
                    const auto fc = cs.ratio_table ? ref::freqs_cis(64, pos + cs.shift, c.yarn_orig, c.comp_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow)
                                                   : ref::freqs_cis(64, pos + cs.shift, 0, c.rope_theta, 1, 0, 0);
                    std::vector<float> v(x.begin() + (size_t)j * wd, x.begin() + (size_t)(j + 1) * wd);
                    for (int h = 0; h < cs.heads; h++) ref::rotary(v.data() + h * cs.width + cs.width - 64, fc, 64, cs.inverse);
                    if (cs.qmode == ATTN_QM_FP8) ref::act_quant_fp8(v.data(), wd);
                    if (cs.qmode == ATTN_QM_FP4_32) ref::fp4_act_quant(v.data(), wd, 32, false);
                    if (cs.qmode == ATTN_QM_FP4_16) ref::fp4_act_quant(v.data(), wd, 16, true);
                    for (int i = 0; i < wd; i++) {
                        float g;
                        if (cs.smode == ATTN_ST_INPLACE) g = ((float *)[bx contents])[(size_t)j * wd + i];
                        else if (cs.smode == ATTN_ST_RING) g = bf16_val(((uint16_t *)[cache contents])[(size_t)(pos % ring) * cs.width + i]);
                        else g = bf16_val(((uint16_t *)[cache contents])[(size_t)(pos / cs.cratio) * cs.width + i]);
                        tot++;
                        if (g != v[i]) {
                            diff++;
                            if (std::fabs(g - v[i]) > std::fabs(v[i]) * (1.0 / 128) * 1.01 && std::fabs(g - v[i]) > 1e-30) big++;
                        }
                    }
                }
                printf("  rope_quant %-30s pos %6d: %zu of %zu differ, %zu by more than 1 bf16 ulp\n", cs.name, pos0, diff, tot, big);
                CHECK(diff * 1000 <= tot, "rope_quant %s", cs.name);
            }
    }
    {  // indexer scores at 32K keys (ratio 1) and 20K (ratio 2), 3 rows
        for (int ratio : {1, 2}) {
            const int n = 3, pos0 = ratio == 1 ? 32760 : 40000;
            const int nk = (pos0 + n) / ratio;
            std::vector<float> q = rand_bf16_vec(r, (size_t)n * 32 * 128);
            ref::fp4_act_quant(q.data(), (int)q.size(), 32, false);
            std::vector<float> kf = rand_bf16_vec(r, (size_t)nk * 128);
            ref::fp4_act_quant(kf.data(), (int)kf.size(), 32, false);
            std::vector<uint16_t> kb(kf.size());
            for (size_t i = 0; i < kf.size(); i++) kb[i] = bf16_bits(kf[i]);
            std::vector<float> w = rand_bf16_vec(r, (size_t)n * 32, 4.0f);
            id<MTLBuffer> bq = upload(q), bk = upload(kb), bw = upload(w);
            const size_t ss = nk + 8;
            id<MTLBuffer> bs = newbuf((size_t)n * ss * 4);
            run_gpu([&](id<MTLComputeCommandEncoder> e) { attn_index_score(m, e, bq, bk, bw, bs, ss, pos0, ratio, n); });
            size_t diff = 0, tot = 0;
            for (int j = 0; j < n; j++) {
                const int len = (pos0 + j + 1) / ratio;
                for (int t = 0; t < len; t++) {
                    double s = 0;
                    for (int h = 0; h < 32; h++) {
                        double a = 0;
                        for (int i = 0; i < 128; i++) a += (double)q[((size_t)j * 32 + h) * 128 + i] * kf[(size_t)t * 128 + i];
                        const float wh = ref::bf16(w[j * 32 + h] / 64.0f);
                        s += ref::bf16(std::max(ref::bf16((float)a), 0.f) * wh);
                    }
                    const float want = ref::bf16((float)s), got = ((float *)[bs contents])[(size_t)j * ss + t];
                    tot++;
                    if (want != got) diff++;
                }
            }
            printf("  index_score ratio %d, %d keys x 3 rows: %zu of %zu differ (bf16 rounding of FP32 vs FP64 sums)\n", ratio, nk, diff, tot);
            CHECK(diff * 1000 <= tot, "index_score");
        }
    }
    {  // top-k (512 of up to 131K, ties: lowest index) and candidate blocks (2048 of 8), real sizes, against std::sort
        for (int pos0 : {300, 20000, 131000}) {
            const int n = 4, ratio = 1;
            const int len = pos0 + n;
            const size_t ss = len + 8;
            std::vector<float> s((size_t)n * ss);
            for (auto &v : s) v = ref::bf16(r.normal() * 0.05f);  // bf16: many ties
            id<MTLBuffer> bs = upload(s);
            const size_t ks = len / 8 + 16;
            id<MTLBuffer> keep = newbuf((size_t)n * ks), pk1 = newbuf((size_t)n * 512 * 4), pk2 = newbuf((size_t)n * 512 * 4);
            run_gpu([&](id<MTLComputeCommandEncoder> e) {
                attn_cand_blocks(m, e, bs, ss, keep, ks, pos0, ratio, n);
                attn_index_topk(m, e, bs, ss, keep, ks, false, pk1, 512, pos0, ratio, n);
                attn_index_topk(m, e, bs, ss, keep, ks, true, pk2, 512, pos0, ratio, n);
            });
            int bad_topk = 0, bad_keep = 0, bad_masked = 0;
            for (int j = 0; j < n; j++) {
                const int nj = (pos0 + j + 1) / ratio;
                std::vector<float> sj(s.begin() + (size_t)j * ss, s.begin() + (size_t)j * ss + nj);
                const auto want = ref::topk_sorted(sj, 512);
                const int *got = (const int *)[pk1 contents] + j * 512;
                for (size_t i = 0; i < want.size(); i++) bad_topk += got[i] != want[i];
                const auto cand = ref::select_candidate_blocks(sj, nj, 2048, 8);
                const uint8_t *kp = (const uint8_t *)[keep contents] + j * ks;
                for (int t = 0; t < nj; t++) bad_keep += (kp[t / 8] != 0) != (cand[t] != 0);
                for (int t = 0; t < nj; t++) if (!cand[t]) sj[t] = -INFINITY;
                const auto want2 = ref::topk_sorted(sj, 512);
                const int *got2 = (const int *)[pk2 contents] + j * 512;
                for (size_t i = 0; i < want2.size(); i++) bad_masked += got2[i] != want2[i];
            }
            printf("  topk / candidates, %d scores: picks %d wrong, candidate keep %d wrong, masked picks %d wrong\n", len, bad_topk,
                   bad_keep, bad_masked);
            CHECK(bad_topk == 0 && bad_keep == 0 && bad_masked == 0, "topk / candidates");
        }
    }
    {  // sparse attention: 64 heads x 512, window 128 + 512 picks (ratio 1 at pos 5000) and window only (pos 60)
        for (int pos0 : {60, 5000}) {
            const int n = 3, ratio = pos0 > 100 ? 1 : 0, ring = 256;
            std::vector<float> q = rand_bf16_vec(r, (size_t)n * 64 * 512, 1.5f);
            std::vector<float> winf((size_t)ring * 512), compf((size_t)(pos0 + n + 1) * 512);
            for (auto &v : winf) v = ref::bf16(r.normal());
            for (auto &v : compf) v = ref::bf16(r.normal());
            std::vector<uint16_t> winb(winf.size()), compb(compf.size());
            for (size_t i = 0; i < winf.size(); i++) winb[i] = bf16_bits(winf[i]);
            for (size_t i = 0; i < compf.size(); i++) compb[i] = bf16_bits(compf[i]);
            std::vector<int> picks((size_t)n * 512);
            for (int j = 0; j < n; j++) {  // 512 distinct sorted rows below (pos + 1)
                std::vector<int> all(pos0 + j + 1);
                std::iota(all.begin(), all.end(), 0);
                for (int i = 0; i < 512 && i < (int)all.size(); i++) std::swap(all[i], all[i + r.next() % (all.size() - i)]);
                std::sort(all.begin(), all.begin() + std::min<size_t>(512, all.size()));
                for (int i = 0; i < 512 && i < (int)all.size(); i++) picks[(size_t)j * 512 + i] = all[i];
            }
            AttnTensor sinks = gen_f32(r, 64, -1, 2);
            id<MTLBuffer> bq = upload(q), bw = upload(winb), bc = upload(compb), bp = upload(picks), bo = newbuf((size_t)n * 64 * 512 * 4);
            run_gpu([&](id<MTLComputeCommandEncoder> e) { attn_sparse(m, e, bq, bw, bc, bp, sinks, bo, pos0, ratio, n); });
            double worst = 0;
            size_t diff = 0;
            const auto sk = ref_vec(sinks, 64);
            for (int j = 0; j < n; j++) {
                const int pos = pos0 + j;
                std::vector<const float *> rows;
                for (int p = std::max(0, pos - 127); p <= pos; p++) rows.push_back(winf.data() + (size_t)(p % ring) * 512);
                if (ratio)
                    for (int i = 0; i < std::min(512, (pos + 1) / ratio); i++) rows.push_back(compf.data() + (size_t)picks[(size_t)j * 512 + i] * 512);
                auto want = ref::sparse_attn(q.data() + (size_t)j * 64 * 512, 64, 512, rows, sk.data(), 1.0 / std::sqrt(512.0));
                // then o's RoPE removed and FP8 per 32 (wo_a's input)
                const auto fc = ratio ? ref::freqs_cis(64, pos, c.yarn_orig, c.comp_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow)
                                      : ref::freqs_cis(64, pos, 0, c.rope_theta, 1, 0, 0);
                for (int h = 0; h < 64; h++) ref::rotary(want.data() + h * 512 + 448, fc, 64, true);
                ref::act_quant_fp8(want.data(), (int)want.size());
                const Cmp cm = compare((float *)[bo contents] + (size_t)j * 64 * 512, want.data(), want.size());
                worst = std::max(worst, cm.rel), diff += cm.ndiff;
            }
            printf("  sparse_attn + inverse RoPE + FP8, pos %d (%s): rel err %.2e, %zu of %d values differ\n", pos0,
                   ratio ? "window + 512 picks" : "window", worst, diff, n * 64 * 512);
            CHECK(worst < 2e-3 && diff * 200 < (size_t)n * 64 * 512, "sparse_attn");
        }
    }
    attn_destroy(m);
}

// ---- the layer stack: decode and verify rows with rollback, against the reference ----------------------------------------

struct StackResult { double worst = 0, sum = 0; int count = 0; };

// xscale: per layer, the scale of each input element (the layer's attn_norm.weight), or none (N(0, 1) inputs)
static void run_stack(const AttnConfig &c, const std::vector<AttnLayerWeights> &W, int positions, uint64_t seed,
                      const std::vector<std::vector<float>> *xscale, const char *title, double tol) {
    const int L = c.layers, H = c.hidden;
    const int ctx = positions + 64;
    AttnModule *m = attn_create(g_dev, c, ctx);
    std::vector<ref::LayerW *> rw(L, nullptr);
    for (int il = 0; il < L; il++)
        if (W[il].wq_a.buf) attn_set_layer(m, il, W[il]), rw[il] = ref_layer(c, il, W[il]);
    ref::Model ref(ref_cfg(c), ctx, rw), ref32(ref_cfg(c), ctx, rw);
    std::vector<StackResult> res32(L);
    Rng r(seed);
    auto gen_x = [&](float *dst, int il) {
        for (int i = 0; i < H; i++) dst[i] = ref::bf16(r.normal() * (xscale ? (*xscale)[il][i] : 1.0f));
    };
    // the true inputs X[pos][layer]
    std::vector<float> X((size_t)positions * L * H);
    for (int p = 0; p < positions; p++)
        for (int il = 0; il < L; il++) gen_x(&X[((size_t)p * L + il) * H], il);
    const int R = c.max_rows;
    id<MTLBuffer> bx = newbuf((size_t)L * R * H * 4), bo = newbuf((size_t)L * R * H * 4);
    std::vector<StackResult> res(L);
    size_t cache_diff[3] = {}, cache_n[3] = {};
    int pos = 0, steps = 0, rolled = 0;
    const int sched[] = {1, 1, 3, 1, 8, 2, 16, 1, 5, 4, 1, 12, 7, 1, 16, 3};
    double tgpu = 0, tref = 0;
    while (pos < positions) {
        int n = std::min(sched[steps % 16], positions - pos);
        n = std::min(n, R);
        // accept k of n rows; the rest get other inputs (a rejected draft)
        const int k = (n == 1 || steps % 3 == 0) ? n : 1 + (int)(r.next() % n);
        float *xp = (float *)[bx contents];
        for (int il = 0; il < L; il++)
            for (int j = 0; j < n; j++) {
                float *dst = xp + ((size_t)il * R + j) * H;
                if (j < k) memcpy(dst, &X[((size_t)(pos + j) * L + il) * H], H * 4);
                else gen_x(dst, il);
            }
        const double t0 = now_s();
        run_gpu([&](id<MTLComputeCommandEncoder> e) {
            for (int il = 0; il < L; il++)
                if (rw[il]) attn_encode(m, e, il, pos, n, bx, (size_t)il * R * H * 4, bo, (size_t)il * R * H * 4);
        });
        const double t1 = now_s();
        tgpu += t1 - t0;
        if (k < n) attn_rollback(m, pos + k), rolled++;
        for (int j = 0; j < k; j++)
            for (int il = 0; il < L; il++) {
                if (!rw[il]) continue;
                ref::g_accum = 1;
                const auto other = ref32.forward(il, pos + j, &X[((size_t)(pos + j) * L + il) * H]);
                ref::g_accum = 0;
                const auto want = ref.forward(il, pos + j, &X[((size_t)(pos + j) * L + il) * H]);
                {
                    const Cmp c2 = compare(other.data(), want.data(), H);
                    res32[il].worst = std::max(res32[il].worst, c2.rel), res32[il].sum += c2.rel, res32[il].count++;
                }
                {  // the caches this position wrote: window row, compressed row, index key
                    const int p = pos + j, hd = c.head_dim;
                    int ring = 0;
                    const uint16_t *wg = (const uint16_t *)[attn_window_cache(m, il, &ring) contents] + (size_t)(p % ring) * hd;
                    const float *wr = ref.st[il].window.data() + (size_t)(p % c.window) * hd;
                    int d = 0;
                    for (int i = 0; i < hd; i++) d += bf16_val(wg[i]) != wr[i];
                    cache_diff[0] += d, cache_n[0] += hd;
                    if (d && getenv("ATTN_VERBOSE")) {
                        printf("  layer %d pos %d: window row differs in %d of %d:", il, p, d, hd);
                        for (int i = 0; i < hd; i++)
                            if (bf16_val(wg[i]) != wr[i]) printf(" [%d] %g vs %g", i, bf16_val(wg[i]), wr[i]);
                        printf("\n");
                    }
                    const int rt = c.ratio[il];
                    if (attn_comp_cache(m, il) && (p + 1) % rt == 0) {
                        const uint16_t *cg = (const uint16_t *)[attn_comp_cache(m, il) contents] + (size_t)(p / rt) * hd;
                        const float *cr = ref.st[il].comp.data() + (size_t)(p / rt) * hd;
                        d = 0;
                        for (int i = 0; i < hd; i++) d += bf16_val(cg[i]) != cr[i];
                        cache_diff[1] += d, cache_n[1] += hd;
                        if (attn_index_keys(m, il)) {
                            const uint16_t *kg = (const uint16_t *)[attn_index_keys(m, il) contents] + (size_t)(p / rt) * c.idx_dim;
                            const float *kr = ref.st[il].kcache.data() + (size_t)(p / rt) * c.idx_dim;
                            d = 0;
                            for (int i = 0; i < c.idx_dim; i++) d += bf16_val(kg[i]) != kr[i];
                            cache_diff[2] += d, cache_n[2] += c.idx_dim;
                        }
                    }
                }
                const Cmp cm = compare((float *)[bo contents] + ((size_t)il * R + j) * H, want.data(), H);
                res[il].worst = std::max(res[il].worst, cm.rel), res[il].sum += cm.rel, res[il].count++;
                if (cm.rel > tol && getenv("ATTN_VERBOSE")) printf("  layer %d pos %d (row %d of %d): rel err %.3e\n", il, pos + j, j, n, cm.rel);
            }
        tref += now_s() - t1;
        pos += k, steps++;
    }
    printf("  %s: %d positions in %d calls (%d rolled back); GPU+host %.1f s, reference %.1f s\n", title, positions, steps, rolled, tgpu, tref);
    printf("  caches against the reference: window rows %zu of %zu values differ, compressed KV %zu of %zu, index keys %zu of %zu\n",
           cache_diff[0], cache_n[0], cache_diff[1], cache_n[1], cache_diff[2], cache_n[2]);
    CHECK(cache_diff[0] * 1000 <= cache_n[0] && cache_diff[1] * 1000 <= cache_n[1] && cache_diff[2] * 1000 <= cache_n[2], "caches");
    for (int il = 0; il < L; il++)
        if (rw[il]) {
            const bool kv = std::count(c.kv_source.begin(), c.kv_source.end(), il), idx = std::count(c.index_source.begin(), c.index_source.end(), il);
            const double gm = res[il].sum / res[il].count, rm = res32[il].sum / res32[il].count;
            printf("  layer %d (ratio %d%s%s%s): GPU vs reference rel err mean %.2e max %.2e; reference in FP32 reversed vs "
                   "reference: mean %.2e max %.2e\n", il, c.ratio[il], kv ? ", kv source" : "", idx && c.ratio[il] ? ", index source" : "",
                   il == c.cand_layer ? ", candidate source" : "", gm, res[il].worst, rm, res32[il].worst);
            // the bar: the GPU no further from the reference than the reordered reference is (with slack for chance:
            // a single rounding flip in a cached row shows for the 128 positions it stays in the window)
            CHECK(res[il].worst < std::max(2 * res32[il].worst, 1e-3) && gm < std::max(3 * rm, 2e-4), "layer %d: GPU error beyond "
                  "the reference's own spread under reordering", il);
        }
    for (auto *p : rw) delete p;
    attn_destroy(m);
}

static void test_layers() {
    printf("== layers: 6 layers of every kind, real dims, decode + verify (1..16 rows) + rollback\n");
    AttnConfig c = attn_config_default();
    c.layers = 6;
    c.ratio = {0, 2, 2, 1, 1, 1};
    c.kv_source = {1, 3};
    c.index_source = {1, 3, 5};
    c.cand_layer = 3;
    c.index_topk = 64, c.cand_blocks = 8, c.cand_block = 8;  // small, so that 300 positions exercise both selections
    std::vector<AttnLayerWeights> W;
    for (int il = 0; il < c.layers; il++) W.push_back(gen_layer(c, il, 100 + il));
    run_stack(c, W, 300, 5, nullptr, "synthetic stack", 1e-2);
}

// ---- real weights ------------------------------------------------------------------------------------------------------

static const std::string kModelDir = std::string(getenv("HOME") ? getenv("HOME") : "") + "/models/DeepSeek-V4.1-Flash-1214";
static const char *kModel = kModelDir.c_str();

// DeepSeek-V4.1-Flash-1214's text_config as the engine's read_config gives it (engine/config.cpp is the engine's).
static stbl::mac::ModelCfg model_cfg() {
    stbl::mac::ModelCfg c;
    c.dir = kModel;
    c.vocab = 129280, c.dim = 5120, c.layers = 40, c.heads = 64, c.kv_heads = 1, c.head_dim = 512, c.rope_dim = 64;
    c.q_rank = 1280, c.o_rank = 1024, c.o_groups = 8, c.window = 128, c.eps = 1e-20f;
    c.rope_theta = 10000, c.comp_rope_theta = 160000, c.yarn_factor = 16, c.yarn_beta_fast = 32, c.yarn_beta_slow = 1;
    c.yarn_orig = 65536;
    const AttnConfig d = attn_config_default();
    c.ratio = d.ratio;
    c.ratio.insert(c.ratio.end(), {0, 0, 0});  // the drafter's entries
    c.kv_source = d.kv_source, c.index_source = d.index_source;
    c.index_heads = 32, c.index_dim = 128, c.index_topk = 512, c.cand_layer = 20, c.cand_blocks = 2048, c.cand_block = 8;
    return c;
}

static stbl::mac::st::Model *g_ckpt;
static stbl::mac::Ctx *g_ctx;
static bool open_ckpt() {
    if (g_ckpt) return true;
    g_ckpt = new stbl::mac::st::Model();
    std::string err;
    if (!g_ckpt->open(kModel, &err)) {
        printf("  checkpoint not readable: %s\n", err.c_str());
        delete g_ckpt, g_ckpt = nullptr;
        return false;
    }
    return true;
}

// Checkpoint layers [1, 2, 3, 20, 21, 24] as a 6-layer stack of the same kinds (ratio 0; ratio 2 kv + index source and
// its reader; ratio 1 kv + index + candidate source, its reader, an index source using the candidates), inputs
// N(0, 1) * the layer's attn_norm.weight; with the model's index_topk / candidate sizes (200 positions: the indexer
// scores every compressed position, top-k keeps them all) and with small ones (300 positions: both selections active).
static void test_real() {
    printf("== real: checkpoint layers 1, 2, 3, 20, 21, 24 as a stack, against the reference\n");
    if (!open_ckpt()) return;
    const int ck[6] = {1, 2, 3, 20, 21, 24};
    for (int small : {0, 1}) {
        AttnConfig c = attn_config_default();
        c.layers = 6;
        c.ratio = {0, 2, 2, 1, 1, 1};
        c.kv_source = {1, 3};
        c.index_source = {1, 3, 5};
        c.cand_layer = 3;
        if (small) c.index_topk = 64, c.cand_blocks = 8, c.cand_block = 8;
        std::vector<AttnLayerWeights> W(6);
        std::vector<std::vector<float>> norm(6);
        std::vector<id<MTLBuffer>> keep;
        for (int il = 0; il < 6; il++) {
            id<MTLBuffer> b;
            std::string err;
            if (!stbl::mac::attn::read_layer(g_ctx, g_ckpt, c, il, ck[il], W[il], &b, err)) {
                printf("  skipped: %s\n", err.c_str());
                return;
            }
            keep.push_back(b);
            const auto &t = g_ckpt->need("layers." + std::to_string(ck[il]) + ".attn_norm.weight");
            std::vector<uint16_t> v(5120);
            g_ckpt->read(t, v.data());
            norm[il] = ref::vec_bf16(v.data(), 5120);
        }
        run_stack(c, W, small ? 300 : 200, 9 + small, &norm,
                  small ? "real layers, index_topk 64, candidates 8 x 8" : "real layers, the model's index_topk and candidates", 1e-2);
    }
}

// The engine's interface: load() of all 40 layers from the checkpoint, forward / rollback on Acts through a Step, the
// first 3 layers against the reference, and save / restore.
static void test_api() {
    namespace A = stbl::mac::attn;
    using namespace stbl::mac;
    printf("== api: load all 40 layers, forward / rollback through Step and Acts, save / restore\n");
    if (!open_ckpt()) return;
    const ModelCfg mc = model_cfg();
    const int ctx = 4096;
    std::string err;
    const double t0 = ::now_s();
    A::Attn *a = A::load(g_ctx, g_ckpt, mc, ctx, err);
    if (!a) {
        printf("  load failed: %s\n", err.c_str());
        g_fail++;
        return;
    }
    printf("  load: %.1f s; weights %.2f GB resident, caches + tables + scratch %.1f MB at ctx %d\n", ::now_s() - t0,
           A::resident_bytes(a) / 1e9, A::cache_bytes(a) / 1e6, ctx);
    for (int cx : {65536, 131072}) {  // the caches alone at longer contexts
        AttnModule *mm = attn_create(g_dev, A::config_of(mc), cx);
        printf("  caches + tables + scratch at ctx %d: %.1f MB\n", cx, attn_resident_bytes(mm) / 1e6);
        attn_destroy(mm);
    }
    // the reference for layers 0, 1, 2 (ratio 0, 0, 2: layer 2 is a kv + index source)
    AttnConfig rc = A::config_of(mc);
    rc.layers = 3, rc.ratio = {0, 0, 2}, rc.kv_source = {2}, rc.index_source = {2}, rc.cand_layer = -1;
    std::vector<ref::LayerW *> rw;
    std::vector<id<MTLBuffer>> keep;
    std::vector<std::vector<float>> norm(3);
    for (int il = 0; il < 3; il++) {
        AttnLayerWeights w;
        id<MTLBuffer> b;
        if (!A::read_layer(g_ctx, g_ckpt, rc, il, il, w, &b, err)) { printf("  %s\n", err.c_str()); g_fail++; return; }
        keep.push_back(b);
        rw.push_back(ref_layer(rc, il, w));
        std::vector<uint16_t> v(5120);
        g_ckpt->read(g_ckpt->need("layers." + std::to_string(il) + ".attn_norm.weight"), v.data());
        norm[il] = ref::vec_bf16(v.data(), 5120);
    }
    ref::Model ref(ref_cfg(rc), ctx, rw);
    const int L = 40, H = 5120, P = 60;
    Acts acts;
    acts.xn = ctx_alloc(g_ctx, (size_t)8 * H * 4), acts.sub = ctx_alloc(g_ctx, (size_t)8 * H * 4);
    Rng r(21);
    std::vector<float> X((size_t)P * L * H);
    for (int p = 0; p < P; p++)
        for (int il = 0; il < L; il++)
            for (int i = 0; i < H; i++) X[((size_t)p * L + il) * H + i] = ref::bf16(r.normal() * (il < 3 ? norm[il][i] : 1.0f));
    // one forward of n rows at pos (rows j >= k get other inputs); outputs [L][n][H]
    id<MTLBuffer> xq_buf = ctx_alloc(g_ctx, (size_t)8 * H * 4);
    bool use_xq = false;  // hand attn the FP8 input (as block's fp8_input) instead of letting it quantize
    auto fwd = [&](int pos, int n, int k, std::vector<float> &outs) {
        outs.assign((size_t)L * n * H, 0.f);
        for (int il = 0; il < L; il++) {  // a step per layer here, to read each layer's output
            float *x = (float *)[acts.xn contents];
            for (int j = 0; j < n; j++)
                for (int i = 0; i < H; i++) x[(size_t)j * H + i] = j < k ? X[((size_t)(pos + j) * L + il) * H + i] : ref::bf16(r.normal());
            if (use_xq) {
                memcpy([xq_buf contents], x, (size_t)n * H * 4);
                ref::act_quant_fp8((float *)[xq_buf contents], n * H);
            }
            Step s = step_begin(g_ctx);
            A::forward(a, s, il, pos, n, acts);
            step_run(s);
            memcpy(&outs[(size_t)il * n * H], [acts.sub contents], (size_t)n * H * 4);
        }
    };
    double worst = 0;
    int pos = 0, step = 0;
    std::vector<float> outs;
    std::vector<uint8_t> saved;
    int saved_pos = -1;
    std::vector<float> after_save;  // layer outputs of the forward right after the save
    while (pos < P) {
        const int n = std::min(step % 3 == 2 ? 8 : 1, P - pos), k = n == 8 ? 5 : n;
        fwd(pos, n, k, outs);
        if (k < n) {
            Step s = step_begin(g_ctx);
            A::rollback(a, s, k);
            step_run(s);
        }
        for (int j = 0; j < k; j++)
            for (int il = 0; il < 3; il++) {
                ref::g_accum = 0;
                const auto want = ref.forward(il, pos + j, &X[((size_t)(pos + j) * L + il) * H]);
                worst = std::max(worst, compare(&outs[((size_t)il * n + j) * H], want.data(), H).rel);
            }
        pos += k, step++;
        if (saved_pos < 0 && pos >= P / 2) {  // save here, and remember the next forward's outputs (then drop it again)
            saved_pos = pos;
            saved.resize(A::state_bytes(a, saved_pos));
            if (!A::save(a, saved_pos, saved.data(), saved.size(), err)) { printf("  save: %s\n", err.c_str()); g_fail++; }
            fwd(pos, 1, 1, after_save);
            Step s = step_begin(g_ctx);
            A::rollback(a, s, 0);
            step_run(s);
        }
    }
    printf("  40 layers, %d positions (decode and 8-row verifies keeping 5): layers 0-2 against the reference: max rel err %.2e\n", P,
           worst);
    CHECK(worst < 2e-2, "api: layers 0-2 against the reference");
    // restore the saved state into a reset module: the next forward gives the same outputs, bit for bit
    A::reset(a);
    if (!A::restore(a, saved_pos, saved.data(), saved.size(), err)) {
        printf("  restore: %s\n", err.c_str());
        g_fail++;
    } else {
        std::vector<float> again;
        fwd(saved_pos, 1, 1, again);
        const Cmp cm = compare(again.data(), after_save.data(), again.size());
        printf("  save at %d (%.2f MB), reset, restore: the next forward's 40 outputs differ in %zu of %zu values\n", saved_pos,
               saved.size() / 1e6, cm.ndiff, cm.n);
        CHECK(cm.ndiff == 0, "api: restore");
        // the same forward again with the FP8 input handed in (block's fp8_input): the same outputs
        Step s = step_begin(g_ctx);
        A::rollback(a, s, 0);
        step_run(s);
        use_xq = true;
        A::set_fp8_input(a, xq_buf);
        std::vector<float> with_xq;
        fwd(saved_pos, 1, 1, with_xq);
        A::set_fp8_input(a, nil);
        use_xq = false;
        const Cmp c2 = compare(with_xq.data(), after_save.data(), with_xq.size());
        printf("  with the FP8 input handed in (set_fp8_input): %zu of %zu values differ\n", c2.ndiff, c2.n);
        CHECK(c2.ndiff == 0, "api: fp8 input");
    }
    for (auto *p : rw) delete p;
    A::unload(a);
}

// ---- timings ----------------------------------------------------------------------------------------------------------------

static void bench() {
    namespace A = stbl::mac::attn;
    printf("== bench: decode µs per layer, the checkpoint's weights (GPU time of one command buffer)\n");
    if (!open_ckpt()) return;
    const stbl::mac::ModelCfg mc = model_cfg();
    const int max_ctx = 32768 + 64;
    std::string err;
    A::Attn *a = A::load(g_ctx, g_ckpt, mc, max_ctx, err);
    if (!a) {
        printf("  load: %s\n", err.c_str());
        g_fail++;
        return;
    }
    AttnModule *m = A::core(a);
    const AttnConfig &c = attn_config(m);
    printf("  weights %.2f GB; caches + RoPE tables + scratch %.1f MB at %d positions; KV bytes per token %zu\n",
           A::resident_bytes(a) / 1e9, A::cache_bytes(a) / 1e6, max_ctx, attn_kv_bytes_per_token(c));
    Rng r(3);
    auto fill = [&](id<MTLBuffer> b) {  // bf16 noise
        if (!b) return;
        uint16_t *p = (uint16_t *)[b contents];
        for (size_t i = 0; i < [b length] / 2; i++) p[i] = bf16_bits(r.normal());
    };
    for (int il = 0; il < c.layers; il++) {
        fill(attn_window_cache(m, il, nullptr));
        fill(attn_comp_cache(m, il));
        fill(attn_index_keys(m, il));
    }
    const int H = c.hidden;
    id<MTLBuffer> bx = newbuf((size_t)16 * H * 4), bo = newbuf((size_t)16 * H * 4);
    {
        std::vector<float> x = rand_bf16_vec(r, (size_t)16 * H);
        memcpy([bx contents], x.data(), x.size() * 4);
    }
    struct Kind { const char *name; int layer; int count; };
    const Kind kinds[] = {{"ratio 0 (layers 0, 1)", 1, 2},
                          {"ratio 2 kv + index source (2, 8, 14)", 8, 3},
                          {"ratio 2 reader (15 layers)", 9, 15},
                          {"ratio 1 kv + index + candidate source (20)", 20, 1},
                          {"ratio 1 reader (15 layers)", 21, 15},
                          {"ratio 1 index source with candidates (24, 28, 32, 36)", 24, 4}};
    printf("  GPU utilization before: %d%%\n", wait_gpu_idle());
    for (int ctx : {1024, 8192, 32768}) {
        const int pos = ctx - 1;
        printf("  context %d (decode at position %d):\n", ctx, pos);
        double total = 0;
        for (const Kind &k : kinds) {
            std::vector<double> t;
            for (int rep = 0; rep < 9; rep++) {
                attn_set_filled(m, pos);
                // the layer 4 times in one command buffer (GPU clocks up; the weights are 127 MB, past the caches)
                t.push_back(run_gpu([&](id<MTLComputeCommandEncoder> e) {
                    for (int i = 0; i < 4; i++) attn_encode(m, e, k.layer, pos, 1, bx, 0, bo, 0);
                }) / 4);
            }
            std::sort(t.begin(), t.end());
            const double us = t[t.size() / 2] * 1e3;
            total += us * k.count;
            printf("    %-55s %7.1f µs\n", k.name, us);
        }
        for (int n : {1, 8}) {
            std::vector<double> t;
            for (int rep = 0; rep < 5; rep++) {
                attn_set_filled(m, pos + 1 - n);
                t.push_back(run_gpu([&](id<MTLComputeCommandEncoder> e) {
                    for (int il = 0; il < c.layers; il++) attn_encode(m, e, il, pos + 1 - n, n, bx, 0, bo, 0);
                }));
            }
            std::sort(t.begin(), t.end());
            if (n == 1)
                printf("    40 layers: sum of the kinds %.0f µs; in one command buffer %.0f µs (%.1f µs per layer)\n", total, t[2] * 1e3,
                       t[2] * 1e3 / 40);
            else
                printf("    verify of %d rows, 40 layers in one command buffer: %.0f µs (%.1f µs per layer)\n", n, t[2] * 1e3, t[2] * 1e3 / 40);
        }
    }
    A::unload(a);
}

// GPU time of single pieces (median of 9 command buffers, each the piece `reps` times)
static void bench_pieces() {
    printf("== pieces: GPU µs per call (median; each command buffer repeats the call over 4 weight copies)\n");
    printf("  GPU utilization before: %d%%\n", wait_gpu_idle());
    AttnConfig c = attn_config_default();
    const int ctx = 32768 + 64;
    AttnModule *m = attn_create(g_dev, c, ctx);
    Rng r(5);
    auto time = [&](const char *name, int reps, std::function<void(id<MTLComputeCommandEncoder>, int)> f) {
        std::vector<double> t;
        for (int k = 0; k < 9; k++) t.push_back(run_gpu([&](id<MTLComputeCommandEncoder> e) { for (int i = 0; i < reps; i++) f(e, i); }));
        std::sort(t.begin(), t.end());
        printf("  %-60s %8.1f µs\n", name, t[4] * 1e3 / reps);
    };
    struct Lin { const char *name; int rows, k, groups; };
    for (const Lin &l : {Lin{"wq_a 1280 x 5120 (6.6 MB)", 1280, 5120, 1}, Lin{"wq_b 32768 x 1280 (42 MB)", 32768, 1280, 1},
                         Lin{"wkv 512 x 5120 (2.6 MB)", 512, 5120, 1}, Lin{"wo_a 8 x 1024 x 4096 (34 MB)", 8192, 4096, 8},
                         Lin{"wo_b 5120 x 8192 (42 MB)", 5120, 8192, 1}, Lin{"index wq_b 4096 x 1280 (5.2 MB)", 4096, 1280, 1}}) {
        AttnTensor w[4], s[4];
        for (int i = 0; i < 4; i++) gen_fp8(r, l.rows, l.k, w[i], s[i]);
        const int kin = l.k * l.groups;
        for (int n : {1, 8, 16}) {
            id<MTLBuffer> bx = upload(rand_bf16_vec(r, (size_t)n * kin)), by = newbuf((size_t)n * l.rows * 4);
            char name[128];
            snprintf(name, sizeof name, "linear %s n=%d", l.name, n);
            time(name, 32, [&](id<MTLComputeCommandEncoder> e, int i) {
                attn_linear(m, e, w[i % 4], s[i % 4], l.rows, l.k, l.groups, {bx, 0}, kin, {by, 0}, l.rows, n, true);
            });
        }
    }
    {
        AttnTensor w = gen_bf16(r, (size_t)512 * 5120, 0.01f);
        id<MTLBuffer> bx = upload(rand_bf16_vec(r, 5120)), by = newbuf(512 * 4);
        time("linear compressor wkv bf16 512 x 5120 (5.2 MB) n=1", 8, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_linear(m, e, w, AttnTensor{}, 512, 5120, 1, {bx, 0}, 5120, {by, 0}, 512, 1, true);
        });
    }
    for (int len : {1024, 8192, 32768}) {
        const int pos = len - 1;
        id<MTLBuffer> q = upload(rand_bf16_vec(r, 32 * 128)), w = upload(rand_bf16_vec(r, 32));
        std::vector<uint16_t> kb((size_t)len * 128);
        for (auto &v : kb) v = bf16_bits(r.normal());
        id<MTLBuffer> keys = upload(kb), sc = newbuf((size_t)(len + 8) * 4);
        id<MTLBuffer> keep = newbuf(len / 8 + 16), picks = newbuf(512 * 4);
        char name[128];
        snprintf(name, sizeof name, "index score, %d keys", len);
        time(name, 32, [&](id<MTLComputeCommandEncoder> e, int) { attn_index_score(m, e, q, keys, w, sc, len + 8, pos, 1, 1); });
        {
            id<MTLBuffer> q16 = upload(rand_bf16_vec(r, 16 * 32 * 128)), w16 = upload(rand_bf16_vec(r, 16 * 32));
            id<MTLBuffer> sc16 = newbuf((size_t)16 * (len + 8) * 4), keep16 = newbuf(16 * (len / 8 + 16)), picks16 = newbuf(16 * 512 * 4);
            snprintf(name, sizeof name, "index score, %d keys, 16 rows", len);
            time(name, 8, [&](id<MTLComputeCommandEncoder> e, int) { attn_index_score(m, e, q16, keys, w16, sc16, len + 8, pos - 15, 1, 16); });
            {  // 128 rows (the prompt pass's calls), ratio 1 and 2: time and a hash of the scores
                attn_set_rows(m, 128);
                id<MTLBuffer> q128 = upload(rand_bf16_vec(r, 128 * 32 * 128)), w128 = upload(rand_bf16_vec(r, 128 * 32));
                id<MTLBuffer> sc128 = newbuf((size_t)128 * (len + 8) * 4);
                for (int ratio : {1, 2}) {
                    memset([sc128 contents], 0, (size_t)128 * (len + 8) * 4);
                    snprintf(name, sizeof name, "index score, %d keys, 128 rows, ratio %d", len, ratio);
                    time(name, 2, [&](id<MTLComputeCommandEncoder> e, int) {
                        attn_index_score(m, e, q128, keys, w128, sc128, len + 8, ratio * len - 128, ratio, 128);
                    });
                    uint64_t h = 1469598103934665603ull;
                    const uint8_t *p = (const uint8_t *)[sc128 contents];
                    for (size_t i = 0; i < (size_t)128 * (len + 8) * 4; i++) h = (h ^ p[i]) * 1099511628211ull;
                    printf("  index score, %d keys, 128 rows, ratio %d: scores hash %016llx\n", len, ratio, (unsigned long long)h);
                }
                attn_set_rows(m, 16);
            }
            snprintf(name, sizeof name, "top-512, %d scores, 16 rows", len);
            time(name, 8, [&](id<MTLComputeCommandEncoder> e, int) {
                attn_index_topk(m, e, sc16, len + 8, keep16, len / 8 + 16, false, picks16, 512, pos - 15, 1, 16);
            });
        }
        snprintf(name, sizeof name, "candidate blocks, %d scores", len);
        time(name, 32, [&](id<MTLComputeCommandEncoder> e, int) { attn_cand_blocks(m, e, sc, len + 8, keep, len / 8 + 16, pos, 1, 1); });
        snprintf(name, sizeof name, "top-512, %d scores (masked)", len);
        time(name, 32, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_index_topk(m, e, sc, len + 8, keep, len / 8 + 16, true, picks, 512, pos, 1, 1);
        });
    }
    {
        const int pos = 32767;
        id<MTLBuffer> q = upload(rand_bf16_vec(r, 8 * 64 * 512));
        std::vector<uint16_t> wb(256 * 512), cb((size_t)(pos + 2) * 512);
        for (auto &v : wb) v = bf16_bits(r.normal());
        for (auto &v : cb) v = bf16_bits(r.normal());
        std::vector<int> pk(8 * 512);
        for (int i = 0; i < 8 * 512; i++) pk[i] = (i % 512) * 60;
        id<MTLBuffer> win = upload(wb), comp = upload(cb), picks = upload(pk), o = newbuf(8 * 64 * 512 * 4);
        AttnTensor sinks = gen_f32(r, 64, 0, 1);
        time("sparse attention, 128 + 512 rows, 64 heads", 32, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q, win, comp, picks, sinks, o, pos, 1, 1);
        });
        time("sparse attention, 8 rows", 32, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q, win, comp, picks, sinks, o, pos - 7, 1, 8);
        });
        id<MTLBuffer> q16 = upload(rand_bf16_vec(r, 16 * 64 * 512)), o16 = newbuf(16 * 64 * 512 * 4);
        std::vector<int> pk16(16 * 512);
        for (int i = 0; i < 16 * 512; i++) pk16[i] = (i % 512) * 60;
        id<MTLBuffer> picks16 = upload(pk16);
        time("sparse attention, 16 rows", 16, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q16, win, comp, picks16, sinks, o16, pos - 15, 1, 16);
        });
        time("window-only attention (ratio 0), 16 rows", 16, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q16, win, win, picks16, sinks, o16, pos - 15, 0, 16);
        });
        auto hash = [](id<MTLBuffer> b, size_t bytes) {
            uint64_t h = 1469598103934665603ull;
            const uint8_t *p = (const uint8_t *)[b contents];
            for (size_t i = 0; i < bytes; i++) h = (h ^ p[i]) * 1099511628211ull;
            return h;
        };
        printf("  sparse attention, 16 rows: output hash %016llx (STBL_MAC_ATTN_SCORES64_ROWS: the 64-entry scores kernel)\n",
               (unsigned long long)hash(o16, 16 * 64 * 512 * 4));
        attn_set_rows(m, 128);
        id<MTLBuffer> q128 = upload(rand_bf16_vec(r, 128 * 64 * 512)), o128 = newbuf(128 * 64 * 512 * 4);
        std::vector<int> pk128(128 * 512);
        for (int i = 0; i < 128 * 512; i++) pk128[i] = ((i % 512) * 60 + i / 512) % (pos + 1);
        id<MTLBuffer> picks128 = upload(pk128);
        time("sparse attention, 128 rows", 4, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q128, win, comp, picks128, sinks, o128, pos - 127, 1, 128);
        });
        printf("  sparse attention, 128 rows: output hash %016llx\n", (unsigned long long)hash(o128, 128 * 64 * 512 * 4));
        time("window-only attention (ratio 0), 128 rows", 4, [&](id<MTLComputeCommandEncoder> e, int) {
            attn_sparse(m, e, q128, win, win, picks128, sinks, o128, pos - 127, 0, 128);
        });
        printf("  window-only attention, 128 rows: output hash %016llx\n", (unsigned long long)hash(o128, 128 * 64 * 512 * 4));
        attn_set_rows(m, 16);
    }
    attn_destroy(m);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        g_ctx = stbl::mac::ctx_create();
        g_dev = g_ctx->dev;
        g_q = g_ctx->queue;
        g_gen = new Gen();
        printf("device: %s\n", [[g_dev name] UTF8String]);
        std::vector<std::string> what;
        for (int i = 1; i < argc; i++) what.push_back(argv[i]);
        if (what.empty()) what = {"unit", "layers", "real", "api"};
        try {
            for (const auto &w : what) {
                if (w == "unit") test_unit();
                else if (w == "layers") test_layers();
                else if (w == "real") test_real();
                else if (w == "api") test_api();
                else if (w == "bench") bench();
                else if (w == "pieces") bench_pieces();
                else printf("unknown: %s\n", w.c_str());
            }
        } catch (const std::exception &e) {
            printf("EXCEPTION: %s\n", e.what());
            return 2;
        }
        printf(g_fail ? "FAILED: %d checks\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
