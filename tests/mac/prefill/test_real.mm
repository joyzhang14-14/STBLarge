// The prefill kernels on real tensors of DeepSeek-V4.1-Flash-1214 (~/models/DeepSeek-V4.1-Flash-1214, read-only),
// against FP64 references: every dense product of one layer (FP8 and BF16) and a set of its routed experts read as the
// expert cache would hold them (the checkpoint's two byte ranges in one slot). Activations are synthetic (normal values,
// act_quant'd where the engine quantizes them). Tolerances as tests/mac/prefill/test_prefill.mm. Skips (exit 0) when the
// shard is not complete or core's safetensors reader is not there.
//   test_real [layer (default 2)] [model dir]
#include "pf_kernels.h"
#include "pf_ref.h"
#include "safetensors.h"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace stbl::mac::prefill;
using namespace pfref;
namespace st = stbl::mac::st;

static int g_fail = 0;

static void run(PfCtx &c, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    f(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) printf("command buffer error: %s\n", [[cb.error description] UTF8String]), g_fail++;
}

static id<MTLBuffer> load(PfCtx &c, st::Model &m, const std::string &name, const st::Tensor **out = nullptr) {
    const st::Tensor &t = m.need(name);
    id<MTLBuffer> b = pf_buf(c, t.nbytes);
    std::string err;
    if (!m.read(t, b.contents, 0, t.nbytes, &err)) throw std::runtime_error(name + ": " + err);
    if (out) *out = &t;
    return b;
}

// One dense product of the layer: W [groups * N][K] (FP8 + scale, or BF16), M positions.
static void dense(PfCtx &c, st::Model &m, const std::string &name, int M, int groups, bool bf16w) {
    const st::Tensor *tw;
    id<MTLBuffer> w = load(c, m, name + ".weight", &tw), s = bf16w ? nil : load(c, m, name + ".scale");
    const int rows = (int)tw->shape[0], K = (int)tw->shape[1], N = rows / groups, Kt = K * groups;
    Rng r(rows + K);
    std::vector<float> xf((size_t)M * Kt), xv(xf.size());
    for (auto &v : xf) v = (float)(r.normal() * 0.7);
    if (bf16w) for (size_t i = 0; i < xf.size(); i++) xv[i] = bf16r(xf[i]);
    else act_quant_fp8(xf.data(), xv.data(), xf.size());
    id<MTLBuffer> xb = pf_buf(c, xv.size() * 2), yb = pf_buf(c, (size_t)M * rows * 4);
    for (size_t i = 0; i < xv.size(); i++) ((uint16_t *)xb.contents)[i] = bf16_of(xv[i]);
    PfGemm g;
    g.x = {xb, 0}, g.w = {w, 0}, g.scale = {s, 0}, g.y = {yb, 0}, g.wt = bf16w ? PF_W_BF16 : PF_W_FP8;
    g.M = M, g.N = N, g.K = K, g.groups = groups, g.x_gk = groups > 1 ? K : 0, g.y_gn = groups > 1 ? N : 0;
    run(c, [&](id<MTLComputeCommandEncoder> e) { pf_gemm(c, e, g); });
    const uint8_t *wp = (const uint8_t *)w.contents, *sp = s ? (const uint8_t *)s.contents : nullptr;
    double worst = 0;
    long bad = 0, checked = 0;
    for (int m0 : {0, M / 2, M - 1})
        for (int gi = 0; gi < groups; gi++)
            for (int n = 0; n < N; n++) {
                const int wr = gi * N + n;
                double sum = 0, a = 0;
                for (int k = 0; k < K; k++) {
                    const double wv = bf16w ? bf16_f(((const uint16_t *)wp)[(size_t)wr * K + k])
                                            : e4m3(wp[(size_t)wr * K + k]) * e8m0(sp[(size_t)(wr / 32) * (K / 32) + k / 32]);
                    const double p = xv[(size_t)m0 * Kt + gi * K + k] * wv;
                    sum += p, a += std::fabs(p);
                }
                const double got = ((float *)yb.contents)[(size_t)m0 * rows + gi * N + n];
                if (a > 0) worst = std::max(worst, std::fabs(got - sum) / a);
                checked++;
                if (std::fabs(got - sum) > K * std::ldexp(a, -24)) bad++;
            }
    if (bad) g_fail++;
    printf("%-44s %-5s [%6d, %5d] x%d, M %d: %ld outputs, max err/sum|xw| %.3g%s\n", name.c_str(), bf16w ? "BF16" : "FP8", rows, K, groups, M,
           checked, worst, bad ? "  FAIL" : "");
}

static void experts(PfCtx &c, st::Model &m, int layer, int E, int n) {
    const int D = 5120, I = 2304, topk = 6;
    PfSlotLayout lay = pf_slot_layout_checkpoint(D, I);
    const size_t slot = (lay.bytes + 16383) / 16384 * 16384;
    id<MTLBuffer> slots = pf_buf(c, slot * E);
    const uint64_t codes = lay.seg[1], scales = lay.bytes - lay.seg[1];
    for (int e = 0; e < E; e++) {  // the expert cache's two preads
        const std::string p = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(e) + ".";
        const st::Tensor &w1 = m.need(p + "w1.weight"), &s1 = m.need(p + "w1.scale");
        std::string err;
        if (!m.pread_range(w1.shard, w1.offset, codes, (uint8_t *)slots.contents + e * slot, &err) ||
            !m.pread_range(s1.shard, s1.offset, scales, (uint8_t *)slots.contents + e * slot + codes, &err))
            throw std::runtime_error(err);
        // the layout assumption: w2, w3 and their scales follow w1 (core/FORMATS.md)
        if (m.need(p + "w2.weight").offset != w1.offset + lay.seg[4] || m.need(p + "w3.weight").offset != w1.offset + lay.seg[2] ||
            m.need(p + "w3.scale").offset != s1.offset + lay.seg[3] - codes)
            throw std::runtime_error("expert byte layout differs from core/FORMATS.md");
    }
    Rng r(99);
    std::vector<int> ids(n * topk);
    std::vector<float> wts(n * topk);
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < topk; k++) {
            int e;
            bool dup;
            do {
                e = (int)(r.next() % E), dup = false;
                for (int q = 0; q < k; q++) dup |= ids[j * topk + q] == e;
            } while (dup);
            ids[j * topk + k] = e, wts[j * topk + k] = (float)(0.05 + 0.3 * r.uni());
        }
    }
    PfExpertBatch b = pf_group_routes(ids.data(), wts.data(), n, topk, E);
    const int Q = (int)b.xi.size(), ne = (int)b.expert.size();
    std::vector<float> xf((size_t)n * D), xq(xf.size());
    for (auto &v : xf) v = (float)(r.normal() * 0.5);
    act_quant_fp8(xf.data(), xq.data(), xf.size());
    id<MTLBuffer> xb = pf_buf(c, xq.size() * 2);
    for (size_t i = 0; i < xq.size(); i++) ((uint16_t *)xb.contents)[i] = bf16_of(xq[i]);
    auto ibuf = [&](const std::vector<int> &v) { id<MTLBuffer> bb = pf_buf(c, v.size() * 4); memcpy(bb.contents, v.data(), v.size() * 4); return bb; };
    std::vector<int> items;
    PfExperts ex;
    pf_expert_tiles(b.cnt, items, ex.cls);
    id<MTLBuffer> xi = ibuf(b.xi), yi = ibuf(b.yi), q0 = ibuf(b.q0), cnt = ibuf(b.cnt), itb = ibuf(items), wt = pf_buf(c, Q * 4), off = pf_buf(c, ne * 8);
    memcpy(wt.contents, b.wt.data(), Q * 4);
    for (int e = 0; e < ne; e++) ((uint64_t *)off.contents)[e] = (uint64_t)b.expert[e] * slot;
    id<MTLBuffer> xg = pf_buf(c, (size_t)(Q + 256) * D * 2), gub = pf_buf(c, (size_t)Q * I * 4), mid = pf_buf(c, (size_t)Q * I * 4),
                  midq = pf_buf(c, (size_t)(Q + 256) * I * 2), eo = pf_buf(c, (size_t)n * topk * D * 2);
    ex.xg = {xg, 0}, ex.slots = {slots, 0}, ex.off = {off, 0}, ex.q0 = {q0, 0}, ex.cnt = {cnt, 0}, ex.yi = {yi, 0}, ex.wt = {wt, 0};
    ex.gu = {gub, 0}, ex.mid = {mid, 0}, ex.midq = {midq, 0}, ex.eo = {eo, 0}, ex.items = {itb, 0};
    ex.ne = ne, ex.Q = Q, ex.widest = b.widest, ex.lay = lay;
    run(c, [&](id<MTLComputeCommandEncoder> e) {
        pf_gather_rows(c, e, {xb, 0}, {xi, 0}, {xg, 0}, Q, D);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        pf_experts(c, e, ex);
    });
    const uint8_t *sp = (const uint8_t *)slots.contents;
    auto w4 = [&](int e, int s, int row, int k, int K) {
        const uint8_t *bb = sp + (size_t)b.expert[e] * slot;
        const uint8_t code = bb[lay.seg[s] + (size_t)row * (K / 2) + k / 2];
        return fp4(k & 1 ? code >> 4 : code & 15) * e8m0(bb[lay.seg[s + 1] + (size_t)row * (K / 32) + k / 32]);
    };
    std::vector<int> ent(Q);
    for (int e = 0; e < ne; e++) for (int q = b.q0[e]; q < b.q0[e] + b.cnt[e]; q++) ent[q] = e;
    std::vector<float> mq((size_t)Q * I);
    act_quant_fp8((float *)mid.contents, mq.data(), mq.size());
    long qbad = 0, mbad = 0, dbad = 0, checked = 0;
    for (size_t i = 0; i < mq.size(); i++) qbad += bf16_of(mq[i]) != ((uint16_t *)midq.contents)[i];
    double worst_mid = 0, worst_dn = 0;
    for (int e = 0; e < ne; e++)
        for (int q : {b.q0[e], b.q0[e] + b.cnt[e] - 1}) {
            const int j = b.xi[q];
            for (int i = 0; i < I; i++) {
                double g = 0, u = 0, ag = 0, au = 0;
                for (int k = 0; k < D; k++) {
                    const double xv = xq[(size_t)j * D + k], pg = xv * w4(e, 0, i, k, D), pu = xv * w4(e, 2, i, k, D);
                    g += pg, u += pu, ag += std::fabs(pg), au += std::fabs(pu);
                }
                double gv = bf16r((float)g), uv = bf16r((float)u);
                uv = std::fmin(std::fmax(uv, -10.0), 10.0), gv = std::fmin(gv, 10.0);
                const double ref = gv / (1 + std::exp(-gv)) * uv * b.wt[q], got = ((float *)mid.contents)[(size_t)q * I + i];
                const double scale = (std::fabs(gv) + ag * 1e-5 + 1e-30) * (std::fabs(uv) + au * 1e-5) * b.wt[q];
                worst_mid = std::max(worst_mid, std::fabs(got - ref) / scale);
                if (std::fabs(got - ref) > std::ldexp(std::fabs(ref), -7) + std::ldexp(scale, -7) + 1e-30) mbad++;
            }
            for (int d = 0; d < D; d++) {
                double s = 0, a = 0;
                for (int i = 0; i < I; i++) {
                    const double p = (double)bf16_f(((uint16_t *)midq.contents)[(size_t)q * I + i]) * w4(e, 4, d, i, I);
                    s += p, a += std::fabs(p);
                }
                const double got = bf16_f(((uint16_t *)eo.contents)[(size_t)b.yi[q] * D + d]), rb = bf16r((float)s);
                if (a > 0) worst_dn = std::max(worst_dn, std::fabs(got - s) / a);
                checked++;
                if (std::fabs(got - rb) > std::fabs(rb) * std::ldexp(1.0, -7) + I * std::ldexp(a, -24)) dbad++;
            }
        }
    if (qbad || mbad || dbad) g_fail++;
    printf("layers.%d.ffn.experts.0-%d (FP4, slot = two preads): n %d, %d pairs; midq %ld differ, mid %ld out (max err/scale %.3g), down %ld of %ld out "
           "(max err/sum|xw| %.3g)%s\n",
           layer, E - 1, n, Q, qbad, mbad, worst_mid, dbad, checked, worst_dn, (qbad || mbad || dbad) ? "  FAIL" : "");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const int layer = argc > 1 ? atoi(argv[1]) : 2;
        const std::string dir = argc > 2 ? argv[2] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        st::Model m;
        std::string err;
        if (!m.open(dir, &err)) return printf("test_real: skipped (%s)\n", err.c_str()), 0;
        const std::string L = "layers." + std::to_string(layer) + ".";
        const st::Tensor *t = m.find(L + "attn.wq_a.weight");
        if (!t || !m.readable(*t)) return printf("test_real: skipped (layer %d not complete)\n", layer), 0;
        PfCtx c;
        if (!pf_ctx_init(c, &err)) return printf("FAIL: %s\n", err.c_str()), 1;
        try {
            const int M = 160;
            dense(c, m, L + "attn.wq_a", M, 1, false);
            dense(c, m, L + "attn.wkv", M, 1, false);
            dense(c, m, L + "attn.wq_b", M, 1, false);
            dense(c, m, L + "attn.wo_a", M, 8, false);
            dense(c, m, L + "attn.wo_b", M, 1, false);
            dense(c, m, L + "ffn.shared_experts.w1", M, 1, false);
            dense(c, m, L + "ffn.shared_experts.w3", M, 1, false);
            dense(c, m, L + "ffn.shared_experts.w2", M, 1, false);
            dense(c, m, L + "ffn.gate", M, 1, true);
            if (m.find(L + "attn.indexer.wq_b.weight")) dense(c, m, L + "attn.indexer.wq_b", M, 1, false);
            if (m.find(L + "attn.compressor.wkv.weight")) dense(c, m, L + "attn.compressor.wkv", M, 1, true);
            experts(c, m, layer, 16, 200);
        } catch (const std::exception &e) {
            printf("FAIL: %s\n", e.what());
            return 1;
        }
        printf(g_fail ? "test_real: %d FAILED\n" : "test_real: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
