// Correctness of the prefill kernels against FP64 CPU references, on synthetic data at the model's shapes.
//
// Tolerances and why:
//  - act_quant: bit for bit (the same operations: max, power-of-two scale, RNE to E4M3, BF16).
//  - dense GEMM, BF16/F16 activations: every product of a decoded weight and an activation is exact in FP32 and the
//    sum accumulates in FP32, so |y - ref| <= K * 2^-24 * sum_k |x_k w_k| (the bound of recursive FP32 summation);
//    observed errors are reported as err / sum|x w|. With round_out the reference is rounded to BF16 too and outputs
//    may differ by one BF16 step where the FP32 sum lands within its error of a rounding boundary: |y - bf16(ref)| must be
//    <= one BF16 step of ref + the bound above.
//  - FP32 activations: the matrix units' precision for FP32 operands is measured and reported; the test bounds it at
//    2^-10 * sum|x w| (documented in docs/mac/prefill.md).
//  - experts: (a) the SwiGLU output mid against the reference from FP64 gate/up: one BF16 step of the clamped g and u can
//    move by their own rounding, so |mid - ref| <= 2^-7 |ref| + 2^-7 * (scale of the row's terms); (b) midq is act_quant of
//    mid, bit for bit; (c) the down output from the GPU's midq: as the dense GEMM with BF16 output.
#include "pf_kernels.h"
#include "pf_plan.h"
#include "pf_ref.h"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace stbl::mac::prefill;
using namespace pfref;

static int g_fail = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);     \
            printf(__VA_ARGS__);                            \
            printf("\n");                                   \
            g_fail++;                                       \
        }                                                   \
    } while (0)

static void run(PfCtx &c, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    f(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) printf("command buffer error: %s\n", [[cb.error description] UTF8String]), g_fail++;
}

static void test_act_quant(PfCtx &c) {
    const size_t n = 64 * 5120;
    Rng r(1);
    id<MTLBuffer> x = pf_buf(c, n * 4), qb = pf_buf(c, n * 2), qf = pf_buf(c, n * 4);
    float *xp = (float *)x.contents;
    for (size_t i = 0; i < n; i++) {
        double v = r.normal() * std::ldexp(1.0, (int)(i / 32 % 24) - 12);  // blocks over 24 binades
        if (i % 977 == 0) v = 0;
        if (i / 32 % 101 == 7) v = 1e-7 * r.normal();  // amax below 1e-4
        xp[i] = (float)v;
    }
    run(c, [&](id<MTLComputeCommandEncoder> e) { pf_act_quant_fp8(c, e, {x, 0}, {qb, 0}, {qf, 0}, n); });
    std::vector<float> ref(n);
    act_quant_fp8(xp, ref.data(), n);
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        const float gq = ((float *)qf.contents)[i], gb = bf16_f(((uint16_t *)qb.contents)[i]);
        if (f_bits(gq) != f_bits(ref[i]) || f_bits(gb) != f_bits(ref[i])) {
            if (bad < 5) printf("  act_quant %zu: x %g gpu %g / %g ref %g\n", i, xp[i], gq, gb, ref[i]);
            bad++;
        }
    }
    CHECK(bad == 0, "act_quant: %zu of %zu differ", bad, n);
    printf("act_quant_fp8: %zu values, %zu differ from the reference\n", n, bad);
}

// x activations: FP8-quantized values (as the engine feeds FP8 weights) or plain BF16 / F16 / F32 values
struct DenseCase {
    const char *name;
    int M, N, K, groups;
    PfXType xt;
    PfWType wt;
    bool round_out;
    const char *tile;
    int check_rows;  // rows to check (all columns), spread over M incl. the last
};

static void test_dense(PfCtx &c, const DenseCase &t) {
    Rng r(42 + t.M + t.N);
    const int G = t.groups, Kt = t.K * G, Nt = t.N * G;  // x row: G * K values; weights: G * N rows of K
    const size_t xs = (size_t)t.M * Kt;
    std::vector<float> xf(xs);
    for (auto &v : xf) v = (float)(r.normal() * 2.0);
    std::vector<float> xv(xs);  // the values the GPU sees
    if (t.wt == PF_W_FP8 && t.xt == PF_X_BF16) act_quant_fp8(xf.data(), xv.data(), xs);
    else if (t.xt == PF_X_BF16) for (size_t i = 0; i < xs; i++) xv[i] = bf16r(xf[i]);
    else if (t.xt == PF_X_F16) for (size_t i = 0; i < xs; i++) xv[i] = (float)(_Float16)xf[i];
    else xv = xf;
    const size_t esz = t.xt == PF_X_F32 ? 4 : 2;
    id<MTLBuffer> xb = pf_buf(c, xs * esz);
    for (size_t i = 0; i < xs; i++) {
        if (t.xt == PF_X_BF16) ((uint16_t *)xb.contents)[i] = bf16_of(xv[i]);
        else if (t.xt == PF_X_F16) ((_Float16 *)xb.contents)[i] = (_Float16)xv[i];
        else ((float *)xb.contents)[i] = xv[i];
    }
    const size_t ws = (size_t)Nt * t.K;
    id<MTLBuffer> wb = pf_buf(c, ws * (t.wt == PF_W_FP8 ? 1 : 2)), sb = pf_buf(c, (size_t)((Nt + 31) / 32) * (t.K / 32));
    if (t.wt == PF_W_FP8) {
        fill_fp8((uint8_t *)wb.contents, ws, r);
        fill_scales((uint8_t *)sb.contents, sb.length, r);
    } else {
        for (size_t i = 0; i < ws; i++) ((uint16_t *)wb.contents)[i] = bf16_of((float)(r.normal() * 0.05));
    }
    auto wval = [&](int n, int k) -> double {  // row n of the stored matrix
        if (t.wt == PF_W_FP8)
            return e4m3(((uint8_t *)wb.contents)[(size_t)n * t.K + k]) * e8m0(((uint8_t *)sb.contents)[(size_t)(n / 32) * (t.K / 32) + k / 32]);
        return bf16_f(((uint16_t *)wb.contents)[(size_t)n * t.K + k]);
    };
    id<MTLBuffer> yb = pf_buf(c, (size_t)t.M * Nt * 4);
    PfGemm g;
    g.x = {xb, 0}, g.w = {wb, 0}, g.scale = {sb, 0}, g.y = {yb, 0};
    g.xt = t.xt, g.wt = t.wt, g.M = t.M, g.N = t.N, g.K = t.K, g.groups = G, g.x_gk = G > 1 ? t.K : 0, g.y_gn = G > 1 ? t.N : 0;
    g.round_out = t.round_out, g.tile = t.tile;
    run(c, [&](id<MTLComputeCommandEncoder> e) { pf_gemm(c, e, g); });
    const float *y = (const float *)yb.contents;
    double worst = 0;  // err / sum|x w|
    long bad = 0, checked = 0;
    for (int ci = 0; ci < t.check_rows; ci++) {
        const int m = t.check_rows == 1 ? t.M - 1 : (int)((long)ci * (t.M - 1) / (t.check_rows - 1));
        for (int g2 = 0; g2 < G; g2++)
            for (int n = 0; n < t.N; n++) {
                double s = 0, a = 0;
                const int wr = g2 * t.N + n;
                for (int k = 0; k < t.K; k++) {
                    const double p = (double)xv[(size_t)m * Kt + g2 * t.K + k] * wval(wr, k);
                    s += p, a += std::fabs(p);
                }
                const double got = y[(size_t)m * Nt + g2 * t.N + n];
                double err, lim;
                if (t.xt == PF_X_F32) err = std::fabs(got - s), lim = std::ldexp(a, -10);
                else if (t.round_out) {
                    const double rb = bf16r((float)s), step = std::fabs(rb) * std::ldexp(1.0, -7);
                    err = std::fabs(got - rb), lim = step + t.K * std::ldexp(a, -24);
                } else err = std::fabs(got - s), lim = t.K * std::ldexp(a, -24);
                if (a > 0) worst = std::max(worst, std::fabs(got - s) / a);
                checked++;
                if (!(err <= lim)) {
                    if (bad < 3) printf("  %s m %d g %d n %d: got %.9g ref %.9g |xw| %.4g\n", t.name, m, g2, n, got, s, a);
                    bad++;
                }
            }
    }
    CHECK(bad == 0, "%s: %ld of %ld outputs out of tolerance", t.name, bad, checked);
    printf("%-34s M %5d N %5d K %5d x%d %s: %ld outputs checked, max err/sum|xw| %.3g%s\n", t.name, t.M, t.N, t.K, G, t.tile ? t.tile : "auto",
           checked, worst, bad ? "  FAIL" : "");
}

// routed experts at the real shapes, few experts, skewed counts (incl. one wider than the widest tile)
static void test_experts(PfCtx &c, int force_rows, int n, int E, uint64_t seed) {
    const int D = 5120, I = 2304, topk = 6;
    Rng r(seed);
    PfSlotLayout lay = pf_slot_layout_packed(D, I);
    const size_t slot = (lay.bytes + 16383) / 16384 * 16384;
    id<MTLBuffer> slots = pf_buf(c, slot * E);
    uint8_t *sp = (uint8_t *)slots.contents;
    for (int e = 0; e < E; e++) {
        uint8_t *b = sp + (size_t)e * slot;
        for (int s = 0; s < 6; s += 2) {
            const size_t nc = lay.seg[s + 1] - lay.seg[s];
            for (size_t i = 0; i < nc; i++) b[lay.seg[s] + i] = (uint8_t)r.next();
            const size_t ns = (s == 4 ? lay.bytes : lay.seg[s + 2]) - lay.seg[s + 1];
            fill_scales(b + lay.seg[s + 1], ns, r, 116, 121);
        }
    }
    // routes: position j picks topk distinct experts, expert 0 is in every position (wider than 256 rows when n > 256)
    std::vector<int> ids(n * topk);
    std::vector<float> wts(n * topk);
    for (int j = 0; j < n; j++) {
        ids[j * topk] = 0;
        for (int k = 1; k < topk; k++) {
            int e;
            bool dup;
            do {
                e = 1 + (int)(r.next() % (E - 1));
                dup = false;
                for (int q = 0; q < k; q++) dup |= ids[j * topk + q] == e;
            } while (dup);
            ids[j * topk + k] = e;
        }
        for (int k = 0; k < topk; k++) wts[j * topk + k] = (float)(0.1 + 0.3 * r.uni());
    }
    PfExpertBatch b = pf_group_routes(ids.data(), wts.data(), n, topk, E);
    const int Q = (int)b.xi.size(), ne = (int)b.expert.size();
    // activations: FP8-quantized rows (BF16)
    std::vector<float> xf((size_t)n * D), xq((size_t)n * D);
    for (auto &v : xf) v = (float)(r.normal() * 1.5);
    act_quant_fp8(xf.data(), xq.data(), xf.size());
    id<MTLBuffer> xb = pf_buf(c, xq.size() * 2);
    for (size_t i = 0; i < xq.size(); i++) ((uint16_t *)xb.contents)[i] = bf16_of(xq[i]);
    auto ibuf = [&](const std::vector<int> &v) { id<MTLBuffer> bb = pf_buf(c, v.size() * 4); memcpy(bb.contents, v.data(), v.size() * 4); return bb; };
    id<MTLBuffer> xi = ibuf(b.xi), yi = ibuf(b.yi), q0 = ibuf(b.q0), cnt = ibuf(b.cnt);
    id<MTLBuffer> wt = pf_buf(c, Q * 4);
    memcpy(wt.contents, b.wt.data(), Q * 4);
    id<MTLBuffer> off = pf_buf(c, ne * 8);
    for (int e = 0; e < ne; e++) ((uint64_t *)off.contents)[e] = (uint64_t)b.expert[e] * slot;
    id<MTLBuffer> xg = pf_buf(c, (size_t)(Q + 256) * D * 2), mid = pf_buf(c, (size_t)Q * I * 4), gub = pf_buf(c, (size_t)Q * I * 4), midq = pf_buf(c, (size_t)(Q + 256) * I * 2),
                  eo = pf_buf(c, (size_t)n * topk * D * 2);
    PfExperts ex;
    ex.xg = {xg, 0}, ex.slots = {slots, 0}, ex.off = {off, 0}, ex.q0 = {q0, 0}, ex.cnt = {cnt, 0}, ex.yi = {yi, 0}, ex.wt = {wt, 0};
    ex.gu = {gub, 0}, ex.mid = {mid, 0}, ex.midq = {midq, 0}, ex.eo = {eo, 0};
    ex.ne = ne, ex.Q = Q, ex.widest = b.widest, ex.lay = lay;
    std::vector<int> items;
    pf_expert_tiles(b.cnt, items, ex.cls, force_rows);
    id<MTLBuffer> itb = ibuf(items);
    ex.items = {itb, 0};
    run(c, [&](id<MTLComputeCommandEncoder> e) {
        pf_gather_rows(c, e, {xb, 0}, {xi, 0}, {xg, 0}, Q, D);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        pf_experts(c, e, ex);
    });
    // gather: bit for bit
    long gbad = 0;
    for (int q = 0; q < Q; q++)
        if (memcmp((uint16_t *)xg.contents + (size_t)q * D, (uint16_t *)xb.contents + (size_t)b.xi[q] * D, D * 2)) gbad++;
    CHECK(gbad == 0, "gather: %ld rows differ", gbad);
    // (b) midq = act_quant(mid), bit for bit
    std::vector<float> mq((size_t)Q * I);
    act_quant_fp8((float *)mid.contents, mq.data(), mq.size());
    long qbad = 0;
    for (size_t i = 0; i < mq.size(); i++) qbad += bf16_of(mq[i]) != ((uint16_t *)midq.contents)[i];
    CHECK(qbad == 0, "experts midq: %ld differ", qbad);
    // (a), (c) on sampled pair rows: the first and last row of every expert, and of expert 0 rows around the tiles' edges
    auto w4 = [&](int e, int s, int row, int k, int K) {
        const uint8_t *bb = sp + (size_t)b.expert[e] * slot;
        const uint8_t code = bb[lay.seg[s] + (size_t)row * (K / 2) + k / 2];
        return fp4(k & 1 ? code >> 4 : code & 15) * e8m0(bb[lay.seg[s + 1] + (size_t)row * (K / 32) + k / 32]);
    };
    std::vector<int> rows;
    for (int e = 0; e < ne; e++) rows.push_back(b.q0[e]), rows.push_back(b.q0[e] + b.cnt[e] - 1);
    for (int m : {31, 32, 63, 64, 127, 128, 255, 256, 257}) if (m < b.cnt[0]) rows.push_back(b.q0[0] + m);
    std::vector<int> ent(Q);
    for (int e = 0; e < ne; e++) for (int q = b.q0[e]; q < b.q0[e] + b.cnt[e]; q++) ent[q] = e;
    double worst_mid = 0, worst_dn = 0;
    long mbad = 0, dbad = 0, checked = 0;
    for (int q : rows) {
        const int e = ent[q], j = b.xi[q];
        for (int i = 0; i < I; i++) {
            double g = 0, u = 0, ag = 0, au = 0;
            for (int k = 0; k < D; k++) {
                const double xv = xq[(size_t)j * D + k], pg = xv * w4(e, 0, i, k, D), pu = xv * w4(e, 2, i, k, D);
                g += pg, u += pu, ag += std::fabs(pg), au += std::fabs(pu);
            }
            double gv = bf16r((float)g), uv = bf16r((float)u);
            uv = std::fmin(std::fmax(uv, -10.0), 10.0), gv = std::fmin(gv, 10.0);
            const double ref = gv / (1 + std::exp(-gv)) * uv * b.wt[q];
            const double got = ((float *)mid.contents)[(size_t)q * I + i];
            // a BF16 step of g or u (relative 2^-8 each, plus the sums' FP32 error) moves silu(g) u by at most ~2^-7 relative
            const double scale = (std::fabs(gv) + ag * 1e-5 + 1e-30) * (std::fabs(uv) + au * 1e-5) * b.wt[q];
            const double err = std::fabs(got - ref);
            worst_mid = std::max(worst_mid, err / (scale + 1e-30));
            if (err > std::ldexp(std::fabs(ref), -7) + std::ldexp(scale, -7) + 1e-30) {
                if (mbad < 3) printf("  mid q %d i %d: got %.8g ref %.8g\n", q, i, got, ref);
                mbad++;
            }
        }
        for (int d = 0; d < D; d++) {
            double s = 0, a = 0;
            for (int i = 0; i < I; i++) {
                const double p = (double)bf16_f(((uint16_t *)midq.contents)[(size_t)q * I + i]) * w4(e, 4, d, i, I);
                s += p, a += std::fabs(p);
            }
            const double got = bf16_f(((uint16_t *)eo.contents)[(size_t)b.yi[q] * D + d]);
            const double rb = bf16r((float)s);
            if (a > 0) worst_dn = std::max(worst_dn, std::fabs(got - s) / a);
            checked++;
            if (std::fabs(got - rb) > std::fabs(rb) * std::ldexp(1.0, -7) + I * std::ldexp(a, -24)) {
                if (dbad < 3) printf("  down q %d d %d: got %.8g ref %.8g\n", q, d, got, s);
                dbad++;
            }
        }
    }
    CHECK(mbad == 0, "experts mid: %ld out of tolerance", mbad);
    CHECK(dbad == 0, "experts down: %ld out of tolerance", dbad);
    printf("experts rows %-4d n %4d E %2d: %d pairs, widest %d; %zu rows checked (%ld down outputs); max mid err/scale %.3g, down err/sum|xw| %.3g%s\n",
           force_rows, n, E, Q, b.widest, rows.size(), checked, worst_mid, worst_dn, (mbad || dbad || qbad || gbad) ? "  FAIL" : "");
}

static void test_moe_sum(PfCtx &c) {
    const int n = 37, topk = 6, dim = 5120;
    Rng r(7);
    id<MTLBuffer> eo = pf_buf(c, (size_t)n * topk * dim * 2), sh = pf_buf(c, (size_t)n * dim * 4), out = pf_buf(c, (size_t)n * dim * 4);
    for (size_t i = 0; i < (size_t)n * topk * dim; i++) ((uint16_t *)eo.contents)[i] = bf16_of((float)r.normal());
    for (size_t i = 0; i < (size_t)n * dim; i++) ((float *)sh.contents)[i] = bf16r((float)r.normal());
    run(c, [&](id<MTLComputeCommandEncoder> e) { pf_moe_sum(c, e, {eo, 0}, {sh, 0}, {out, 0}, n, topk, dim); });
    long bad = 0;
    for (int j = 0; j < n; j++)
        for (int d = 0; d < dim; d++) {
            float v = 0;
            for (int k = 0; k < topk; k++) v += bf16_f(((uint16_t *)eo.contents)[((size_t)j * topk + k) * dim + d]);
            const float ref = bf16r(v + ((float *)sh.contents)[(size_t)j * dim + d]);
            bad += f_bits(ref) != f_bits(((float *)out.contents)[(size_t)j * dim + d]);
        }
    CHECK(bad == 0, "moe_sum: %ld differ", bad);
    printf("moe_sum: %d x %d, %ld differ (bit for bit, the same order of FP32 additions)\n", n, dim, bad);
}

static void test_plan() {
    // the expected distinct experts of the uniform model against a count from uniform routes
    Rng r(3);
    for (int n : {64, 512, 2048}) {
        std::vector<int> ids(n * 6);
        for (int j = 0; j < n; j++)
            for (int k = 0; k < 6; k++) {
                int e;
                bool dup;
                do {
                    e = (int)(r.next() % 384), dup = false;
                    for (int q = 0; q < k; q++) dup |= ids[j * 6 + q] == e;
                } while (dup);
                ids[j * 6 + k] = e;
            }
        const double ex = pf_expected_distinct(n), got = pf_distinct(ids.data(), n, 6, 384);
        CHECK(std::fabs(got - ex) < 4 * std::sqrt(ex) + 2, "distinct n %d: %g vs %g", n, got, ex);
        printf("distinct experts, n %4d: expected %.1f, uniform routes gave %.0f\n", n, ex, got);
    }
    // grouping: rows in position order within an expert, yi = j * topk + r
    const int ids[] = {3, 1, 1, 2, 3, 0};
    const float w[] = {.1f, .2f, .3f, .4f, .5f, .6f};
    PfExpertBatch b = pf_group_routes(ids, w, 3, 2, 4);
    CHECK(b.expert == std::vector<int>({0, 1, 2, 3}) && b.cnt == std::vector<int>({1, 2, 1, 2}) && b.xi == std::vector<int>({2, 0, 1, 1, 0, 2}) &&
              b.yi == std::vector<int>({5, 1, 2, 3, 0, 4}) && b.widest == 2,
          "pf_group_routes");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        PfCtx c;
        std::string err;
        if (!pf_ctx_init(c, &err)) {
            printf("FAIL: %s\n", err.c_str());
            return 1;
        }
        test_plan();
        test_act_quant(c);
        test_moe_sum(c);
        const DenseCase cases[] = {
            {"wq_a fp8 bf16-x", 200, 1280, 5120, 1, PF_X_BF16, PF_W_FP8, false, nullptr, 4},
            {"wq_a fp8 bf16-x round", 2048, 1280, 5120, 1, PF_X_BF16, PF_W_FP8, true, nullptr, 3},
            {"wkv fp8 tile 32x64", 77, 512, 5120, 1, PF_X_BF16, PF_W_FP8, false, "32x64", 4},
            {"wq_b fp8 tile 128x128", 130, 32768, 1280, 1, PF_X_BF16, PF_W_FP8, true, "128x128", 2},
            {"wo_a fp8 grouped 8", 300, 1024, 4096, 8, PF_X_BF16, PF_W_FP8, true, "64x64", 2},
            {"wo_b fp8 tile 128x64", 129, 5120, 8192, 1, PF_X_BF16, PF_W_FP8, false, "128x64", 2},
            {"shared w2 fp8 tile 256x64", 513, 5120, 2304, 1, PF_X_BF16, PF_W_FP8, false, "256x64", 3},
            {"rows past N (N 32)", 100, 32, 5120, 1, PF_X_BF16, PF_W_FP8, false, nullptr, 3},
            {"wq_a fp8 f16-x", 100, 1280, 5120, 1, PF_X_F16, PF_W_FP8, false, nullptr, 3},
            {"wq_a fp8 f32-x", 100, 1280, 5120, 1, PF_X_F32, PF_W_FP8, false, nullptr, 3},
            {"router bf16-w bf16-x", 256, 384, 5120, 1, PF_X_BF16, PF_W_BF16, false, nullptr, 4},
            {"router bf16-w f32-x", 256, 384, 5120, 1, PF_X_F32, PF_W_BF16, false, nullptr, 4},
        };
        for (const auto &t : cases) test_dense(c, t);
        test_experts(c, 32, 64, 12, 11);
        test_experts(c, 64, 300, 24, 12);
        test_experts(c, 128, 300, 12, 13);
        test_experts(c, 256, 520, 8, 14);
        test_experts(c, 0, 700, 40, 15);  // the default plan: 256-row tiles and the smallest that holds the rest
        test_experts(c, 0, 1100, 6, 16);
        printf(g_fail ? "test_prefill: %d FAILED\n" : "test_prefill: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
