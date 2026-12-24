// The block module on the checkpoint's own tensors (one layer, the embedding, the final norm and the output head), against
// the same CPU references as test_block.mm. The stream fed in: real token embeddings expanded to the 4 copies, a stand-in
// attention output (the attention is another module's), stand-in routed outputs (likewise). Skips (exit 0) when a shard it
// needs is not complete. Usage: test_real <model dir> [layer = 1]
#include "ref.h"
#include "safetensors.h"

#include <chrono>
#include <set>
#include <thread>

using namespace stbl::mac;

static Tally T;
static Env E;
static const BlkCfg C;
static st::Model M;

static bool have(const std::vector<std::string> &names) {
    for (const auto &n : names) {
        const st::Tensor *t = M.find(n);
        if (!t || !M.readable(*t)) {
            printf("SKIP: %s %s\n", n.c_str(), t ? "is in a shard not yet complete" : "not found");
            return false;
        }
    }
    return true;
}
static id<MTLBuffer> load(const std::string &name) {
    const st::Tensor &t = M.need(name);
    id<MTLBuffer> b = newbuf(E, t.nbytes);
    std::string err;
    if (!M.read(t, b.contents, 0, UINT64_MAX, &err)) {
        fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str());
        exit(2);
    }
    return b;
}

static void check_mixes(const char *what, const float *x, id<MTLBuffer> fn, id<MTLBuffer> sc, id<MTLBuffer> bs, id<MTLBuffer> pre,
                        id<MTLBuffer> post, id<MTLBuffer> comb, int n) {
    const int D = C.dim;
    double e = 0;
    for (int p = 0; p < n; p++) {
        double rp[4], ro[4], rc[16];
        ref_hc_mixes(x + (size_t)p * 4 * D, P<float>(fn), P<float>(sc), P<float>(bs), 4, D, C.sinkhorn_iters, C.norm_eps, C.hc_eps, rp, ro, rc);
        for (int j = 0; j < 4; j++) e = std::max({e, fabs(P<float>(pre)[p * 4 + j] - rp[j]), fabs(P<float>(post)[p * 4 + j] - ro[j])});
        for (int j = 0; j < 16; j++) e = std::max(e, fabs(P<float>(comb)[p * 16 + j] - rc[j]));
    }
    T.check(e < 1e-5, what, "max abs err vs FP64 %.2e (< 1e-5)", e);
}
static void check_pre_norm(const char *what, const float *x, id<MTLBuffer> pre, const uint16_t *nw, id<MTLBuffer> t0, id<MTLBuffer> xn,
                           int n) {
    const int D = C.dim;
    int tbad = 0, flips = 0, far = 0;
    std::vector<float> t(D), xr(D);
    for (int p = 0; p < n; p++) {
        ref_hc_pre(x + (size_t)p * 4 * D, P<float>(pre) + p * 4, 4, D, t.data());
        ref_rms_norm(t.data(), nw, D, C.norm_eps, xr.data());
        for (int d = 0; d < D; d++) {
            tbad += fbits(t[d]) != fbits(P<float>(t0)[(size_t)p * D + d]);
            const float g = P<float>(xn)[(size_t)p * D + d];
            if (g != xr[d]) flips++, far += fabsf(g - xr[d]) > fabsf(xr[d]) * (1.f / 128);
        }
    }
    T.check(tbad == 0 && far == 0 && flips < n * D / 100, what, "hc_pre diffs %g; norm 1-step %g, larger %g", tbad, flips, far);
}
static void check_post(const char *what, const float *y, const float *res, id<MTLBuffer> post, id<MTLBuffer> comb, id<MTLBuffer> out,
                       int n) {
    const int D = C.dim;
    int bad = 0;
    std::vector<float> o(4 * D);
    for (int p = 0; p < n; p++) {
        ref_hc_post(y + (size_t)p * D, res + (size_t)p * 4 * D, P<float>(post) + p * 4, P<float>(comb) + p * 16, 4, D, o.data());
        for (int i = 0; i < 4 * D; i++) bad += fbits(o[i]) != fbits(P<float>(out)[(size_t)p * 4 * D + i]);
    }
    T.check(bad == 0, what, "%g differing bits", bad);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        const int L = argc > 2 ? atoi(argv[2]) : 1;
        std::string err;
        if (!M.open(dir, &err)) {
            printf("SKIP: %s\n", err.c_str());
            return 0;
        }
        const std::string lp = "layers." + std::to_string(L) + ".";
        const std::vector<std::string> need = {"embed.weight", lp + "hc_attn_fn", lp + "hc_attn_scale", lp + "hc_attn_base",
                                               lp + "hc_ffn_fn", lp + "hc_ffn_scale", lp + "hc_ffn_base", lp + "attn_norm.weight",
                                               lp + "ffn_norm.weight", lp + "ffn.gate.weight", lp + "ffn.gate.bias",
                                               lp + "ffn.shared_experts.w1.weight", lp + "ffn.shared_experts.w1.scale",
                                               lp + "ffn.shared_experts.w3.weight", lp + "ffn.shared_experts.w3.scale",
                                               lp + "ffn.shared_experts.w2.weight", lp + "ffn.shared_experts.w2.scale"};
        if (!have(need)) return 0;
        E = env_open();
        printf("block on the checkpoint's tensors (layer %d), %s\n", L, E.dev.name.UTF8String);
        const int D = C.dim, N = 16, Ex = C.experts, K = C.topk, I = C.inter;

        // tokens: a spread over the vocabulary (ordinary text ids and a few special ones)
        std::vector<int> tok = {0, 1, 2, 100, 1000, 3000, 9000, 20000, 33333, 50000, 70000, 90000, 110000, 128000, 128799, 129279};
        id<MTLBuffer> emb = load("embed.weight"), btok = upload(E, tok);
        id<MTLBuffer> h = newbuf(E, (size_t)N * 4 * D * 4), pm = newbuf(E, N * 16);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_embed(E.k, enc, B(emb), B(btok), B(h), B(pm), N); });
        {
            int bad = 0;
            for (int p = 0; p < N; p++)
                for (int j = 0; j < 4; j++)
                    for (int d = 0; d < D; d++)
                        bad += P<float>(h)[((size_t)p * 4 + j) * D + d] != bf16_val(P<uint16_t>(emb)[(size_t)tok[p] * D + d]);
            T.check(bad == 0, "embedding rows (16 tokens) exact", "%g differing", bad);
        }
        const std::vector<float> hx(P<float>(h), P<float>(h) + (size_t)N * 4 * D);

        // the attention half: hc_attn mixes, hc_pre (one-hot pre_mix at the first layer; here: layer L's input) + attn_norm
        id<MTLBuffer> afn = load(lp + "hc_attn_fn"), asc = load(lp + "hc_attn_scale"), abs_ = load(lp + "hc_attn_base");
        id<MTLBuffer> anw = load(lp + "attn_norm.weight"), fnw = load(lp + "ffn_norm.weight");
        id<MTLBuffer> ffn = load(lp + "hc_ffn_fn"), fsc = load(lp + "hc_ffn_scale"), fbs = load(lp + "hc_ffn_base");
        id<MTLBuffer> scr = newbuf(E, blk_hc_scratch_bytes(N));
        id<MTLBuffer> apre = newbuf(E, N * 16), apost = newbuf(E, N * 16), acomb = newbuf(E, N * 64);
        id<MTLBuffer> xn = newbuf(E, (size_t)N * D * 4), t0 = newbuf(E, (size_t)N * D * 4);
        // a premix that is not one-hot, to exercise hc_pre: the previous layer's would be like this layer's own pre
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_hc_mixes(E.k, enc, B(h), B(afn), B(asc), B(abs_), B(apre), B(apost), B(acomb), B(scr), N);
            blk_hc_pre_norm(E.k, enc, B(h), B(apre), B(anw), B(xn), B(t0), N);
        });
        printf("  real hc_attn: pre %.4f %.4f %.4f %.4f  post %.4f ..  comb[0] %.4f\n", P<float>(apre)[0], P<float>(apre)[1], P<float>(apre)[2],
               P<float>(apre)[3], P<float>(apost)[0], P<float>(acomb)[0]);
        check_mixes("hc_attn mixes (Sinkhorn) on real hc_attn_fn/scale/base", hx.data(), afn, asc, abs_, apre, apost, acomb, N);
        check_pre_norm("hc_pre + attn_norm (real weight)", hx.data(), apre, P<uint16_t>(anw), t0, xn, N);

        // attention output stand-in, hc_post into res
        Rng r(11);
        auto sub = hidden(r, (size_t)N * D, 0.05f);
        id<MTLBuffer> bsub = upload(E, sub), res = newbuf(E, (size_t)N * 4 * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_hc_post(E.k, enc, B(bsub), B(h), B(apost), B(acomb), B(res), N); });
        check_post("hc_post (attention side)", sub.data(), hx.data(), apost, acomb, res, N);
        const std::vector<float> rx(P<float>(res), P<float>(res) + (size_t)N * 4 * D);

        // the FFN half: hc_ffn mixes on res, hc_pre with the attention side's pre + ffn_norm
        id<MTLBuffer> fpre = newbuf(E, N * 16), fpost = newbuf(E, N * 16), fcomb = newbuf(E, N * 64);
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_hc_mixes(E.k, enc, B(res), B(ffn), B(fsc), B(fbs), B(fpre), B(fpost), B(fcomb), B(scr), N);
            blk_hc_pre_norm(E.k, enc, B(res), B(apre), B(fnw), B(xn), B(t0), N);
        });
        check_mixes("hc_ffn mixes (Sinkhorn) on real weights", rx.data(), ffn, fsc, fbs, fpre, fpost, fcomb, N);
        {  // the fused front gives the same mixes and hc_pre (bits), and an xn within one BF16 step
            id<MTLBuffer> p2 = newbuf(E, N * 16), q2 = newbuf(E, N * 16), c2 = newbuf(E, N * 64), x2 = newbuf(E, (size_t)N * D * 4),
                          t2 = newbuf(E, (size_t)N * D * 4), s2 = newbuf(E, blk_hc_front_scratch_bytes(E.k, N));
            run(E, [&](id<MTLComputeCommandEncoder> enc) {
                blk_hc_front(E.k, enc, B(res), B(apre), B(ffn), B(fsc), B(fbs), B(fnw), B(p2), B(q2), B(c2), B(x2), B(t2), BlkBuf{}, B(s2), N);
            });
            const bool same = !memcmp(p2.contents, fpre.contents, N * 16) && !memcmp(q2.contents, fpost.contents, N * 16) &&
                              !memcmp(c2.contents, fcomb.contents, N * 64) && !memcmp(t2.contents, t0.contents, (size_t)N * D * 4);
            int fl = 0;
            for (size_t i = 0; i < (size_t)N * D; i++) fl += P<float>(x2)[i] != P<float>(xn)[i];
            T.check(same && fl < N * D / 100, "blk_hc_front (ffn side, real weights) == separate kernels", "xn values one step apart: %g", fl);
        }
        check_pre_norm("hc_pre + ffn_norm (real weight)", rx.data(), apre, P<uint16_t>(fnw), t0, xn, N);
        const std::vector<float> xv(P<float>(xn), P<float>(xn) + (size_t)N * D);

        // router on the real gate
        id<MTLBuffer> gw = load(lp + "ffn.gate.weight"), gb = load(lp + "ffn.gate.bias");
        id<MTLBuffer> sc = newbuf(E, (size_t)N * Ex * 4), ids = newbuf(E, (size_t)N * K * 4), wts = newbuf(E, (size_t)N * K * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_router(E.k, enc, B(xn), B(gw), B(gb), B(sc), B(ids), B(wts), N); });
        {
            double worst = 0, gap = 1e30;
            int hostbad = 0, sel64 = 0;
            for (int p = 0; p < N; p++) {
                std::vector<double> s64(Ex);
                for (int e = 0; e < Ex; e++) {
                    double y, m;
                    ref_dot_bf16(P<uint16_t>(gw) + (size_t)e * D, &xv[(size_t)p * D], D, &y, &m);
                    s64[e] = ref_sqrt_softplus(y);
                    const double tol = gamma_m(D / 256 * 8 + 10) * m / std::max(2 * s64[e], 1e-3) + 4 * 0x1p-23 * s64[e] + 1e-30;
                    worst = std::max(worst, fabs(P<float>(sc)[(size_t)p * Ex + e] - s64[e]) / tol);
                }
                int hid[8];
                float hw[8];
                blk_route_host(P<float>(sc) + (size_t)p * Ex, P<float>(gb), Ex, K, C.route_scale, hid, hw);
                for (int t = 0; t < K; t++) hostbad += hid[t] != P<int>(ids)[p * K + t] || fbits(hw[t]) != fbits(P<float>(wts)[p * K + t]);
                std::vector<int> o(Ex);
                for (int e = 0; e < Ex; e++) o[e] = e;
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s64[a] + P<float>(gb)[a] > s64[b] + P<float>(gb)[b]; });
                sel64 += std::set<int>(o.begin(), o.begin() + K) != std::set<int>(P<int>(ids) + p * K, P<int>(ids) + p * K + K);
                const double k6 = s64[o[K - 1]] + P<float>(gb)[o[K - 1]], k7 = s64[o[K]] + P<float>(gb)[o[K]];
                gap = std::min(gap, k6 - k7);
            }
            T.check(worst <= 1, "router scores vs FP64 (real gate) within the FP32 dot bound + 4 ulp", "worst / tol %.3f", worst);
            T.check(hostbad == 0, "router ids, weights == host rule on the GPU scores (bits)", "%g differing", hostbad);
            T.check(sel64 == 0, "router selection == FP64 scores' selection (16 rows)", "%g rows differ; smallest 6th-7th key gap %.2e", sel64, gap);
            printf("  row 0 experts %d %d %d %d %d %d  weights %.4f %.4f %.4f %.4f %.4f %.4f\n", P<int>(ids)[0], P<int>(ids)[1], P<int>(ids)[2],
                   P<int>(ids)[3], P<int>(ids)[4], P<int>(ids)[5], P<float>(wts)[0], P<float>(wts)[1], P<float>(wts)[2], P<float>(wts)[3],
                   P<float>(wts)[4], P<float>(wts)[5]);
        }

        // shared expert on the real FP8 weights
        const std::string sp = lp + "ffn.shared_experts.";
        id<MTLBuffer> w1 = load(sp + "w1.weight"), s1 = load(sp + "w1.scale"), w3 = load(sp + "w3.weight"), s3 = load(sp + "w3.scale"),
                      w2 = load(sp + "w2.weight"), s2 = load(sp + "w2.scale");
        const BlkFp8 W1{B(w1), B(s1), I, D}, W3{B(w3), B(s3), I, D}, W2{B(w2), B(s2), D, I};
        id<MTLBuffer> sscr = newbuf(E, blk_shared_scratch_bytes(E.k, N)), shout = newbuf(E, (size_t)N * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_shared_expert(E.k, enc, B(xn), W1, W3, W2, B(shout), B(sscr), N); });
        {
            auto up = [](size_t v) { return (v + 255) / 256 * 256; };
            const float *xq = P<float>(sscr), *g = (const float *)((char *)sscr.contents + up((size_t)N * D * 4)),
                        *u = (const float *)((const char *)g + up((size_t)N * I * 4)), *mq = (const float *)((const char *)u + up((size_t)N * I * 4));
            std::vector<float> xr((size_t)N * D);
            ref_act_quant(xv.data(), N * D, xr.data());
            int qbad = 0;
            for (size_t i = 0; i < xr.size(); i++) qbad += fbits(xr[i]) != fbits(xq[i]);
            T.check(qbad == 0, "shared expert: act_quant of the FFN input bit for bit", "%g differing", qbad);
            double worst = 0;
            for (int p = 0; p < N; p++)
                for (int row = 0; row < I; row++)
                    for (int m = 0; m < 2; m++) {
                        double y, mag;
                        id<MTLBuffer> w = m ? w3 : w1, s = m ? s3 : s1;
                        ref_dot_fp8(P<uint8_t>(w) + (size_t)row * D, P<uint8_t>(s) + (size_t)(row / 32) * (D / 32), xq + (size_t)p * D, D, &y, &mag);
                        const double tol = gamma_m(32 + D / 1024 + 6) * mag * (1 + 0x1p-8) + fabs(y) * 0x1p-8 + 1e-30;
                        worst = std::max(worst, fabs((m ? u : g)[(size_t)p * I + row] - y) / tol);
                    }
            T.check(worst <= 1, "shared expert: w1, w3 (real FP8) vs FP64 within bound + BF16 rounding", "worst / tol %.3f", worst);
            std::vector<float> sw((size_t)N * I), mr((size_t)N * I);
            for (size_t i = 0; i < sw.size(); i++) sw[i] = ref_swiglu(g[i], u[i], C.swiglu_limit);
            ref_act_quant(sw.data(), N * I, mr.data());
            int mbad = 0, mfar = 0, clamped = 0;
            for (size_t i = 0; i < mr.size(); i++) {
                if (fbits(mr[i]) != fbits(mq[i])) mbad++, mfar += fabsf(mr[i] - mq[i]) > fabsf(mr[i]) * 0.07f;
                clamped += g[i] > C.swiglu_limit || fabsf(u[i]) > C.swiglu_limit;
            }
            T.check(mfar == 0 && mbad <= (int)(mr.size() / 10000) + 1, "shared expert: SwiGLU + act_quant vs FP32 mirror", "%g differing (%g beyond one step); %g values clamped",
                    mbad, mfar, clamped);
            worst = 0;
            for (int p = 0; p < N; p++)
                for (int row = 0; row < D; row++) {
                    double y, mag;
                    ref_dot_fp8(P<uint8_t>(w2) + (size_t)row * I, P<uint8_t>(s2) + (size_t)(row / 32) * (I / 32), mq + (size_t)p * I, I, &y, &mag);
                    const double tol = gamma_m(32 + I / 1024 + 6) * mag * (1 + 0x1p-8) + fabs(y) * 0x1p-8 + 1e-30;
                    worst = std::max(worst, fabs(P<float>(shout)[(size_t)p * D + row] - y) / tol);
                }
            T.check(worst <= 1, "shared expert: w2 (real FP8) vs FP64 within bound + BF16 rounding", "worst / tol %.3f", worst);
        }

        // combine (stand-in routed outputs) + hc_post into the layer's output
        auto routed = hidden(r, (size_t)N * K * D, 0.02f);
        id<MTLBuffer> brt = upload(E, routed), hout = newbuf(E, (size_t)N * 4 * D * 4), yb = newbuf(E, (size_t)N * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_moe_combine_post(E.k, enc, B(brt), B(ids), K, B(shout), B(res), B(fpost), B(fcomb), B(hout), B(yb), N);
        });
        {
            std::vector<float> y((size_t)N * D);
            int ybad = 0;
            for (int p = 0; p < N; p++) {
                ref_moe_sum(&routed[(size_t)p * K * D], P<int>(ids) + p * K, K, P<float>(shout) + (size_t)p * D, D, &y[(size_t)p * D]);
                for (int d = 0; d < D; d++) ybad += fbits(y[(size_t)p * D + d]) != fbits(P<float>(yb)[(size_t)p * D + d]);
            }
            T.check(ybad == 0, "MoE sum (real router ids, ascending id) bit for bit", "%g differing", ybad);
            check_post("combine + hc_post (FFN side) bit for bit", y.data(), rx.data(), fpost, fcomb, hout, N);
        }

        // the output head: final hc_pre (the FFN side's pre as pre_mix) + norm.weight, logits, argmax, the screen
        if (!have({"norm.weight", "head.weight"})) {
            printf("%s: %d failed (head skipped)\n", T.fails ? "FAIL" : "PASS", T.fails);
            return T.fails;
        }
        id<MTLBuffer> onw = load("norm.weight"), head = load("head.weight");
        const int V = C.vocab;
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_hc_pre_norm(E.k, enc, B(hout), B(fpre), B(onw), B(xn), B(t0), N); });
        {
            const std::vector<float> ho(P<float>(hout), P<float>(hout) + (size_t)N * 4 * D);
            check_pre_norm("final hc_pre + norm (real norm.weight)", ho.data(), fpre, P<uint16_t>(onw), t0, xn, N);
        }
        id<MTLBuffer> lg = newbuf(E, (size_t)N * V * 4), am = newbuf(E, 128), ams = newbuf(E, blk_argmax_scratch_bytes(N));
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_head_logits(E.k, enc, B(xn), B(head), B(lg), N);
            blk_argmax(E.k, enc, B(lg), V, B(am), B(am, 64), B(ams), N);
        });
        const std::vector<float> hxn(P<float>(xn), P<float>(xn) + (size_t)N * D);
        double worst = 0;
        for (int p : {0, N - 1}) {
            std::vector<double> wl(16, 0);
            std::vector<std::thread> th;
            for (int t = 0; t < 16; t++)
                th.emplace_back([&, t] {
                    for (int row = t; row < V; row += 16) {
                        double y, mag;
                        ref_dot_bf16(P<uint16_t>(head) + (size_t)row * D, &hxn[(size_t)p * D], D, &y, &mag);
                        wl[t] = std::max(wl[t], fabs(P<float>(lg)[(size_t)p * V + row] - y) / (gamma_m(D / 256 * 8 + 5) * mag + 1e-30));
                    }
                });
            for (auto &q : th) q.join();
            for (double v : wl) worst = std::max(worst, v);
        }
        T.check(worst <= 1, "head logits (real head) vs FP64 within gamma(165) sum |w x| (rows 0, 15)", "worst / bound %.3f", worst);
        std::vector<int> amax(N);
        int abad = 0;
        for (int p = 0; p < N; p++) {
            const float *l = P<float>(lg) + (size_t)p * V;
            int b = 0;
            for (int i = 1; i < V; i++)
                if (l[i] > l[b]) b = i;
            amax[p] = b;
            abad += P<int>(am)[p] != b;
        }
        T.check(abad == 0, "argmax exact (real head)", "%g differ", abad);
        BlkHeadScreen hs;
        char e2[256];
        const auto tb = std::chrono::steady_clock::now();
        if (!blk_head_screen_build(E.k, E.q, B(head), &hs, e2, sizeof e2)) {
            T.check(false, e2);
        } else {
            printf("  screen copy of the real head built in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count());
            id<MTLBuffer> so = newbuf(E, 192), ss = newbuf(E, blk_head_screen_scratch_bytes(hs, N, 4096));
            run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_head_screen(E.k, enc, hs, B(head), B(xn), B(so), B(so, 64), B(so, 128), B(ss), N, 4096); });
            int sbad = 0;
            std::vector<int> cnt;
            for (int p = 0; p < N; p++) {
                sbad += P<int>(so)[p] != amax[p] || P<int>(so)[16 + p] != (int)fbits(P<float>(lg)[(size_t)p * V + amax[p]]);
                cnt.push_back(P<int>(so)[32 + p]);
            }
            std::sort(cnt.begin(), cnt.end());
            T.check(sbad == 0, "head screen (real head) == full argmax, bits", "candidates: min %g median %g max %g", cnt[0], cnt[N / 2], cnt[N - 1]);
            printf("  (this stream is layer %d's output, not a last layer's: the candidate counts of a real decode are measured by the engine)\n", L);
        }
        printf("%s: %d failed\n", T.fails ? "FAIL" : "PASS", T.fails);
        return T.fails;
    }
}
