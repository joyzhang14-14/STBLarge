// The block module's kernels against the CPU references (ref.h) on synthetic data at the model's shapes
// (dim 5120, hc 4, 384 experts top 6, inter 2304, vocab 129,280), at 1 row (decode) and 16 rows (verify).
// Each check states its tolerance and why. Exit code: the number of failed checks.
#include "ref.h"

#include <algorithm>
#include <set>
#include <thread>

static Tally T;
static Env E;
static const BlkCfg C;

// rows checked: decode, a verify batch; and a row's bits must not depend on n
static const int kNs[] = {1, 16};

static void test_embed() {
    printf("embed\n");
    Rng r(1);
    const int V = 4096, D = C.dim, n = 5;
    auto tab = bf16_weights(r, (size_t)V * D, 0.02f);
    std::vector<int> tok = {7, 0, 4095, 7, 1234};
    id<MTLBuffer> bt = upload(E, tab), bk = upload(E, tok), bh = newbuf(E, (size_t)n * 4 * D * 4), bp = newbuf(E, n * 16);
    run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_embed(E.k, enc, B(bt), B(bk), B(bh), B(bp), n); });
    int bad = 0;
    for (int p = 0; p < n; p++)
        for (int j = 0; j < 4; j++)
            for (int d = 0; d < D; d++) bad += P<float>(bh)[((size_t)p * 4 + j) * D + d] != bf16_val(tab[(size_t)tok[p] * D + d]);
    for (int p = 0; p < n; p++)
        for (int j = 0; j < 4; j++) bad += P<float>(bp)[p * 4 + j] != (j == 0 ? 1.f : 0.f);
    T.check(bad == 0, "rows copied to the 4 copies, pre_mix one-hot (exact)", "%g differing", bad);
}

// mHC weights like the checkpoint's (layer 1: fn ~ N(0, 2e-3)... we use what keeps the sigmoids and softmax in range)
struct Hc {
    std::vector<float> fn, scale, base;
};
static Hc hc_weights(Rng &r) {
    Hc h;
    const int n = 4 * C.dim;
    h.fn.resize((size_t)24 * n);
    for (auto &x : h.fn) x = (float)(r.normal() * 0.01);
    h.scale = {(float)(0.5 + r.uni()), (float)(0.5 + r.uni()), (float)(0.5 + r.uni())};
    h.base.resize(24);
    for (auto &x : h.base) x = (float)(r.normal() * 0.5);
    return h;
}

static void test_hc() {
    printf("mHC: hc_mixes (Sinkhorn), hc_pre + norm, hc_post, combine\n");
    Rng r(2);
    const int D = C.dim, N = 16;
    Hc h = hc_weights(r);
    auto x = hidden(r, (size_t)N * 4 * D, 0.5f);
    auto nw = bf16_weights(r, D, 0.3f);
    for (auto &w : nw) w = bf16_bits(1.f + bf16_val(w));
    id<MTLBuffer> bx = upload(E, x), bfn = upload(E, h.fn), bs = upload(E, h.scale), bb = upload(E, h.base), bnw = upload(E, nw);
    id<MTLBuffer> scr = newbuf(E, blk_hc_scratch_bytes(N));
    std::vector<float> pre1, post1, comb1;
    for (int n : kNs) {
        id<MTLBuffer> pre = newbuf(E, n * 16), post = newbuf(E, n * 16), comb = newbuf(E, n * 64);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_hc_mixes(E.k, enc, B(bx), B(bfn), B(bs), B(bb), B(pre), B(post), B(comb), B(scr), n); });
        double ep = 0, eo = 0, ec = 0;
        for (int p = 0; p < n; p++) {
            double rp[4], ro[4], rc[16];
            ref_hc_mixes(&x[(size_t)p * 4 * D], h.fn.data(), h.scale.data(), h.base.data(), 4, D, C.sinkhorn_iters, C.norm_eps, C.hc_eps, rp, ro, rc);
            for (int j = 0; j < 4; j++) ep = std::max(ep, fabs(P<float>(pre)[p * 4 + j] - rp[j])), eo = std::max(eo, fabs(P<float>(post)[p * 4 + j] - ro[j]));
            for (int j = 0; j < 16; j++) ec = std::max(ec, fabs(P<float>(comb)[p * 16 + j] - rc[j]));
        }
        char what[128];
        // the 24 dot products over 20,480 terms carry ~1e-6 of sum |f x| (here ~ 2, so ~1e-6 absolute in the sigmoid's and
        // softmax's arguments); sigmoid, softmax and Sinkhorn do not amplify it: 1e-5 absolute on values of order 1.
        snprintf(what, sizeof what, "n=%d pre/post/comb vs FP64 hc_split_sinkhorn, max abs err < 1e-5", n);
        T.check(ep < 1e-5 && eo < 1e-5 && ec < 1e-5, what, "pre %.2e post %.2e comb %.2e", ep, eo, ec);
        if (n == 1) {
            pre1.assign(P<float>(pre), P<float>(pre) + 4), post1.assign(P<float>(post), P<float>(post) + 4), comb1.assign(P<float>(comb), P<float>(comb) + 16);
        } else {
            T.check(!memcmp(pre1.data(), P<float>(pre), 16) && !memcmp(post1.data(), P<float>(post), 16) && !memcmp(comb1.data(), P<float>(comb), 64),
                    "row 0 of n=16 equals n=1 bit for bit");
        }
        // hc_pre + norm: t bit for bit (elementwise, torch's order); xn within one BF16 step where the FP32 mean of squares
        // (a reduction whose order differs from the FP64 reference) moves a value across a rounding boundary
        id<MTLBuffer> xn = newbuf(E, (size_t)n * D * 4), t0 = newbuf(E, (size_t)n * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_hc_pre_norm(E.k, enc, B(bx), B(pre), B(bnw), B(xn), B(t0), n); });
        int tbad = 0, flips = 0, far = 0;
        std::vector<float> t(D), xr(D);
        for (int p = 0; p < n; p++) {
            ref_hc_pre(&x[(size_t)p * 4 * D], P<float>(pre) + p * 4, 4, D, t.data());
            ref_rms_norm(t.data(), nw.data(), D, C.norm_eps, xr.data());
            for (int d = 0; d < D; d++) {
                tbad += fbits(t[d]) != fbits(P<float>(t0)[(size_t)p * D + d]);
                const float g = P<float>(xn)[(size_t)p * D + d];
                if (g != xr[d]) {
                    flips++;
                    if (fabsf(g - xr[d]) > fabsf(xr[d]) * (1.f / 128)) far++;
                }
            }
        }
        snprintf(what, sizeof what, "n=%d hc_pre bit for bit; norm within 1 BF16 step, < 1%% of values", n);
        T.check(tbad == 0 && far == 0 && flips < n * D / 100, what, "t diffs %g, xn 1-step %g, larger %g", tbad, flips, far);
        // hc_pre alone and rms_norm alone agree with the fused kernel bit for bit
        id<MTLBuffer> t1 = newbuf(E, (size_t)n * D * 4), xn2 = newbuf(E, (size_t)n * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_hc_pre(E.k, enc, B(bx), B(pre), B(t1), n);
            blk_rms_norm(E.k, enc, B(t1), B(bnw), B(xn2), n);
        });
        T.check(!memcmp(t1.contents, t0.contents, (size_t)n * D * 4) && !memcmp(xn2.contents, xn.contents, (size_t)n * D * 4),
                "hc_pre + rms_norm separately == fused (bits)");
        // the fused front (2 dispatches): mixes == blk_hc_mixes (bits), hc_pre == reference (bits), norm within one step,
        // xq == act_quant of its own xn (bits); pre_out written over pre_in (allowed)
        {
            id<MTLBuffer> fpre = newbuf(E, n * 16), fpost = newbuf(E, n * 16), fcomb = newbuf(E, n * 64), fxn = newbuf(E, (size_t)n * D * 4),
                          ft0 = newbuf(E, (size_t)n * D * 4), fxq = newbuf(E, (size_t)n * D * 4), fscr = newbuf(E, blk_hc_front_scratch_bytes(E.k, n));
            memcpy(fpre.contents, pre.contents, n * 16);  // pre_in = this test's pre, overwritten by the new pre
            run(E, [&](id<MTLComputeCommandEncoder> enc) {
                blk_hc_front(E.k, enc, B(bx), B(fpre), B(bfn), B(bs), B(bb), B(bnw), B(fpre), B(fpost), B(fcomb), B(fxn), B(ft0), B(fxq), B(fscr), n);
            });
            const bool same = !memcmp(fpre.contents, pre.contents, n * 16) && !memcmp(fpost.contents, post.contents, n * 16) &&
                              !memcmp(fcomb.contents, comb.contents, n * 64) && !memcmp(ft0.contents, t0.contents, (size_t)n * D * 4);
            int fl = 0, ff = 0, qb = 0;
            std::vector<float> xq((size_t)n * D);
            ref_act_quant(P<float>(fxn), n * D, xq.data());
            for (int p = 0; p < n; p++) {
                ref_hc_pre(&x[(size_t)p * 4 * D], P<float>(pre) + p * 4, 4, D, t.data());
                ref_rms_norm(t.data(), nw.data(), D, C.norm_eps, xr.data());
                for (int d = 0; d < D; d++) {
                    const float g = P<float>(fxn)[(size_t)p * D + d];
                    if (g != xr[d]) fl++, ff += fabsf(g - xr[d]) > fabsf(xr[d]) * (1.f / 128);
                    qb += fbits(xq[(size_t)p * D + d]) != fbits(P<float>(fxq)[(size_t)p * D + d]);
                }
            }
            snprintf(what, sizeof what, "n=%d blk_hc_front: mixes, hc_pre bits == separate; norm 1 step < 1%%; xq bits", n);
            T.check(same && ff == 0 && fl < n * D / 100 && qb == 0, what, "norm 1-step %g, larger %g, xq diffs %g", fl, ff, qb);
        }
        // hc_post: elementwise in torch's order, bit for bit
        auto sub = hidden(r, (size_t)n * D, 0.3f);
        id<MTLBuffer> bsub = upload(E, sub), out = newbuf(E, (size_t)n * 4 * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_hc_post(E.k, enc, B(bsub), B(bx), B(post), B(comb), B(out), n); });
        int pbad = 0;
        std::vector<float> o(4 * D);
        for (int p = 0; p < n; p++) {
            ref_hc_post(&sub[(size_t)p * D], &x[(size_t)p * 4 * D], P<float>(post) + p * 4, P<float>(comb) + p * 16, 4, D, o.data());
            for (int i = 0; i < 4 * D; i++) pbad += fbits(o[i]) != fbits(P<float>(out)[(size_t)p * 4 * D + i]);
        }
        snprintf(what, sizeof what, "n=%d hc_post bit for bit", n);
        T.check(pbad == 0, what, "%g differing", pbad);
        // combine + hc_post: routed outputs (BF16 values) summed in ascending expert id, + shared, BF16; then hc_post
        const int K = C.topk;
        auto routed = hidden(r, (size_t)n * K * D, 0.05f), shared = hidden(r, (size_t)n * D, 0.1f);
        std::vector<int> ids(n * K);
        for (int p = 0; p < n; p++) {
            std::set<int> u;
            for (int s = 0; s < K; s++) {
                int e;
                do e = r.below(C.experts);
                while (u.count(e));
                u.insert(e), ids[p * K + s] = e;
            }
        }
        id<MTLBuffer> brt = upload(E, routed), bid = upload(E, ids), bsh = upload(E, shared), out2 = newbuf(E, (size_t)n * 4 * D * 4),
                      yb = newbuf(E, (size_t)n * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_moe_combine_post(E.k, enc, B(brt), B(bid), K, B(bsh), B(bx), B(post), B(comb), B(out2), B(yb), n);
        });
        int cbad = 0, ybad = 0;
        std::vector<float> y(D);
        for (int p = 0; p < n; p++) {
            ref_moe_sum(&routed[(size_t)p * K * D], &ids[p * K], K, &shared[(size_t)p * D], D, y.data());
            for (int d = 0; d < D; d++) ybad += fbits(y[d]) != fbits(P<float>(yb)[(size_t)p * D + d]);
            ref_hc_post(y.data(), &x[(size_t)p * 4 * D], P<float>(post) + p * 4, P<float>(comb) + p * 16, 4, D, o.data());
            for (int i = 0; i < 4 * D; i++) cbad += fbits(o[i]) != fbits(P<float>(out2)[(size_t)p * 4 * D + i]);
        }
        snprintf(what, sizeof what, "n=%d MoE sum (ascending id) + hc_post bit for bit", n);
        T.check(cbad == 0 && ybad == 0, what, "y diffs %g, out diffs %g", ybad, cbad);
    }
}

static void test_router() {
    printf("router (sqrtsoftplus, noaux_tc bias, top 6 of 384, norm, scale 1.5)\n");
    Rng r(3);
    const int D = C.dim, Ex = C.experts, K = C.topk, N = 16;
    auto gw = bf16_weights(r, (size_t)Ex * D, 0.01f);
    // ties: experts 300, 17 and 211 have the row of expert 5 (identical logits bit for bit), and that row is made to win for
    // rows 0..3 of x; bias equal on 5, 17, 211 (300 lower)
    for (int e : {17, 211, 300}) memcpy(&gw[(size_t)e * D], &gw[(size_t)5 * D], D * 2);
    std::vector<float> bias(Ex);
    for (auto &b : bias) b = (float)(r.normal() * 0.02);
    bias[17] = bias[211] = bias[5];
    bias[300] = bias[5] - 0.5f;
    auto x = hidden(r, (size_t)N * D, 1.0f);
    for (int p = 0; p < 4; p++)
        for (int d = 0; d < D; d++) x[(size_t)p * D + d] = bf16r_h(x[(size_t)p * D + d] * 0.2f + 40.f * bf16_val(gw[(size_t)5 * D + d]));
    id<MTLBuffer> bw = upload(E, gw), bbias = upload(E, bias), bx = upload(E, x);
    std::vector<int> ids1;
    for (int n : kNs) {
        id<MTLBuffer> sc = newbuf(E, (size_t)n * Ex * 4), ids = newbuf(E, (size_t)n * K * 4), wts = newbuf(E, (size_t)n * K * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_router(E.k, enc, B(bx), B(bw), B(bbias), B(sc), B(ids), B(wts), n); });
        double worst = 0;
        int sel64 = 0, hostbad = 0;
        for (int p = 0; p < n; p++) {
            std::vector<double> s64(Ex);
            for (int e = 0; e < Ex; e++) {
                double y, m;
                ref_dot_bf16(&gw[(size_t)e * D], &x[(size_t)p * D], D, &y, &m);
                s64[e] = ref_sqrt_softplus(y);
                // score error: the logit's (gamma over 160 fma + 5 + ... levels) scaled by the slope of sqrt(softplus) (<= 1/(2 s)
                // * sigmoid <= ...), plus a few ulps of exp / log / sqrt: measured against |logit error bound| + 4 ulps
                const double g = P<float>(sc)[(size_t)p * Ex + e];
                const double tol = gamma_m(D / 256 * 8 + 10) * m / std::max(2 * s64[e], 1e-3) + 4 * 0x1p-23 * s64[e] + 1e-30;
                worst = std::max(worst, fabs(g - s64[e]) / tol);
            }
            // the GPU selection == the host rule on the GPU's scores (exact), and == the FP64 scores' selection
            int hid[8];
            float hw[8];
            blk_route_host(P<float>(sc) + (size_t)p * Ex, bias.data(), Ex, K, C.route_scale, hid, hw);
            for (int t = 0; t < K; t++)
                hostbad += hid[t] != P<int>(ids)[p * K + t] || fbits(hw[t]) != fbits(P<float>(wts)[p * K + t]);
            std::vector<int> o(Ex);
            for (int e = 0; e < Ex; e++) o[e] = e;
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s64[a] + bias[a] > s64[b] + bias[b]; });
            std::set<int> a(o.begin(), o.begin() + K), b(P<int>(ids) + p * K, P<int>(ids) + p * K + K);
            sel64 += a != b;
        }
        char what[160];
        snprintf(what, sizeof what, "n=%d scores vs FP64 within the FP32 dot bound + 4 ulp", n);
        T.check(worst <= 1, what, "worst / tol %.3f", worst);
        snprintf(what, sizeof what, "n=%d ids, weights == host rule on the GPU scores (bits)", n);
        T.check(hostbad == 0, what, "%g differing", hostbad);
        snprintf(what, sizeof what, "n=%d selected set == FP64 scores' selection", n);
        T.check(sel64 == 0, what, "%g rows differ", sel64);
        // ties: rows 0..3 pick 5 first, then 17, 211 (equal keys, lower index first), 300 not before them
        int tie_ok = 1;
        for (int p = 0; p < std::min(n, 4); p++) {
            const int *q = P<int>(ids) + p * K;
            tie_ok &= q[0] == 5 && q[1] == 17 && q[2] == 211;
            tie_ok &= P<float>(sc)[(size_t)p * Ex + 5] == P<float>(sc)[(size_t)p * Ex + 211];
        }
        snprintf(what, sizeof what, "n=%d exact ties go to the lower expert (5, 17, 211 of equal keys)", n);
        T.check(tie_ok, what);
        // weights: sum to the scale (sum of w = 1.5 up to rounding)
        double ws = 0;
        for (int t = 0; t < K; t++) ws += P<float>(wts)[t];
        snprintf(what, sizeof what, "n=%d weights sum to routed_scaling_factor", n);
        T.check(fabs(ws - 1.5) < 1e-5, what, "row 0: %.7f", ws);
        if (n == 1) ids1.assign(P<int>(ids), P<int>(ids) + K);
        else T.check(!memcmp(ids1.data(), ids.contents, K * 4), "row 0 of n=16 equals n=1");
    }
}

static void test_shared() {
    printf("shared expert (FP8 w1, w3, w2; act_quant per 32; SwiGLU limit 10)\n");
    Rng r(4);
    const int D = C.dim, I = C.inter, N = 16;
    std::vector<uint8_t> w1, s1, w3, s3, w2, s2;
    fp8_weights(r, I, D, w1, s1), fp8_weights(r, I, D, w3, s3), fp8_weights(r, D, I, w2, s2);
    auto x = hidden(r, (size_t)N * D, 1.0f);
    id<MTLBuffer> b1 = upload(E, w1), bs1 = upload(E, s1), b3 = upload(E, w3), bs3 = upload(E, s3), b2 = upload(E, w2), bs2 = upload(E, s2);
    const BlkFp8 W1{B(b1), B(bs1), I, D}, W3{B(b3), B(bs3), I, D}, W2{B(b2), B(bs2), D, I};
    id<MTLBuffer> bx = upload(E, x);
    for (int n : kNs) {
        char what[160];
        id<MTLBuffer> scr = newbuf(E, blk_shared_scratch_bytes(E.k, n)), out = newbuf(E, (size_t)n * D * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_shared_expert(E.k, enc, B(bx), W1, W3, W2, B(out), B(scr), n); });
        // the scratch holds each stage: xq [n][D], g [n][I], u [n][I], mq [n][I] (256-byte aligned pieces)
        auto up = [](size_t v) { return (v + 255) / 256 * 256; };
        const float *xq = P<float>(scr), *g = (const float *)((char *)scr.contents + up((size_t)n * D * 4)),
                    *u = (const float *)((const char *)g + up((size_t)n * I * 4)), *mq = (const float *)((const char *)u + up((size_t)n * I * 4));
        // act_quant: bit for bit (power-of-two scale, one rounding to E4M3)
        std::vector<float> xr((size_t)n * D);
        ref_act_quant(x.data(), n * D, xr.data());
        int qbad = 0;
        for (size_t i = 0; i < xr.size(); i++) qbad += fbits(xr[i]) != fbits(xq[i]);
        snprintf(what, sizeof what, "n=%d act_quant bit for bit", n);
        T.check(qbad == 0, what, "%g differing", qbad);
        // w1, w3 on the GPU's xq: the FP32 sum within gamma(32 + K/1024 + 6) sum |w x| of FP64, then BF16-rounded: half a BF16
        // step <= 2^-8 of the FP32 value, so |out - exact| <= gamma mag (1 + 2^-8) + 2^-8 |exact|
        double worst = 0;
        for (int p = 0; p < n; p++)
            for (int row = 0; row < I; row++)
                for (int m = 0; m < 2; m++) {
                    double y, mag;
                    const auto &w = m ? w3 : w1;
                    const auto &s = m ? s3 : s1;
                    ref_dot_fp8(&w[(size_t)row * D], &s[(size_t)(row / 32) * (D / 32)], xq + (size_t)p * D, D, &y, &mag);
                    const double gv = (m ? u : g)[(size_t)p * I + row];
                    const double tol = gamma_m(32 + D / 1024 + 6) * mag * (1 + 0x1p-8) + fabs(y) * 0x1p-8 + 1e-30;
                    worst = std::max(worst, fabs(gv - y) / tol);
                }
        snprintf(what, sizeof what, "n=%d w1, w3 vs FP64 within the FP32 bound + BF16 rounding", n);
        T.check(worst <= 1, what, "worst / tol %.3f", worst);
        // SwiGLU + act_quant on the GPU's g and u: bit for bit except where the device's exp differs from the host's by an ulp
        // and that moves the BF16 product (rare): <= 1e-4 of the values, each within one E4M3 step
        std::vector<float> sw((size_t)n * I), mr((size_t)n * I);
        for (size_t i = 0; i < sw.size(); i++) sw[i] = ref_swiglu(g[i], u[i], C.swiglu_limit);
        ref_act_quant(sw.data(), n * I, mr.data());
        int mbad = 0, mfar = 0;
        for (size_t i = 0; i < mr.size(); i++)
            if (fbits(mr[i]) != fbits(mq[i])) mbad++, mfar += fabsf(mr[i] - mq[i]) > fabsf(mr[i]) * 0.07f;
        snprintf(what, sizeof what, "n=%d SwiGLU (limit 10) + act_quant vs FP32 mirror", n);
        T.check(mfar == 0 && mbad <= (int)(mr.size() / 10000) + 1, what, "%g differing (%g beyond one step)", mbad, mfar);
        // w2 on the GPU's mq, BF16 out
        worst = 0;
        for (int p = 0; p < n; p++)
            for (int row = 0; row < D; row++) {
                double y, mag;
                ref_dot_fp8(&w2[(size_t)row * I], &s2[(size_t)(row / 32) * (I / 32)], mq + (size_t)p * I, I, &y, &mag);
                const double tol = gamma_m(32 + I / 1024 + 6) * mag * (1 + 0x1p-8) + fabs(y) * 0x1p-8 + 1e-30;
                worst = std::max(worst, fabs(P<float>(out)[(size_t)p * D + row] - y) / tol);
            }
        snprintf(what, sizeof what, "n=%d w2 vs FP64 within the FP32 bound + BF16 rounding", n);
        T.check(worst <= 1, what, "worst / tol %.3f", worst);
    }
}

// The engine's layouts (Route rows of kMaxTopk = 8 slots, routed outputs likewise) and the guesses
static void test_layouts() {
    printf("engine layouts: router / combine with 8-slot rows, as_given order; next-layer guesses\n");
    Rng r(9);
    const int D = C.dim, Ex = C.experts, K = C.topk, n = 8, LD = 8;
    auto gw = bf16_weights(r, (size_t)Ex * D, 0.01f);
    std::vector<float> bias(Ex);
    for (auto &b : bias) b = (float)(r.normal() * 0.02);
    auto x = hidden(r, (size_t)n * D, 1.0f);
    id<MTLBuffer> bw = upload(E, gw), bb = upload(E, bias), bx = upload(E, x), sc = newbuf(E, (size_t)n * Ex * 4);
    id<MTLBuffer> i6 = newbuf(E, n * K * 4), w6 = newbuf(E, n * K * 4), i8 = newbuf(E, n * LD * 4), w8 = newbuf(E, n * LD * 4);
    memset(i8.contents, 0xff, i8.length);
    run(E, [&](id<MTLComputeCommandEncoder> enc) {
        blk_router(E.k, enc, B(bx), B(bw), B(bb), B(sc), B(i6), B(w6), n);
        blk_router(E.k, enc, B(bx), B(bw), B(bb), B(sc), B(i8), B(w8), n, LD);
    });
    int bad = 0;
    for (int p = 0; p < n; p++) {
        for (int t = 0; t < K; t++)
            bad += P<int>(i8)[p * LD + t] != P<int>(i6)[p * K + t] || fbits(P<float>(w8)[p * LD + t]) != fbits(P<float>(w6)[p * K + t]);
        for (int t = K; t < LD; t++) bad += P<int>(i8)[p * LD + t] != -1;  // the slots past topk untouched
    }
    T.check(bad == 0, "router with ld 8 == ld 6, slots 6..7 untouched", "%g differing", bad);
    // guesses: the host's interleave of each row's top 4 (top_k on the GPU scores) == the kernel's
    for (int top : {1, 4, 16}) {
        id<MTLBuffer> g = newbuf(E, (1 + 32) * 4);
        run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_guess(E.k, enc, B(bx), B(bw), B(bb), B(sc), B(g), n, top, 32); });
        std::vector<std::vector<int>> rows(n);
        for (int p = 0; p < n; p++) {
            std::vector<int> ids(top);
            std::vector<float> w(top);
            blk_route_host(P<float>(sc) + (size_t)p * Ex, bias.data(), Ex, top, 1.f, ids.data(), w.data());
            rows[p] = ids;
        }
        std::vector<int> want;
        for (int q = 0; q < top; q++)
            for (int p = 0; p < n; p++)
                if (std::find(want.begin(), want.end(), rows[p][q]) == want.end() && want.size() < 32) want.push_back(rows[p][q]);
        bool ok = P<int>(g)[0] == (int)want.size();
        for (size_t i = 0; ok && i < want.size(); i++) ok = P<int>(g)[1 + i] == want[i];
        char what[96];
        snprintf(what, sizeof what, "guess top %d x %d rows == host interleave_topk (count %d)", top, n, (int)want.size());
        T.check(ok, what);
    }
    // combine with 8-slot rows == with 6-slot rows; as_given adds in slot order
    std::vector<float> res = hidden(r, (size_t)n * 4 * D, 0.5f), sh = hidden(r, (size_t)n * D, 0.1f);
    std::vector<float> post(n * 4, 0.7f), comb(n * 16, 0.25f);
    std::vector<float> rt6 = hidden(r, (size_t)n * K * D, 0.05f), rt8((size_t)n * LD * D, 1e30f);
    std::vector<int> id6(n * K), id8(n * LD, -1);
    for (int p = 0; p < n; p++)
        for (int t = 0; t < K; t++) {
            id6[p * K + t] = id8[p * LD + t] = (p * 50 + 383 - t * 61) % Ex;
            memcpy(&rt8[((size_t)p * LD + t) * D], &rt6[((size_t)p * K + t) * D], D * 4);
        }
    id<MTLBuffer> bres = upload(E, res), bsh = upload(E, sh), bpo = upload(E, post), bco = upload(E, comb), br6 = upload(E, rt6),
                  br8 = upload(E, rt8), bi6 = upload(E, id6), bi8 = upload(E, id8), o6 = newbuf(E, (size_t)n * 4 * D * 4),
                  o8 = newbuf(E, (size_t)n * 4 * D * 4), og = newbuf(E, (size_t)n * 4 * D * 4), yg = newbuf(E, (size_t)n * D * 4);
    run(E, [&](id<MTLComputeCommandEncoder> enc) {
        blk_moe_combine_post(E.k, enc, B(br6), B(bi6), K, B(bsh), B(bres), B(bpo), B(bco), B(o6), BlkBuf{}, n);
        blk_moe_combine_post(E.k, enc, B(br8), B(bi8), K, B(bsh), B(bres), B(bpo), B(bco), B(o8), BlkBuf{}, n, false, LD);
        blk_moe_combine_post(E.k, enc, B(br8), B(bi8), K, B(bsh), B(bres), B(bpo), B(bco), B(og), B(yg), n, true, LD);
    });
    T.check(!memcmp(o6.contents, o8.contents, (size_t)n * 4 * D * 4), "combine with ld 8 == ld 6 (bits)");
    int gbad = 0;
    for (int p = 0; p < n; p++)
        for (int d = 0; d < D; d++) {
            float v = 0.f;
            for (int t = 0; t < K; t++) v += rt6[((size_t)p * K + t) * D + d];
            gbad += fbits(bf16r_h(v + sh[(size_t)p * D + d])) != fbits(P<float>(yg)[(size_t)p * D + d]);
        }
    T.check(gbad == 0, "combine as_given: routed outputs added in slot (rank) order", "%g differing", gbad);
}

// ---- output head ----
// a fast generator for 662 M BF16 values (normal-ish: sum of 4 uniforms), threaded
static void fill_head(std::vector<uint16_t> &h, size_t n, float sd, uint64_t seed) {
    h.resize(n);
    const int nt = 16;
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
            uint64_t s = seed * 0x9E3779B97F4A7C15ull + t * 0x632BE59BD9B4E019ull + 1;
            auto nx = [&] {
                s ^= s << 13, s ^= s >> 7, s ^= s << 17;
                return s;
            };
            for (size_t i = n * t / nt; i < n * (t + 1) / nt; i++) {
                const uint64_t a = nx();
                const double v = ((a & 0xffff) + ((a >> 16) & 0xffff) + ((a >> 32) & 0xffff) + (a >> 48) - 2 * 65535.0) / 37837.0;
                h[i] = bf16_bits((float)(v * sd));
            }
        });
    for (auto &x : th) x.join();
}

static void test_head() {
    printf("output head (129,280 x 5,120 BF16): logits, argmax, top-k, certified screen\n");
    const int V = C.vocab, D = C.dim, N = 16;
    std::vector<uint16_t> hw;
    fill_head(hw, (size_t)V * D, 0.02f, 5);
    Rng r(5);
    // positions: rows 0..7 "peaked" (x close to a head row, like a confident model), 8..15 flat (random x); rows 2, 3: an exact
    // tie planted (rows 70001 and 123456 copied from 777, x near row 777)
    for (int t : {70001, 123456}) memcpy(&hw[(size_t)t * D], &hw[(size_t)777 * D], D * 2);
    std::vector<float> x((size_t)N * D);
    for (int p = 0; p < N; p++) {
        const int tgt = (p == 2 || p == 3) ? 777 : r.below(V);
        for (int d = 0; d < D; d++)
            x[(size_t)p * D + d] = bf16r_h((float)(r.normal() * 1.0 + (p < 8 ? 60.0 * bf16_val(hw[(size_t)tgt * D + d]) : 0)));
    }
    id<MTLBuffer> bh = upload(E, hw), bx = upload(E, x);
    std::vector<uint16_t>().swap(hw);  // the buffer has it now
    const uint16_t *W = P<uint16_t>(bh);
    BlkHeadScreen hs;
    char err[256];
    if (!blk_head_screen_build(E.k, E.q, B(bh), &hs, err, sizeof err)) {
        T.check(false, err);
        return;
    }
    // the screening copy: each code the E4M3 rounding of w / s (spot rows), cb >= |w - q| (the bound's main term)
    {
        int bad = 0, cbbad = 0;
        for (int row : {0, 1, 777, 50000, V - 1}) {
            double d2 = 0;
            for (int b = 0; b < D / 32; b++) {
                float amax = 1e-4f;  // over the 32 x 32 tile
                for (int rr = row / 32 * 32; rr < row / 32 * 32 + 32; rr++)
                    for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(bf16_val(W[(size_t)rr * D + b * 32 + i])));
                const uint32_t tb = fbits(amax * (1.f / 448.f));
                const float s = ldexpf(1.f, (int)((tb >> 23) & 0xff) - 127 + ((tb & 0x7fffff) != 0));
                bad += P<uint8_t>(hs.s)[(size_t)(row / 32) * (D / 32) + b] != (uint8_t)(fbits(s) >> 23);
                for (int i = 0; i < 32; i++) {
                    const float w = bf16_val(W[(size_t)row * D + b * 32 + i]);
                    const uint8_t c = e4m3_code_h(std::min(std::max(w / s, -448.f), 448.f));
                    bad += P<uint8_t>(hs.q)[(size_t)row * D + b * 32 + i] != c;
                    const double dq = w - (double)e4m3_val(c) * s;
                    d2 += dq * dq;
                }
            }
            cbbad += P<float>(hs.cb)[row] < sqrt(d2);
        }
        T.check(bad == 0 && cbbad == 0, "screen copy (32x32 tiles): codes and scales as the E4M3 rounding; cb >= |w - q| (5 rows)", "%g / %g bad", bad, cbbad);
    }
    for (int n : kNs) {
        char what[160];
        id<MTLBuffer> lg = newbuf(E, (size_t)n * V * 4), am = newbuf(E, 128), ams = newbuf(E, blk_argmax_scratch_bytes(n));
        run(E, [&](id<MTLComputeCommandEncoder> enc) {
            blk_head_logits(E.k, enc, B(bx), B(bh), B(lg), n);
            blk_argmax(E.k, enc, B(lg), V, B(am), B(am, 64), B(ams), n);
        });
        // logits within the FP32 dot bound of FP64 (all rows of 2 positions: FP64 over 662 M products each)
        double worst = 0;
        for (int p : {0, n - 1}) {
            std::vector<double> wl(16, 0);
            std::vector<std::thread> th;
            for (int t = 0; t < 16; t++)
                th.emplace_back([&, t] {
                    for (int row = t; row < V; row += 16) {
                        double y, mag;
                        ref_dot_bf16(W + (size_t)row * D, &x[(size_t)p * D], D, &y, &mag);
                        wl[t] = std::max(wl[t], fabs(P<float>(lg)[(size_t)p * V + row] - y) / (gamma_m(D / 256 * 8 + 5) * mag + 1e-30));
                    }
                });
            for (auto &q : th) q.join();
            for (double v : wl) worst = std::max(worst, v);
        }
        snprintf(what, sizeof what, "n=%d logits vs FP64 within gamma(165) sum |w x|", n);
        T.check(worst <= 1, what, "worst / bound %.3f", worst);
        // argmax == the host's argmax of the GPU logits (lowest index on ties)
        int abad = 0;
        std::vector<int> amax(n);
        for (int p = 0; p < n; p++) {
            const float *l = P<float>(lg) + (size_t)p * V;
            int b = 0;
            for (int i = 1; i < V; i++)
                if (l[i] > l[b]) b = i;
            amax[p] = b;
            abad += P<int>(am)[p] != b || P<int>(am)[16 + p] != (int)fbits(l[b]);
        }
        snprintf(what, sizeof what, "n=%d argmax exact (index and value)", n);
        T.check(abad == 0, what, "%g rows differ", abad);
        if (n > 3) T.check(amax[2] == 777 && amax[3] == 777, "planted tie (777, 70001, 123456) -> 777");
        // top-k: exact against a host sort of the GPU logits (value desc, index asc)
        for (int kk : {1, 8, 64}) {
            id<MTLBuffer> tv = newbuf(E, (size_t)n * kk * 4), ti = newbuf(E, (size_t)n * kk * 4), ts = newbuf(E, blk_topk_scratch_bytes(n, kk));
            run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_topk(E.k, enc, B(lg), V, kk, B(tv), B(ti), B(ts), n); });
            int tbad = 0;
            for (int p = 0; p < n; p++) {
                const float *l = P<float>(lg) + (size_t)p * V;
                std::vector<int> o(V);
                for (int i = 0; i < V; i++) o[i] = i;
                std::partial_sort(o.begin(), o.begin() + kk, o.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
                for (int q = 0; q < kk; q++) tbad += P<int>(ti)[p * kk + q] != o[q] || fbits(P<float>(tv)[p * kk + q]) != fbits(l[o[q]]);
            }
            snprintf(what, sizeof what, "n=%d top-%d exact (order, ties to the lower index)", n, kk);
            T.check(tbad == 0, what, "%g differ", tbad);
        }
        // the screen: the same row and value bits as the full head's argmax, whatever the candidate count; and with a cap
        // too small (16) the every-row fallback still exact
        for (int cap : {4096, 16}) {
            id<MTLBuffer> so = newbuf(E, 192), ss = newbuf(E, blk_head_screen_scratch_bytes(hs, n, cap));
            run(E, [&](id<MTLComputeCommandEncoder> enc) { blk_head_screen(E.k, enc, hs, B(bh), B(bx), B(so), B(so, 64), B(so, 128), B(ss), n, cap); });
            int sbad = 0, cmax = 0, cmin = 1 << 30, over = 0;
            for (int p = 0; p < n; p++) {
                const int id = P<int>(so)[p], vb = P<int>(so)[16 + p], cnt = P<int>(so)[32 + p];
                sbad += id != amax[p] || vb != (int)fbits(P<float>(lg)[(size_t)p * V + amax[p]]);
                if (p < 8) cmax = std::max(cmax, cnt), cmin = std::min(cmin, cnt);
                over += cnt > cap;
            }
            snprintf(what, sizeof what, "n=%d screen cap %d == full argmax (bits)", n, cap);
            T.check(sbad == 0, what, "peaked rows' candidates %g..%g; rows past the cap %g", cmin, cmax, over);
        }
    }
    printf("  (flat rows: random x, logits with no clear top; their candidate counts are large, see bench)\n");
}

int main() {
    @autoreleasepool {
        E = env_open();
        printf("block tests on %s\n", E.dev.name.UTF8String);
        test_embed();
        test_hc();
        test_router();
        test_shared();
        test_layouts();
        test_head();
        printf("%s: %d failed\n", T.fails ? "FAIL" : "PASS", T.fails);
        return T.fails;
    }
}
