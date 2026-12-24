// GPU time per call of the block module's functions at the model's shapes, rows n = 1 (decode) .. 16 (verify).
// Each figure: `reps` calls back to back in one serial compute encoder (as in a step), GPU time / reps, best of 15 command
// buffers. The weights are synthetic (timing does not depend on their values, except the head screen's candidate count).
// Weight-heavy calls rotate over copies of their weights (40 layers' worth for the mHC and router matrices, 8 shared
// experts = 283 MB), so the GPU's caches do not hold them between calls, as in a real step.
#include "util.h"

#include <thread>

static Env E;
static const BlkCfg C;

static void fill_random(id<MTLBuffer> b, uint64_t seed) {  // fast bytes (threaded xorshift)
    uint8_t *p = (uint8_t *)b.contents;
    const size_t n = b.length / 8;
    std::vector<std::thread> th;
    for (int t = 0; t < 16; t++)
        th.emplace_back([=] {
            uint64_t s = seed * 0x9E3779B97F4A7C15ull + t + 1;
            for (size_t i = n * t / 16; i < n * (t + 1) / 16; i++) {
                s ^= s << 13, s ^= s >> 7, s ^= s << 17;
                ((uint64_t *)p)[i] = s;
            }
        });
    for (auto &x : th) x.join();
}
// BF16 words of small normal-ish values (random bytes would include NaN / huge values)
static void fill_bf16(id<MTLBuffer> b, float sd, uint64_t seed) {
    fill_random(b, seed);
    uint16_t *p = (uint16_t *)b.contents;
    const size_t n = b.length / 2;
    std::vector<std::thread> th;
    for (int t = 0; t < 16; t++)
        th.emplace_back([=] {
            for (size_t i = n * t / 16; i < n * (t + 1) / 16; i++) {
                const float v = ((int)(p[i] & 0x3ff) - 512) / 512.f * sd * 1.7f;
                p[i] = bf16_bits(v);
            }
        });
    for (auto &x : th) x.join();
}
static void fill_fp8(id<MTLBuffer> b, uint64_t seed) {  // codes without NaN
    fill_random(b, seed);
    uint8_t *p = (uint8_t *)b.contents;
    for (size_t i = 0; i < b.length; i++)
        if ((p[i] & 0x7f) == 0x7f) p[i] &= 0xfe;
}

int main() {
    @autoreleasepool {
        E = env_open();
        const int D = C.dim, Ex = C.experts, I = C.inter, V = C.vocab, K = C.topk, N = 16;
        printf("block: GPU us per call on %s (synthetic weights)\n", E.dev.name.UTF8String);
        Rng r(1);
        // weights
        const int NL = 40, NS = 8;  // copies: per-layer matrices, shared experts
        std::vector<id<MTLBuffer>> fns, gws;
        id<MTLBuffer> hsc = upload(E, std::vector<float>{1, 1, 1}), hb = newbuf(E, 24 * 4);
        for (int l = 0; l < NL; l++) {
            id<MTLBuffer> fn = newbuf(E, (size_t)24 * 4 * D * 4);
            float *f = P<float>(fn);
            for (size_t i = 0; i < (size_t)24 * 4 * D; i++) f[i] = (float)(((int)(i * 2654435761u >> 20) & 1023) - 512) * 2e-5f;
            fns.push_back(fn);
            id<MTLBuffer> gw = newbuf(E, (size_t)Ex * D * 2);
            fill_bf16(gw, 0.02f, 100 + l);
            gws.push_back(gw);
        }
        id<MTLBuffer> nw = newbuf(E, D * 2), gb = newbuf(E, Ex * 4), emb = newbuf(E, (size_t)V * D * 2);
        fill_bf16(nw, 1.f, 1), fill_bf16(emb, 0.02f, 3);
        std::vector<BlkFp8> W1s, W3s, W2s;
        for (int c = 0; c < NS; c++) {
            id<MTLBuffer> w1 = newbuf(E, (size_t)I * D), w3 = newbuf(E, (size_t)I * D), w2 = newbuf(E, (size_t)D * I);
            id<MTLBuffer> s1 = newbuf(E, (size_t)I * D / 1024), s3 = newbuf(E, (size_t)I * D / 1024), s2 = newbuf(E, (size_t)D * I / 1024);
            fill_fp8(w1, 4 + 3 * c), fill_fp8(w3, 5 + 3 * c), fill_fp8(w2, 6 + 3 * c);
            memset(s1.contents, 118, s1.length), memset(s3.contents, 118, s3.length), memset(s2.contents, 118, s2.length);
            W1s.push_back({B(w1), B(s1), I, D}), W3s.push_back({B(w3), B(s3), I, D}), W2s.push_back({B(w2), B(s2), D, I});
        }
        int ci = 0;  // the rotation's counter
        auto fn = [&] { return fns[ci % NL]; };
        auto gw = [&] { return gws[ci % NL]; };
        id<MTLBuffer> head = newbuf(E, (size_t)V * D * 2);
        fill_bf16(head, 0.02f, 7);
        // activations
        auto hx = hidden(r, (size_t)N * 4 * D, 0.5f);
        id<MTLBuffer> h = upload(E, hx), res = newbuf(E, (size_t)N * 4 * D * 4), out = newbuf(E, (size_t)N * 4 * D * 4);
        id<MTLBuffer> pre = newbuf(E, N * 16), post = newbuf(E, N * 16), comb = newbuf(E, N * 64), scr = newbuf(E, blk_hc_scratch_bytes(N));
        id<MTLBuffer> xn = upload(E, hidden(r, (size_t)N * D, 1.f)), sub = upload(E, hidden(r, (size_t)N * D, 0.1f));
        id<MTLBuffer> sc = newbuf(E, (size_t)N * Ex * 4), ids = newbuf(E, (size_t)N * K * 4), wts = newbuf(E, (size_t)N * K * 4);
        id<MTLBuffer> shs = newbuf(E, blk_shared_scratch_bytes(E.k, N)), sho = newbuf(E, (size_t)N * D * 4);
        id<MTLBuffer> routed = upload(E, hidden(r, (size_t)N * K * D, 0.02f));
        {
            int *q = P<int>(ids);
            for (int i = 0; i < N * K; i++) q[i] = (i * 37) % Ex;
        }
        id<MTLBuffer> tok = newbuf(E, N * 4), lg = newbuf(E, (size_t)N * V * 4), am = newbuf(E, 128), ams = newbuf(E, blk_argmax_scratch_bytes(N));
        id<MTLBuffer> tv = newbuf(E, N * 64 * 4), ti = newbuf(E, N * 64 * 4), ts = newbuf(E, blk_topk_scratch_bytes(N, 64));
        {
            float *p = P<float>(pre);
            for (int i = 0; i < N * 4; i++) p[i] = 0.25f;
            p = P<float>(post);
            for (int i = 0; i < N * 4; i++) p[i] = 0.5f;
            p = P<float>(comb);
            for (int i = 0; i < N * 16; i++) p[i] = 0.25f;
        }
        BlkHeadScreen hs;
        char err[256];
        if (!blk_head_screen_build(E.k, E.q, B(head), &hs, err, sizeof err)) return 2;
        id<MTLBuffer> so = newbuf(E, 192), ss = newbuf(E, blk_head_screen_scratch_bytes(hs, N, 4096));
        // a "peaked" input for the screen: x along head row 1234 (+ noise), like a confident prediction
        id<MTLBuffer> xpk = newbuf(E, (size_t)N * D * 4);
        for (int p = 0; p < N; p++)
            for (int d = 0; d < D; d++)
                P<float>(xpk)[(size_t)p * D + d] = bf16r_h((float)(r.normal() + 60.0 * bf16_val(P<uint16_t>(head)[(size_t)(1234 + p) * D + d])));

        const int ns[] = {1, 2, 4, 8, 16};
        printf("%-44s", "function \\ rows");
        for (int n : ns) printf("%9d", n);
        printf("\n");
        auto row = [&](const char *name, int reps, const std::function<void(id<MTLComputeCommandEncoder>, int)> &f, double bytes = 0) {
            printf("%-44s", name);
            double t1 = 0;
            for (int n : ns) {
                const double us = time_us(E, reps, [&](id<MTLComputeCommandEncoder> enc) { ci++, f(enc, n); });
                if (n == 1) t1 = us;
                printf("%9.2f", us);
            }
            if (bytes > 0) printf("   (n=1: %.0f GB/s of weights)", bytes / t1 / 1e3);
            printf("\n");
        };
        row("embed", 200, [&](auto enc, int n) { blk_embed(E.k, enc, B(emb), B(tok), B(h), B(pre), n); });
        // the mHC functions write pre / post / comb / the stream: point them elsewhere than what the others read
        id<MTLBuffer> pre2 = newbuf(E, N * 16), post2 = newbuf(E, N * 16), comb2 = newbuf(E, N * 64);
        row("hc_mixes (dot 24 x 20480 + Sinkhorn)", 200,
            [&](auto enc, int n) { blk_hc_mixes(E.k, enc, B(h), B(fn()), B(hsc), B(hb), B(pre2), B(post2), B(comb2), B(scr), n); },
            24.0 * 4 * D * 4);
        id<MTLBuffer> xn2 = newbuf(E, (size_t)N * D * 4);
        row("hc_pre + rms_norm", 200, [&](auto enc, int n) { blk_hc_pre_norm(E.k, enc, B(h), B(pre), B(nw), B(xn2), BlkBuf{}, n); });
        id<MTLBuffer> fscr = newbuf(E, blk_hc_front_scratch_bytes(E.k, N)), xq = newbuf(E, (size_t)N * D * 4);
        row("hc_front (mixes + hc_pre + norm, fused)", 200, [&](auto enc, int n) {
            blk_hc_front(E.k, enc, B(h), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, BlkBuf{}, B(fscr), n);
        }, 24.0 * 4 * D * 4);
        row("hc_front + FP8 copy of xn (ffn side)", 200, [&](auto enc, int n) {
            blk_hc_front(E.k, enc, B(h), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, B(xq), B(fscr), n);
        }, 24.0 * 4 * D * 4);
        row("hc_post", 200, [&](auto enc, int n) { blk_hc_post(E.k, enc, B(sub), B(h), B(post), B(comb), B(out), n); });
        row("moe combine (6 routed + shared) + hc_post", 200,
            [&](auto enc, int n) { blk_moe_combine_post(E.k, enc, B(routed), B(ids), K, B(sho), B(h), B(post), B(comb), B(out), BlkBuf{}, n); });
        id<MTLBuffer> ids2 = newbuf(E, (size_t)N * K * 4);
        row("router (BF16 384 x 5120, top 6)", 200, [&](auto enc, int n) { blk_router(E.k, enc, B(xn), B(gw()), B(gb), B(sc), B(ids2), B(wts), n); },
            (double)Ex * D * 2);
        row("shared expert (FP8 w1+w3, w2)", 50, [&](auto enc, int n) { blk_shared_expert(E.k, enc, B(xn), W1s[ci % NS], W3s[ci % NS], W2s[ci % NS], B(sho), B(shs), n); },
            3.0 * I * D + 3.0 * I * D / 1024);
        row("  of which w1+w3 (one dispatch)", 50, [&](auto enc, int n) {
            blk_linear_fp8(E.k, enc, W1s[ci % NS], B(shs), &W3s[ci % NS], B(shs, 256 * 1024), B(xn), n, true);
        }, 2.0 * I * D);
        row("  of which w2", 50, [&](auto enc, int n) { blk_linear_fp8(E.k, enc, W2s[ci % NS], B(sho), nullptr, BlkBuf{}, B(shs), n, true); }, 1.0 * I * D);
        row("final hc_pre + norm", 200, [&](auto enc, int n) { blk_hc_pre_norm(E.k, enc, B(h), B(pre), B(nw), B(xn2), BlkBuf{}, n); });
        row("head logits (BF16 129280 x 5120)", 5, [&](auto enc, int n) { blk_head_logits(E.k, enc, B(xn), B(head), B(lg), n); }, (double)V * D * 2);
        row("argmax over 129280", 100, [&](auto enc, int n) { blk_argmax(E.k, enc, B(lg), V, B(am), B(am, 64), B(ams), n); });
        row("top-64 over 129280", 20, [&](auto enc, int n) { blk_topk(E.k, enc, B(lg), V, 64, B(tv), B(ti), B(ts), n); });
        row("head screen, peaked x (few candidates)", 5, [&](auto enc, int n) { blk_head_screen(E.k, enc, hs, B(head), B(xpk), B(so), B(so, 64), B(so, 128), B(ss), n); },
            (double)V * D * 1.03);
        {
            int c = 0;
            for (int p = 0; p < N; p++) c = std::max(c, P<int>(so)[32 + p]);
            printf("    (peaked: at most %d candidates per row)\n", c);
        }
        row("head screen, flat x (past the cap: all rows)", 3, [&](auto enc, int n) { blk_head_screen(E.k, enc, hs, B(head), B(xn), B(so), B(so, 64), B(so, 128), B(ss), n); });
        // one layer's block work as the engine would run it (fused front on both sides, the FFN side's FP8 copy feeding the
        // shared expert), n = 1 and 16: 11 dispatches; and the unfused sequence (14) for comparison
        for (int n : {1, 16}) {
            const double fused = time_us(E, 40, [&](id<MTLComputeCommandEncoder> enc) {
                ci++;
                blk_hc_front(E.k, enc, B(h), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, BlkBuf{}, B(fscr), n);
                blk_hc_post(E.k, enc, B(sub), B(h), B(post), B(comb), B(res), n);
                ci++;
                blk_hc_front(E.k, enc, B(res), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, B(xq), B(fscr), n);
                blk_router(E.k, enc, B(xn), B(gw()), B(gb), B(sc), B(ids2), B(wts), n);
                blk_shared_expert(E.k, enc, B(xn), W1s[ci % NS], W3s[ci % NS], W2s[ci % NS], B(sho), B(shs), n, B(xq));
                blk_moe_combine_post(E.k, enc, B(routed), B(ids), K, B(sho), B(res), B(post), B(comb), B(out), BlkBuf{}, n);
            });
            const double plain = time_us(E, 40, [&](id<MTLComputeCommandEncoder> enc) {
                ci++;
                blk_hc_mixes(E.k, enc, B(h), B(fn()), B(hsc), B(hb), B(pre2), B(post2), B(comb2), B(scr), n);
                blk_hc_pre_norm(E.k, enc, B(h), B(pre), B(nw), B(xn2), BlkBuf{}, n);
                blk_hc_post(E.k, enc, B(sub), B(h), B(post), B(comb), B(res), n);
                ci++;
                blk_hc_mixes(E.k, enc, B(res), B(fn()), B(hsc), B(hb), B(pre2), B(post2), B(comb2), B(scr), n);
                blk_hc_pre_norm(E.k, enc, B(res), B(pre), B(nw), B(xn2), BlkBuf{}, n);
                blk_router(E.k, enc, B(xn), B(gw()), B(gb), B(sc), B(ids2), B(wts), n);
                blk_shared_expert(E.k, enc, B(xn), W1s[ci % NS], W3s[ci % NS], W2s[ci % NS], B(sho), B(shs), n);
                blk_moe_combine_post(E.k, enc, B(routed), B(ids), K, B(sho), B(res), B(post), B(comb), B(out), BlkBuf{}, n);
            });
            // the fused sequence in a concurrent encoder: barriers only where a call reads the previous one's output; the
            // router and the shared expert overlap
            const double conc = time_us(E, 40, [&](id<MTLComputeCommandEncoder> enc) {
                auto bar = [&] { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                ci++;
                bar(), blk_hc_front(E.k, enc, B(h), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, BlkBuf{}, B(fscr), n);
                bar(), blk_hc_post(E.k, enc, B(sub), B(h), B(post), B(comb), B(res), n);
                ci++;
                bar(), blk_hc_front(E.k, enc, B(res), B(pre), B(fn()), B(hsc), B(hb), B(nw), B(pre2), B(post2), B(comb2), B(xn2), BlkBuf{}, B(xq), B(fscr), n);
                bar(), blk_router(E.k, enc, B(xn), B(gw()), B(gb), B(sc), B(ids2), B(wts), n);
                blk_shared_expert(E.k, enc, B(xn), W1s[ci % NS], W3s[ci % NS], W2s[ci % NS], B(sho), B(shs), n, B(xq));
                bar(), blk_moe_combine_post(E.k, enc, B(routed), B(ids), K, B(sho), B(res), B(post), B(comb), B(out), BlkBuf{}, n);
            }, 15, MTLDispatchTypeConcurrent);
            printf("one layer's block work, n=%2d: fused %.1f us (x 40 = %.2f ms per step); unfused %.1f us; concurrent %.1f us\n", n, fused,
                   fused * 40 / 1e3, plain, conc);
        }
        return 0;
    }
}
