#include "ref_dspark.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <numeric>
#include <thread>

#include "../../../stbl/mac/dspark/formats.h"

using namespace stbl::mac::dspark;

namespace dspark_ref {

namespace {

template <class F>
void par(size_t n, F f) {
    const unsigned T = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; t++)
        th.emplace_back([&, t] {
            for (size_t i = t; i < n; i += T) f(i);
        });
    for (auto &x : th) x.join();
}

using Vec = std::vector<float>;

// a linear layer as the official linear(): FP8 weights quantize x to FP8 per 32 first; BF16 out when round
bool g_rev = false;  // set around a Ref's calls (the tests run one reference at a time)

Vec linear(const Drafter::Tensor &W, const float *x, int n, size_t xs, bool round = true, int grp = 0) {
    Vec xq((size_t)n * xs);
    memcpy(xq.data(), x, xq.size() * 4);
    if (W.type == 2 && !grp)
        for (int j = 0; j < n; j++) act_quant_fp8(xq.data() + (size_t)j * xs, W.cols);
    Vec y((size_t)n * W.rows);
    const uint8_t *w8 = (const uint8_t *)W.data, *s8 = (const uint8_t *)W.scale;
    const uint16_t *w16 = (const uint16_t *)W.data;
    const int K = W.cols, kb = K / 32;
    par((size_t)W.rows, [&](size_t r) {
        const size_t xo = grp ? (r / grp) * K : 0;
        double acc[8] = {0};
        float accf[8] = {0};
        for (int kk = 0; kk < K; kk++) {
            const int k = g_rev ? K - 1 - kk : kk;
            const double w = W.type == 2 ? (double)e4m3_to_f32(w8[r * K + k]) * e8m0_to_f32(s8[(r / 32) * kb + k / 32])
                                         : (double)bf16_to_f32(w16[r * K + k]);
            if (g_rev)
                for (int j = 0; j < n; j++) accf[j] += (float)w * xq[(size_t)j * xs + xo + k];
            else
                for (int j = 0; j < n; j++) acc[j] += w * xq[(size_t)j * xs + xo + k];
        }
        for (int j = 0; j < n; j++) {
            const float v = g_rev ? accf[j] : (float)acc[j];
            y[(size_t)j * W.rows + r] = round ? bf16r(v) : v;
        }
    });
    return y;
}

Vec rmsnorm(const float *x, const float *w, int n, int dim, float eps) {
    Vec y((size_t)n * dim);
    for (int j = 0; j < n; j++) {
        double s = 0;
        for (int i = 0; i < dim; i++) s += (double)x[(size_t)j * dim + i] * x[(size_t)j * dim + i];
        const double r = 1.0 / sqrt(s / dim + eps);
        for (int i = 0; i < dim; i++) y[(size_t)j * dim + i] = bf16r((float)(w[i] * (x[(size_t)j * dim + i] * r)));
    }
    return y;
}

// apply_rotary_emb on the last `rope` dims of each head at positions p0 + j (freqs as torch makes them in float32)
void rope(float *x, int n, int heads, int width, int rope, int p0, double theta, bool inverse) {
    for (int j = 0; j < n; j++)
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < rope / 2; i++) {
                const float f = 1.0f / powf((float)theta, (float)(2 * i) / (float)rope);
                const float ang = (float)(p0 + j) * f;
                const double c = (float)cos((double)ang), s0 = (float)sin((double)ang), s = inverse ? -s0 : s0;
                float *v = x + ((size_t)j * heads + h) * width + (width - rope) + 2 * i;
                const double a = v[0], b = v[1];
                v[0] = bf16r((float)(a * c - b * s)), v[1] = bf16r((float)(a * s + b * c));
            }
}

void quant_rows(float *x, size_t count) { act_quant_fp8(x, (int)count); }

}  // namespace

Ref::Ref(const Drafter &d, bool fp32_reverse) : d_(d), rev_(fp32_reverse), c_(d.config()), win_(c_.blocks, std::vector<float>((size_t)c_.window * c_.head_dim, 0.f)) {}

void Ref::feed(int p, const float *mh) {
    g_rev = rev_;
    const Config &c = c_;
    Vec x = linear(d_.tensor("main_proj"), mh, 1, (size_t)c.T() * c.dim);
    Vec mx = rmsnorm(x.data(), (const float *)d_.tensor("main_norm").data, 1, c.dim, c.eps);
    for (int b = 0; b < c.blocks; b++) {
        const std::string pre = std::to_string(b) + ".";
        Vec kv = linear(d_.tensor(pre + "wkv"), mx.data(), 1, c.dim);
        kv = rmsnorm(kv.data(), (const float *)d_.tensor(pre + "kv_norm").data, 1, c.head_dim, c.eps);
        rope(kv.data(), 1, 1, c.head_dim, c.rope, p, c.rope_theta, false);
        quant_rows(kv.data(), kv.size());
        std::copy(kv.begin(), kv.end(), win_[b].begin() + (size_t)(p % c.window) * c.head_dim);
    }
}

Out Ref::draft(int pos, int token, int n, bool with_head) const {
    g_rev = rev_;
    const Config &c = c_;
    const int i = pos - 1, r0 = i + 1, nwin = std::min(c.window, i + 1), D = c.dim, HC = c.hc, H = HC * D;
    const int qd = c.heads * c.head_dim, mix = (2 + HC) * HC;
    // forward_embed: [token, noise...], each the embedding row repeated over the hc copies; pre_mix one-hot
    Vec h((size_t)n * H);
    const Drafter::Tensor emb = d_.tensor("embed");
    for (int j = 0; j < n; j++) {
        const int t = j == 0 ? token : c.noise;
        for (int k = 0; k < HC; k++)
            for (int d = 0; d < D; d++) h[(size_t)j * H + k * D + d] = bf16_to_f32(((const uint16_t *)emb.data)[(size_t)t * D + d]);
    }
    std::vector<double> pre_mix((size_t)n * HC, 0.0);
    for (int j = 0; j < n; j++) pre_mix[(size_t)j * HC] = 1.0;

    auto hc_mixes = [&](const std::string &site, const std::string &pre, std::vector<double> &pr, std::vector<double> &po,
                        std::vector<double> &cb) {
        const float *fn = (const float *)d_.tensor(pre + "hc_" + site + "_fn").data;
        const float *sc = (const float *)d_.tensor(pre + "hc_" + site + "_scale").data;
        const float *bs = (const float *)d_.tensor(pre + "hc_" + site + "_base").data;
        pr.assign((size_t)n * HC, 0), po.assign((size_t)n * HC, 0), cb.assign((size_t)n * HC * HC, 0);
        for (int j = 0; j < n; j++) {
            const float *x = h.data() + (size_t)j * H;
            double ss = 0;
            for (int q = 0; q < H; q++) ss += (double)x[q] * x[q];
            const double rs = 1.0 / sqrt(ss / H + c.eps);
            std::vector<double> m(mix);
            for (int r = 0; r < mix; r++) {
                double a = 0;
                for (int q = 0; q < H; q++) a += (double)fn[(size_t)r * H + q] * x[q];
                m[r] = a * rs;
            }
            for (int k = 0; k < HC; k++) {
                pr[j * HC + k] = 1 / (1 + exp(-(m[k] * sc[0] + bs[k]))) + c.hc_eps;
                po[j * HC + k] = 2 / (1 + exp(-(m[k + HC] * sc[1] + bs[k + HC])));
            }
            double cm[4][4];
            for (int a = 0; a < HC; a++) {
                double mx = -1e300, s = 0;
                for (int b = 0; b < HC; b++) cm[a][b] = m[2 * HC + a * HC + b] * sc[2] + bs[2 * HC + a * HC + b], mx = std::max(mx, cm[a][b]);
                for (int b = 0; b < HC; b++) cm[a][b] = exp(cm[a][b] - mx), s += cm[a][b];
                for (int b = 0; b < HC; b++) cm[a][b] = cm[a][b] / s + c.hc_eps;
            }
            for (int it = 0; it < c.sinkhorn; it++) {
                if (it > 0)
                    for (int a = 0; a < HC; a++) {
                        double s = 0;
                        for (int b = 0; b < HC; b++) s += cm[a][b];
                        for (int b = 0; b < HC; b++) cm[a][b] /= s + c.hc_eps;
                    }
                for (int b = 0; b < HC; b++) {
                    double s = 0;
                    for (int a = 0; a < HC; a++) s += cm[a][b];
                    for (int a = 0; a < HC; a++) cm[a][b] /= s + c.hc_eps;
                }
            }
            for (int a = 0; a < HC; a++)
                for (int b = 0; b < HC; b++) cb[(size_t)j * HC * HC + a * HC + b] = cm[a][b];
        }
    };
    auto hc_pre = [&](const std::vector<double> &pm) {
        Vec y((size_t)n * D);
        for (int j = 0; j < n; j++)
            for (int d = 0; d < D; d++) {
                double s = 0;
                for (int k = 0; k < HC; k++) s += pm[j * HC + k] * h[(size_t)j * H + k * D + d];
                y[(size_t)j * D + d] = bf16r((float)s);
            }
        return y;
    };
    auto hc_post = [&](const Vec &x, const std::vector<double> &po, const std::vector<double> &cb) {
        Vec y((size_t)n * H);
        for (int j = 0; j < n; j++)
            for (int k = 0; k < HC; k++)
                for (int d = 0; d < D; d++) {
                    double s = po[j * HC + k] * x[(size_t)j * D + d];
                    for (int a = 0; a < HC; a++) s += cb[(size_t)j * HC * HC + a * HC + k] * h[(size_t)j * H + a * D + d];
                    y[(size_t)j * H + k * D + d] = bf16r((float)s);
                }
        h = y;
    };

    Out out;
    for (int b = 0; b < c.blocks; b++) {
        const std::string pre = std::to_string(b) + ".";
        std::vector<double> pre_attn, post, comb, pre_ffn;
        // attention
        hc_mixes("attn", pre, pre_attn, post, comb);
        Vec x = rmsnorm(hc_pre(pre_mix).data(), (const float *)d_.tensor(pre + "attn_norm").data, n, D, c.eps);
        Vec qr = linear(d_.tensor(pre + "wq_a"), x.data(), n, D);
        qr = rmsnorm(qr.data(), (const float *)d_.tensor(pre + "q_norm").data, n, c.q_rank, c.eps);
        Vec q = linear(d_.tensor(pre + "wq_b"), qr.data(), n, c.q_rank);
        rope(q.data(), n, c.heads, c.head_dim, c.rope, r0, c.rope_theta, false);
        Vec kv = linear(d_.tensor(pre + "wkv"), x.data(), n, D);
        kv = rmsnorm(kv.data(), (const float *)d_.tensor(pre + "kv_norm").data, n, c.head_dim, c.eps);
        rope(kv.data(), n, 1, c.head_dim, c.rope, r0, c.rope_theta, false);
        quant_rows(kv.data(), kv.size());
        const float *sink = (const float *)d_.tensor(pre + "attn_sink").data;
        Vec o((size_t)n * qd);
        par((size_t)n * c.heads, [&](size_t jh) {
            const int j = (int)(jh / c.heads), hh = (int)(jh % c.heads);
            const float *qv = q.data() + ((size_t)j * c.heads + hh) * c.head_dim;
            const int nk = nwin + n;
            std::vector<double> sc(nk);
            auto row = [&](int t) { return t < nwin ? win_[b].data() + (size_t)t * c.head_dim : kv.data() + (size_t)(t - nwin) * c.head_dim; };
            double mx = -1e30;
            for (int t = 0; t < nk; t++) {
                double s = 0;
                const float *r = row(t);
                for (int d = 0; d < c.head_dim; d++) s += (double)qv[d] * r[d];
                sc[t] = s / sqrt((double)c.head_dim), mx = std::max(mx, sc[t]);
            }
            double den = 0;
            for (int t = 0; t < nk; t++) {
                const double p = exp(sc[t] - mx);
                den += p, sc[t] = bf16r((float)p);
            }
            den += exp(sink[hh] - mx);
            for (int d = 0; d < c.head_dim; d++) {
                double a = 0;
                for (int t = 0; t < nk; t++) a += sc[t] * row(t)[d];
                o[((size_t)j * c.heads + hh) * c.head_dim + d] = bf16r((float)(a / den));
            }
        });
        dbg["qr"] = qr, dbg["q"] = q, dbg["kvs"] = kv, dbg["o_pre"] = o;
        rope(o.data(), n, c.heads, c.head_dim, c.rope, r0, c.rope_theta, true);
        quant_rows(o.data(), o.size());
        Vec low = linear(d_.tensor(pre + "wo_a"), o.data(), n, qd, true, c.o_rank);
        Vec ao = linear(d_.tensor(pre + "wo_b"), low.data(), n, (size_t)c.o_groups * c.o_rank);
        dbg["low"] = low, dbg["attn_out"] = ao, dbg["o"] = o;
        hc_post(ao, post, comb);
        dbg["h_attn"] = h;
        // MoE
        hc_mixes("ffn", pre, pre_ffn, post, comb);
        x = rmsnorm(hc_pre(pre_attn).data(), (const float *)d_.tensor(pre + "ffn_norm").data, n, D, c.eps);
        Vec sc = linear(d_.tensor(pre + "gate"), x.data(), n, D, false);
        out.scores.insert(out.scores.end(), sc.begin(), sc.end());
        const float *bias = (const float *)d_.tensor(pre + "gate_bias").data;
        Vec xq = x;
        for (int j = 0; j < n; j++) act_quant_fp8(xq.data() + (size_t)j * D, D);
        const Drafter::Tensor ex = d_.tensor(pre + "experts");
        const Drafter::ExpertOffsets eo = d_.expert_offsets();
        const uint64_t w1 = eo.w1, w1s = eo.w1s, w3 = eo.w3, w3s = eo.w3s, w2 = eo.w2, w2s = eo.w2s;
        Vec y((size_t)n * D, 0.f);
        for (int j = 0; j < n; j++) {
            std::vector<double> s(c.experts);
            for (int e = 0; e < c.experts; e++) {
                const double v = sc[(size_t)j * c.experts + e];
                const double sp = v > 20 ? v : log1p(exp(v));
                s[e] = (float)sqrt((float)sp);
            }
            std::vector<int> ord(c.experts);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b2) { return (float)(s[a] + bias[a]) > (float)(s[b2] + bias[b2]); });
            double sum = 0;
            for (int k = 0; k < c.topk; k++) sum += s[ord[k]], out.route.push_back(ord[k]);
            out.route_gap.push_back((s[ord[c.topk - 1]] + bias[ord[c.topk - 1]]) - (s[ord[c.topk]] + bias[ord[c.topk]]));
            std::vector<double> acc(D, 0.0);
            for (int k = 0; k < c.topk; k++) {
                const int e = ord[k];
                const double wt = s[e] / (sum + 1e-20) * c.route_scale;
                const uint8_t *slot = (const uint8_t *)ex.data + (size_t)e * ex.cols;
                Vec mid(c.inter);
                par((size_t)c.inter, [&](size_t r) {
                    double g = 0, u = 0;
                    for (int kk = 0; kk < D; kk += 2) {
                        const uint8_t b1 = slot[w1 + r * (D / 2) + kk / 2], b3 = slot[w3 + r * (D / 2) + kk / 2];
                        const double s1 = e8m0_to_f32(slot[w1s + r * (D / 32) + kk / 32]), s3 = e8m0_to_f32(slot[w3s + r * (D / 32) + kk / 32]);
                        g += s1 * (e2m1_to_f32(b1 & 15) * xq[(size_t)j * D + kk] + e2m1_to_f32(b1 >> 4) * xq[(size_t)j * D + kk + 1]);
                        u += s3 * (e2m1_to_f32(b3 & 15) * xq[(size_t)j * D + kk] + e2m1_to_f32(b3 >> 4) * xq[(size_t)j * D + kk + 1]);
                    }
                    double gv = bf16r((float)g), uv = bf16r((float)u);
                    uv = std::min<double>(std::max<double>(uv, -c.swiglu_limit), c.swiglu_limit), gv = std::min<double>(gv, c.swiglu_limit);
                    mid[r] = bf16r((float)(wt * (gv / (1 + exp(-gv)) * uv)));
                });
                act_quant_fp8(mid.data(), c.inter);
                par((size_t)D, [&](size_t r) {
                    double a = 0;
                    for (int kk = 0; kk < c.inter; kk += 2) {
                        const uint8_t b2 = slot[w2 + r * (c.inter / 2) + kk / 2];
                        const double s2 = e8m0_to_f32(slot[w2s + r * (c.inter / 32) + kk / 32]);
                        a += s2 * (e2m1_to_f32(b2 & 15) * mid[kk] + e2m1_to_f32(b2 >> 4) * mid[kk + 1]);
                    }
                    acc[r] += bf16r((float)a);
                });
            }
            for (int d = 0; d < D; d++) y[(size_t)j * D + d] = (float)acc[d];
        }
        Vec g = linear(d_.tensor(pre + "sh1"), x.data(), n, D), u = linear(d_.tensor(pre + "sh3"), x.data(), n, D);
        Vec m((size_t)n * c.inter);
        for (size_t t = 0; t < m.size(); t++) {
            double gv = std::min<double>(g[t], c.swiglu_limit), uv = std::min<double>(std::max<double>(u[t], -c.swiglu_limit), c.swiglu_limit);
            m[t] = bf16r((float)(gv / (1 + exp(-gv)) * uv));
        }
        Vec shv = linear(d_.tensor(pre + "sh2"), m.data(), n, c.inter);
        for (size_t t = 0; t < y.size(); t++) y[t] = bf16r((float)((double)y[t] + shv[t]));
        dbg["moe_out"] = y, dbg["shout"] = shv, dbg["scores"] = sc, dbg["ffn_x"] = x;
        hc_post(y, post, comb);
        dbg["h"] = h;
        pre_mix = pre_ffn;
    }
    out.features = hc_pre(pre_mix);
    out.head_in = rmsnorm(out.features.data(), (const float *)d_.tensor("norm").data, n, D, c.eps);
    if (!with_head) return out;
    out.logits = linear(d_.tensor("head8"), out.head_in.data(), n, D, false);
    // forward_head: draft k's bias from the Markov head of the token before it (sample at temperature 0: argmax)
    const Drafter::Tensor me = d_.tensor("markov.embed"), mhd = d_.tensor("markov.head");
    int prev = token;
    for (int k = 0; k < n; k++) {
        std::vector<double> e(c.rank);
        for (int d = 0; d < c.rank; d++) e[d] = bf16_to_f32(((const uint16_t *)me.data)[(size_t)prev * c.rank + d]);
        std::vector<double> v(c.vocab);
        par((size_t)c.vocab / 1024 + 1, [&](size_t blk) {
            for (size_t t = blk * 1024; t < std::min<size_t>(c.vocab, (blk + 1) * 1024); t++) {
                double s = 0;
                for (int d = 0; d < c.rank; d++) s += (double)bf16_to_f32(((const uint16_t *)mhd.data)[t * c.rank + d]) * e[d];
                v[t] = (double)out.logits[(size_t)k * c.vocab + t] + (float)s;
            }
        });
        int best = 0;
        double v2 = -INFINITY;
        for (int t = 1; t < c.vocab; t++) {
            if (v[t] > v[best]) v2 = v[best], best = t;
            else v2 = std::max(v2, v[t]);
        }
        out.ids.push_back(best), out.margin.push_back(v[best] - v2);
        double s = 0;
        const float *cwp = d_.confidence_weights();
        for (int d = 0; d < D; d++) s += (double)cwp[d] * out.features[(size_t)k * D + d];
        for (int d = 0; d < c.rank; d++) s += (double)cwp[D + d] * e[d];
        out.conf.push_back((float)s);
        prev = best;
    }
    return out;
}

}  // namespace dspark_ref
