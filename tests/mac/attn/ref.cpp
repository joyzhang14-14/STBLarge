// See ref.h. Line comments quote the official inference/model.py and kernel.py.
#include "ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace ref {

int g_accum = 0;

// sum of a[i] * b[i]: FP64 (g_accum 0), or FP32 in reverse order (1: the same math in another order)
template <class A, class B>
static double dot(const A *a, const B *b, int n) {
    if (g_accum == 0) {
        double acc = 0;
        for (int i = 0; i < n; i++) acc += (double)a[i] * (double)b[i];
        return acc;
    }
    float acc = 0;
    for (int i = n - 1; i >= 0; i--) acc += (float)a[i] * (float)b[i];
    return acc;
}

float bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

float e4m3_value(uint8_t b) {  // sign, 4 exponent bits (bias 7), 3 mantissa bits
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (float)(s ? -v : v);
}

float e4m3_round(float x) {
    const double a = std::fabs((double)x);
    if (a == 0) return x;
    int e;
    std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1): floor(log2 a) = e - 1
    const int ex = std::max(e - 1, -6);
    const double step = std::ldexp(1.0, ex - 3);
    const double r = std::nearbyint(a / step) * step;  // round half to even (default rounding mode)
    return (float)std::copysign(r, (double)x);
}

float fp4_round(float x) {
    static const double grid[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const double a = std::fabs((double)x);
    int best = 0;
    for (int i = 1; i < 8; i++) {
        const double d = std::fabs(a - grid[i]), db = std::fabs(a - grid[best]);
        if (d < db || (d == db && (i & 1) == 0 && (best & 1) == 1)) best = i;  // ties to the even code
    }
    return (float)std::copysign(grid[best], (double)x);
}

float pow2_ceil(float t) {
    int e;
    const double f = std::frexp((double)t, &e);  // t = f * 2^e
    return (float)(f == 0.5 ? std::ldexp(1.0, e - 1) : std::ldexp(1.0, e));
}

// act_quant_kernel, inplace: amax = max(amax, 1e-4); s = fast_round_scale(amax, 1/448);
// y = bf16(float(fp8(clamp(x / s, -448, 448))) * s)
void act_quant_fp8(float *x, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[b + i]));
        amax = std::max(amax, 1e-4f);
        const float s = pow2_ceil(amax * (1.0f / 448.0f));
        for (int i = 0; i < 32; i++) x[b + i] = bf16(e4m3_round(std::min(std::max(x[b + i] / s, -448.f), 448.f)) * s);
    }
}

// fp4_quant_kernel, inplace: E4M3 scale: amax = max(amax, 6 * 2^-9), s = fp8(amax / 6); E8M0 scale:
// amax = max(amax, 6 * 2^-126), s = fast_round_scale(amax, 1/6)
void fp4_act_quant(float *x, int n, int block, bool e4m3_scale) {
    for (int b = 0; b < n; b += block) {
        float amax = 0;
        for (int i = 0; i < block; i++) amax = std::max(amax, std::fabs(x[b + i]));
        float s;
        if (e4m3_scale) {
            amax = std::max(amax, 6.0f * std::ldexp(1.0f, -9));
            s = e4m3_round(amax / 6.0f);
        } else {
            amax = std::max(amax, 6.0f * std::ldexp(1.0f, -126));
            s = pow2_ceil(amax * (1.0f / 6.0f));
        }
        for (int i = 0; i < block; i++) x[b + i] = bf16(fp4_round(std::min(std::max(x[b + i] / s, -6.f), 6.f)) * s);
    }
}

W dequant_fp8(const uint8_t *w, const uint8_t *s, int rows, int k) {
    W r;
    r.rows = rows, r.k = k, r.fp8 = true;
    r.v.resize((size_t)rows * k);
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = e4m3_value((uint8_t)i);
    const int kb = (k + 31) / 32;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < k; j++) {
            const float sc = std::ldexp(1.0f, (int)s[(size_t)(i / 32) * kb + j / 32] - 127);
            r.v[(size_t)i * k + j] = lut[w[(size_t)i * k + j]] * sc;
        }
    return r;
}
static float bf16_value(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
W from_bf16(const uint16_t *w, int rows, int k) {
    W r;
    r.rows = rows, r.k = k;
    r.v.resize((size_t)rows * k);
    for (size_t i = 0; i < r.v.size(); i++) r.v[i] = bf16_value(w[i]);
    return r;
}
W from_f32(const float *w, int rows, int k) {
    W r;
    r.rows = rows, r.k = k;
    r.v.assign(w, w + (size_t)rows * k);
    return r;
}
std::vector<float> vec_bf16(const uint16_t *w, int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; i++) v[i] = bf16_value(w[i]);
    return v;
}

template <class F>
static void parallel_rows(int rows, F f) {
    const int nt = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    if (rows < 256) {
        for (int i = 0; i < rows; i++) f(i);
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
            for (int i = t; i < rows; i += nt) f(i);
        });
    for (auto &t : th) t.join();
}

// linear(): quantized weights take an FP8 activation (act_quant per 32); F.linear otherwise. The GEMM's output is in
// the default dtype (bf16), except the fp32 compressor weights (ratio > 1) whose output stays fp32.
std::vector<float> linear(const W &w, const float *x, bool round_out) {
    std::vector<float> xq(x, x + w.k);
    if (w.fp8) act_quant_fp8(xq.data(), w.k);
    std::vector<float> y(w.rows);
    parallel_rows(w.rows, [&](int i) {
        const float *r = w.v.data() + (size_t)i * w.k;
        const double acc = dot(r, xq.data(), w.k);
        y[i] = round_out ? bf16((float)acc) : (float)acc;
    });
    return y;
}

// RMSNorm: x.float(); x * rsqrt(mean(x^2) + eps); (weight * x).to(bf16)
std::vector<float> rms_norm(const float *x, const std::vector<float> &w, int dim, double eps) {
    const double ss = dot(x, x, dim);
    const float r = (float)(1.0 / std::sqrt(ss / dim + eps));
    std::vector<float> y(dim);
    for (int i = 0; i < dim; i++) y[i] = bf16(w[i] * (x[i] * r));
    return y;
}

// precompute_freqs_cis(dim, ...)[pos]: freqs = 1 / base^(arange(0, dim, 2) / dim) (fp32), the YaRN ramp, then
// polar(1, pos * freqs)
std::vector<float> freqs_cis(int dim, int pos, double orig, double base, double factor, double fast, double slow) {
    std::vector<float> freqs(dim / 2);
    // fp32 throughout: arange(0, dim, 2, float32) / dim, base ** that (fp32 pow), 1.0 / that (fp32)
    for (int i = 0; i < dim / 2; i++) freqs[i] = 1.0f / std::pow((float)base, (float)(2 * i) / (float)dim);
    if (orig > 0) {
        auto corrected_dim = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
        const int low = std::max((int)std::floor(corrected_dim(fast)), 0);
        const int high = std::min((int)std::ceil(corrected_dim(slow)), dim - 1);
        for (int i = 0; i < dim / 2; i++) {
            const float ramp = std::min(std::max((float)(i - low) / (float)std::max((double)(high - low), 1e-3), 0.f), 1.f);
            const float smooth = 1 - ramp;
            freqs[i] = freqs[i] / (float)factor * (1 - smooth) + freqs[i] * smooth;
        }
    }
    std::vector<float> cs(dim);
    for (int i = 0; i < dim / 2; i++) {
        const float a = (float)pos * freqs[i];  // torch.outer in fp32
        cs[2 * i] = (float)std::cos((double)a);
        cs[2 * i + 1] = (float)std::sin((double)a);
    }
    return cs;
}

// apply_rotary_emb on x[..., -rope:]: pairs as complex numbers times freqs_cis (conjugated when inverse), copied back in
// x's dtype (bf16)
void rotary(float *x, const std::vector<float> &cs, int rope, bool inverse) {
    for (int p = 0; p < rope / 2; p++) {
        const double c = cs[2 * p], s = inverse ? -cs[2 * p + 1] : cs[2 * p + 1];
        const double a = x[2 * p], b = x[2 * p + 1];
        x[2 * p] = bf16((float)(a * c - b * s));
        x[2 * p + 1] = bf16((float)(a * s + b * c));
    }
}

// sparse_attn_kernel for one query: blocks of 64 indices; acc_s = q . kv * scale (-inf for idx -1); running max from
// -1e30; p = exp(s - m); sum_exp = sum_exp * exp(m_prev - m) + sum p; acc_o = acc_o * exp(m_prev - m) + bf16(p) . kv;
// at the end sum_exp += exp(sink - m), o = bf16(acc_o / sum_exp)
std::vector<float> sparse_attn(const float *q, int heads, int d, const std::vector<const float *> &rows,
                               const float *sinks, double scale) {
    std::vector<float> o((size_t)heads * d);
    const int topk = (int)rows.size();
    for (int h = 0; h < heads; h++) {
        const float *qh = q + (size_t)h * d;
        float m = -1e30f, sum = 0;
        std::vector<float> acc(d, 0.f);
        for (int b0 = 0; b0 < topk; b0 += 64) {
            const int b1 = std::min(topk, b0 + 64);
            float s[64];
            float bm = m;
            for (int t = b0; t < b1; t++) {
                if (!rows[t]) {
                    s[t - b0] = -INFINITY;
                    continue;
                }
                const double a = dot(qh, rows[t], d);
                s[t - b0] = (float)a * (float)scale;
                bm = std::max(bm, s[t - b0]);
            }
            const float sc = std::exp(m - bm);
            float bs = 0;
            for (int i = 0; i < d; i++) acc[i] *= sc;
            for (int t = b0; t < b1; t++) {
                const float p = std::exp(s[t - b0] - bm);
                bs += p;
                if (!rows[t]) continue;
                const float pb = bf16(p);
                for (int i = 0; i < d; i++) acc[i] += pb * rows[t][i];
            }
            sum = sum * sc + bs;
            m = bm;
        }
        sum += std::exp(sinks[h] - m);
        for (int i = 0; i < d; i++) o[(size_t)h * d + i] = bf16(acc[i] / sum);
    }
    return o;
}

std::vector<int> topk_sorted(const std::vector<float> &s, int k) {
    std::vector<int> o(s.size());
    std::iota(o.begin(), o.end(), 0);
    k = std::min<int>(k, (int)s.size());
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    return o;
}

// select_candidate_blocks: block score = its best position (-inf pads the last block); the block of the newest
// position pinned to +inf; keep the topk_blocks best blocks whose score is > -inf; back to positions
std::vector<char> select_candidate_blocks(const std::vector<float> &s, int n, int topk_blocks, int block) {
    const int nb = (n + block - 1) / block;
    std::vector<float> bs(nb, -INFINITY);
    for (int i = 0; i < n; i++) bs[i / block] = std::max(bs[i / block], s[i]);
    bs[(n - 1) / block] = INFINITY;
    const std::vector<int> top = topk_sorted(bs, std::min(topk_blocks, nb));
    std::vector<char> keep(n, 0);
    for (int b : top)
        if (bs[b] > -INFINITY)
            for (int i = b * block; i < std::min(n, (b + 1) * block); i++) keep[i] = 1;
    return keep;
}

static bool has(const std::vector<int> &v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

Model::Model(const Cfg &c_, int ctx_, std::vector<LayerW *> w_) : c(c_), ctx(ctx_), w(std::move(w_)) {
    st.resize(w.size());
    for (size_t il = 0; il < w.size(); il++) {
        L &l = st[il];
        l.window.assign((size_t)c.window * c.head_dim, 0.f);
        const int r = c.ratio[il];
        if (has(c.kv_source, (int)il)) {
            if (r > 1) {
                l.kv_state.assign((size_t)r * c.head_dim, 0.f);
                l.score_state.assign((size_t)r * c.head_dim, -INFINITY);
            }
            l.comp.assign((size_t)(ctx / r) * c.head_dim, 0.f);
            l.kcache.assign((size_t)(ctx / r) * c.idx_dim, 0.f);
        }
    }
}

std::vector<float> Model::forward(int il, int start_pos, const float *x) {
    const LayerW &lw = *w[il];
    L &l = st[il];
    const int ratio = c.ratio[il], hd = c.head_dim, rd = c.rope;
    const bool is_kv_source = has(c.kv_source, il), is_index_source = has(c.index_source, il);
    // self.freqs_cis: compressed theta with YaRN when compress_ratio, else rope_theta without YaRN
    auto fc = [&](int p) {
        return ratio ? freqs_cis(rd, p, c.yarn_orig, c.comp_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow)
                     : freqs_cis(rd, p, 0, c.rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow);
    };
    const std::vector<float> fpos = fc(start_pos);

    // qr = self.q_norm(self.wq_a(x)); q = self.wq_b(qr).unflatten(heads); apply_rotary_emb(q[..., -rd:], freqs_cis)
    const std::vector<float> qa = linear(lw.wq_a, x, true);
    const std::vector<float> qr = rms_norm(qa.data(), lw.q_norm, c.q_rank, c.eps);
    std::vector<float> q = linear(lw.wq_b, qr.data(), true);
    for (int h = 0; h < c.heads; h++) rotary(q.data() + (size_t)h * hd + hd - rd, fpos, rd, false);

    // _window_kv: kv = kv_norm(wkv(x)); rotary on the tail; act_quant(kv, 32, ue8m0, inplace); ring slot start_pos % win
    std::vector<float> kv = linear(lw.wkv, x, true);
    kv = rms_norm(kv.data(), lw.kv_norm, hd, c.eps);
    rotary(kv.data() + hd - rd, fpos, rd, false);
    act_quant_fp8(kv.data(), hd);
    std::copy(kv.begin(), kv.end(), l.window.begin() + (size_t)(start_pos % c.window) * hd);
    // get_window_topk_idxs (decode): the ring oldest first, slots past start_pos -1
    std::vector<const float *> rows;
    {
        const int oldest = start_pos % c.window + 1;
        for (int t = 0; t < c.window; t++) {
            const int idx = t < c.window - oldest ? oldest + t : t - (c.window - oldest);
            rows.push_back(idx > start_pos ? nullptr : l.window.data() + (size_t)idx * hd);
        }
    }

    if (ratio) {
        // _compress_kv
        const int compress_len = (start_pos + 1) / ratio;
        std::vector<float> latent;
        if (is_kv_source) {
            // Compressor.forward
            if (ratio == 1) {
                const std::vector<float> k = linear(lw.c_wkv, x, true);  // bf16 Linear
                latent = rms_norm(k.data(), lw.c_norm, hd, c.eps);
            } else {
                const std::vector<float> kvc = linear(lw.c_wkv, x, false), sc = linear(lw.c_wgate, x, false);  // fp32
                const int slot = start_pos % ratio;
                std::copy(kvc.begin(), kvc.end(), l.kv_state.begin() + (size_t)slot * hd);
                std::copy(sc.begin(), sc.end(), l.score_state.begin() + (size_t)slot * hd);
                if ((start_pos + 1) % ratio == 0) {
                    // (kv_state * score_state.softmax(dim=1)).sum(dim=1), fp32; then .to(bf16) and the norm
                    std::vector<float> pooled(hd);
                    for (int i = 0; i < hd; i++) {
                        float mx = -INFINITY;
                        for (int r = 0; r < ratio; r++) mx = std::max(mx, l.score_state[(size_t)r * hd + i]);
                        double sum = 0;
                        for (int r = 0; r < ratio; r++) sum += std::exp((double)l.score_state[(size_t)r * hd + i] - mx);
                        double acc = 0;
                        for (int r = 0; r < ratio; r++)
                            acc += (double)l.kv_state[(size_t)r * hd + i] * (std::exp((double)l.score_state[(size_t)r * hd + i] - mx) / sum);
                        pooled[i] = bf16((float)acc);
                    }
                    latent = rms_norm(pooled.data(), lw.c_norm, hd, c.eps);
                }
            }
            comp_owner = il;
        }
        // _compress_topk_idxs
        std::vector<int> idxs;
        if (!is_index_source) {
            idxs = topk_idxs;
        } else if (compress_len == 0) {
            idxs.clear();
        } else {
            // Indexer.forward
            const std::vector<float> lat_cs = fc(start_pos + 1 - ratio);
            if (is_kv_source && !latent.empty()) {
                std::vector<float> k = linear(lw.i_wk, latent.data(), true);
                k = rms_norm(k.data(), lw.i_k_norm, c.idx_dim, c.eps);
                rotary(k.data() + c.idx_dim - rd, lat_cs, rd, false);
                fp4_act_quant(k.data(), c.idx_dim, 32, false);
                std::copy(k.begin(), k.end(), l.kcache.begin() + (size_t)(start_pos / ratio) * c.idx_dim);
            }
            if (is_kv_source) index_owner = il;
            std::vector<float> iq = linear(lw.i_wq_b, qr.data(), true);
            for (int h = 0; h < c.idx_heads; h++) rotary(iq.data() + (size_t)h * c.idx_dim + c.idx_dim - rd, fpos, rd, false);
            fp4_act_quant(iq.data(), (int)iq.size(), 32, false);
            const std::vector<float> &kc = st[index_owner].kcache;
            std::vector<float> wts = linear(lw.i_proj, x, true);
            const double softmax_scale = std::pow((double)c.idx_dim, -0.5), hs = std::pow((double)c.idx_heads, -0.5);
            for (auto &v : wts) v = bf16((float)(v * (softmax_scale * hs)));
            // index_score = einsum (bf16) -> relu -> * weights (bf16) -> sum over heads (bf16)
            std::vector<float> score(compress_len);
            for (int t = 0; t < compress_len; t++) {
                double s = 0;
                for (int h = 0; h < c.idx_heads; h++) {
                    const double a = dot(iq.data() + (size_t)h * c.idx_dim, kc.data() + (size_t)t * c.idx_dim, c.idx_dim);
                    const float e = std::max(bf16((float)a), 0.0f);
                    s += bf16(e * wts[h]);
                }
                score[t] = bf16((float)s);
            }
            if (il == c.cand_layer) {
                candidates = select_candidate_blocks(score, compress_len, c.cand_blocks, c.cand_block);
            } else if (c.cand_layer >= 0 && il > c.cand_layer) {
                for (int t = 0; t < compress_len; t++)
                    if (!candidates[t]) score[t] = -INFINITY;
            }
            idxs = topk_sorted(score, std::min(c.index_topk, compress_len));
            last_picks = idxs;
            topk_idxs = idxs;
        }
        if (is_kv_source && !latent.empty()) {
            const std::vector<float> lat_cs = fc(start_pos + 1 - ratio);
            rotary(latent.data() + hd - rd, lat_cs, rd, false);
            fp4_act_quant(latent.data(), hd, 16, true);
            std::copy(latent.begin(), latent.end(), l.comp.begin() + (size_t)(start_pos / ratio) * hd);
        }
        const std::vector<float> &ckv = st[comp_owner].comp;
        for (int i : idxs) rows.push_back(i >= 0 && i < compress_len ? ckv.data() + (size_t)i * hd : nullptr);
    }

    std::vector<float> o = sparse_attn(q.data(), c.heads, hd, rows, lw.sinks.data(), 1.0 / std::sqrt((double)hd));
    for (int h = 0; h < c.heads; h++) rotary(o.data() + (size_t)h * hd + hd - rd, fpos, rd, true);
    // o.view(groups); act_quant(o); einsum("bsgd,grd->bsgr", o, wo_a) in bf16; wo_b(o.flatten(2))
    act_quant_fp8(o.data(), (int)o.size());
    const int gk = c.heads * hd / c.o_groups, lo = c.o_groups * c.o_rank;
    std::vector<float> low(lo);
    parallel_rows(lo, [&](int r) {
        const int g = r / c.o_rank;
        const float *wr = lw.wo_a.v.data() + (size_t)r * gk, *og = o.data() + (size_t)g * gk;
        const double acc = dot(wr, og, gk);
        low[r] = bf16((float)acc);
    });
    return linear(lw.wo_b, low.data(), true);
}

}  // namespace ref
