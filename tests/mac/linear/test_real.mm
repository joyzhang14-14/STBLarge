// tests/mac/linear/test_real.mm: the linear kernels on the checkpoint's own tensors (~/models/DeepSeek-V4.1-Flash-1214,
// read-only, through core's safetensors reader): every dense matrix kind of a layer (FP8 and BF16), the head, and six
// routed experts read into cache slots as two preads each, against the FP64 reference. Inputs: random activations,
// FP8-quantized as the official act_quant does. Skips (exit 0) when the model directory or a shard is missing.
//   test_real [model_dir] [layer]
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <string>

#include "harness.h"
#include "ref.h"
#include "safetensors.h"

using namespace lintest;
using namespace linref;
namespace st = stbl::mac::st;

static int g_fail = 0, g_skip = 0;
static void report(const std::string &name, bool ok, const std::string &detail) {
    printf("%-64s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_fail++;
    fflush(stdout);
}

static double gamma_n(int n) { return n * ldexp(1.0, -24) / (1 - n * ldexp(1.0, -24)); }
// a bound for either kernel: the longest addition chain is at most k (one product added at a time) + 64
static double gamma_any(int k) { return gamma_n(k + 64); }

struct Loaded {
    Matrix m;
    Mat ref;
    bool ok = false;
};

// reads tensor `name` (and `name`.scale for FP8) into new shared buffers
static Loaded load(Dev &d, st::Model &md, const std::string &name) {
    Loaded o;
    const st::Tensor *t = md.find(name + ".weight");
    if (!t || !md.readable(*t)) return o;
    const bool fp8 = t->dtype == st::DType::F8_E4M3;
    if (!fp8 && t->dtype != st::DType::BF16) return o;
    o.m.fmt = fp8 ? Fmt::FP8 : Fmt::BF16;
    o.m.rows = (int)t->shape[0], o.m.k = (int)t->shape[1];
    o.m.w = d.buf(t->nbytes);
    std::string err;
    if (!md.read(*t, d.ptr<uint8_t>(o.m.w), 0, UINT64_MAX, &err)) return o;
    if (fp8) {
        const st::Tensor &s = md.need(name + ".scale");
        o.m.s = d.buf(s.nbytes);
        if (!md.read(s, d.ptr<uint8_t>(o.m.s), 0, UINT64_MAX, &err)) return o;
    }
    o.ref = {fp8 ? FP8 : BF16, o.m.rows, o.m.k, d.ptr<uint8_t>(o.m.w), fp8 ? d.ptr<uint8_t>(o.m.s) : nullptr};
    o.ok = true;
    return o;
}

// y = W x for ncol random FP8-quantized inputs (BF16 matrices: plain FP32 inputs), checked on rows r % step == 0
static void check_dense(Dev &d, st::Model &md, const std::string &name, std::vector<int> ncols, int step, bool round,
                        int groups = 1) {
    Loaded L = load(d, md, name);
    if (!L.ok) {
        printf("%-64s SKIP  (not readable)\n", name.c_str());
        g_skip++;
        return;
    }
    Rng r(std::hash<std::string>()(name));
    const int rows = L.m.rows, k = L.m.k, rpg = rows / groups, xk = k * groups;
    for (int ncol : ncols) {
        Buf x = d.buf((size_t)ncol * xk * 4), y = d.buf((size_t)ncol * rows * 4), yr = d.buf((size_t)ncol * rows * 4);
        std::vector<std::vector<float>> xs(ncol);
        for (int c = 0; c < ncol; c++) {
            xs[c].resize(xk);
            for (auto &v : xs[c]) v = (float)r.normal();
            if (L.m.fmt == Fmt::FP8) act_quant_fp8(xs[c].data(), xk);
            memcpy(d.ptr<float>(x) + (size_t)c * xk, xs[c].data(), (size_t)xk * 4);
        }
        const double t = d.run([&](id<MTLComputeCommandEncoder> e) {
            if (groups > 1) {
                d.lin.gemv_grouped(e, L.m, rpg, k, x, xk, y, rows, ncol, false);
                d.lin.gemv_grouped(e, L.m, rpg, k, x, xk, yr, rows, ncol, true);
            } else {
                d.lin.gemv(e, L.m, x, k, y, rows, ncol, false);
                d.lin.gemv(e, L.m, x, k, yr, rows, ncol, true);
            }
        });
        (void)t;
        const double gam = gamma_any(k);
        std::atomic<int> bad{0}, badr{0};
        std::vector<double> worst((rows + step - 1) / step, 0), relerr((rows + step - 1) / step, 0);
        pfor((rows + step - 1) / step, [&](int i) {
            const int row = i * step, g = row / rpg;
            for (int c = 0; c < ncol; c++) {
                double want, mag;
                L.ref.dot(row, xs[c].data() + (size_t)g * k, want, mag);
                const float got = d.ptr<float>(y)[(size_t)c * rows + row];
                const double ratio = fabs(got - want) / (gam * mag + 1e-38);
                worst[i] = std::max(worst[i], ratio);
                relerr[i] = std::max(relerr[i], fabs(got - want) / (mag + 1e-38));
                if (!(ratio <= 1)) bad++;
                if (bf16r(got) != d.ptr<float>(yr)[(size_t)c * rows + row]) badr++;
            }
        });
        char det[160];
        snprintf(det, sizeof det, "max |err| / sum|terms| %.2g (bound %.2g)%s", *std::max_element(relerr.begin(), relerr.end()),
                 gam, badr ? " BF16 rounding mismatch" : "");
        char nm[128];
        snprintf(nm, sizeof nm, "%s %s [%d x %d]%s x %d col%s", name.c_str(), L.m.fmt == Fmt::FP8 ? "fp8" : "bf16", rows, k,
                 groups > 1 ? " grouped" : "", ncol, step > 1 ? " (rows sampled)" : "");
        report(nm, bad == 0 && badr == 0, det);
    }
    (void)round;
}

// six routed experts of `layer`, each read into a slot of the expert store's layout as its two preads (codes of w1 w2 w3
// at 0, their scales at s1, 16 KiB past the codes): the layout routed() reads
static void check_experts(Dev &d, st::Model &md, int layer) {
    const ExpertLayout lay = stbl::mac::linear::expert_layout(5120, 2304, 18825216);
    const uint64_t codes = 3ull * 2304 * 5120 / 2, scales = 3ull * 2304 * 5120 / 32;
    const int E[6] = {0, 7, 42, 133, 256, 383};
    Buf slots = d.buf(lay.slot * 6);
    std::vector<Mat> w1, w2, w3;
    for (int i = 0; i < 6; i++) {
        const std::string p = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(E[i]) + ".";
        const st::Tensor *c = md.find(p + "w1.weight"), *s = md.find(p + "w1.scale");
        if (!c || !s || !md.readable(*c)) {
            printf("%-64s SKIP  (not readable)\n", ("experts of layer " + std::to_string(layer)).c_str());
            g_skip++;
            return;
        }
        // the layout claims (docs/mac/core.md): w1, w2, w3 codes contiguous, then the scales
        const st::Tensor &c2 = md.need(p + "w2.weight"), &c3 = md.need(p + "w3.weight");
        const st::Tensor &s2 = md.need(p + "w2.scale"), &s3 = md.need(p + "w3.scale");
        if (c2.offset != c->offset + lay.w2 || c3.offset != c->offset + lay.w3 || s2.offset != s->offset + (lay.s2 - lay.s1) ||
            s3.offset != s->offset + (lay.s3 - lay.s1)) {
            report("expert slot layout = the checkpoint's order", false, p);
            return;
        }
        uint8_t *sl = d.ptr<uint8_t>(slots) + lay.slot * i;
        std::string err;
        if (!md.pread_range(c->shard, c->offset, codes, sl, &err) || !md.pread_range(s->shard, s->offset, scales, sl + lay.s1, &err)) {
            report("expert preads", false, err);
            return;
        }
        w1.push_back({FP4, lay.inter, lay.dim, sl + lay.w1, sl + lay.s1});
        w3.push_back({FP4, lay.inter, lay.dim, sl + lay.w3, sl + lay.s3});
        w2.push_back({FP4, lay.dim, lay.inter, sl + lay.w2, sl + lay.s2});
    }
    Rng r(layer * 77 + 1);
    for (int ntok : {1, 6}) {
        // token t uses experts (t + i) % 6 for i < 4 (verify) or all six (decode)
        const int topk = ntok == 1 ? 6 : 4;
        std::vector<Job> jobs(6);
        std::vector<std::pair<int, int>> pairs;  // (token, expert)
        int maxc = 0;
        for (int t = 0; t < ntok; t++)
            for (int i = 0; i < topk; i++) {
                const int e = (t + i) % 6, p = (int)pairs.size();
                Job &j = jobs[e];
                j.woff = j.soff = lay.slot * e;
                j.xrow[j.ncol] = t, j.yrow[j.ncol] = p, j.weight[j.ncol] = 0.1f + 0.05f * i;
                j.ncol++;
                maxc = std::max(maxc, (int)j.ncol);
                pairs.push_back({t, e});
            }
        const int np = (int)pairs.size();
        Buf jb = d.buf(6 * sizeof(Job)), x = d.buf((size_t)ntok * lay.dim * 4), mid = d.buf((size_t)np * lay.inter * 4),
            gu = d.buf((size_t)np * 2 * lay.inter * 4), y = d.buf((size_t)np * lay.dim * 4);
        memcpy(d.ptr<Job>(jb), jobs.data(), 6 * sizeof(Job));
        std::vector<std::vector<float>> xs(ntok);
        for (int t = 0; t < ntok; t++) {
            xs[t].resize(lay.dim);
            for (auto &v : xs[t]) v = (float)(r.normal() * 0.5);
            act_quant_fp8(xs[t].data(), lay.dim);
            memcpy(d.ptr<float>(x) + (size_t)t * lay.dim, xs[t].data(), (size_t)lay.dim * 4);
        }
        d.run([&](id<MTLComputeCommandEncoder> e) {
            d.lin.expert_gate_up(e, lay, slots, jb, 6, maxc, x, mid, 10.f, gu);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            d.lin.expert_down(e, lay, slots, jb, 6, maxc, mid, y);
        });
        std::atomic<int> bad{0}, badd{0};
        double worst = 0, wd = 0;
        for (int p = 0; p < np; p++) {
            const auto [t, e] = pairs[p];
            std::vector<double> wl(lay.inter, 0);
            pfor(lay.inter, [&](int i) {
                for (int h = 0; h < 2; h++) {
                    double want, mag;
                    (h ? w3 : w1)[e].dot(i, xs[t].data(), want, mag);
                    const float got = d.ptr<float>(gu)[(size_t)p * 2 * lay.inter + h * lay.inter + i];
                    const double rel = fabs(got - want) / (mag + 1e-38);
                    wl[i] = std::max(wl[i], rel);
                    if (!(fabs(got - want) <= gamma_any(lay.dim) * mag + 1e-38)) bad++;
                }
            });
            worst = std::max(worst, *std::max_element(wl.begin(), wl.end()));
            const float *m = d.ptr<float>(mid) + (size_t)p * lay.inter;
            std::vector<double> wdl(lay.dim, 0);
            pfor(lay.dim, [&](int i) {
                double want, mag;
                w2[e].dot(i, m, want, mag);
                const float got = d.ptr<float>(y)[(size_t)p * lay.dim + i];
                wdl[i] = fabs(got - want) / (mag + 1e-38);
                if (!(fabs(got - want) <= gamma_any(lay.inter) * mag + fabs(want) * ldexp(1.0, -8) * 1.0001 + 1e-38) ||
                    bf16r(got) != got)
                    badd++;
            });
            wd = std::max(wd, *std::max_element(wdl.begin(), wdl.end()));
        }
        char nm[128], det[128];
        snprintf(nm, sizeof nm, "layers.%d experts {0,7,42,133,256,383} gate+up fp4, %d tok", layer, ntok);
        snprintf(det, sizeof det, "max |err| / sum|terms| %.2g", worst);
        report(nm, bad == 0, det);
        snprintf(nm, sizeof nm, "layers.%d experts down fp4 (BF16 out), %d tok", layer, ntok);
        snprintf(det, sizeof det, "max |err| / sum|terms| %.2g (+ BF16 rounding)", wd);
        report(nm, badd == 0, det);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        const int layer = argc > 2 ? atoi(argv[2]) : 2;
        st::Model md;
        std::string err;
        if (!md.open(dir, &err)) {
            printf("SKIP: %s: %s\n", dir.c_str(), err.c_str());
            return 0;
        }
        Dev d;
        if (!d.open()) return 1;
        const std::string L = "layers." + std::to_string(layer) + ".";
        const std::vector<int> c16 = {1, 6, 16}, c6 = {1, 6};
        check_dense(d, md, L + "attn.wq_a", c16, 1, true);
        check_dense(d, md, L + "attn.wq_b", c6, 7, true);
        check_dense(d, md, L + "attn.wkv", c16, 1, true);
        check_dense(d, md, L + "attn.wo_a", c6, 3, true, 8);
        check_dense(d, md, L + "attn.wo_b", c6, 3, true);
        check_dense(d, md, L + "attn.compressor.wkv", c6, 1, false);
        check_dense(d, md, L + "attn.compressor.wgate", c6, 1, false);
        check_dense(d, md, L + "attn.indexer.wq_b", c6, 1, true);
        check_dense(d, md, L + "attn.indexer.weights_proj", c6, 1, false);
        check_dense(d, md, L + "attn.indexer.wk", c6, 1, false);
        check_dense(d, md, L + "ffn.gate", c6, 1, false);
        check_dense(d, md, L + "ffn.shared_experts.w1", c6, 1, true);
        check_dense(d, md, L + "ffn.shared_experts.w2", c6, 1, true);
        check_dense(d, md, "head", {1, 6}, 61, false);
        check_dense(d, md, "mtp.0.main_proj", {1}, 5, true);
        check_experts(d, md, layer);
        printf("\n%s: %d failed, %d skipped\n", g_fail ? "FAIL" : "OK", g_fail, g_skip);
        return g_fail ? 1 : 0;
    }
}
