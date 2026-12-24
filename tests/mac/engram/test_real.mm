// Engram on the real checkpoint: the tables of layers 1 and 14 (shards 47 and 48, read by row from the drive), their
// wkv / q_weight / k_weight, through the whole path (prepare -> reads -> GPU wait on the event -> kernels) against a
// CPU reference that reads the rows with its own preads and computes in FP64 from the BF16 / FP8 values on.
// Then the latency of the reads per step as the engine would issue them (cold rows, F_NOCACHE), per thread count.
//   test_real META MODEL_DIR
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <random>
#include <vector>

#include "engram/engram.h"

using namespace stbl::mac;
using namespace stbl::mac::engram;

static int fails = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                        \
            printf("\n");                               \
            fails++;                                    \
        }                                               \
    } while (0)

static const int K = 6144, N = (kHc + 1) * kDim;

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: test_real META MODEL_DIR\n");
        return 2;
    }
    const std::string dir = argv[2];
    const Layout L = load_layout(argv[1], dir + "/config.json");
    st::Model model;
    std::string err;
    if (!model.open(dir, &err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::vector<TableSrc> tables;
    for (int id : L.layer_ids) tables.push_back(find_table(model, id));
    for (int li = 0; li < L.layers(); li++)
        printf("table layer %d: %llu rows, values %s +%llu, scales +%llu\n", L.layer_ids[li], (unsigned long long)tables[li].rows,
               tables[li].values_path.substr(tables[li].values_path.rfind('/') + 1).c_str(),
               (unsigned long long)tables[li].values_off, (unsigned long long)tables[li].scales_off);
    Ctx &c = ctx_default();
    std::vector<LayerWeights> W;
    for (int id : L.layer_ids) W.push_back(load_layer_weights(&c, model, id));

    // ---- correctness: a decode of a few positions and a verify-sized batch, against the CPU ----
    std::mt19937 g(3);
    const int V = (int)L.token_map.size();
    std::vector<int32_t> toks;
    for (int i = 0; i < 12; i++) toks.push_back((int32_t)(g() % V));
    RunnerOptions o;
    o.io.threads = 32, o.io.cache_rows = 1 << 14;
    Runner E(&c, L, tables, W, o);
    std::vector<int64_t> hist;
    for (int32_t t : toks) hist.push_back(L.token_map[t]);
    int vfd[2], sfd[2];
    for (int li = 0; li < 2; li++) vfd[li] = open(tables[li].values_path.c_str(), O_RDONLY), sfd[li] = open(tables[li].scales_path.c_str(), O_RDONLY);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int plan[][2] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 8}};  // (pos0, n)
    size_t total = 0, bad = 0, exact = 0, unchanged = 0;
    double gmin = 1, gmax = 0;
    for (auto &pn : plan) {
        const int pos0 = pn[0], n = pn[1];
        id<MTLBuffer> h = ctx_alloc(&c, (size_t)n * kHc * kDim * 4);
        std::vector<float> h0((size_t)n * kHc * kDim);
        for (auto &v : h0) v = bf16_round(nd(g) * 0.1f);
        memcpy([h contents], h0.data(), h0.size() * 4);
        const uint64_t t = E.prepare(&toks[pos0], pos0, n);
        Step s = step_begin(&c);
        for (int li = 0; li < 2; li++) E.encode_layer(s, t, li, h, 0);  // both layers on one h, in order
        step_run(s);
        E.release(t);
        // CPU: rows by pread, dequant + act quant (exact ops), FP64 GEMV and gate, layer 1 then layer 14
        std::vector<double> hd(h0.begin(), h0.end());
        for (int li = 0; li < 2; li++) {
            const uint8_t *wkv = (const uint8_t *)[W[li].wkv contents], *wsc = (const uint8_t *)[W[li].wkv_scale contents];
            const float *qk = (const float *)[W[li].qk contents];
            for (int j = 0; j < n; j++) {
                uint64_t rows[64];
                hash_rows(L, li, hist.data(), pos0 + j, rows);
                std::vector<float> x(K);
                for (int r = 0; r < 24; r++) {
                    uint8_t v[256], sc[8];
                    if (pread(vfd[li], v, 256, (off_t)(tables[li].values_off + rows[r] * 256)) != 256 ||
                        pread(sfd[li], sc, 8, (off_t)(tables[li].scales_off + rows[r] * 8)) != 8)
                        CHECK(false, "pread");
                    for (int b = 0; b < 8; b++) {
                        float e[32], amax = 0;
                        for (int i = 0; i < 32; i++) {
                            e[i] = bf16_round(e4m3_value(v[b * 32 + i]) * e8m0_value(sc[b]));
                            amax = fmaxf(amax, fabsf(e[i]));
                        }
                        int ex;
                        const float f = frexpf(fmaxf(amax, 1e-4f) * (1.0f / 448.0f), &ex);
                        const float sq = ldexpf(1.0f, f == 0.5f ? ex - 1 : ex);
                        for (int i = 0; i < 32; i++)
                            x[r * 256 + b * 32 + i] = bf16_round(e4m3_round(fminf(fmaxf(e[i] / sq, -448.f), 448.f)) * sq);
                    }
                }
                std::vector<double> kv(N);
                for (int row = 0; row < N; row++) {
                    double acc = 0;
                    for (int k = 0; k < K; k++)
                        acc += (double)e4m3_value(wkv[(size_t)row * K + k]) * e8m0_value(wsc[(row / 32) * (K / 32) + k / 32]) * x[k];
                    kv[row] = bf16_round((float)acc);  // the official fp8_gemm writes BF16
                }
                for (int cc = 0; cc < kHc; cc++) {
                    double *hj = &hd[((size_t)j * kHc + cc) * kDim];
                    double hh = 0, kk = 0, d = 0;
                    for (int i = 0; i < kDim; i++)
                        hh += hj[i] * hj[i], kk += kv[cc * kDim + i] * kv[cc * kDim + i], d += hj[i] * qk[cc * kDim + i] * kv[cc * kDim + i];
                    const double dd = d / sqrt(hh / kDim + 1e-20) / sqrt(kk / kDim + 1e-20) / sqrt((double)kDim);
                    const double gate = 1 / (1 + exp(-copysign(sqrt(fmax(fabs(dd), 1e-6)), dd)));
                    gmin = fmin(gmin, gate), gmax = fmax(gmax, gate);
                    for (int i = 0; i < kDim; i++) hj[i] = bf16_round((float)(hj[i] + gate * kv[kHc * kDim + i]));
                }
            }
        }
        const float *hg = (const float *)[h contents];
        for (size_t i = 0; i < hd.size(); i++) {
            total++;
            exact += hg[i] == (float)hd[i];
            unchanged += hg[i] == h0[i];
            // two BF16 roundings (layer 1's output is layer 14's input) and the kv's own BF16 rounding: 2 ulp
            if (fabs(hg[i] - hd[i]) > ldexp(fabs(hd[i]), -6) + 1e-6) bad++;
        }
    }
    CHECK(bad == 0, "real: %zu of %zu stream values out of tolerance", bad, total);
    CHECK(unchanged < total / 2, "real: Engram left the stream unchanged");
    printf("real (layers 1 then 14 on one stream, 12 positions): %zu values, %zu out of tolerance, %.3f%% equal to the "
           "CPU, gates %.4f .. %.4f\n", total, bad, 100.0 * exact / total, gmin, gmax);
    const IoStats st0 = E.reader().stats();
    printf("reads: %llu rows asked, %llu from the cache, %llu preads, %llu bytes\n", (unsigned long long)st0.rows,
           (unsigned long long)st0.hits, (unsigned long long)st0.reads, (unsigned long long)st0.bytes);

    // ---- one step's GPU time for an Engram layer (rows ready), real weights ----
    {
        id<MTLBuffer> h = ctx_alloc(&c, (size_t)kHc * kDim * 4);
        const int32_t tk = 77;
        const uint64_t t = E.prepare(&tk, 12, 1);
        E.wait(t, 0), E.wait(t, 1);
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            Step s = step_begin(&c);
            for (int k = 0; k < 10; k++) E.encode(step_encoder(s), t, 0, h, 0);
            step_run(s);
            best = std::min(best, step_gpu_ms(s) / 10);
        }
        E.release(t);
        printf("GPU per Engram layer and decode position (dequant + gemv + gate): %.3f ms\n", best);
    }

    // ---- reserve -> encode -> commit before the ids are known -> fill: the GPU waits on the event ----
    {
        const int n = 3, pos0 = 12;
        const int32_t tk[3] = {101, 2024, 77777};
        std::vector<float> h0((size_t)n * kHc * kDim);
        for (auto &v : h0) v = bf16_round(nd(g) * 0.1f);
        id<MTLBuffer> ha = ctx_upload(&c, h0.data(), h0.size() * 4), hb = ctx_upload(&c, h0.data(), h0.size() * 4);
        // A: prepare then encode
        uint64_t t = E.prepare(tk, pos0, n);
        Step s = step_begin(&c);
        for (int li = 0; li < 2; li++) E.encode_layer(s, t, li, ha, 0);
        step_run(s);
        E.release(t);
        // B: the same positions again (a rollback to pos0), encoded and committed first, filled 20 ms later
        t = E.reserve(n);
        Step s2 = step_begin(&c);
        for (int li = 0; li < 2; li++) E.encode_layer(s2, t, li, hb, 0);
        step_commit(s2);
        usleep(20000);
        const bool waited = [s2.cb status] != MTLCommandBufferStatusCompleted;
        E.fill(t, tk, pos0);
        step_wait(s2);
        E.release(t);
        CHECK(waited, "the command buffer ran before its rows were filled");
        CHECK(memcmp([ha contents], [hb contents], h0.size() * 4) == 0, "reserve/fill gave another result than prepare");
        printf("reserve -> commit -> fill 20 ms later: GPU %s, results %s\n", waited ? "waited" : "DID NOT WAIT",
               memcmp([ha contents], [hb contents], h0.size() * 4) ? "DIFFER" : "equal to prepare's");
    }

    for (int li = 0; li < 2; li++) close(vfd[li]), close(sfd[li]);
    printf(fails ? "test_real FAILED\n" : "test_real passed\n");
    return fails ? 1 : 0;
}
