// tests/mac/linear/test_routed.mm: linear::routed (the engine's call: core's Step, the engine's Acts / Route) on synthetic
// experts in cache slots. Every (position, rank) row of acts.routed must equal, bit for bit, the direct expert kernels
// (test_linear checks those against FP64) run on that pair alone with the configuration routed uses for its job, and
// rows outside the pass (or past topk / n) must stay untouched. Covers both passes, experts shared by several positions
// (one job, 1 to n columns), the split of 1-2-column and 3+-column jobs, and slots expert_bytes apart with
// expert_bytes > one expert.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>

#include "harness.h"
#include "ref.h"

#if LINEAR_HAS_ENGINE
#include "core/mac_ctx.h"
#endif

using namespace lintest;
using namespace linref;

static int g_fail = 0;
static void report(const std::string &name, bool ok, const std::string &detail) {
    printf("%-64s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_fail++;
    fflush(stdout);
}

int main() {
    @autoreleasepool {
        Dev d;
        if (!d.open()) return 1;
        const int D = 5120, I = 2304, KT = 8, NS = 10;
        const float limit = 10.f;
        const size_t eb = 18825216;  // the expert store's slot stride (experts::kSlotBytes)
        const ExpertLayout lay = stbl::mac::linear::expert_layout(D, I, eb);
        Buf pool = d.buf(eb * NS);
        {
            uint8_t *p = d.ptr<uint8_t>(pool);
            pfor(NS * 64, [&](int t) {
                Rng rr(0xabc0000ull + t);
                const int e = t / 64, part = t % 64;
                uint8_t *sl = p + eb * e;
                for (size_t i = part; i < lay.s1; i += 64) sl[i] = (uint8_t)rr.u32();
                for (size_t i = lay.s1 + part; i < lay.s3 + (size_t)I * D / 32; i += 64) {
                    const bool w2 = i >= lay.s2 && i < lay.s3;
                    const size_t row = (i - (w2 ? lay.s2 : i >= lay.s3 ? lay.s3 : lay.s1)) / ((w2 ? I : D) / 32);
                    sl[i] = (uint8_t)(w2 ? 115 + rr.u32() % 5 : 114 + rr.u32() % 5 + (row % 6 == 0 ? 7 : 0));
                }
            });
        }
        Rng r(99);
        for (int n : {1, 2, 3, 6, 8}) {
            const int topk = 6;
            // routing: position j picks topk distinct ids of NS; id e lives in slot (e * 7) % NS; ~70% hits
            Buf w = d.buf(8 * KT * 4), hit = d.buf(8 * KT * 4), slot = d.buf(8 * KT * 4), xn = d.buf((size_t)8 * D * 4),
                out = d.buf((size_t)8 * KT * D * 4);
            std::vector<std::vector<float>> xq(n);
            for (int j = 0; j < n; j++) {
                std::vector<int> pick;
                // positions overlap a lot (as verify drafts do): ids from a window of 8 of the 10 experts
                while ((int)pick.size() < topk) {
                    const int e = (j % 3 + (int)(r.u32() % 8)) % NS;
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < topk; k++) {
                    d.ptr<float>(w)[j * KT + k] = (float)(0.05 + 0.4 * r.uni());
                    d.ptr<int>(hit)[j * KT + k] = r.uni() < 0.7;
                    d.ptr<int>(slot)[j * KT + k] = (pick[k] * 7) % NS;
                }
                for (int i = 0; i < D; i++) d.ptr<float>(xn)[(size_t)j * D + i] = bf16r((float)r.normal());
                xq[j].assign(d.ptr<float>(xn) + (size_t)j * D, d.ptr<float>(xn) + (size_t)(j + 1) * D);
                act_quant_fp8(xq[j].data(), D);
            }
            const uint32_t sentinel = 0x7fc12345u;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) d.ptr<uint32_t>(out)[i] = sentinel;
#if LINEAR_HAS_ENGINE
            {
                using namespace stbl::mac;
                Ctx *c = ctx_create();
                ModelCfg cfg;
                cfg.dim = D, cfg.inter = I, cfg.swiglu_limit = limit;
                Acts acts{};
                acts.xn = xn.buf, acts.routed = out.buf;
                Route rt;
                rt.w = w.buf, rt.hit = hit.buf, rt.slot = slot.buf;
                Step s = step_begin(c);
                linear::routed(s, cfg, pool.buf, eb, topk, acts, n, rt, 0);
                linear::routed(s, cfg, pool.buf, eb, topk, acts, n, rt, 1);
                step_run(s);
                ctx_destroy(c);
            }
            const char *via = "routed(Step, Acts, Route)";
#else
            d.run([&](id<MTLComputeCommandEncoder> e) {
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 0);
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 1);
            });
            const char *via = "routed_encode";
#endif
            // expected: each pair alone through the direct kernels, with its job's configuration
            const int small = std::min(n, 2);
            const Cfg gs = Linear::pick_gate_up(Fmt::FP4, small), gb = Linear::pick_gate_up(Fmt::FP4, std::max(n, 3));
            const Cfg ds = Linear::resolve(Fmt::FP4, D, I, small, n * topk, Cfg{0, 0, 0, 0});
            const Cfg db = Linear::resolve(Fmt::FP4, D, I, std::max(n, 3), n * topk, Cfg{});  // as routed (forwards)
            Buf xb = d.buf((size_t)D * 4), mb = d.buf((size_t)I * 4), yb = d.buf((size_t)D * 4), jb = d.buf(sizeof(Job));
            int bad = 0, bigjobs = 0, maxcols = 0;
            std::set<std::pair<int, int>> jobs_seen;
            for (int j = 0; j < n; j++)
                for (int k = 0; k < topk; k++) {
                    const int p = d.ptr<int>(hit)[j * KT + k] ? 0 : 1, sl = d.ptr<int>(slot)[j * KT + k];
                    int cnt = 0;
                    for (int q = 0; q < n * topk; q++)
                        if ((d.ptr<int>(hit)[(q / topk) * KT + q % topk] ? 0 : 1) == p && d.ptr<int>(slot)[(q / topk) * KT + q % topk] == sl)
                            cnt++;
                    const bool big = n >= 3 && cnt >= 3;
                    if (jobs_seen.insert({p, sl}).second) bigjobs += big;
                    maxcols = std::max(maxcols, cnt);
                    Job job;
                    job.woff = job.soff = (uint64_t)sl * eb;
                    job.ncol = 1, job.xrow[0] = 0, job.yrow[0] = 0, job.weight[0] = d.ptr<float>(w)[j * KT + k];
                    memcpy(d.ptr<Job>(jb), &job, sizeof job);
                    memcpy(d.ptr<float>(xb), xq[j].data(), (size_t)D * 4);
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.expert_gate_up(e, lay, pool, jb, 1, big ? std::max(n, 3) : small, xb, mb, limit, {}, big ? gb : gs);
                        d.lin.expert_down(e, lay, pool, jb, 1, big ? std::max(n, 3) : small, mb, yb, big ? db : ds);
                    });
                    if (memcmp(d.ptr<float>(yb), d.ptr<float>(out) + (size_t)(j * KT + k) * D, (size_t)D * 4) != 0) bad++;
                }
            int touched = 0;  // rows that no pair of a pass owns
            for (int row = 0; row < 8 * KT; row++) {
                const int j = row / KT, k = row % KT;
                if (j < n && k < topk) continue;
                for (int i = 0; i < D; i++) touched += d.ptr<uint32_t>(out)[(size_t)row * D + i] != sentinel;
            }
            char nm[128], det[160];
            snprintf(nm, sizeof nm, "%s: %d pos x top%d, 2 passes", via, n, topk);
            snprintf(det, sizeof det, "%d of %d rows differ from the direct kernels; %d foreign values written; %zu jobs (%d of 3+ cols), max %d cols",
                     bad, n * topk, touched, jobs_seen.size(), bigjobs, maxcols);
            report(nm, bad == 0 && touched == 0, det);
        }
        {
            // misses the host never resolved (slot -1 from the GPU lookup: the layers a failed forward's drain runs): pass 1
            // must write nothing. Grouped by slot they were one job of 48 columns, past a job's 16, whose writes went far
            // outside the tables and the output (into the expert pool, in the engine).
            const int n = 8, topk = 6;
            Buf w = d.buf(8 * KT * 4), hit = d.buf(8 * KT * 4), slot = d.buf(8 * KT * 4), xn = d.buf((size_t)8 * D * 4),
                out = d.buf((size_t)8 * KT * D * 4);
            for (int i = 0; i < 8 * KT; i++) d.ptr<float>(w)[i] = 0.1f, d.ptr<int>(hit)[i] = 0, d.ptr<int>(slot)[i] = -1;
            for (size_t i = 0; i < (size_t)8 * D; i++) d.ptr<float>(xn)[i] = 0.5f;
            const uint32_t sentinel = 0x7fc12345u;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) d.ptr<uint32_t>(out)[i] = sentinel;
            d.run([&](id<MTLComputeCommandEncoder> e) {
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 1);
            });
            int touched = 0;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) touched += d.ptr<uint32_t>(out)[i] != sentinel;
            report("routed_encode: 8 pos x top6 unresolved misses (slot -1), pass 1", touched == 0,
                   std::to_string(touched) + " values written (none expected)");
        }
        printf("\n%s: %d failed\n", g_fail ? "FAIL" : "OK", g_fail);
        return g_fail ? 1 : 0;
    }
}
