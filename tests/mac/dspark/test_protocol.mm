// The speculative protocol (stbl/mac/dspark/protocol.h) with a stand-in target: the tokens a speculative decode emits are
// those of step-by-step decoding, greedy and sampled (position-keyed Gumbel noise, as serve.py's Sampler), whatever the
// drafts and the rule's choices; the target's per-position state is rolled back to the accepted prefix. Then the same loop
// with the Metal drafter (synthetic weights) proposing the drafts.
#import <Foundation/Foundation.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <functional>
#include <vector>

#include "../../../stbl/mac/dspark/drafter.h"
#include "../../../stbl/mac/dspark/protocol.h"

using namespace stbl::mac::dspark;

static int g_fail = 0;
#define CHECK(cond, ...)                \
    do {                                \
        if (!(cond)) {                  \
            printf("FAIL %s: ", #cond); \
            printf(__VA_ARGS__);        \
            printf("\n");               \
            g_fail++;                   \
        }                               \
    } while (0)

static uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// A stand-in target with a KV-like cache: position p's state is a hash of its token and position p - 1's state (a forward
// writes it for each of its rows); its logits come from that state alone. A rollback must truncate the cache to the kept
// rows, or the next forward reads a wrong state and the tokens differ.
struct Target {
    int V = 64;
    std::vector<uint64_t> state;  // per position
    int batch_pos0 = 0, batch_n = 0;
    uint64_t forwards = 0, rows = 0;
    // the logits after position p (from its state)
    std::vector<double> logits(int p) const {
        std::vector<double> l(V);
        for (int v = 0; v < V; v++) l[v] = (double)(mix(state[p] * 1315423911ull + v) >> 11) / 9007199254740992.0 * 4.0;
        return l;
    }
    // one forward of n rows at pos = state.size(): writes their states, returns each row's logits
    std::vector<std::vector<double>> forward(const int *tok, int n) {
        const int p0 = (int)state.size();
        std::vector<std::vector<double>> out;
        for (int j = 0; j < n; j++) {
            const uint64_t prev = p0 + j ? state[p0 + j - 1] : 0x1234;
            state.push_back(mix(prev ^ (uint64_t)tok[j] * 0x100000001b3ull));
            out.push_back(logits(p0 + j));
        }
        batch_pos0 = p0, batch_n = n, forwards++, rows += n;
        return out;
    }
    void rollback(int keep) {
        if (keep < 1 || keep > batch_n) throw std::runtime_error("bad rollback");
        state.resize(batch_pos0 + keep), batch_n = keep;
    }
};

// The pick of a row: greedy argmax (ties to the lower id) or Gumbel-max at temperature T with noise from (seed, the absolute
// position of the token picked): sampling one position at a time and verifying a chain give the same token.
struct Picker {
    double T = 0;
    uint64_t seed = 1;
    int operator()(const std::vector<double> &l, int position) const {
        int best = 0;
        double bv = -1e300;
        for (int v = 0; v < (int)l.size(); v++) {
            double x = l[v];
            if (T > 0) {
                const double u = ((mix(seed * 0x9e37ull + (uint64_t)position * 131071ull + v) >> 11) + 0.5) / 9007199254740992.0;
                x = x / T - log(-log(u));
            }
            if (x > bv) bv = x, best = v;
        }
        return best;
    }
};

// step-by-step: the prompt, then one token a forward
static std::vector<int> sequential(const std::vector<int> &prompt, int gen, const Picker &pk) {
    Target t;
    auto l = t.forward(prompt.data(), (int)prompt.size());
    std::vector<int> out{pk(l.back(), (int)prompt.size())};
    while ((int)out.size() < gen) {
        const int tok = out.back();
        l = t.forward(&tok, 1);
        out.push_back(pk(l.back(), (int)t.state.size()));
    }
    return out;
}

// A host stand-in drafter: draft k is the target's own pick k + 1 positions ahead with probability acc (computed on a copy
// of the target), else a wrong token; its confidence leans on whether it is right.
struct HostDrafter {
    double acc;
    uint64_t salt;
    std::vector<int> drafts(const Target &t, int token, int n, const Picker &pk, std::vector<float> &conf, uint64_t round) const {
        Target c = t;
        std::vector<int> ids;
        int tok = token;
        bool right = true;
        conf.assign(n, 0.f);
        for (int k = 0; k < n; k++) {
            auto l = c.forward(&tok, 1);
            const int truth = pk(l.back(), (int)c.state.size());
            const bool ok = right && (mix(salt ^ round * 977 + k) >> 11) / 9007199254740992.0 < acc;
            const int d = ok ? truth : (truth + 1 + (int)(mix(round + k) % (c.V - 1))) % c.V;
            ids.push_back(d), conf[k] = ok ? 1.5f : -1.0f;
            right = ok;
            tok = d;
        }
        return ids;
    }
};

// The speculative loop: draft (the rule picks how many to verify), verify the chain, accept, roll back the target.
static std::vector<int> speculative(const std::vector<int> &prompt, int gen, const Picker &pk, const HostDrafter &hd, bool rule_on,
                                    int &rounds, double &per_round) {
    Target t;
    auto l = t.forward(prompt.data(), (int)prompt.size());
    std::vector<int> out{pk(l.back(), (int)prompt.size())};
    DraftCalib cal;
    RuleState st(cal);
    RuleSwitches sw;
    double clock = 0;
    auto now = [&] { return clock += 1e-4; };  // a stand-in clock: every call 0.1 ms later
    rounds = 0;
    while ((int)out.size() < gen) {
        const int pos = (int)t.state.size(), token = out.back();
        std::vector<float> c;
        std::vector<int> all = hd.drafts(t, token, 5, pk, c, rounds);
        int ids[kMaxPos];
        float conf[kMaxPos];
        int nv = 5;
        if (rule_on) {
            auto conf_fn = [&](int k) { return c[k]; };
            auto step_fn = [&](int k) { return StepResult{all[k], c[k] > 0 ? 6.0 : 0.5}; };
            const RuleRound r = run_rule(st, cal, sw, DraftRule{0.10, 0.025, 0.02}, 5, 5, 0.006, conf_fn, step_fn, ids, conf, now);
            nv = r.nv;
            for (int k = 0; k < nv; k++) CHECK(ids[k] == all[k], "rule round draft %d", k);
        } else {
            std::copy(all.begin(), all.end(), ids);
        }
        const VerifyChain vc = verify_chain(token, ids, nv);
        const auto rowsl = t.forward(vc.tokens, vc.n);
        int picks[kMaxPos];
        for (int q = 0; q < vc.n; q++) picks[q] = pk(rowsl[q], pos + q + 1);
        const Accept a = accept(ids, nv, picks);
        t.rollback(a.keep);
        for (int q = 0; q < a.n_emitted && (int)out.size() < gen; q++) out.push_back(a.emitted[q]);
        rounds++;
    }
    per_round = (double)(gen - 1) / rounds;
    return out;
}

static void host_protocol() {
    printf("== protocol with a stand-in target and drafter ==\n");
    const std::vector<int> prompt{3, 14, 15, 9, 26, 5};
    const int gen = 300;
    for (double T : {0.0, 0.7}) {
        Picker pk{T, 42};
        const std::vector<int> ref = sequential(prompt, gen, pk);
        for (double acc : {0.0, 0.5, 0.9, 1.0})
            for (bool rule : {false, true}) {
                int rounds;
                double tpr;
                const std::vector<int> got = speculative(prompt, gen, pk, HostDrafter{acc, 7}, rule, rounds, tpr);
                const bool same = got == ref;
                printf("  T %.1f, drafts right %3.0f %%, %s: %s, %d rounds, %.2f tokens a round\n", T, acc * 100, rule ? "rule  " : "all 5 ",
                       same ? "same tokens" : "DIFFERENT", rounds, tpr);
                CHECK(same, "speculative tokens differ (T %.1f acc %.1f rule %d)", T, acc, rule);
            }
    }
    {
        // a rollback that forgets to truncate the state is caught: the check above depends on it
        Target t;
        const int toks[3] = {1, 2, 3};
        t.forward(toks, 3);
        t.rollback(1);
        CHECK(t.state.size() == 1, "rollback");
    }
    {
        // the rule's corner cases: a hopeless first draft skips the head; free verification takes every draft
        DraftCalib cal;
        RuleState st(cal);
        RuleSwitches sw;
        int ids[kMaxPos];
        float conf[kMaxPos];
        int steps = 0;
        auto step = [&](int k) {
            steps++;
            return StepResult{100 + k, 10.0};
        };
        double clk = 0;
        auto now = [&] { return clk += 1e-4; };
        RuleRound r = run_rule(st, cal, sw, DraftRule{0.1, 0.5, 0}, 5, 5, 0.006, [](int) { return -8.f; }, step, ids, conf, now);
        CHECK(r.nv == 0 && steps == 0, "a hopeless round ran %d steps, nv %d", steps, r.nv);
        steps = 0;
        r = run_rule(st, cal, sw, DraftRule{0.1, 0.0, 0}, 5, 5, 0.006, [](int) { return 4.f; }, step, ids, conf, now);
        CHECK(r.nv == 5 && steps == 5 && ids[4] == 104, "free verification: nv %d steps %d", r.nv, steps);
        // the long block's drafts past the trained one get ext_bias
        r = run_rule(st, cal, sw, DraftRule{0.1, 0.0, 0}, 7, 5, 0.006, [](int) { return 4.f; }, step, ids, conf, now);
        CHECK(r.nv == 7, "long block nv %d", r.nv);
        printf("  rule corner cases checked (prices after: blocks %.4f s, head step %.5f s, step %.5f s)\n", st.dc_b, st.dc_hm, st.dc_m);
    }
}

// The engine's loop with the Metal drafter: features of each verify row from the stand-in target (a function of the row's
// position and token), draft_auto, verify, accept, rollback of target and drafter.
static void gpu_protocol() {
    printf("== protocol with the Metal drafter (synthetic weights) ==\n");
    auto d = Drafter::synthetic(3, 4096);
    const Config &c = d->config();
    const size_t TD = (size_t)c.T() * c.dim;
    auto feats = [&](int p, int tok, float *out) {
        for (size_t i = 0; i < TD; i++) out[i] = (float)((int)(mix((uint64_t)p * 1000003ull + tok * 7919ull + i) % 2001) - 1000) / 600.0f;
    };
    // the target's vocabulary is the drafter's, its next token a hash of its state (the drafts are mostly wrong: the plumbing
    // is what is tested; the host test above covers acceptance)
    struct BigTarget : Target {
        BigTarget() { V = 129280; }
    };
    for (double T : {0.0, 0.8}) {
        Picker pk{T, 5};
        auto pick_row = [&](const Target &t, int p) {
            // a sparse pick over the big vocabulary: the hash of the state, or with sampling the hash of state and position
            return (int)(mix(t.state[p] ^ (T > 0 ? mix((uint64_t)(p + 1) * 31 + pk.seed) : 0)) % 129280);
        };
        const std::vector<int> prompt{0, 100, 200, 300, 400, 500, 600, 700, 800, 900};
        const int gen = 40;
        // step by step
        std::vector<int> ref;
        {
            Target t;
            t.forward(prompt.data(), (int)prompt.size());
            ref.push_back(pick_row(t, (int)prompt.size() - 1));
            while ((int)ref.size() < gen) {
                const int tok = ref.back();
                t.forward(&tok, 1);
                ref.push_back(pick_row(t, (int)t.state.size() - 1));
            }
        }
        // speculative
        Target t;
        d->reset();
        t.forward(prompt.data(), (int)prompt.size());
        std::vector<float> mh(prompt.size() * TD);
        for (size_t p = 0; p < prompt.size(); p++) feats((int)p, prompt[p], mh.data() + p * TD);
        d->set_features(0, (int)prompt.size(), mh.data());
        std::vector<int> out{pick_row(t, (int)prompt.size() - 1)};
        int rounds = 0, drafted = 0, kept = 0;
        double us = 0;
        while ((int)out.size() < gen) {
            const int pos = (int)t.state.size(), token = out.back();
            int ids[kMaxPos];
            float conf[kMaxPos];
            const int nv = d->draft_auto(token, ids, conf, DraftRule{0.0, 0.0, 0.0});  // every draft verified
            us += d->timing().total_us;
            const VerifyChain vc = verify_chain(token, ids, nv);
            t.forward(vc.tokens, vc.n);
            std::vector<float> mv((size_t)vc.n * TD);
            for (int q = 0; q < vc.n; q++) feats(pos + q, vc.tokens[q], mv.data() + q * TD);
            d->set_features(pos, vc.n, mv.data());
            int picks[kMaxPos];
            for (int q = 0; q < vc.n; q++) picks[q] = pick_row(t, pos + q);
            const Accept a = accept(ids, nv, picks);
            t.rollback(a.keep);
            d->rollback(pos + a.keep);
            d->round_end(a.keep);
            CHECK(d->pos() == (int)t.state.size(), "drafter at %d, target at %zu", d->pos(), t.state.size());
            for (int q = 0; q < a.n_emitted && (int)out.size() < gen; q++) out.push_back(a.emitted[q]);
            rounds++, drafted += nv, kept += a.k;
        }
        const bool same = out == ref;
        printf("  T %.1f: %s, %d rounds, %d drafts verified, %d accepted, %.0f us a draft round\n", T, same ? "same tokens" : "DIFFERENT",
               rounds, drafted, kept, us / rounds);
        CHECK(same, "GPU-drafted speculative tokens differ (T %.1f)", T);
    }
}

int main() {
    @autoreleasepool {
        try {
            host_protocol();
            gpu_protocol();
        } catch (const std::exception &e) {
            printf("FAIL exception: %s\n", e.what());
            return 1;
        }
        printf(g_fail ? "test_protocol: %d FAILED\n" : "test_protocol: all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
