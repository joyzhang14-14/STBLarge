// The speculative protocol the engine runs around the DSpark drafter: what a verify forward receives, the accept rule, what
// is rolled back, and run.py's --conf auto rule (stbl_draft_auto: dynamic verification) as core/spec.cu draft() runs it.
// Plain C++ (no Metal): the engine module calls it, the tests drive it with stand-ins.
//
// Upstream sources: stbl/core/spec.cu (the rule round), core/drafter.h (DraftRule, DraftCalib), core/draft_cal.h (DraftCal,
// STBL_DRAFT_CAL, off by default for DeepSeek-V4.1), core/engine_api.cu (stbl_rollback's round end: rt_tok / rt_sec, ext_next),
// core/engine_rollback.cu, stbl/run.py and stbl/serve.py (the accept loop: k = first draft != the verify's token there).
#pragma once
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace stbl::mac::dspark {

constexpr int kMaxPos = 8;  // a forward's widest (the engine's kMaxPos): the token and at most 7 drafts (STBL_DRAFT_EXT)

// run.py's --conf auto: verify seconds ~ a + s * positions (VerifyCost.fit()), draft_s the draft's seconds (unused with
// STBL_CONF_DYN_VER=1, the default: the engine measures its own draft prices).
struct DraftRule {
    double a, s, draft_s;
};

// DSpark's calibration (core/drafter.h DraftCalib; the defaults are DeepSeek-V4.1's DSpark, fitted offline upstream).
struct DraftCalib {
    double acc_a = 1.15, acc_b = -0.1;              // STBL_CONF_MARGIN=0: P(right) = sigmoid(acc_a conf + acc_b)
    double mg_w[3] = {0.6607, -0.8429, 0.4208};     // default: sigmoid(mg_w0 conf + mg_w1 + mg_w2 margin)
    double mg_gate = 4.0;                           // the margin the first draft is priced at before the head runs
    int ext = 7;                                    // STBL_DRAFT_EXT's long block
    double ext_bias = -0.25;                        // logit added to drafts past the trained block
    double dc_b = 0.0065, dc_hm = 0.0035, dc_m = 0.0004;  // draft price priors (s): blocks, first step, later step
    double rt_tok = 3.2, rt_sec = 0.22;             // STBL_CONF_DYN_VER=2's rate prior
};

// The rule's switches with the CUDA engine's defaults for DeepSeek-V4.1 (core/engine.h / engine_load.cu): STBL_CONF_MARGIN=1,
// STBL_CONF_DYN_VER=1, STBL_DRAFT_FORGET=0, STBL_DRAFT_CAL=0, no leaf (only GLM-5.3 and Qwen4-exp make one).
struct RuleSwitches {
    bool margin = true;
    int dyn_ver = 1;  // 0: rule.draft_s as the draft price; 1: measured prices; 2: rate * seconds - tokens
};

// What the rule learns within a request (core/spec.cu rule_reset / rule_save): the draft prices and the round rate.
// stbl_reset puts them back to the priors; a saved state carries them (5 doubles, kRuleCore).
struct RuleState {
    double dc_b, dc_hm, dc_m, rt_tok, rt_sec;
    explicit RuleState(const DraftCalib &c = DraftCalib()) { reset(c); }
    void reset(const DraftCalib &c) { dc_b = c.dc_b, dc_hm = c.dc_hm, dc_m = c.dc_m, rt_tok = c.rt_tok, rt_sec = c.rt_sec; }
    void save(double *w) const { w[0] = dc_b, w[1] = dc_hm, w[2] = dc_m, w[3] = rt_tok, w[4] = rt_sec; }
    void load(const double *w) { dc_b = w[0], dc_hm = w[1], dc_m = w[2], rt_tok = w[3], rt_sec = w[4]; }
};

// One draft's outcome of a step: its id and margin (top 1 - top 2 of logits + bias).
struct StepResult {
    int id;
    double margin;
};

// The rule round of core/spec.cu draft() (rule != nullptr), for any drafter. conf(k): draft k's confidence logit from the
// features and the context of the token before it (callable before draft k's step: draft 0's context is the round's token,
// draft k's the id step k - 1 picked). step(k): draft k's head (k == 0: the output head of all n rows first), bias, argmax;
// returns its id and margin. seconds(): a clock. B: the drafter's trained block (drafts at k >= B get ext_bias).
// blocks_s: the seconds the blocks (and features) took, measured by the caller from the round's start.
// Returns nv, the drafts worth verifying; ids[0..nv) their ids, conf[0..k] the confidences up to the deciding draft (NaN after).
struct RuleRound {
    int nv = 0, steps = 0;
    double best = 0;
};
template <class ConfFn, class StepFn>
RuleRound run_rule(RuleState &st, const DraftCalib &cl, const RuleSwitches &sw, const DraftRule &rule, int n, int B, double blocks_s,
                   ConfFn conf_fn, StepFn step_fn, int *ids, float *conf, const std::function<double()> &now) {
    if (n < 1 || n > kMaxPos) throw std::runtime_error("dspark: bad draft block " + std::to_string(n));
    st.dc_b = 0.9 * st.dc_b + 0.1 * blocks_s;
    for (int k = 0; k < n; k++) ids[k] = -1, conf[k] = NAN;
    const bool mg = sw.margin;
    const double H = std::max(st.dc_hm - st.dc_m, 0.0), rate = st.rt_tok / st.rt_sec;
    auto score = [&](int nv, double tokens) {
        const double draft = sw.dyn_ver ? st.dc_b + (nv ? H + nv * st.dc_m : 0.0) : rule.draft_s;
        const double sec = draft + rule.a + rule.s * (nv + 1);
        return sw.dyn_ver == 2 ? rate * sec - tokens : sec / tokens;
    };
    auto p_right = [&](int k, float cf, double margin) {
        const double ext = k < B ? 0.0 : cl.ext_bias;
        return 1 / (1 + exp(-((mg ? cl.mg_w[0] * cf + cl.mg_w[1] + cl.mg_w[2] * margin : cl.acc_a * cf + cl.acc_b) + ext)));
    };
    RuleRound r;
    int id[kMaxPos];
    double mgn_k = 0;
    auto step = [&](int k) {
        const double t0 = now();
        r.steps++;
        const StepResult s = step_fn(k);
        id[k] = s.id, mgn_k = s.margin;
        double &avg = k == 0 ? st.dc_hm : st.dc_m;
        avg = 0.9 * avg + 0.1 * (now() - t0);
    };
    double acc = 1, tokens = 1, best = score(0, tokens);
    int nv = 0;
    for (int k = 0; k < n; k++) {
        conf[k] = conf_fn(k);
        if (mg && k == 0 && !(score(1, 1 + p_right(0, conf[0], cl.mg_gate)) < best)) break;  // not even then: no head at all
        if (mg) step(k);
        const double mgn = mg ? mgn_k : 0.0, p = p_right(k, conf[k], mgn);
        acc *= p;
        tokens += acc;
        const double v = score(k + 1, tokens);
        if (!(v < best)) break;
        best = v, nv = k + 1;
        if (!mg) step(k);
    }
    std::copy(id, id + nv, ids);
    r.nv = nv, r.best = best;
    return r;
}

// What a verify forward of the chain receives (DeepSeek-V4.1 has no leaf: stbl_draft_leaf always 0, stbl_rollback_path is
// stbl_rollback): rows [token, ids[0], ..., ids[nv - 1]] at positions pos .. pos + nv, one forward of nv + 1 <= kMaxPos rows,
// every row's greedy token (or the sampler's pick at that row's position) out.
struct VerifyChain {
    int n = 0;
    int tokens[kMaxPos];
};
inline VerifyChain verify_chain(int token, const int *ids, int nv) {
    if (nv < 0 || nv + 1 > kMaxPos) throw std::runtime_error("dspark: " + std::to_string(nv) + " drafts do not fit a forward");
    VerifyChain c;
    c.n = nv + 1, c.tokens[0] = token;
    for (int k = 0; k < nv; k++) c.tokens[k + 1] = ids[k];
    return c;
}

// The accept rule (run.py / serve.py): picks[q] is the token the main model gives after row q (greedy: its argmax; sampled:
// the sampler's Gumbel-max pick at absolute position pos + q + 1, whose noise depends on the position alone, so a draft is
// accepted exactly when it is the token one-at-a-time sampling gives). k = the first draft that differs (nv: none);
// keep = k + 1 positions of the forward stay; the emitted tokens are picks[0..k]; picks[k] is the next round's token.
struct Accept {
    int k = 0, keep = 1;
    int emitted[kMaxPos];
    int n_emitted = 0;
    int next_token = -1;
};
inline Accept accept(const int *ids, int nv, const int *picks) {
    Accept a;
    while (a.k < nv && ids[a.k] == picks[a.k]) a.k++;
    a.keep = a.k + 1;
    for (int q = 0; q <= a.k; q++) a.emitted[q] = picks[q];
    a.n_emitted = a.k + 1, a.next_token = picks[a.k];
    return a;
}

// stbl_rollback's round end (core/engine_api.cu): the rate's moving sums (a rule round only) and STBL_DRAFT_EXT's switch for
// the next round (its full block or more all kept). The KV / state rollback of the target to the first `keep` rows of the
// forward and the drafter's (positions >= pos0 + keep never enter its window) are the engine's and Drafter::rollback's.
struct RoundEnd {
    bool round_open = false;  // set when a rule round starts (draft_auto), cleared here
    double round_t0 = 0;
    int ext_nv = 0;           // the drafts the last rule round chose
    bool ext_next = false;
    uint64_t rounds = 0;
    void opened(double t0, int nv) { round_open = true, round_t0 = t0, ext_nv = nv; }
    void closed(RuleState &st, int keep, int block, double now_s) {
        if (round_open) {
            round_open = false, rounds++;
            st.rt_tok = 0.97 * st.rt_tok + keep;
            st.rt_sec = 0.97 * st.rt_sec + (now_s - round_t0);
        }
        ext_next = ext_nv >= block && keep > ext_nv;
        ext_nv = 0;
    }
};

inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace stbl::mac::dspark
