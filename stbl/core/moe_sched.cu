// split_engine.py: stbl/model.cu lines 2044-3035, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Stable top-k of s + bias (ties to the lower index), as the router and the guesses sort.
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}

// A position's routed experts in the router's rank order (RouterSpec::rank_rule): top_k's set and order, reordered for
// RankRule::kTorchSorted. Every routing whose rank order reaches a sum takes it (prefill, decode, waves, draft heads).
std::vector<int> route_topk(const RouterSpec &r, const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o = top_k(s, bias, n, k);
    if (r.rank_rule == RankRule::kTorchSorted) torch_topk_order(o.data(), s, bias.data(), k);
    return o;
}

// ---- MoE ------------------------------------------------------------------------------------------

// Each position's top k by s (+ bias), merged by rank: every position's best, then every second best, ...
std::vector<int> interleave_topk(const std::vector<float> &s, const std::vector<float> &bias, int n, int E, int k) {
    std::vector<std::vector<int>> g(n);
    for (int j = 0; j < n; j++) g[j] = top_k(s.data() + (size_t)j * E, bias, E, k);
    std::vector<int> out;
    for (int r = 0; r < k; r++)
        for (int j = 0; j < n; j++)
            if (std::find(out.begin(), out.end(), g[j][r]) == out.end()) out.push_back(g[j][r]);
    return out;
}

// The ranks a guess looks at without STBL_SPEC_RULE (spec_rank).
constexpr int kRankMax = 16;

// stbl_read_wait: a layer's wait for its expert reads longer than this is a stall (as the trace tools count W -> X).
constexpr uint64_t kStallNs = 50000;

// The router's scores from its logits in place (n values), by the model's rule (core/router.h).
void route_scores(const RouterSpec &r, float *s, int n, cudaStream_t st) {
    switch (r.fn) {
        case ScoreFn::kSqrtSoftplus: return stbl_sqrt_softplus(s, n, st);
        case ScoreFn::kSigmoid: return stbl_sigmoid(s, n, st);
        default: throw std::runtime_error("no kernel for the router's score function");
    }
}

// route_scores written to h (host-mapped pinned memory, read by the host after an event behind the launch).
void route_scores_to(const RouterSpec &r, float *h, const float *s, int n, cudaStream_t st) {
    switch (r.fn) {
        case ScoreFn::kSqrtSoftplus: return stbl_sqrt_softplus_to(h, s, n, st);
        case ScoreFn::kSigmoid: return stbl_sigmoid_to(h, s, n, st);
        default: throw std::runtime_error("no kernel for the router's score function");
    }
}

// The front half of the MoE: the routers, their scores to the host behind route_ev[il & 1], the recipe's shared FFN.
// res: the stream after layer il's attention, from which the recipe's look-ahead input (STBL_LENS) gives the next layer's
// router its input.
void moe_front(stbl_model *m, int il, const float *x, int n, const float *res = nullptr) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts;
    mark(m, T_ROUTER);
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    const bool lens = ahead && res && m->recipe->lookahead(m);
    const bool a1 = ahead && !lens;  // router2 with the others (STBL_LENS: after route_ev, on the lens)
    if (!res) m->lens_now[il & 1] = false;  // stbl_block_test (block_front sets it, outside its graph)
    // STBL_FUSE bit 2: router, router2, router3 are consecutive [kMaxPos][E] blocks (as in route_h): the routers' scores
    // in one route_scores_to and one copy to the host over the span from router to the last one's n rows (the rows past n
    // of the blocks before are scratch nobody reads)
    const int nr = 1 + a1 + ahead2;
    const bool rjoin = (m->fuse & 2) && !learned1 && !learned2 && (nr == 1 || a1) &&
                       m->router2 == m->router + (size_t)kMaxPos * E && m->router3 == m->router2 + (size_t)kMaxPos * E;
    const size_t rspan = (size_t)(nr - 1) * kMaxPos * E + (size_t)n * E;
    bool rm = false;  // STBL_GEMV_MERGE bit 1: the routers in one launch
    if ((m->gmerge & 1) && nr > 1) {
        float *ry[3];
        const void *rw[3];
        const int rr[3] = {E, E, E}, r0[3] = {0, 0, 0};
        int nm = 0;
        ry[nm] = m->router, rw[nm++] = l.gate16;
        if (a1) ry[nm] = m->router2, rw[nm++] = m->L[il + 1].gate16;
        if (ahead2) ry[nm] = m->router3, rw[nm++] = m->L[il + 2].gate16;
        rm = std::all_of(rw, rw + nm, [](const void *p) { return p != nullptr; }) &&
             stbl_gemv_multi(0, nm, ry, rw, nullptr, rr, r0, x, (size_t)c.dim, c.dim, n, m->st);
    }
    if (!rm) router_gemv(l, m->router, x, E, c.dim, n, m->st);
    if (!rjoin) route_scores(c.router, m->router, n * E, m->st);
    if (a1) {
        if (!rm) router_gemv(m->L[il + 1], m->router2, x, E, c.dim, n, m->st);
        if (!rjoin) route_scores(c.router, m->router2, n * E, m->st);
    }
    if (ahead2) {
        if (!rm) router_gemv(m->L[il + 2], m->router3, x, E, c.dim, n, m->st);
        if (!rjoin) route_scores(c.router, m->router3, n * E, m->st);
    }
    // with rjoin the scores go straight into route_h (pinned, device-accessible): no copy node (its ~7 us seam on each side)
    if (rjoin) route_scores_to(c.router, m->route_h, m->router, (int)rspan, m->st);
    if (learned1 || learned2) stbl_rms_norm(m->pr_xs, x, m->pr_one, n, c.dim, 1e-6f, m->st);
    if (learned1) learned_queue(m, m->pr[1], il + 1, n);
    if (learned2) learned_queue(m, m->pr[2], il + 2, n);
    // the router scores come back behind route_ev; the shared expert queued after it runs while the host routes
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    if (!rjoin) {
        CK(cudaMemcpyAsync(rh, m->router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (a1) CK(cudaMemcpyAsync(rh + RS, m->router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (ahead2) CK(cudaMemcpyAsync(rh + 2 * RS, m->router3, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(m->capturing ? cudaEventRecordWithFlags(m->route_ev[il & 1], m->st, cudaEventRecordExternal)
                    : cudaEventRecord(m->route_ev[il & 1], m->st));
    if (lens) {
        const float *lx = m->recipe->lookahead_input(m, il, res, n);
        router_gemv(m->L[il + 1], m->router2, lx, E, c.dim, n, m->st);
        route_scores_to(c.router, m->lens_h[il & 1], m->router2, n * E, m->st);
        CK(m->capturing ? cudaEventRecordWithFlags(m->route2_ev[il & 1], m->st, cudaEventRecordExternal)
                        : cudaEventRecord(m->route2_ev[il & 1], m->st));
    }
    mark(m, T_SHARED);
    m->recipe->shared_ffn(m, il, x, n);
}

// STBL_SPEC (defined after engram()).
void spec_guess(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                const std::vector<int> &routed_all, const std::vector<char> &missing, const float *wk);
void spec_after(stbl_model *m, int il, int n, const float *out);
void spec_record(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order);
void spec_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order,
                 const std::vector<int> &routed_all, const std::vector<char> &missing, const float *wk);
std::vector<int> spec_rank(const stbl_model *m, int t, int n);

// The back half: routing on the host, the routed experts (reading the missing ones), the sum into out.
// STBL_WAVE: in layer il's stall once the guess is in. The positions before the first one with a missing expert have their
// exact stream, so (checked in moe(il + 1): wave_eq) their exact layer il + 1 FFN input; layer il + 1's cached experts the
// guess routes them to are computed now on sp_st into wave_eo, each column as moe() would (input row, routing weight). Their
// cache slots stay pinned (take_slot skips them) until moe(il + 1) has waited for wave_ev.
void wave_unpin(stbl_model *m) {
    std::lock_guard<std::mutex> lk(m->pf_mu);
    m->wave_pin.clear();
}

void wave_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order, const std::vector<int> &routed_all,
                 const std::vector<char> &missing) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, t = il + 1;
    Layer &l = m->L[t];
    if (m->wave_layer >= 0) CK(cudaEventSynchronize(m->wave_ev));
    m->wave_layer = -1, m->wave_cols.clear();
    wave_unpin(m);
    int P = 0;
    for (; P < n; P++) {
        bool blk = false;
        for (int e : order[P]) blk = blk || missing[std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin()];
        if (blk) break;
    }
    if (!P) {
        m->wave_st[4]++;
        return;
    }
    std::vector<int> es;
    std::vector<std::vector<std::pair<int, float>>> by(E);
    std::vector<const uint8_t *> ptr(E, nullptr);
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        for (int j = 0; j < P; j++) {
            const float *s = m->sp_rh + (size_t)j * E;
            const std::vector<int> o = route_topk(c.router, s, l.bias_h, E, K);
            const float sum = route_sum(c.router, s, o.data(), K);
            for (int e : o) {
                const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
                auto it = m->ec.where.find(key);
                if (it == m->ec.where.end()) continue;
                if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end() && jb->second->state.load() < 2) continue;
                const float wt = route_weight(c.router, s[e], sum);
                if (by[e].empty()) {
                    es.push_back(e), m->wave_pin.push_back(key);
                    ptr[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                }
                by[e].emplace_back(j, wt);
            }
        }
    }
    if (es.empty()) return;
    const ExpertOp &xo = *l.xop;
    // as moe()'s run_set: two matrices, gate and up in matrix 0 (2 inter rows a pair in wave_g, act2 reads its halves);
    // kOnOutput: act gets no weights (moe()'s sum multiplies them onto the outputs it takes from wave_eo)
    const bool two = xo.matrices == 2, onout = xo.at == WeightAt::kOnOutput;
    const int NM = two ? 1 : 2;
    const size_t GI = (size_t)(two ? 2 : 1) * c.inter;
    const uint64_t up = l.xs.mat_at[1], down = l.xs.mat_at[xo.matrices - 1];
    const bool fq = (m->fuse & 2) && c.inter % 32 == 0;
    const int XW = c.xw;
    cudaStream_t main = m->st;
    m->st = m->sp_st;
    CK(cudaMemcpyAsync(m->wave_x, m->sp_xn, (size_t)P * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    xo.in_quant(m->wave_xq, m->recipe->expert_input(m, t, m->sp_xn, P), P * XW, m->st);
    int q = 0;
    for (size_t u0 = 0; u0 < es.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, es.size() - u0), q0 = q;
        std::vector<const void *> w(NM * ne), wd(ne);
        std::vector<int> nc(NM * ne);
        std::vector<const float *> x(NM * ne * 8), xd(ne * 8);
        std::vector<float *> y(NM * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        for (int g = 0; g < ne; g++) {
            const int e = es[u0 + g];
            w[g] = ptr[e], wd[g] = ptr[e] + down;
            if (!two) w[ne + g] = ptr[e] + up;
            int col = 0;
            for (auto [j, wt] : by[e]) {
                ws.push_back(wt);
                x[g * 8 + col] = m->wave_xq + (size_t)j * XW;
                y[g * 8 + col] = m->wave_g + (size_t)q * GI;
                if (!two) x[(ne + g) * 8 + col] = m->wave_xq + (size_t)j * XW, y[(ne + g) * 8 + col] = m->wave_u + (size_t)q * c.inter;
                xd[g * 8 + col] = m->wave_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->wave_eo + (size_t)q * XW;
                m->wave_cols.emplace_back(j, e, wt);
                col++, q++;
            }
            nc[g] = col;
            if (!two) nc[ne + g] = col;
        }
        xo.gemv(m, w, nc.data(), x.data(), y.data(), NM * ne, (int)GI, XW);
        for (int a = q0; a < q; a += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - a);
            float *mid = m->wave_mid + (size_t)a * c.inter;
            const float *wq = onout ? nullptr : ws.data() + (a - q0);
            if (two) xo.act2(mid, m->wave_g + (size_t)a * GI, wq, cnt, c.swiglu_limit, c.inter, fq, m->st);
            else xo.act(mid, m->wave_g + (size_t)a * c.inter, m->wave_u + (size_t)a * c.inter, wq, cnt, c.swiglu_limit, c.inter, fq, m->st);
        }
        if (!fq) xo.mid_quant(m->wave_mid + (size_t)q0 * c.inter, (q - q0) * c.inter, m->st);
        xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, XW, c.inter);
    }
    CK(cudaEventRecord(m->wave_ev, m->st));
    m->st = main;
    m->wave_layer = t, m->wave_rows = P;
    m->wave_st[0]++, m->wave_st[1] += q, m->wave_st[7] += es.size();
}

// kOnOutput's routing weights [n][K] on the host (ExpertOp::sum's w), from the scores sc [n][E], the routed order and each
// position's sum of its top-k scores; empty for weights in the act.
std::vector<float> onout_weights(const stbl_model *m, int il, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                                 const std::vector<float> &sum) {
    std::vector<float> wk;
    if (m->L[il].xop->at != WeightAt::kOnOutput) return wk;
    const int E = m->c.experts;
    for (size_t j = 0; j < order.size(); j++)
        for (int e : order[j]) wk.push_back(route_weight(m->c.router, sc[j * E + e], sum[j]));
    return wk;
}

// The routed experts' sum by ExpertOp::sum_order: kRecipe, its sum (eo) or pf_sum (eo16, the layer-wise prefill's BF16
// outputs); kTorchTopk, the core's: each position's terms in topk_hand_order, stbl_moe_sum_wx with the op's lanes and flags.
void op_sum(const ExpertOp &xo, float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *ids,
            int n, int K, int dim, cudaStream_t st) {
    if (xo.sum_order == SumOrder::kRecipe) {
        if (eo16) return xo.pf_sum(out, eo16, shared, w, ids, n, K, dim, st);
        return xo.sum(out, eo, shared, w, ids, n, K, dim, st);
    }
    std::vector<float> ws((size_t)n * K);
    std::vector<int> rk((size_t)n * K);
    for (int j = 0; j < n; j++) {
        int *r = rk.data() + (size_t)j * K;
        topk_hand_order(ids + (size_t)j * K, K, r);
        for (int t = 0; t < K; t++) ws[(size_t)j * K + t] = w[(size_t)j * K + r[t]];
    }
    stbl_moe_sum_wx(out, eo16 ? nullptr : eo, eo16, shared, ws.data(), rk.data(), n, K, dim, xo.sum_lanes, xo.sum_flags, st);
}

// Layer il's FFN output out [n][dim]: its routed experts' outputs moe_eo [n][K][xw] summed with the shared FFN's moe_out
// (op_sum; w: kOnOutput's routing weights, ids: sum_ids' experts, both host [n][K] or null), or for LatentMoE summed at
// their width into moe_lat and taken to out by the recipe's expert_combine (up-projection, shared FFN, norm).
void moe_sum(stbl_model *m, int il, float *out, const float *w, const int *ids, int n) {
    const Cfg &c = m->c;
    const ExpertOp &xo = *m->L[il].xop;
    if (c.xw == c.dim) return op_sum(xo, out, m->moe_eo, nullptr, m->moe_out, w, ids, n, c.topk, c.xw, m->st);
    op_sum(xo, m->moe_lat, m->moe_eo, nullptr, nullptr, w, ids, n, c.topk, c.xw, m->st);
    m->recipe->expert_combine(m, il, m->moe_lat, m->moe_out, out, n);
}

void moe(stbl_model *m, int il, const float *x, float *out, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts, K = c.topk;
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    CK(cudaEventSynchronize(m->route_ev[il & 1]));
    m->ds_tick++;  // STBL_DIRECT_SLOT: the kernels of the calls before have run
    const bool wv = m->wave_layer == il;  // STBL_WAVE: compare the stall's rows with this layer's input while the host routes
    if (wv) {
        stbl_rows_eq(m->wave_eq, m->wave_x, x, m->wave_rows, c.dim, m->sp_st);
        CK(cudaEventRecord(m->wave_ev, m->sp_st));
    } else if (m->wave_layer >= 0) {
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
    }
    if (m->nur_n) {  // the experts the layers before routed are no longer read (STBL_NURSERY)
        m->nur_tick++;
        m->nur_free.insert(m->nur_free.end(), m->nur_hold.begin(), m->nur_hold.end());
        m->nur_hold.clear();
        nur_service(m, nullptr);
        std::lock_guard<std::mutex> lk(m->pf_mu);
        m->nur_free.insert(m->nur_free.end(), m->nur_freed.begin(), m->nur_freed.end());
        m->nur_freed.clear();
    }
    const std::vector<float> sc(rh, rh + (size_t)n * E);
    trace_ev(m, 'R', il, n);
    std::vector<float> s3 = ahead2 ? std::vector<float>(rh + 2 * RS, rh + 2 * RS + (size_t)n * E) : std::vector<float>();
    const std::vector<float> zero(E, 0.f);
    if (learned2) learned_scores(m, m->pr[2], il + 2, n, s3);
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f);
    std::vector<int> routed_all;  // distinct experts of all positions, by position then rank
    for (int j = 0; j < n; j++) {
        order[j] = route_topk(c.router, sc.data() + (size_t)j * E, l.bias_h, E, K);
        sum[j] = route_sum(c.router, sc.data() + (size_t)j * E, order[j].data(), K);
        for (int e : order[j])
            if (std::find(routed_all.begin(), routed_all.end(), e) == routed_all.end()) routed_all.push_back(e);
    }
    m->last_route = order[n - 1];
    if (!m->use_cnt.empty())  // cluster support: STBL_USAGE_FILE
        for (int e : routed_all) m->use_cnt[(size_t)il * E + e]++;
    if (m->spec) spec_record(m, il, n, sc, order);
    if (m->cost_ready && n > 1) {  // STBL_COSTLOG: uncached experts each position adds
        std::vector<int> seen;
        for (int j = 0; j < n; j++)
            for (int e : order[j]) {
                if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
                seen.push_back(e);
                if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) m->cost_act[j]++;
            }
    }
    auto routed = [&](int e) { return std::find(routed_all.begin(), routed_all.end(), e) != routed_all.end(); };
    // generic: experimental (STBL_DSGUESS, read by run.py through stbl_dsguess)
    if (m->dsguess > 0 && n > 1 && (int)m->dsg_pred.size() > il && !m->dsg_pred[il].empty()) {
        std::vector<int> g;
        for (int j = 0; j < std::min<int>(n, (int)m->dsg_pred[il].size()); j++)
            for (int e : m->dsg_pred[il][j])
                if (std::find(g.begin(), g.end(), e) == g.end()) g.push_back(e);
        const bool stale = m->pred_layer == il;
        uint64_t *d = &m->dsg[(size_t)il * 6];
        d[0] += g.size(), d[2] += routed_all.size();
        for (int e : g) d[1] += routed(e);
        if (stale) {
            d[3] += m->pred.size();
            for (int e : m->pred) d[4] += routed(e);
        }
        for (int e : routed_all)
            d[5] += std::find(g.begin(), g.end(), e) != g.end() ||
                    (stale && std::find(m->pred.begin(), m->pred.end(), e) != m->pred.end());
        m->dsg_pred[il].clear();
    }
    if (m->pred_layer == il && n == 1) {
        for (size_t i = 0; i < m->pred.size(); i++)
            if (m->pred_cold[i]) m->la[0]++, m->la[1] += routed(m->pred[i]);
        for (int i = 0; i < K; i++)
            if (!resident(m, (uint64_t)il << 32 | (uint32_t)order[0][i]))
                m->la[2]++, m->la[3] += std::find(m->pred.begin(), m->pred.end(), order[0][i]) != m->pred.end();
    }
    // STBL_LENS: the guess is made when first needed (its scores come behind route2_ev)
    bool pred_due = ahead && m->lens_now[il & 1];
    const float *s2h = pred_due ? m->lens_h[il & 1] : rh + RS;
    auto make_pred = [&] {  // the guesses of every position, interleaved by rank
        if (pred_due) CK(cudaEventSynchronize(m->route2_ev[il & 1]));
        pred_due = false;
        std::vector<float> s2(s2h, s2h + (size_t)n * E);
        if (learned1) learned_scores(m, m->pr[1], il + 1, n, s2);
        m->pred = learned1 && m->pf_thresh > 0 ? likely(m, il + 1, s2, n, E, K, m->pf_thresh)
                                               : interleave_topk(s2, learned1 ? zero : m->L[il + 1].bias_h, n, E, std::min(m->ahead, E));
        m->pred_cold.assign(m->pred.size(), 0);
        for (size_t i = 0; i < m->pred.size(); i++)
            m->pred_cold[i] = !resident(m, (uint64_t)(il + 1) << 32 | (uint32_t)m->pred[i]);
        m->pred_layer = il + 1;
    };
    if (ahead && !pred_due) make_pred();
    if (m->guess_log) {  // STBL_GUESS_LOG
        if (pred_due) make_pred();
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->guess_log);
        std::vector<uint8_t> cold(2 * E, 0);
        for (int d = 1; d <= 2; d++)
            for (int e = 0; e < E && il + d < c.layers; e++)
                cold[(d - 1) * E + e] = !resident(m, (uint64_t)(il + d) << 32 | (uint32_t)e);
        fwrite(cold.data(), 1, cold.size(), m->guess_log);
        const std::vector<float> z((size_t)n * E, 0.f);
        fwrite(ahead ? s2h : z.data(), 4, (size_t)n * E, m->guess_log);
        fwrite(ahead2 ? rh + 2 * RS : z.data(), 4, (size_t)n * E, m->guess_log);
    }
    if (m->dump_routes)
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_routes);
    if (m->dump_moe) {
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->dump_moe);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_moe);
        const std::vector<float> xh = to_host(m, x, n * c.dim);
        std::vector<uint16_t> xb(xh.size());
        for (size_t i = 0; i < xh.size(); i++) {
            uint32_t u;
            memcpy(&u, &xh[i], 4);
            xb[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        fwrite(xb.data(), 2, xb.size(), m->dump_moe);
    }
    if (m->spec_pf > 0)
        for (auto &kv : m->pf_jobs) {
            PfJob &jb = *kv.second;
            if (jb.layer != il || !jb.spec) continue;
            jb.spec = false;
            const int st = jb.state.load();
            m->sp_use[routed(jb.e) ? (st == 2 ? 0 : 1) : (st == 0 ? 3 : 2)]++;
        }
    uint32_t gl[4][6][4] = {};  // stbl_guess_stats: this layer's prefetches at its routing (added to gs at X, by stall)
    uint64_t gl_lead[4] = {};
    if (!m->pf_jobs.empty()) {
        const auto now = std::chrono::steady_clock::now();  // (pf_jobs and these fields: the host thread's own)
        for (auto &kv : m->pf_jobs) {
            PfJob &jb = *kv.second;
            if (jb.layer != il || jb.gseen || jb.bg || !jb.src) continue;
            jb.gseen = true;
            const int s = (jb.src & 3) ? (jb.src & 3) - 1 : 3, st = jb.state.load(), r = routed(jb.e);
            gl[s][jb.band][!r ? 3 : st == 2 ? 0 : st == 1 ? 1 : 2]++;
            if (r) gl_lead[s] += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now - jb.t_iss).count();
        }
    }
    int pa_ahead = 0;  // STBL_PF_ADAPT: white pieces in flight at this routing
    std::vector<std::pair<int, int>> pa_ahead_bk;  // STBL_PA_CAL fit 3: per guess, its bucket and white pieces in flight
    if (m->prefetch > 0) {  // this layer's unrouted guesses: cancel the ones not started; forget landed older ones
        std::unique_lock<std::mutex> plk(m->pf_mu, std::defer_lock);
        if (m->pf_abandon) {
            plk.lock();
            m->free_slots.insert(m->free_slots.end(), m->pf_free.begin(), m->pf_free.end());
            m->pf_free.clear();
        }
        if (m->pf_adapt)  // STBL_PF_ADAPT: this layer's guesses, each counted once, at its routing
            for (auto &kv : m->pf_jobs) {
                PfJob &jb = *kv.second;
                if (jb.layer != il || jb.seen || jb.bg || jb.bk < 0) continue;
                jb.seen = true;
                const int st = jb.state.load(), fly = m->pf_abandon ? jb.inflight : 0, go = jb.done.load() + fly;  // pieces started
                const bool r = routed(jb.e), w = !r && (st == 1 || st == 2);
                uint64_t *k = m->pa_cnt[jb.bk];
                if (r && st <= 2) k[st == 2 ? 1 : st == 1 ? 2 : 3]++;
                else if (w) k[4]++;
                const int use = r && st <= 2 ? go : 0, white = w ? go : 0, ahead = w && st == 1 ? fly : 0;
                k[5] += use, k[6] += white, k[7] += ahead;
                pa_ahead += ahead;
                const int ufly = r && st == 1 ? fly : 0;  // useful pieces still in flight
                m->pa_fly[jb.bk] += ufly;
                pa_note(m, jb.bk, 1, use - (m->pa_cal & 8 ? ufly : m->pa_cal & 4 ? 0.5 * ufly : 0), white,
                        (m->pa_cal & 3) == 3 ? 0 : ahead, 0);
                if ((m->pa_cal & 3) == 3 && ahead) pa_ahead_bk.emplace_back(jb.bk, ahead);
            }
        if (pa_ahead > 3)  // STBL_PA_CAL fit 3: the white pieces in flight above 3, shared out over the guesses
            for (auto [bk, a] : pa_ahead_bk) m->pa_dec[bk][3] += a * (pa_ahead - 3.0) / pa_ahead;
        // generic: experimental (STBL_PF_REFINE, with STBL_PREFETCH2)
        // STBL_PF_REFINE: the next layer's prefetches issued a layer earlier (STBL_PREFETCH2) that its guess made now
        // leaves out are dropped like a routed layer's unrouted ones
        std::vector<int> keep;
        if (pred_due && m->pf_refine) make_pred();
        const bool refine = m->pf_refine && ahead && m->pred_layer == il + 1;
        if (refine) {
            const bool all = (m->pr[1].rank > 0 && m->pf_thresh > 0) || (n > 1 && m->pf_verify <= 0);
            const int cap1 = all ? (int)m->pred.size() : n == 1 ? m->prefetch : m->pf_verify;
            keep.assign(m->pred.begin(), m->pred.begin() + std::min<int>(cap1, (int)m->pred.size()));
        }
        auto drop = [&](const PfJob &jb) {
            if (jb.layer == il) return !routed(jb.e);
            return refine && jb.layer == il + 1 && std::find(keep.begin(), keep.end(), jb.e) == keep.end();
        };
        for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
            PfJob &jb = *it->second;
            int state = 0;
            if (drop(jb)) pf_fate(m, jb, 2);  // its layer did not route it: wasted, with whatever of it is read
            if (m->pf_abandon && drop(jb) && (state = 1, jb.state.compare_exchange_strong(state, 6))) {
                // partly read: its other pieces are skipped; the slot is freed once the pieces being read have landed
                job_unmap(m, it->first, jb, jb.inflight == 0);
                m->pf_abandoned++;
                m->pf_refined += jb.layer != il;
                trace_ev(m, 'K', jb.layer, jb.e);
                it = m->pf_jobs.erase(it);
                continue;
            }
            state = 0;
            const bool keep = m->pf_keep && jb.layer == il;  // STBL_PF_KEEPQ: one not started stays queued
            if (drop(jb) && (keep ? (state = jb.state.load(), false) : jb.state.compare_exchange_strong(state, 3))) {
                job_unmap(m, it->first, jb, true);
                m->pf[3]++;
                m->pf_refined += jb.layer != il;
                it = m->pf_jobs.erase(it);
            } else if (jb.nur && jb.layer == il && !routed(jb.e) && state == 2) {  // landed unused: dropped, never copied
                m->nur_stat[4]++;
                trace_ev(m, 'd', jb.layer, jb.e);
                job_unmap(m, it->first, jb, true);
                it = m->pf_jobs.erase(it);
            } else if (m->pf_demote && !jb.nur && jb.layer == il && !routed(jb.e) && (state == 1 || state == 2)) {
                m->ec.lru.splice(m->ec.lru.end(), m->ec.lru, m->ec.where.find(it->first)->second.second);
                if (m->evs) evs_back(m, it->first, m->ec.where.find(it->first)->second.first);
                m->pf_demoted++;
                ++it;
            } else if (jb.layer < il && jb.state.load() == 2) {
                it = m->pf_jobs.erase(it);
            } else {
                ++it;
            }
        }
    }
    // the GPU has passed route_ev (the shared expert after it reads no slot), so evicted slots are no longer
    // read by earlier kernels.
    // Cached experts of this layer are touched first so that a miss cannot evict one of them.
    for (int e : routed_all) {
        auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) {
            m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
            if (m->evs) evs_front(m, it->first, it->second.first);
            m->ds_use[it->second.first] = m->ds_tick;
        } else if (auto nt = m->nur_where.find((uint64_t)il << 32 | (uint32_t)e); nt != m->nur_where.end()) m->nur[nt->second].tick = m->nur_tick;
    }
    if (m->ev_long > 0 && !m->ev_long_on && m->pos - m->ev_long_from >= m->ev_long) ev_long_set(m, true);
    if (m->ev_tail > 0) {  // decayed use counts, each use weighted exp((clock - ev_pos0) / ev_half)
        if ((ev_clock(m) - m->ev_pos0) / m->ev_half > 600) {
            const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (double &v : m->ev_freq) v *= f;
            m->ev_pos0 = ev_clock(m);
        }
        for (int e : routed_all) m->ev_freq[(size_t)il * E + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
        if (m->ev_soft > 0 && m->ev_soft_k > K) {  // STBL_HEAT_SOFT
            std::vector<std::pair<int, double>> soft;
            for (int j = 0; j < n; j++) {
                const std::vector<int> o = top_k(sc.data() + (size_t)j * E, l.bias_h, E, m->ev_soft_k);
                double v = 1;
                for (int i = K; i < m->ev_soft_k; i++) {
                    v *= m->ev_soft;
                    if (routed(o[i])) continue;
                    auto it = std::find_if(soft.begin(), soft.end(), [&](const std::pair<int, double> &q) { return q.first == o[i]; });
                    if (it == soft.end()) soft.emplace_back(o[i], v);
                    else it->second = std::max(it->second, v);
                }
            }
            const double w = exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (auto [e, v] : soft) m->ev_freq[(size_t)il * E + e] += v * w;
        }
    }
    std::vector<Piece> ps;
    const int U = (int)routed_all.size();
    std::vector<const uint8_t *> ew(U);
    std::vector<char> missing(U);
    std::vector<std::shared_ptr<PfJob>> pending(U);
    std::vector<size_t> pfrom(U + 1, 0);  // STBL_EXPERT_EARLY: expert u's demand pieces are ps[pfrom[u] .. pfrom[u + 1])
    const uint64_t miss0 = m->blk[0];  // stbl_guess_stats: this layer's misses
    std::vector<char> remote(m->cl ? U : 0, 0);  // cluster support: the worker computes this expert's pairs (core/cluster.h); sized only with a link
    bool any_remote = false;
    for (int u = 0; u < U; u++) {
        pfrom[u] = ps.size();
        if (m->cl && cl_owns(m, il, routed_all[u])) {
            remote[u] = 1, any_remote = true, ew[u] = nullptr;
            m->cl->uses++;
            continue;
        }
        missing[u] = expert(m, il, routed_all[u], ps, &ew[u], &pending[u], true) != 0;
    }
    // what the stall-time guess and the wave must leave out of this layer's partial sum: the experts read now, and the
    // worker's (their rows arrive at the end)
    std::vector<char> absent_cl;
    if (any_remote) {
        absent_cl = missing;
        for (int u = 0; u < U; u++) absent_cl[u] = absent_cl[u] || remote[u];
    }
    const std::vector<char> &absent = any_remote ? absent_cl : missing;
    const uint64_t gl_miss = m->blk[0] - miss0;
    pfrom[U] = ps.size();
    const ExpertOp &xo = *l.xop;  // the routed experts' arithmetic
    const int XW = c.xw;          // their width
    if (!m->recipe->expert_input_ready(m, il)) xo.in_quant(m->moe_xq, m->recipe->expert_input(m, il, x, n), n * XW, m->st);
    if (any_remote) {  // cluster support: the worker's pairs, in (expert, position, rank) order
        std::vector<ClPair> cp;
        for (int u = 0; u < U; u++) {
            if (!remote[u]) continue;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++)
                    if (order[j][i] == routed_all[u])
                        cp.push_back(ClPair{(uint16_t)j, (uint16_t)i, (uint32_t)routed_all[u],
                                            route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j])});
        }
        cl_stage(m, il, n, std::move(cp));
    }
    // matrices 2: gate and up in matrix 0 (2 inter rows), down in matrix 1; kOnOutput: the weights go to sum, not act
    const bool two = xo.matrices == 2, onout = xo.at == WeightAt::kOnOutput;
    const uint64_t up = l.xs.mat_at[1], down = l.xs.mat_at[xo.matrices - 1];
    // the experts with missing == want, each taking its (position j, rank i) pairs as columns: gate and up
    // of up to kMxBatch / 2 experts per launch, then SwiGLU and quantization of their pairs, then down;
    // pair (j, i) lands in moe_eo[j][i] and the outputs are added in top-k order at the end, so the
    // grouping does not change the sums (each column is computed as a one-position call would)
    // phase 1: gate + up, SwiGLU and its quantization; 2: down. qb (STBL_EXPERT_EARLY): expert u's pairs at qb[u] (fixed, so that
    // its SwiGLU outputs wait for its down launch untouched), else from 0 in each launch
    std::vector<char> wskip((size_t)n * K, 0), wdone(U, 0);  // STBL_WAVE: pairs taken from the stall; experts with none left
    // two: gate and up are one matrix per expert (rows 2 inter, into moe_g at GI floats a pair), act2 reads its halves
    const int NM = two ? 1 : 2;                           // gate / up matrices per expert
    const size_t GI = (size_t)(two ? 2 : 1) * c.inter;   // their output floats per pair in moe_g
    const bool fq = (m->fuse & 2) && c.inter % 32 == 0;  // STBL_FUSE bit 2: SwiGLU and its quantization in one
    auto act = [&](float *mid, size_t q0, const float *wq, int cnt) {  // cnt pairs from pair q0, their weights wq
        if (two) xo.act2(mid, m->moe_g + q0 * GI, onout ? nullptr : wq, cnt, c.swiglu_limit, c.inter, fq, m->st);
        else xo.act(mid, m->moe_g + q0 * c.inter, m->moe_u + q0 * c.inter, onout ? nullptr : wq, cnt, c.swiglu_limit, c.inter, fq, m->st);
    };
    auto run_set = [&](const std::vector<int> &us, int phase = 3, const std::vector<int> *qb = nullptr) {
        for (size_t u0 = 0; u0 < us.size(); u0 += kMxBatch / 2) {
            const int ne = (int)std::min<size_t>(kMxBatch / 2, us.size() - u0);
            std::vector<const void *> w(NM * ne), wd(ne);
            std::vector<int> nc(NM * ne);
            std::vector<const float *> x(NM * ne * 8), xd(ne * 8);
            std::vector<float *> y(NM * ne * 8), yd(ne * 8);
            std::vector<float> ws;
            std::vector<std::pair<int, int>> seg;  // qb: each expert's first pair and its pairs
            int q = 0;
            for (int g = 0; g < ne; g++) {
                const int u = us[u0 + g];
                if (qb) q = (*qb)[u];
                seg.emplace_back(q, 0);
                const uint8_t *we = ew[u];
                w[g] = we, wd[g] = we + down;
                if (!two) w[ne + g] = we + up;
                int col = 0;
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < K; i++) {
                        if (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]) continue;
                        ws.push_back(route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j]));
                        x[g * 8 + col] = m->moe_xq + (size_t)j * XW;
                        y[g * 8 + col] = m->moe_g + (size_t)q * GI;
                        if (!two) x[(ne + g) * 8 + col] = m->moe_xq + (size_t)j * XW, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                        xd[g * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->moe_eo + ((size_t)j * K + i) * XW;
                        col++, q++;
                    }
                nc[g] = col;
                if (!two) nc[ne + g] = col;
                seg.back().second = col;
            }
            if (phase & 1) {
                xo.gemv(m, w, nc.data(), x.data(), y.data(), NM * ne, (int)GI, XW);
                if (!qb) {
                    for (int q0 = 0; q0 < q; q0 += kMxBatch) act(m->moe_mid + (size_t)q0 * c.inter, q0, ws.data() + q0, std::min<int>(kMxBatch, q - q0));
                    if (!fq) xo.mid_quant(m->moe_mid, q * c.inter, m->st);
                } else {
                    for (size_t g = 0, wi = 0; g < seg.size(); wi += seg[g++].second) {  // each expert's pairs (at most 8 <= kMxBatch)
                        const auto [q0, cnt] = seg[g];
                        float *mid = m->moe_mid + (size_t)q0 * c.inter;
                        act(mid, q0, ws.data() + wi, cnt);
                        if (!fq) xo.mid_quant(mid, cnt * c.inter, m->st);
                    }
                }
            }
            if (phase & 2) xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, XW, c.inter);
        }
    };
    std::vector<char> launched(U, 0);  // STBL_EXPERT_EARLY: missing experts' phases queued (bit 1 gate / up, bit 2 down)
    const int xe = m->ur && xo.early_ok ? m->expert_early : 0;
    std::vector<int> qb(U, 0);  // STBL_EXPERT_EARLY: each missing expert's first (position, rank) pair
    for (int u = 0, q = 0; u < U; u++) {
        qb[u] = q;
        if (!missing[u]) continue;
        for (int j = 0; j < n; j++) q += (int)std::count(order[j].begin(), order[j].end(), routed_all[u]);
    }
    auto run_experts = [&](bool want) {
        if (want && xe) {  // the rest of the missing experts, at their fixed pairs
            std::vector<int> both, dn;
            for (int u = 0; u < U; u++)
                if (missing[u] && launched[u] != 3) (launched[u] & 1 ? dn : both).push_back(u);
            run_set(dn, 2, &qb);
            run_set(both, 3, &qb);
            return;
        }
        std::vector<int> us;
        for (int u = 0; u < U; u++)
            if ((bool)missing[u] == want && !wdone[u] && !(any_remote && remote[u])) us.push_back(u);
        run_set(us);
    };
    std::unique_ptr<std::atomic<int>[]> eleft(xe ? new std::atomic<int>[2 * U] : nullptr);  // pieces, gate / up pieces not landed
    std::vector<std::atomic<int> *> per, per3;
    if (xe) {
        per.resize(ps.size()), per3.resize(ps.size(), nullptr);
        for (int u = 0; u < U; u++) {
            eleft[u] = (int)(pfrom[u + 1] - pfrom[u]);
            eleft[U + u] = 0;
            for (size_t i = pfrom[u]; i < pfrom[u + 1]; i++) {
                per[i] = &eleft[u];
                if (ps[i].mat < xo.matrices - 1) per3[i] = &eleft[U + u], eleft[U + u]++;
            }
        }
    }
    auto launch_ready = [&] {  // STBL_EXPERT_EARLY: the missing experts (=2: their gate / up, then down) whose pieces have landed
        if (!xe) return;
        for (int u = 0; u < U; u++) {
            if (!missing[u] || launched[u] == 3) continue;
            const PfJob *jb = pending[u].get();
            const bool all = jb ? jb->state.load() == 2 : eleft[u].load() == 0;
            if (xe == 1) {
                if (!all) continue;
                launched[u] = 3;
                trace_ev(m, 'O', il, routed_all[u]);
                run_set(std::vector<int>{u}, 3, &qb);
                continue;
            }
            if (!(launched[u] & 1)) {
                int gu = 0;
                if (jb)
                    for (const Piece &pc : jb->ps) gu += pc.mat < xo.matrices - 1;
                if (!(all || (jb ? jb->state.load() == 1 && jb->gu_done.load() >= gu : eleft[U + u].load() == 0))) continue;
                launched[u] |= 1;
                trace_ev(m, 'O', il, routed_all[u]);
                m->land_gu += !all;  // (stbl_pf_disposition) gate / up before the expert's last piece landed
                run_set(std::vector<int>{u}, 1, &qb);
            }
            if (all && !(launched[u] & 2)) {
                launched[u] |= 2;
                m->land_down++;  // (stbl_pf_disposition)
                run_set(std::vector<int>{u}, 2, &qb);
            }
        }
    };
    if (wv) {  // STBL_WAVE: the pairs whose input row and routing weight match take the stall's outputs
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
        std::vector<int> d, s;
        for (size_t p = 0; p < m->wave_cols.size(); p++) {
            const auto [j, e, wt] = m->wave_cols[p];
            const int i = (int)(std::find(order[j].begin(), order[j].end(), e) - order[j].begin());
            const int u = (int)(std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin());
            if (i == K || missing[u]) continue;
            const float w = route_weight(c.router, sc[(size_t)j * E + e], sum[j]);
            if (!m->wave_eq[j]) {
                m->wave_st[3]++;
                continue;
            }
            if (w != wt) {
                m->wave_st[5]++;
                continue;
            }
            wskip[(size_t)j * K + i] = 1, d.push_back(j * K + i), s.push_back((int)p);
        }
        m->wave_st[2] += d.size();
        for (int u = 0; u < U; u++) {
            if (missing[u]) continue;
            bool all = true;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) all = all && (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]);
            wdone[u] = all, m->wave_st[6] += all;
        }
        if (!d.empty()) {
            CK(cudaStreamWaitEvent(m->st, m->wave_ev));
            // stbl_rows_copy takes at most 64 rows a launch (n x topk pairs can be more: Hy4-flash's 8 x 16); distinct rows
            for (size_t r0 = 0; r0 < d.size(); r0 += 64)
                stbl_rows_copy(m->moe_eo, m->wave_eo, d.data() + r0, s.data() + r0, (int)std::min<size_t>(64, d.size() - r0), XW, m->st);
        }
    }
    mark(m, T_EXPERT);
    run_experts(false);
    const std::vector<float> wsp = onout ? onout_weights(m, il, sc, order, sum) : std::vector<float>();  // the guesses' sums
    if (m->spec && il + 1 < c.layers) {
        if (pred_due) make_pred();
        spec_guess(m, il, n, sc, order, routed_all, absent, onout ? wsp.data() : nullptr);
    }
    if (any_remote) cl_pump(m, false);
    auto read_ms = [&] {  // STBL_SPEC_WAIT: the reads this layer waits for at the drive's speed D (core/calib.cu)
        size_t pcs = ps.size();
        for (auto &jb : pending)
            if (jb) pcs += jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load());
        return (double)pcs * l.xs.piece_read / m->disk_bpms;
    };
    const int nmiss = (int)std::count(missing.begin(), missing.end(), 1);
    const int gate = il + 1 >= c.layers ? 0 : !nmiss ? 1 : nmiss < m->spec_min ? 2 : m->spec_wait > 0 && read_ms() < m->spec_wait ? 3 : 4;
    const bool spf = m->spec_pf > 0 && !m->spec && m->ur && gate == 4;
    // under pf_mu; cls / bk: STBL_PF_ADAPT's guess source and rank bucket (bk < 0: the place in guess / positions)
    // STBL_PF_COLDCAP: count counts the prefetches issued (uncached and admitted), not the guess's first entries
    auto issue = [&](int layer, const std::vector<int> &guess, int count, int cls = 0, int bk = -1) {
        for (int i = 0, got = 0; i < (int)guess.size() && (m->pf_coldcap ? got < count : i < count); i++) {
            const uint64_t key = (uint64_t)layer << 32 | (uint32_t)guess[i];
            if (resident(m, key)) continue;
            const int rk = bk >= 0 ? bk : i / std::max(n, 1), band = rk < 4 ? rk : rk < 6 ? 4 : 5;
            const int kb = (cls * 6 + band) * 2 + (n > 1);
            if (m->pf_adapt && !pa_admit(m, kb)) continue;
            auto jb = std::make_shared<PfJob>();
            jb->layer = layer, jb->e = guess[i];
            if (m->pf_adapt) jb->bk = (int8_t)kb, m->pa_cnt[kb][0]++, m->pa_evicted.erase(key), m->pa_by = kb;
            jb->src = (uint8_t)(1 << cls), jb->band = (int8_t)band, jb->t_iss = std::chrono::steady_clock::now();  // stbl_guess_stats
            jb->urgent = i < m->pf_defer_from;  // STBL_PF_DEFER_FROM: the likeliest land at once
            const int ns = m->nur_n && m->nur_pf && nur_fits(m, layer, jb->e) ? nur_take(m) : -1;
            if (ns >= 0) {  // STBL_NURSERY
                jb->nur = true, jb->slot = ns;
                NurSlot &x = nur_assign(m, ns, layer, jb->e, 0);
                expert_pieces(m, layer, jb->e, x.base, jb->ps, m->pf_piece ? m->pf_piece : kPiece, &x);
                m->nur_stat[1]++;
            } else {
                if (m->nur_n && m->nur_pf) m->nur_stat[6]++;
                const int slot = take_slot(m);
                jb->slot = slot;
                expert_pieces(m, layer, jb->e, m->ec.mem + (uint64_t)slot * m->ec.slot_bytes, jb->ps, m->pf_piece ? m->pf_piece : kPiece);
                m->ec.lru.push_front(key);
                m->ec.where[key] = {slot, m->ec.lru.begin()};
                if (m->evs) evs_front(m, key, slot);
            }
            m->pa_by = -1;
            m->pf_jobs[key] = jb;
            if (m->ur) jb->seq = ++m->ur->qseq;
            for (int pc = 0; pc < (int)jb->ps.size(); pc++) m->pf_queue.emplace_back(jb, pc);
            m->pf[0]++, got++;
            trace_ev(m, 'P', layer, jb->e);
            if (jb->bk >= 0) trace_ev(m, 'q', layer, jb->bk);
        }
    };
    auto prefetch_next = [&] {
        if (pred_due) make_pred();
        if (m->prefetch > 0 && m->pred_layer == il + 1) {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            const bool thresh1 = m->pr[1].rank > 0 && m->pf_thresh > 0;
            const int cap1 = thresh1 || n > 1 && m->pf_verify <= 0 ? (int)m->pred.size()
                             : n == 1 ? m->prefetch : m->pf_verify;
            issue(il + 1, m->pred, cap1);
            if (ahead2 && m->prefetch2 > 0) {  // generic: experimental (STBL_PREFETCH2)
                const bool thresh2 = learned2 && m->pf_thresh > 0;
                const std::vector<int> o3 =
                    learned2 && m->pf_thresh > 0 ? likely(m, il + 2, s3, n, E, K, m->pf_thresh)
                              : interleave_topk(s3, learned2 ? zero : m->L[il + 2].bias_h, n, E, std::min(m->prefetch2, E));
                issue(il + 2, o3, thresh2 || n == 1 || m->pf_verify <= 0 ? (int)o3.size() : m->pf_verify, 2);
            }
            m->pf_cv.notify_all();
            if (m->ur) m->ur->cv.notify_all();
        }
    };
    mark(m, T_READ);
    trace_ev(m, 'W', il, 0);
    const auto tw = std::chrono::steady_clock::now();
    double pa_x = 0, pa_xp = 0;  // STBL_PF_ADAPT: pieces this layer waits for (demand, the rest of prefetches)
    if (m->pf_adapt) {
        pa_x = (double)ps.size();
        for (auto &jb : pending)
            if (jb) pa_xp += (double)(jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load()));
    }
    if (m->pf_defer) {  // the GPU is idle once the work queued so far is done, until the reads are in
        CK(cudaEventRecord(m->idle_ev, m->st));
        m->gpu_wait = 1;
        m->ur->cv.notify_all();
    }
    const bool early = m->ur && m->pf_early && !spf;
    bool sp_done = false;
    if (m->nur_n) CK(cudaEventRecord(m->nur_ev, m->st));  // the GPU is idle once it has passed
    auto svc = [&] {  // STBL_NURSERY: promotions while the host waits (not while the guess runs)
        if (m->nur_n) nur_service(m, !spf || sp_done ? m->nur_ev : nullptr);
    };
    auto wait_reads = [&](UrWait &w) {
        while (w.left.load()) {
            if (any_remote) cl_pump(m, false);
            launch_ready();
            svc();
            std::this_thread::yield();
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    };
    auto spec_issue = [&] {  // the guess's B most likely uncached experts of il + 1, ahead of the stale ones
        sp_done = true;
        if (float ms = 0; cudaEventElapsedTime(&ms, m->sp_t0, m->sp_t1) == cudaSuccess) m->sp_gpu_ms += ms, m->sp_gpu_n++;
        std::vector<int> g = spec_rank(m, il + 1, n);
        g.resize(std::min<size_t>(g.size(), m->spec_rule ? m->spec_cap : m->spec_pf));
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (!m->spec_stale)  // the stale-router guesses of il + 1 not started that this guess does not rank
            for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
                PfJob &jb = *it->second;
                int state = 0;
                if (jb.layer == il + 1 && !jb.spec && std::find(g.begin(), g.end(), jb.e) == g.end() &&
                    jb.state.compare_exchange_strong(state, 3)) {
                    job_unmap(m, it->first, jb, true);
                    m->pf[3]++, m->sp_use[4]++;
                    it = m->pf_jobs.erase(it);
                } else {
                    ++it;
                }
            }
        for (size_t gi = 0; gi < g.size(); gi++) {  // a stale-router prefetch of the same expert is adopted
            const int e = g[gi];
            const uint64_t key = (uint64_t)(il + 1) << 32 | (uint32_t)e;
            if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end()) {
                jb->second->spec = true;
                jb->second->src |= 2;  // stbl_guess_stats: the stall-time guess ranks it too
                continue;
            }
            if (resident(m, key)) continue;
            issue(il + 1, std::vector<int>{e}, 1, 1, (int)gi / std::max(n, 1));
            if (auto jt = m->pf_jobs.find(key); jt != m->pf_jobs.end()) jt->second->spec = true, m->sp_pf[2]++;  // not held back
        }
        m->pf_cv.notify_all();
        m->ur->cv.notify_all();
    };
    std::chrono::steady_clock::time_point q0;
    auto on_time = [&] {  // the guess's scores are in: its prefetches
        if (sp_done || cudaEventQuery(m->sp_t1) != cudaSuccess) return false;
        m->sp_pf[0]++, spec_issue(), trace_ev(m, 'G', il, 1);
        if (m->wave) wave_launch(m, il, n, order, routed_all, absent);
        m->sp_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        if (m->spec_wait_auto) m->spec_wait = std::max(0.5f, m->spec_wait - 0.025f);  // on time: a little lower
        return true;
    };
    if (spf) {  // the demand pieces first; the guess's prefetches as soon as its scores are in
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        q0 = std::chrono::steady_clock::now();
        spec_launch(m, il, n, order, routed_all, absent, onout ? wsp.data() : nullptr);
        trace_ev(m, 'S', il, (int)std::min<long>(32767, std::chrono::duration_cast<std::chrono::microseconds>(
                                                               std::chrono::steady_clock::now() - q0).count()));
        while (w.left.load()) {
            if (any_remote) cl_pump(m, false);
            if (!on_time()) {
                launch_ready();
                svc();
                std::this_thread::yield();
            }
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    } else if (early) {  // the demand pieces go first, the next layer's prefetches queue behind them
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        const uint64_t i0 = m->pf[0];
        prefetch_next();
        m->pf_early_n += m->pf[0] - i0;  // stbl_pf_disposition
        wait_reads(w);
    } else if (m->nur_n) {
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        wait_reads(w);
    } else {
        read_pieces(m, ps);  // the GPU runs the kernels queued above meanwhile
    }
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() <= 1)  // reading (STBL_PF_NOTAKE: or still queued)
            if (!(spf && m->spec_poll && on_time())) launch_ready(), svc(), std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    trace_ev(m, 'X', il, 0);
    if (m->pf_adapt && pa_x + pa_xp > 0)
        pa_fit(m, pa_x, pa_xp, pa_ahead, n > 1,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count());
    {  // stbl_read_wait
        const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tw).count();
        uint64_t *rw = &m->rwait[(size_t)il * 4];
        rw[0]++, rw[2] += ns;
        if (ns > kStallNs) rw[1]++, rw[3] += ns;
        const int sd = ns > kStallNs;  // stbl_guess_stats
        for (int s = 0; s < 4; s++) {
            m->gs_lead[sd][s] += gl_lead[s];
            for (int b = 0; b < 6; b++)
                for (int o = 0; o < 4; o++) m->gs[sd][s][b][o] += gl[s][b][o];
        }
        m->gs_miss[sd] += gl_miss;
    }
    if (m->spec_stats && m->spec_pf > 0 && !m->spec && m->ur) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        m->sp_gate[n > 1][gate]++, m->sp_gstall[n > 1][gate] += ms > 0.05, m->sp_gms[n > 1][gate] += ms;
    }
    m->gpu_wait = 0;
    const bool hold = spf && !sp_done && m->spec_hold && !m->spec_stale;  // STBL_SPEC_HOLD: the guess's prefetches only
    if (!early && (!spf || m->spec_stale || !sp_done) && !hold) prefetch_next();
    mark(m, T_EXPERT);
    run_experts(true);
    if (any_remote) cl_finish(m, il);  // cluster support: the worker's rows into moe_eo
    std::vector<float> wk;  // kOnOutput: the routing weights [n][K]
    std::vector<int> ids;   // sum_ids: the routed experts [n][K]
    for (int j = 0; j < n && (onout || xo.sum_ids); j++)
        for (int i = 0; i < K; i++) {
            if (onout) wk.push_back(route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j]));
            if (xo.sum_ids) ids.push_back(order[j][i]);
        }
    moe_sum(m, il, out, onout ? wk.data() : nullptr, xo.sum_ids ? ids.data() : nullptr, n);
    if (spf) {  // the next layer's front half reuses the guess's scratch buffers
        if (!sp_done) {
            if (m->spec_late) {
                CK(cudaEventSynchronize(m->sp_t1));
                m->sp_pf[1]++, spec_issue(), trace_ev(m, 'G', il, 0);
            } else {  // STBL_SPEC_LATE=0
                m->sp_drop++;
                if (hold) prefetch_next();
            }
            if (m->spec_wait_auto) m->spec_wait = std::min(12.f, m->spec_wait + 0.475f);  // late: higher (about 5% late)
        }
        CK(cudaStreamWaitEvent(m->st, m->sp_t1));
    }
    if (m->spec && il + 1 < c.layers) spec_after(m, il, n, out);
    if (pred_due) make_pred();  // a layer that issued only the stall-time guess's prefetches
    mark(m, T_HC);
}

// STBL_DS_NOWAIT: expert e of expert group g read in the background class, as a prefetch job (pf_mu held by the caller,
// who notifies the reader once its jobs are queued; take_slot skips the slots the current call's kernels read); false when it
// is cached already.
bool bg_read(stbl_model *m, int g, int e) {
    const uint64_t key = (uint64_t)g << 32 | (uint32_t)e;
    if (resident(m, key)) return false;
    auto jb = std::make_shared<PfJob>();
    jb->layer = g, jb->e = e, jb->bg = true;
    jb->slot = take_slot(m);
    expert_pieces(m, g, e, m->ec.mem + (uint64_t)jb->slot * m->ec.slot_bytes, jb->ps);
    m->ec.lru.push_front(key);
    m->ec.where[key] = {jb->slot, m->ec.lru.begin()};
    if (m->evs) evs_front(m, key, jb->slot);
    m->pf_jobs[key] = jb;
    if (m->ur) jb->seq = ++m->ur->qseq;
    for (int pc = 0; pc < (int)jb->ps.size(); pc++) m->pf_bg.emplace_back(jb, pc);
    return true;
}

// ExpertOp::sum_ids: the routed experts [n][K] in rank order (empty when the layer's op does not take them).
std::vector<int> sum_ids(const Layer &l, const std::vector<std::vector<int>> &order) {
    std::vector<int> ids;
    if (l.xop->sum_ids)
        for (const std::vector<int> &o : order) ids.insert(ids.end(), o.begin(), o.end());
    return ids;
}
