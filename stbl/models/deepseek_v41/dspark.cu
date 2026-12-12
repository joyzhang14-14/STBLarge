// split_engine.py: stbl/model.cu lines 3681-3882, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- DSpark draft head ------------------------------------------------------------------------------
// The official forward_spec (model.py DSparkBlock / DSparkAttention / forward_head). The draft only
// steers which tokens get verified, so it follows the official arithmetic without the bit-for-bit care
// of the main forward. Every main position p leaves main_x_p = main_norm(main_proj(mean-of-hc attention
// inputs of the target layers)); each draft layer keeps a 128-slot window of kv_norm(wkv(main_x_p)).
// The window is filled lazily (ds_flush) so that positions a rollback drops never enter it.

// Its shape (block, noise token, target layers, experts, top k, blocks, markov rank) comes from config.json (DsDraftCfg);
// the core runs its rounds (core/drafter.h, core/spec.cu) with its calibration (DraftCalib's defaults are DSpark's).

// Writes the draft windows for positions ds_pos .. pos - 1, which belong to the last forward.
void ds_flush(stbl_model *m) {
    if (!ds_of(m)->dspark || ds_of(m)->ds_pos >= m->pos) return;
    const Cfg &c = m->c;
    const int j0 = ds_of(m)->ds_pos - m->batch_pos0, cnt = m->pos - ds_of(m)->ds_pos;
    if (j0 < 0) throw std::runtime_error("draft window has a gap");
    gemv_n(m, ds_of(m)->ds_proj, m->t0, ds_of(m)->mh + (size_t)j0 * ds_of(m)->dc.targets.size() * c.dim, cnt, true);
    stbl_rms_norm(ds_of(m)->ds_mx, m->t0, ds_of(m)->ds_main_norm, cnt, c.dim, c.eps, m->st);
    for (Layer &l : ds_of(m)->D) {
        gemv_n(m, ds_of(l)->wkv, m->t0, ds_of(m)->ds_mx, cnt, true);
        stbl_rms_norm(ds_of(m)->kvs, m->t0, ds_of(l)->kv_norm, cnt, ds_of(c)->head_dim, c.eps, m->st);
        stbl_rope_n(ds_of(m)->kvs, ds_of(c)->head_dim, ds_of(m)->rope_plain + (size_t)ds_of(m)->ds_pos * ds_of(c)->rope, cnt, 1, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
        stbl_act_quant_fp8(ds_of(m)->kvs, cnt * ds_of(c)->head_dim, m->st);
        for (int j = 0; j < cnt; j++)
            CK(cudaMemcpyAsync(ds_of(l)->win_kv + (size_t)((ds_of(m)->ds_pos + j) % ds_of(c)->window) * ds_of(c)->head_dim, ds_of(m)->kvs + (size_t)j * ds_of(c)->head_dim,
                               (size_t)ds_of(c)->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    ds_of(m)->ds_pos = m->pos;
}

// Draft attention for the n-position block at positions r0 .. r0 + n - 1 (r0 = i + 1, or later for a relay): each
// query sees the window slots of positions <= i and the whole block.
void ds_attention(stbl_model *m, Layer &l, int i, int n, int r0, const float *x, float *out) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim;
    auto cs = [&](int j) { return ds_of(m)->rope_plain + (size_t)(r0 + j) * ds_of(c)->rope; };
    gemv_n(m, ds_of(l)->wq_a, m->t0, x, n, true);
    stbl_rms_norm(ds_of(m)->qr, m->t0, ds_of(l)->q_norm, n, ds_of(c)->q_rank, c.eps, m->st);
    gemv_n(m, ds_of(l)->wkv, m->t0, x, n, true, ds_of(l)->wq_a.type == DT_F8_E4M3);
    stbl_rms_norm(ds_of(m)->kvs, m->t0, ds_of(l)->kv_norm, n, ds_of(c)->head_dim, c.eps, m->st);
    stbl_rope_n(ds_of(m)->kvs, ds_of(c)->head_dim, cs(0), n, 1, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
    stbl_act_quant_fp8(ds_of(m)->kvs, n * ds_of(c)->head_dim, m->st);
    gemv_n(m, ds_of(l)->wq_b, ds_of(m)->q, ds_of(m)->qr, n, true);
    stbl_rope_n(ds_of(m)->q, qd, cs(0), n, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
    std::vector<int> idx;
    for (int s = 0; s < std::min(ds_of(c)->window, i + 1); s++) idx.push_back(s);
    for (int j = 0; j < n; j++) idx.push_back(ds_of(c)->window + j);
    CK(cudaMemcpyAsync(ds_of(m)->attn_idx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice, m->st));
    for (int j = 0; j < n; j++)
        stbl_sparse_attn(ds_of(m)->o + (size_t)j * qd, ds_of(m)->q + (size_t)j * qd, ds_of(l)->win_kv, ds_of(c)->window, ds_of(m)->kvs, ds_of(m)->attn_idx,
                         (int)idx.size(), ds_of(l)->sinks, ds_of(c)->heads, ds_of(c)->head_dim, (float)(1.0 / sqrt((double)ds_of(c)->head_dim)), m->st);
    CK(cudaStreamSynchronize(m->st));  // idx is a host vector
    stbl_rope_n(ds_of(m)->o, qd, cs(0), n, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, m->st);
    stbl_act_quant_fp8(ds_of(m)->o, n * (int)qd, m->st);
    wo_a_gemv(m, l, n);
    gemv_n(m, ds_of(l)->wo_b, out, ds_of(m)->low, n, true);
}

// Draft MoE: dspark_n_routed_experts (128), top dspark_num_experts_per_tok (3), plus the shared expert.
void ds_moe(stbl_model *m, int L, int n, const float *x, float *out) {
    const Cfg &c = m->c;
    Layer &l = ds_of(m)->D[L];
    const int E = ds_of(m)->dc.experts, K = ds_of(m)->dc.topk;
    router_gemv(l, m->router, x, E, c.dim, n, m->st);
    stbl_sqrt_softplus(m->router, n * E, m->st);
    const std::vector<float> sc = to_host(m, m->router, n * E);
    const ExpertOp &xo = *l.xop;
    xo.in_quant(m->moe_xq, x, n * c.dim, m->st);
    const uint64_t up = l.xs.mat_at[1], down = l.xs.mat_at[2];
    std::vector<std::pair<int, int>> pairs;
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f);
    for (int j = 0; j < n; j++) {
        order[j] = top_k(sc.data() + (size_t)j * E, l.bias_h, E, K);
        for (int i = 0; i < K; i++) sum[j] += sc[(size_t)j * E + order[j][i]], pairs.emplace_back(j, i);
    }
    // grouped by expert (positions of the block often pick the same ones): each expert's weights are read
    // once for all its (position, rank) pairs, as moe() does
    std::vector<int> us;
    for (auto [j, i] : pairs)
        if (std::find(us.begin(), us.end(), order[j][i]) == us.end()) us.push_back(order[j][i]);
    // their slots: resident, or in the expert cache under layer c.layers + L, the missing ones read now (to_host above
    // synced the stream, so no queued kernel still reads a slot that a miss evicts)
    std::vector<const uint8_t *> ew(us.size());
    std::vector<char> zero(us.size(), 0);  // STBL_DS_NOWAIT: left out
    int nz = 0;
    if (ds_of(m)->ds_exp) {
        for (size_t u = 0; u < us.size(); u++) ew[u] = ds_of(m)->ds_exp + ((size_t)L * E + us[u]) * m->ec.slot_bytes;
    } else {
        const int il = c.layers + L;
        m->ds_tick++;  // STBL_DIRECT_SLOT: to_host synced the stream
        const uint64_t h0 = m->ec.hits, m0 = m->ec.misses;
        if (m->nw_on && L < 3 && (m->nowait >> L & 1)) {  // by the draft's snapshot only (core/spec.cu)
            for (size_t u = 0; u < us.size(); u++) nz += zero[u] = !m->nw_have[(size_t)L * m->nw_stride + us[u]];
            if (m->nowait_k > 0 && nz > m->nowait_k) ds_of(m)->ds_nw[L][1] += nz, nz = 0, std::fill(zero.begin(), zero.end(), 0);
        }
        for (int e : us) {  // touched first so that a miss cannot evict one of them; use counts as moe() keeps them
            auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
            if (it != m->ec.where.end()) m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
            if (m->evs && it != m->ec.where.end()) evs_front(m, it->first, it->second.first);
            if (it != m->ec.where.end()) m->ds_use[it->second.first] = m->ds_tick;
            if (m->ev_tail > 0) m->ev_freq[(size_t)il * c.experts + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
        }
        std::vector<Piece> ps;
        std::vector<std::shared_ptr<PfJob>> pending(us.size());
        for (size_t u = 0; u < us.size(); u++)
            if (!zero[u]) expert(m, il, us[u], ps, &ew[u], &pending[u]);
        read_pieces(m, ps);
        for (auto &jb : pending) {
            if (!jb) continue;
            if (L < 3) ds_of(m)->ds_nw[L][4]++;
            while (jb->state.load() == 1) std::this_thread::yield();
            if (jb->state.load() == 4) read_pieces(m, jb->ps);
        }
        if (L < 3) ds_of(m)->ds_nw[L][3] += m->ec.misses - m0;
        ds_of(m)->ds_hits += m->ec.hits - h0, ds_of(m)->ds_misses += m->ec.misses - m0;  // apart from the main model's counts
        m->ec.hits = h0, m->ec.misses = m0;
        if (nz > 0) {  // STBL_DS_NOWAIT: the left-out experts are read in the background class, as prefetch jobs (core bg_read)
            std::lock_guard<std::mutex> lk(m->pf_mu);
            for (size_t u = 0; u < us.size(); u++)
                if (zero[u] && bg_read(m, il, us[u])) ds_of(m)->ds_nw[L][2]++;
            ds_of(m)->ds_nw[L][0] += nz;
            m->ur->cv.notify_all();
        }
    }
    std::vector<int> cu;  // the experts computed
    std::vector<const uint8_t *> cw;
    for (size_t u = 0; u < us.size(); u++)
        if (!zero[u]) cu.push_back(us[u]), cw.push_back(ew[u]);
    if (nz > 0) CK(cudaMemsetAsync(m->moe_eo, 0, (size_t)n * K * c.dim * sizeof(float), m->st));  // the left-out pairs' rows
    for (size_t u0 = 0; u0 < cu.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, cu.size() - u0);
        std::vector<const void *> w(2 * ne), wd(ne);
        std::vector<int> nc(2 * ne);
        std::vector<const float *> xs(2 * ne * 8), xd(ne * 8);
        std::vector<float *> y(2 * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        int q = 0;
        for (int g = 0; g < ne; g++) {
            const uint8_t *we = cw[u0 + g];
            w[g] = we, w[ne + g] = we + up, wd[g] = we + down;
            int col = 0;
            for (auto [j, i] : pairs) {
                if (order[j][i] != cu[u0 + g]) continue;
                ws.push_back(route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j]));
                xs[g * 8 + col] = xs[(ne + g) * 8 + col] = m->moe_xq + (size_t)j * c.dim;
                y[g * 8 + col] = m->moe_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                xd[g * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->moe_eo + ((size_t)j * K + i) * c.dim;
                col++, q++;
            }
            nc[g] = nc[ne + g] = col;
        }
        xo.gemv(m, w, nc.data(), xs.data(), y.data(), 2 * ne, c.inter, c.dim);
        for (int q0 = 0; q0 < q; q0 += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - q0);
            xo.act(m->moe_mid + (size_t)q0 * c.inter, m->moe_g + (size_t)q0 * c.inter, m->moe_u + (size_t)q0 * c.inter,
                   ws.data() + q0, cnt, c.swiglu_limit, c.inter, false, m->st);
        }
        xo.mid_quant(m->moe_mid, q * c.inter, m->st);
        xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
    }
    gemv_n(m, l.sh_w1, m->moe_g, x, n, true);
    gemv_n(m, l.sh_w3, m->moe_u, x, n, true, l.sh_w1.type == DT_F8_E4M3);
    stbl_swiglu(m->moe_mid, m->moe_g, m->moe_u, 1.f, c.swiglu_limit, n * c.inter, m->st);
    gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
    xo.sum(out, m->moe_eo, m->moe_out, nullptr, nullptr, n, K, c.dim, m->st);  // (DeepSeek's op: weights in the act, rank order)
}

void ds_block(stbl_model *m, int L, int i, int n, int r0) {
    const Cfg &c = m->c;
    Layer &l = ds_of(m)->D[L];
    stbl_hc_mixes_n(ds_of(m)->pre_attn, ds_of(m)->post, ds_of(m)->comb, m->h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                    ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->h, ds_of(m)->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, ds_of(l)->norm[0], n, c.dim, c.eps, m->st);
    ds_attention(m, l, i, n, r0, m->xn, m->sub);
    stbl_hc_post_n(m->res, m->sub, m->h, ds_of(m)->post, ds_of(m)->comb, c.hc, c.dim, n, m->st);  // the new stream into the other buffer
    std::swap(m->h, m->res);
    stbl_hc_mixes_n(ds_of(m)->pre_ffn, ds_of(m)->post, ds_of(m)->comb, m->h, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim,
                    ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->h, ds_of(m)->pre_attn, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, ds_of(l)->norm[1], n, c.dim, c.eps, m->st);
    ds_moe(m, L, n, m->xn, m->sub);
    stbl_hc_post_n(m->res, m->sub, m->h, ds_of(m)->post, ds_of(m)->comb, c.hc, c.dim, n, m->st);  // the new stream into the other buffer
    std::swap(m->h, m->res);
    std::swap(ds_of(m)->pre_mix, ds_of(m)->pre_ffn);  // pre_ffn is written afresh before its next read
}

// The DSpark draft head as the core's drafter (core/drafter.h); its weights and state are in DsState (made by load_dspark).
class DsDrafter : public Drafter {
   public:
    explicit DsDrafter(DsState *ds) : ds_(ds) {}
    const char *name() const override { return "dspark"; }
    int block() const override { return ds_->dc.block; }
    // a group per block, keyed layers + block, unless STBL_DRAFT_RESIDENT keeps them resident
    std::vector<ExpertGroup> groups(const stbl_model *m) const override {
        std::vector<ExpertGroup> g;
        for (const Layer &l : ds_->D) g.push_back({&l.xs, ds_->dc.experts, ds_->ds_exp != nullptr});
        return g;
    }
    // the blocks' window rings, written by flush (ds_flush), not by a layer's forward
    void state(stbl_model *m, StateList &s) const override {
        const Cfg &c = m->c;
        for (size_t k = 0; k < ds_->D.size(); k++)
            s.e.push_back({StateKind::kRing, c.layers + (int)k, ds_of(ds_->D[k])->win_kv, (size_t)ds_of(c)->head_dim, ds_of(c)->window, 1, false});
    }
    // the draft head reads the attention input of its target layers (the mean of the stream's copies)
    void layer_input(stbl_model *m, int il, int n) override {
        const Cfg &c = m->c;
        const size_t H = (size_t)c.hc * c.dim;
        const std::vector<int> &tg = ds_->dc.targets;
        for (int t = 0; t < (int)tg.size(); t++)
            if (il == tg[t])
                for (int j = 0; j < n; j++) stbl_hc_mean(ds_->mh + ((size_t)j * tg.size() + t) * c.dim, m->h + j * H, c.hc, c.dim, m->st);
    }
    void flush(stbl_model *m) override { ds_flush(m); }
    void sync(stbl_model *m) override { ds_->ds_pos = m->pos; }
    // the prefill's: the last 128 positions' target-layer inputs (DsPf::mh), their windows written after the pass
    int pf_first_row(int n) const override { return std::max(0, n - 128); }  // cluster support: what pf_layer_input reads
    void pf_layer_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override {
        const Cfg &c = m->c;
        const size_t H = (size_t)c.hc * c.dim;
        const DsPf &d = ds_->pf;
        const int ds_n = std::min(n, 128);  // the last positions whose draft windows the prefill fills
        const std::vector<int> &tg = ds_->dc.targets;
        for (int t = 0; t < (int)tg.size(); t++)
            if (il == tg[t])
                for (int j = std::max(j0, n - ds_n); j < j0 + sn; j++)
                    stbl_hc_mean(d.mh + ((size_t)(j - (n - ds_n)) * tg.size() + t) * c.dim, d.h + (size_t)(j - j0) * H, c.hc, c.dim, m->st);
    }
    // the draft windows of the pass's last positions (ds_flush, eight at a time)
    void pf_end(stbl_model *m, PfState &p, int n) override {
        const Cfg &c = m->c;
        const int P0 = m->pos, ds_n = std::min(n, 128);
        ds_->ds_pos = std::max(ds_->ds_pos, P0 + n - ds_n);
        for (int a = 0; a < ds_n; a += kMaxPos) {
            const int cnt = std::min(kMaxPos, ds_n - a);
            const size_t T = ds_->dc.targets.size();
            CK(cudaMemcpyAsync(ds_->mh, ds_->pf.mh + (size_t)a * T * c.dim, (size_t)cnt * T * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
            m->batch_pos0 = ds_->ds_pos = P0 + n - ds_n + a;
            m->pos = m->batch_pos0 + cnt;
            ds_flush(m);
        }
        CK(cudaStreamSynchronize(m->st));
    }
    // the token and dspark_block_size - 1 noise tokens, one-hot pre_mix, the blocks over the window ending at the last
    // position, hc_pre and the norm after the last block
    void blocks(stbl_model *m, int token, int n, int shift) override {
        const Cfg &c = m->c;
        const int i = m->pos - 1;
        const size_t H = (size_t)c.hc * c.dim;
        static const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};  // static: the copies may still read it after this returns
        int toks[kMaxPos];
        for (int j = 0; j < n; j++) toks[j] = j == 0 ? token : ds_->dc.noise;
        embed_rows(m, toks, n);
        for (int j = 0; j < n; j++) {
            stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : toks[j], c.dim, c.hc, m->st);
            CK(cudaMemcpyAsync(ds_->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
        }
        if (m->nw_on) ds_->ds_nw_drafts++;
        for (int L = 0; L < (int)ds_->D.size(); L++) ds_block(m, L, i, n, i + 1 + shift);
        stbl_hc_pre_n(m->t0, m->h, ds_->pre_mix, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->xn, m->t0, ds_->ds_norm, n, c.dim, c.eps, m->st);
    }
    // the confidence head reads the blocks' output before the norm
    void features(stbl_model *m, int n) override { ds_->xk = to_host(m, m->t0, n * m->c.dim); }
    // the markov head: an embedding (dspark_markov_rank) of the token before the draft, its bias over the vocabulary
    int ctx_dim() const override { return ds_->dc.rank; }
    const float *ctx_dev() const override { return ds_->ds_emb; }
    void ctx_token(stbl_model *m, int token) override { stbl_embed(ds_->ds_emb, ds_->ds_mk_embd, token, ds_->dc.rank, 1, m->st); }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        stbl_embed_dev(ds_->ds_emb, ds_->ds_mk_embd, dev_id, ds_->dc.rank, m->st);
    }
    const float *bias(stbl_model *m) override {
        stbl_gemv_bf16(ds_->ds_bias, ds_->ds_mk_head, ds_->ds_emb, m->c.vocab, ds_->dc.rank, 0, 0, m->st);
        return ds_->ds_bias;
    }
    // draft k's: its block output and the markov embedding of the token before it
    float confidence(int k, const float *emb) const override {
        const int dim = (int)(ds_->ds_conf.size() - ds_->dc.rank), R = ds_->dc.rank;
        double s = 0;
        for (int d = 0; d < dim; d++) s += (double)ds_->ds_conf[d] * ds_->xk[(size_t)k * dim + d];
        for (int d = 0; d < R; d++) s += (double)ds_->ds_conf[dim + d] * emb[d];
        return (float)s;
    }
    void probe(stbl_model *m, int n) override;
    void close(stbl_model *m) override {
        if (!m->nowait) return;
        auto f = [&](int k) {
            return std::to_string(ds_->ds_nw[0][k]) + "/" + std::to_string(ds_->ds_nw[1][k]) + "/" + std::to_string(ds_->ds_nw[2][k]);
        };
        fprintf(stderr, "stbl: draft no-wait (mask %d, K %d): %llu drafts; per block 1/2/3: left out %s, over K waited %s, background "
                "reads %s, misses read at once %s, waited in flight %s\n", m->nowait, m->nowait_k,
                (unsigned long long)ds_->ds_nw_drafts, f(0).c_str(), f(1).c_str(), f(2).c_str(), f(3).c_str(), f(4).c_str());
    }
    void lookups(const stbl_model *m, uint64_t *hits, uint64_t *misses) const override {
        *hits = ds_->ds_hits, *misses = ds_->ds_misses;
    }

   protected:
    DsState *ds_;
};

// generic: experimental (STBL_DSGUESS, STBL_COSTLOG)
// STBL_DSGUESS / STBL_COSTLOG: every layer's router on the draft streams (each layer's FFN norm on the blocks' output).
void DsDrafter::probe(stbl_model *m, int n) {
    const Cfg &c = m->c;
    const int E = c.experts;
    m->dsg_pred.assign(c.layers, {});
    std::fill(m->cost_pred, m->cost_pred + kMaxPos, 0.f);
    for (int il = 0; il < c.layers; il++) {
        stbl_rms_norm(m->moe_xq, m->t0, ds_of(m->L[il])->norm[1], n, c.dim, c.eps, m->st);
        router_gemv(m->L[il], m->router2, m->moe_xq, E, c.dim, n, m->st);
        stbl_sqrt_softplus(m->router2, n * E, m->st);
        const std::vector<float> s = to_host(m, m->router2, n * E);
        for (int j = 0; j < n; j++) {
            const float *r = s.data() + (size_t)j * E;
            if (m->dsguess > 0) m->dsg_pred[il].push_back(top_k(r, m->L[il].bias_h, E, std::min(m->dsguess, E)));
            if (!m->costlog) continue;
            double mx = -1e30, sum = 0, exp_cold = 0;
            for (int e = 0; e < E; e++) mx = std::max(mx, 4.0 * (r[e] + m->L[il].bias_h[e]));
            std::vector<double> w(E);
            for (int e = 0; e < E; e++) sum += w[e] = exp(4.0 * (r[e] + m->L[il].bias_h[e]) - mx);
            for (int e = 0; e < E; e++)
                if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) exp_cold += std::min(1.0, 6 * w[e] / sum);
            m->cost_pred[j] += (float)exp_cold;
        }
    }
    m->cost_ready = m->costlog != nullptr;
    std::fill(m->cost_act, m->cost_act + kMaxPos, 0);
}

// STBL_DS_MK_CACHE=1 (DeepSeek-V4.1-Flash's recipe default when not set, load_dspark; 0: off): the markov bias vectors of the
// last context tokens they were computed for stay on the device, as many as fit in the markov head's own bytes (rank / 2 vectors
// of the vocabulary's length; load_dspark), so a draft whose context token has one reads none of the head. The bias depends on
// that token alone (ctx_token and ctx_draft both put its embedding row's BF16 values in ds_emb) and a missing vector is computed
// by bias()'s own call into its slot, so a kept vector is bit for bit the one bias() would compute: the drafts, their margins and
// confidences are unchanged. A drafted id reaches the host through a pinned word queued after its embedding; bias() reads it
// after syncing the stream (with the conf auto rule the stream is idle there: the previous draft's pick synced it). The least
// recently used vector makes room.
// =2 (measuring): each hit is also computed afresh and compared with the kept vector. Counts at close.
class DsDrafterMk final : public DsDrafter {
   public:
    DsDrafterMk(DsState *ds, int cap, int vocab, bool check)
        : DsDrafter(ds), cap_(cap), vocab_(vocab), check_(check), slot_(vocab, -1), tok_of_(cap, -1), used_(cap, 0) {
        vec_ = dalloc((size_t)cap * vocab);
        CK(cudaMallocHost(&pin_, sizeof(int)));
        *pin_ = -1;
    }
    void ctx_token(stbl_model *m, int token) override {
        DsDrafter::ctx_token(m, token);
        tok_ = token;
    }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        DsDrafter::ctx_draft(m, dev_id);
        CK(cudaMemcpyAsync(pin_, dev_id, sizeof(int), cudaMemcpyDeviceToHost, m->st));
        tok_ = -1;  // in pin_ once the stream gets there
    }
    const float *bias(stbl_model *m) override {
        int t = tok_;
        if (t < 0) {
            CK(cudaStreamSynchronize(m->st));
            t = *pin_;
        }
        lookups_++;
        if (t < 0 || t >= vocab_) return uncached_++, DsDrafter::bias(m);
        int s = slot_[t];
        if (s >= 0) {
            hits_++;
            used_[s] = ++clock_;
            float *y = vec_ + (size_t)s * vocab_;
            if (check_) {  // =2: the vector bias() computes now, against the kept one
                const std::vector<float> a = to_host(m, DsDrafter::bias(m), vocab_), b = to_host(m, y, vocab_);
                checked_++, differ_ += memcmp(a.data(), b.data(), (size_t)vocab_ * 4) != 0;
            }
            return y;
        }
        s = (int)(std::min_element(used_.begin(), used_.end()) - used_.begin());  // a free slot (0) or the least recently used
        if (tok_of_[s] >= 0) slot_[tok_of_[s]] = -1;
        tok_of_[s] = t, slot_[t] = s, used_[s] = ++clock_;
        misses_++;
        float *y = vec_ + (size_t)s * vocab_;
        stbl_gemv_bf16(y, ds_->ds_mk_head, ds_->ds_emb, m->c.vocab, ds_->dc.rank, 0, 0, m->st);
        return y;
    }
    void close(stbl_model *m) override {
        DsDrafter::close(m);
        fprintf(stderr, "stbl: STBL_DS_MK_CACHE: %llu bias lookups, %llu hits, %llu computed into the cache, %llu uncached; %d vectors "
                "(%.1f MiB)", (unsigned long long)lookups_, (unsigned long long)hits_, (unsigned long long)misses_,
                (unsigned long long)uncached_, cap_, (double)cap_ * vocab_ * 4 / (1 << 20));
        if (check_) fprintf(stderr, "; checked %llu hits, %llu differ", (unsigned long long)checked_, (unsigned long long)differ_);
        fprintf(stderr, "\n");
    }

   private:
    const int cap_, vocab_;
    const bool check_;
    float *vec_ = nullptr;  // [cap][vocab]
    int *pin_ = nullptr;    // pinned: the last drafted id
    int tok_ = -1;          // the context token, or -1: in pin_
    std::vector<int> slot_, tok_of_;  // per token its slot (-1: none); per slot its token
    std::vector<uint64_t> used_;      // per slot the clock of its last use (0: free)
    uint64_t clock_ = 0, lookups_ = 0, hits_ = 0, misses_ = 0, uncached_ = 0, checked_ = 0, differ_ = 0;
};
