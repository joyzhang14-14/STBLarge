// split_engine.py: stbl/model.cu lines 5196-5551, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside extern "C".

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    stbl_model *m = new stbl_model();
    try {
        load(m, path, ctx, expert_slots);
        derived_writeback(true);  // the derived copies' source sha256s their manifests lacked, now that every check passed
        if (const char *w = getenv("STBL_CLUSTER_WORKER"); w && w[0]) {  // cluster support: this is the head
            try {
                cl_connect(m, w);
            } catch (const std::exception &e) {  // the model is loaded and its threads run: closed, not deleted
                if (err && errlen > 0) snprintf(err, errlen, "%s", e.what());
                m->cl = nullptr;  // (a half-made link is left to the process's end)
                stbl_close(m);
                return nullptr;
            }
        }
        if (const char *u = getenv("STBL_USAGE_FILE"); u && u[0])  // cluster support: count the routed experts, added to this file at close
            m->use_path = u, m->use_cnt.assign((size_t)m->c.layers * m->c.experts, 0);
        return m;
    } catch (const std::exception &e) {
        derived_writeback(false);
        if (err && errlen > 0) snprintf(err, errlen, "%s", e.what());
        stbl_upload_stage_free();  // a load that stopped before its own free
        delete m;
        return nullptr;
    }
}

int stbl_step(stbl_model *m, int token, float *logits) {
    try {
        if (m->mg) mg_poll(m);  // STBL_MEMGUARD: a safe point
        int next;
        forward(m, &token, 1, logits, &next);
        return next;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    try {
        if (m->mg) mg_poll(m);
        forward(m, tokens, n, logits, next);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    struct InPrefill {  // stbl_io_bytes: the reads till it returns count as kIoPrefill
        InPrefill() { g_io.prefill = 1; }
        ~InPrefill() { g_io.prefill = 0; }
    } in_prefill;
    try {
        if (m->mg) mg_poll(m);
        ev_long_set(m, false);
        const int r = prefill(m, tokens, n, logits);
        m->ev_long_from = m->pos;
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// STBL_DRAFT_CAL (core/draft_cal.h): a rule round's nv verified drafts, acc of them kept: their labels and the curve's new fit.
void draft_cal_learn(stbl_model *m, int nv, int acc) {
    nv = std::min(nv, kMaxPos), acc = std::max(0, std::min(acc, nv));
    if (nv < 1) return;
    float t2[2 * kMaxPos];
    CK(cudaMemcpyAsync(t2, m->dh.top2, 2 * nv * sizeof(float), cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    DraftCal &q = *m->dcal;
    for (int k = 0; k < acc; k++) q.add(t2[2 * k] - t2[2 * k + 1], true);
    if (acc < nv) q.add(t2[2 * acc] - t2[2 * acc + 1], false);
    q.fit();
    m->drafter->cal.mg_w[1] = q.w1, m->drafter->cal.mg_w[2] = q.w2;
}

int stbl_rollback(stbl_model *m, int keep) {
    try {
        if (m->round_open) {  // a stbl_draft_auto round ends here: its tokens and seconds (draft + verify) for the rate
            if (m->dcal) draft_cal_learn(m, m->ext_nv, keep - 1);
            m->round_open = false, m->conf_rounds++;
            m->rt_tok = 0.97 * m->rt_tok + keep;
            m->rt_sec = 0.97 * m->rt_sec + std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count();
            if (m->conf_log)
                fprintf(m->conf_log, "K %d %.6f\n", keep, std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count());
        }
        m->ext_next = m->drafter && m->ext_nv >= m->drafter->block() && keep > m->ext_nv;  // the round's full block or more all kept
        m->ext_nv = 0;
        rollback(m, keep);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_memguard_poll(stbl_model *m) {
    try {
        if (!m->mg) return -1;
        mg_poll(m);
        return mg_live_slots(m);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -2;
    }
}

void stbl_reset(stbl_model *m) {
    ev_long_set(m, false);
    m->ev_off += m->pos;  // the eviction clock carries on
    m->pos = 0;
    m->seq_epoch++;  // cluster support: the worker's mirror of the sequence no longer stands for it
    m->rec_pend = 0;  // kRecurrent: the recipe's begin at position 0 starts from a zero state
    m->ev_long_from = 0;
    if (m->state.hist) m->state.hist->clear();
    m->batch_n = 0;
    if (m->drafter) m->drafter->sync(m);
    rule_reset(m);  // a new request: the rule's prices and calibration from the load's priors
    m->round_open = false;
    m->ext_next = false, m->ext_nv = 0;
}

void stbl_draft_alt(const stbl_model *m, int *alt) {
    std::copy(m->alt, m->alt + (m->drafter ? m->drafter->block() : 0), alt);
}

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) {
    try {
        using clk = std::chrono::steady_clock;
        auto t = clk::now();
        auto lap = [&] {
            const auto t1 = clk::now();
            const float d = (float)std::chrono::duration<double>(t1 - t).count();
            t = t1;
            return d;
        };
        const int r = draft(m, token, ids, conf);
        const int B = r;  // the drafter's block
        if (m->draft_ext_log && B + 2 <= kMaxPos && m->pos + 1 + B + B <= m->ctx) {  // STBL_DRAFT_EXT_LOG: the longer blocks and the relay too
            float sec[4] = {lap()}, c6[kMaxPos], c7[kMaxPos], cr[kMaxPos];
            int i6[kMaxPos], i7[kMaxPos], ir[kMaxPos];
            draft(m, token, i6, c6, nullptr, B + 1), sec[1] = lap();
            draft(m, token, i7, c7, nullptr, B + 2), sec[2] = lap();
            draft(m, ids[B - 1], ir, cr, nullptr, B, B), sec[3] = lap();
            const int head[2] = {m->pos, token};
            fwrite(head, 4, 2, m->draft_ext_log);
            fwrite(ids, 4, B, m->draft_ext_log), fwrite(conf, 4, B, m->draft_ext_log);
            fwrite(i6, 4, B + 1, m->draft_ext_log), fwrite(c6, 4, B + 1, m->draft_ext_log);
            fwrite(i7, 4, B + 2, m->draft_ext_log), fwrite(c7, 4, B + 2, m->draft_ext_log);
            fwrite(ir, 4, B, m->draft_ext_log), fwrite(cr, 4, B, m->draft_ext_log);
            fwrite(sec, 4, 4, m->draft_ext_log);
        }
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_head_screen_mode(const stbl_model *m) { return m->head_screen; }

int stbl_top1(const stbl_model *m, float *out) {
    std::copy(m->top1, m->top1 + std::max(m->top1_n, 0), out);
    return m->top1_n;
}

int stbl_draft_lazy(const stbl_model *m) { return m->drafter && m->draft_lazy; }

int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s) {
    try {
        const DraftRule rule{a, s, draft_s};
        if (!m->drafter) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        const int X = m->drafter->cal.ext;  // STBL_DRAFT_EXT's long block
        int n = m->draft_ext && m->ext_next && m->pos + X <= m->ctx ? X : m->drafter->block();
        if (m->conf_rounds < m->conf_force_blk.size() && m->conf_force_blk[m->conf_rounds] > 0 && m->pos + X <= m->ctx)
            n = m->conf_force_blk[m->conf_rounds];
        return draft(m, token, ids, conf, &rule, n);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in,
                    float *h_out, float *pre_out, int stage) {
    try {
        return m->recipe->block_test(m, il, pos, token, h_in, pre_in, h_out, pre_out, stage);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_last_route(const stbl_model *m, int *ids) {
    std::copy(m->last_route.begin(), m->last_route.end(), ids);
    return (int)m->last_route.size();
}

int stbl_timing(const stbl_model *m, double *sec, int n) {
    for (int i = 0; i < n && i < T_N; i++) sec[i] = m->tsum[i];
    return T_N;
}

int stbl_vocab(const stbl_model *m) { return m->c.vocab; }
int stbl_dim(const stbl_model *m) { return m ? m->c.dim : 0; }
const char *stbl_error(const stbl_model *m) { return m->err.c_str(); }

void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->pf[i];
}

int stbl_io_bytes(const stbl_model *, uint64_t *out, int n) {
    for (int i = 0; i < n && i < kIoN; i++) out[i] = g_io.b[i].load(std::memory_order_relaxed);
    return kIoN;
}

int stbl_read_wait(const stbl_model *m, uint64_t *out, int n) {
    std::copy(m->rwait.begin(), m->rwait.begin() + std::min<size_t>(std::max(n, 0), m->rwait.size()), out);
    return m->c.layers;
}

void stbl_blocking(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 3; i++) out[i] = m->blk[i];
}

int stbl_pf_disposition(const stbl_model *m, uint64_t *out, int n) {
    const uint64_t v[10] = {m->pf_abandoned, m->pf_promo_dem, m->pf_promo_bg, m->pf_demoted, m->pf_early_n,
                            m->ur ? m->ur->held_wd.load() : 0, m->ur ? m->ur->held_max.load() : 0, m->pf_refined, m->land_gu, m->land_down};
    for (int i = 0; i < n && i < 10; i++) out[i] = v[i];
    return 10;
}

int stbl_guess_stats(const stbl_model *m, uint64_t *out, int n) {
    std::vector<uint64_t> v((const uint64_t *)m->gs, (const uint64_t *)m->gs + 192);
    v.insert(v.end(), (const uint64_t *)m->gs_lead, (const uint64_t *)m->gs_lead + 8);
    v.insert(v.end(), {m->gs_miss[0], m->gs_miss[1], m->sp_pf[0], m->sp_pf[1], m->sp_pf[2], (uint64_t)(m->sp_gpu_ms * 1e3),
                       m->sp_gpu_n, (uint64_t)(m->sp_host_ms * 1e3), m->sp_drop});
    std::copy(v.begin(), v.begin() + std::min<size_t>(std::max(n, 0), v.size()), out);
    return (int)v.size();
}

int stbl_head_screen_stats(const stbl_model *m, uint64_t from, uint64_t *out) {
    const size_t all = m->hs_counts.size(), a = std::min<size_t>(from, all);
    std::vector<int> v(m->hs_counts.begin() + a, m->hs_counts.end());
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v.empty() ? 0 : (uint64_t)v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
    const uint64_t r[9] = {v.size(), q(0.5), q(0.9), q(0.99), v.empty() ? 0 : (uint64_t)v.back(), all, m->hs_fwd, m->hs_fallback, m->hs_bad};
    std::copy(r, r + 9, out);
    return 9;
}

void stbl_lookahead(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->la[i];
}

void stbl_dsguess(const stbl_model *m, uint64_t *out) {
    std::copy(m->dsg.begin(), m->dsg.end(), out);
}

int stbl_bw_state(const stbl_model *m, double *out) {
    if (!m->bw_measured) return -1;
    for (int i = 0; i < 6; i++) out[i] = m->bw_state[i];
    return 0;
}

void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->ec.hits;
    *misses = m->ec.misses;
}

void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    if (m->drafter) m->drafter->lookups(m, hits, misses);
    else *hits = *misses = 0;
}

// Fast prefill (core/pf_fast.cu): the layer-wise prefill's dense linears. mode 0: the exact kernels (bit for bit the decode
// path); 1: the FP8 linears through tensor-core GEMMs; 2: every dense linear; < 0: no change. Returns the mode now in use, or
// -1 (stbl_error says why: another value, no cuBLAS, no memory for the arena). STBL_PF_FAST at the first prefill sets it when
// this was not called. Between prefills only.
int stbl_prefill_fast(stbl_model *m, int mode) {
    try {
        if (mode >= 0) pff_set(mode);
        return pff_mode();
    } catch (const std::exception &e) {
        if (m) m->err = e.what();
        return -1;
    }
}

// Cluster support: the listed experts read from another machine's drive over RDMA into free cache slots (core/cluster_load.cu;
// scripts/cluster/expertd.cpp serves them). where: "ADDR:PORT[,ADDR:PORT...]", the connections spread over them. Returns the experts
// loaded, or -1; stats (if given) gets bytes moved, seconds, pieces.
int stbl_cluster_netload(stbl_model *m, const char *where, const uint64_t *keys, int n, int threads, double *stats) {
    try {
        return cl_netload(m, where, keys, n, threads, stats);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// Cluster support: serve as an expert worker on addr:port until the head leaves (core/cluster.cu). The caller has warmed the
// cache with the experts of its share. Returns 0, or -1.
int stbl_cluster_serve(stbl_model *m, const char *addr, int port) {
    try {
        cl_serve(m, addr, port);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

void stbl_close(stbl_model *m) {
    if (m && m->cl) cl_close(m);
    if (m && !m->use_cnt.empty()) {  // STBL_USAGE_FILE: uint64 [layers][experts], this run's counts added to the file's
        std::vector<uint64_t> old(m->use_cnt.size(), 0);
        if (FILE *f = fopen(m->use_path.c_str(), "rb")) {
            if (fread(old.data(), 8, old.size(), f) != old.size()) std::fill(old.begin(), old.end(), 0);
            fclose(f);
        }
        for (size_t i = 0; i < old.size(); i++) old[i] += m->use_cnt[i];
        if (FILE *f = fopen((m->use_path + ".part").c_str(), "wb")) {
            const bool ok = fwrite(old.data(), 8, old.size(), f) == old.size();
            fclose(f);
            if (ok) rename((m->use_path + ".part").c_str(), m->use_path.c_str());
        }
    }
    if (m && m->head_screen && !m->hs_counts.empty()) {
        std::vector<int> v = m->hs_counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        std::string h;
        for (int lo = 0, hi = 2; lo <= kScreenCap; lo = hi + 1, hi = hi * 2) {
            const size_t k = std::upper_bound(v.begin(), v.end(), std::min(hi, kScreenCap)) - std::lower_bound(v.begin(), v.end(), lo);
            if (k) h += " " + std::to_string(lo) + "-" + std::to_string(std::min(hi, kScreenCap)) + ":" + std::to_string(k);
        }
        const size_t over = v.end() - std::upper_bound(v.begin(), v.end(), kScreenCap);
        fprintf(stderr, "stbl: head screen%s: %zu positions, candidates median %d p90 %d p99 %d max %d; histogram%s >%d:%zu; "
                "full-head forwards %llu; mismatches %llu\n", m->head6 ? " (mx6)" : "", v.size(), q(0.5), q(0.9), q(0.99), v.back(), h.c_str(), kScreenCap,
                over, (unsigned long long)m->hs_fallback, (unsigned long long)m->hs_bad);
    }
    stbl_hr_close();  // STBL_HEAD_ROWS (core/head_rows.cpp): its summary
    if (m && !m->dh.counts.empty()) {  // STBL_DS_SCREEN
        std::vector<int> v = m->dh.counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        fprintf(stderr, "stbl: draft screen: %zu drafts, candidates median %d p90 %d p99 %d max %d; full-head fallbacks %llu; "
                "mismatches %llu%s\n", v.size(), q(0.5), q(0.9), q(0.99), v.back(), (unsigned long long)m->dh.full,
                (unsigned long long)m->dh.bad, m->dh.chk ? "" : " (unchecked)");
    }
    if (m && m->dump) fclose(m->dump);
    if (m && m->dump_routes) fclose(m->dump_routes);
    if (m && m->dump_moe) fclose(m->dump_moe);
    if (m && m->dump_attn) fclose(m->dump_attn);
    if (m && m->costlog) fclose(m->costlog);
    if (m && m->draft_topk) fclose(m->draft_topk);
    if (m && m->draft_ext_log) fclose(m->draft_ext_log);
    if (m && m->conf_log) fclose(m->conf_log);
    if (m && m->guess_log) fclose(m->guess_log);
    if (m && m->conf_rounds)
        fprintf(stderr, "stbl: conf auto: draft blocks %.2f ms, first draft (output head + markov) %.2f ms, later markov step "
                "%.2f ms; rate %.2f tok/s over the last rounds; verify fit %.1f + %.1f ms x positions\n", m->dc_b * 1e3, m->dc_hm * 1e3,
                m->dc_m * 1e3, m->rt_tok / m->rt_sec, m->fit_a * 1e3, m->fit_s * 1e3);
    if (m && m->dcal)
        fprintf(stderr, "stbl: draft cal: %.0f labels, curve %.4f + %.4f margin (from %.4f + %.4f): p at margin 0 / 2 / 4 %.3f / %.3f / %.3f\n",
                m->dcal->labels, m->dcal->w1, m->dcal->w2, m->dcal->p1, m->dcal->p2, 1 / (1 + exp(-m->dcal->w1)),
                1 / (1 + exp(-(m->dcal->w1 + 2 * m->dcal->w2))), 1 / (1 + exp(-(m->dcal->w1 + 4 * m->dcal->w2))));
    if (m && m->drafter) m->drafter->close(m);  // its counters (DSpark: STBL_DS_NOWAIT's)
    if (m && m->leaf) stbl_leaf_close(m->leaf), stbl_leaf_free(m->leaf), m->leaf = nullptr;  // core/leaf.h
    if (m && m->spec_pf && m->spec_wait > 0) fprintf(stderr, "stbl: spec wait threshold %.2f ms\n", m->spec_wait);
    if (m && m->spec_pf)
        fprintf(stderr, "stbl: spec prefetch: guesses on time %llu, late %llu, reads issued %llu; at their layer: routed and "
                "landed %llu, routed not landed %llu, unrouted read %llu, unrouted cancelled %llu; stale cancelled %llu\n",
                (unsigned long long)m->sp_pf[0], (unsigned long long)m->sp_pf[1], (unsigned long long)m->sp_pf[2],
                (unsigned long long)m->sp_use[0], (unsigned long long)m->sp_use[1], (unsigned long long)m->sp_use[2],
                (unsigned long long)m->sp_use[3], (unsigned long long)m->sp_use[4]);
    if (m && m->wave)
        fprintf(stderr, "stbl: wave: launches %llu, experts computed %llu, pairs computed %llu, used %llu, row differed %llu, "
                "weight differed %llu, experts skipped %llu, position 0 blocked %llu\n",
                (unsigned long long)m->wave_st[0], (unsigned long long)m->wave_st[7], (unsigned long long)m->wave_st[1],
                (unsigned long long)m->wave_st[2], (unsigned long long)m->wave_st[3], (unsigned long long)m->wave_st[5],
                (unsigned long long)m->wave_st[6], (unsigned long long)m->wave_st[4]);
    if (m && m->spec_pf && m->spec_stats) {
        static const char *const gn[5] = {"last layer", "nothing to read", "under STBL_SPEC_MIN", "under STBL_SPEC_WAIT", "guessed"};
        for (int k = 0; k < 2; k++)
            for (int g = 0; g < 5; g++)
                fprintf(stderr, "stbl: spec gate: %s, %s: layers %llu, stalled %llu, wait %.1f ms\n", k ? "several positions" : "one position",
                        gn[g], (unsigned long long)m->sp_gate[k][g], (unsigned long long)m->sp_gstall[k][g], m->sp_gms[k][g]);
        fprintf(stderr, "stbl: spec guess: GPU %.3f ms each over %llu; on time: queued to issued %.3f ms each; late dropped %llu\n",
                m->sp_gpu_ms / std::max<uint64_t>(m->sp_gpu_n, 1), (unsigned long long)m->sp_gpu_n,
                m->sp_host_ms / std::max<uint64_t>(m->sp_pf[0], 1), (unsigned long long)m->sp_drop);
    }
    if (m && m->spec) {
        fprintf(stderr, "stbl: spec guesses %llu, GPU %.3f ms each\n", (unsigned long long)m->sp_runs,
                m->sp_ms / std::max<uint64_t>(m->sp_runs, 1));
        if (m->spec == 2)
            fprintf(stderr, "stbl: spec check %llu / %llu layers identical\n", (unsigned long long)m->sp_check[1],
                    (unsigned long long)m->sp_check[0]);
        if (m->spec_log) fclose(m->spec_log);
    }
    if (m && m->ev_long > 0) fprintf(stderr, "stbl: evict long: switched on %llu times\n", (unsigned long long)m->ev_long_switches);
    if (m && m->timing == 2)  // STBL_TIMING=2: the GPU time between the marks, by section, over the whole run (forward() sums it)
        fprintf(stderr, "stbl: timing s: hc %.4f engram %.4f attention %.4f router %.4f read %.4f expert %.4f shared %.4f head %.4f "
                "attention-pos %.4f\n", m->tsum[T_HC], m->tsum[T_ENGRAM], m->tsum[T_ATTN], m->tsum[T_ROUTER], m->tsum[T_READ],
                m->tsum[T_EXPERT], m->tsum[T_SHARED], m->tsum[T_HEAD], m->tsum[T_ATTN_POS]);
    if (m && m->lwp)
        fprintf(stderr, "stbl: prefill pool %d slots: short for a layer %llu times (room made; %llu batches of experts run early)%s\n",
                m->lwp->pool_n, (unsigned long long)m->lwp->short_free, (unsigned long long)m->lwp->short_batch,
                m->lwp->short_free ? ": slower, and the cache keeps other experts after the prefill than with a large pool" : "");
    if (m && (m->dslot || !m->cc_fd.empty()))
        fprintf(stderr, "stbl: direct slot: %llu eviction candidates skipped as still read; cache check %llu pieces, %llu differ\n",
                (unsigned long long)m->ds_skip, (unsigned long long)m->cc_n.load(), (unsigned long long)m->cc_bad.load());
    if (m && m->ev_scans)
        fprintf(stderr, "stbl: evict scans %llu, %.1f ms in all (%.2f us each), %.0f slots looked at each, %llu skipped as read by "
                "the current call\n", (unsigned long long)m->ev_scans, m->ev_scan_ms, 1e3 * m->ev_scan_ms / m->ev_scans,
                (double)m->ev_seen / m->ev_scans, (unsigned long long)m->ds_skip);
    if (m && m->evs) evs_close(m);  // the eviction scan copy's line
    if (m && m->pf_adapt) {
        fprintf(stderr, "stbl: pf value: beta %.4f ms per demand piece, gamma %.4f ms per white piece in flight at routing, bandwidth %.4f ms "
                "per white piece, over %llu read waits\n", m->pa_beta, m->pa_gamma, m->pa_bw, (unsigned long long)m->pa_waits);
        for (int f = 0; f < 4; f++) fprintf(stderr, "stbl: pf fit %d: beta %.4f gamma %.4f\n", f, m->pa_fb[f][0], m->pa_fb[f][1]);
        static const char *src[3] = {"router", "stall", "router+2"}, *band[6] = {"0", "1", "2", "3", "4-5", "6+"};
        for (int k = 0; k < stbl_model::kPaB; k++) {
            const uint64_t *c = m->pa_cnt[k];
            if (!c[0] && !c[9]) continue;
            fprintf(stderr, "stbl: pf bucket %s rank %s %s: issued %llu, on time %llu, late %llu, taken %llu, unrouted read %llu, useful pieces %llu, "
                    "white pieces %llu, white in flight at routing %llu, polluting misses %llu, held back %llu, useful in flight %llu; value now %.4f ms per guess%s\n",
                    src[k / 12], band[k / 2 % 6], k % 2 ? "several" : "one", (unsigned long long)c[0], (unsigned long long)c[1],
                    (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
                    (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8], (unsigned long long)c[9],
                    (unsigned long long)m->pa_fly[k], pa_value(m, k), m->pa_off[k] ? " (off)" : "");
        }
    }
    if (m)
        fprintf(stderr, "stbl: prefetch abandoned %llu, dropped by the next guess %llu, promoted to demand %llu, promoted from background %llu, "
                "demoted %llu, issued early %llu; reader checks stopped at a prefetch cap: beside demand %llu, in flight %llu\n",
                (unsigned long long)m->pf_abandoned, (unsigned long long)m->pf_refined, (unsigned long long)m->pf_promo_dem,
                (unsigned long long)m->pf_promo_bg, (unsigned long long)m->pf_demoted, (unsigned long long)m->pf_early_n,
                (unsigned long long)(m->ur ? m->ur->held_wd.load() : 0), (unsigned long long)(m->ur ? m->ur->held_max.load() : 0));
    if (m)
        fprintf(stderr, "stbl: land-and-compute: gate / up launches before the expert's last piece %llu, early down launches %llu\n",
                (unsigned long long)m->land_gu, (unsigned long long)m->land_down);
    if (m) nursery_stats(m);  // STBL_NURSERY (experimental)
    if (m && m->pf_defer)
        fprintf(stderr, "stbl: prefetch staging: staged pieces %llu, dropped unused %llu, copied while the GPU waited %llu\n",
                (unsigned long long)m->pf_staged, (unsigned long long)m->pf_unused, (unsigned long long)m->pf_idle_copied);
    if (m && m->trace) {
        if (FILE *f = fopen(m->trace_path.c_str(), "w")) {
            std::lock_guard<std::mutex> lk(m->tr_mu);
            for (const auto &ev : m->tr) fprintf(f, "%.3f %c %d %d\n", ev.t, ev.k, ev.layer, ev.e);
            fclose(f);
        }
    }
    if (m) mg_close(m);  // STBL_MEMGUARD
    if (m) {
        {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            m->pf_stop = true;
        }
        m->pf_cv.notify_all();
        for (auto &t : m->pf_threads) t.join();
        if (m->ur) {
            {
                std::lock_guard<std::mutex> lk(m->ur->mu);
                m->ur->stop = true;
            }
            m->ur->cv.notify_all();
            m->ur->th.join();
            close(m->ur->fd);
        }
        if (m->gdec) gdec_close(m);  // STBL_GDEC: an x64 directory's decode threads and counts, after the reader
        if (m->ent) ent_close(m);  // STBL_ENT: its decode threads, after the reader
        if (m->recipe) m->recipe->close(m);
    }
    if (m && m->direct)
        for (int d : m->rfd) close(d);
    if (m && m->f12) {  // STBL_F12: buffered descriptors are the f12 files' own (the shards' are m->f's)
        if (!m->direct)
            for (size_t i = m->f12->shard0; i < m->rfd.size(); i++) close(m->rfd[i]);
        delete m->f12;
    }
    delete m;  // device memory is released with the process
}
