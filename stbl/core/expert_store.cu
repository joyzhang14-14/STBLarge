// split_engine.py: stbl/model.cu lines 1582-2013, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// A slot to fill: never used, freed by a cancelled prefetch, or the least recently used one that no
// prefetch is still reading into.
int take_slot(stbl_model *m) {
    ExpertCache &ec = m->ec;
    if (!m->free_slots.empty()) {
        const int s = m->free_slots.back();
        m->free_slots.pop_back();
        return s;
    }
    if (m->next_slot < ec.slots) return m->next_slot++;
    // STBL_EVICT_TAIL: the lowest decayed use count of the tail (never used: at once), read over a contiguous copy of the list
    // (core/evict_scan.cu)
    auto best = evs_scan(m);
    if (best == ec.lru.end())
        throw std::runtime_error("every expert cache slot is being read into: none of the " + std::to_string(ec.slots) + " slots can be "
                                 "evicted (the current call's experts, STBL_WAVE's pinned next-layer experts, prefetches still "
                                 "reading, or lent to the layer-wise prefill); a larger "
                                 "STBL_CACHE_MAX_GIB, or fewer prefetches (STBL_PREFETCH, STBL_SPEC_CAP)");
    const uint64_t key = *best;
    trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
    if (m->pf_adapt && ++m->pa_evn && m->pa_by >= 0) {  // STBL_PF_ADAPT: evicted for a prefetch
        if (m->pa_evicted.size() >= 8192) m->pa_evicted.clear();
        m->pa_evicted[key] = {m->pa_by, m->pa_evn};
    }
    if (auto job = m->pf_jobs.find(key); job != m->pf_jobs.end()) {
        pf_fate(m, *job->second, 2);  // evicted before its layer routed it
        m->pf_jobs.erase(job);
    }
    const int s = ec.where[key].first;
    ec.where.erase(key);
    ec.lru.erase(best);
    return s;
}

// Whether two layers' experts have the same segments (the file offsets aside).
bool same_layout(const ExpertLayout &a, const ExpertLayout &b) {
    if (a.nseg != b.nseg || a.matrices != b.matrices || a.slot != b.slot) return false;
    for (int p = 0; p < a.nseg; p++) {
        const ExpSeg &x = a.seg[p], &y = b.seg[p];
        if (x.at != y.at || x.bytes != y.bytes || x.scale_at != y.scale_at || x.sdiv != y.sdiv || x.mat != y.mat ||
            x.cs_at != y.cs_at || x.cs_bytes != y.cs_bytes)
            return false;
    }
    return true;
}

// The checks the core makes of a recipe's segment table: segments that fit the slot and the reader's stage.
void check_layout(const ExpertLayout &xs, const std::string &what) {
    bool ok = xs.nseg > 0 && xs.nseg <= kExpSegs && xs.matrices > 0 && xs.matrices <= 3;
    for (int p = 0; ok && p < xs.nseg; p++) {
        const ExpSeg &g = xs.seg[p];
        ok = (g.sdiv == 0 || (g.sdiv >= 16 && g.bytes % g.sdiv == 0)) && g.at + g.bytes <= xs.slot &&
             (!g.sdiv || g.scale_at + g.bytes / g.sdiv <= xs.slot) && g.mat >= 0 && g.mat < xs.matrices &&
             (!g.cs_bytes || (!g.sdiv && xs.cs_host[p] && g.cs_at + g.cs_bytes <= xs.slot));
    }
    if (!ok) throw std::runtime_error(what + ": unexpected expert segment table");
}

// Appends the reads of expert e of a layer to `ps`, landing at dst, segment by segment (its segment table, Layer::xs): runs
// of at most `piece` code bytes, each with its codes' scales when the segment has them (DeepSeek: at most piece / 16
// blocks of 32 values, each its FP4 codes and their scales; a matrix's region of the slot holds its codes, then its scales).
// STBL_NURSERY (ns; generic: experimental, core/nursery.cu): dst is ns->base, the scales go to ns->scale.
void expert_pieces(const stbl_model *m, int layer, int e, uint8_t *dst, std::vector<Piece> &ps, uint64_t piece = kPiece,
                   const NurSlot *ns = nullptr) {
    const ExpertLayout &xs = *m->xg[layer].xs;  // the draft head's groups follow the layers
    const bool dir = m->dslot && !ns && dst >= m->ec.mem && dst < m->ec.mem + (uint64_t)m->ec.slots * m->ec.slot_bytes;
    for (int p = 0; p < xs.nseg; p++) {
        const ExpSeg &g = xs.seg[p];
        const ExpSrc &x = xs.src[p][e];
        const uint64_t u = g.sdiv ? g.sdiv : 1, units = g.bytes / u;  // units: scale bytes (or bytes)
        uint64_t step = piece / u;
        if (!g.sdiv && units % step && units % step <= step / 2) {  // a short last piece (Hy4-flash's 4.5 MiB down: 2 + 2 + 0.5 MiB):
            const uint64_t n = units / step + 1;                    // n even pieces instead, 4 KiB multiples
            step = (units + n - 1) / n;
            step = (step + 4095) / 4096 * 4096;
        }
        if (g.cs_bytes && ns) throw std::runtime_error("STBL_NURSERY: experts with resident companion scales are not supported");
        for (uint64_t b = 0; b < units; b += step) {
            const uint64_t nb = std::min(step, units - b);
            ps.push_back({dst + g.at + b * u, m->rfd[x.shard], x.w + b * u, nb * u, g.sdiv ? x.s + b : 0, (int16_t)layer,
                          (int16_t)e, !g.sdiv ? nullptr : ns ? ns->scale[p] + b : dst + g.scale_at + b, ns != nullptr, g.mat,
                          dir, g.sdiv ? nb : 0});
            if (g.cs_bytes && b == 0) {  // the segment's resident companion scales land with its first piece
                Piece &pc = ps.back();
                pc.sdst = dst + g.cs_at, pc.sbytes = g.cs_bytes, pc.shost = xs.cs_host[p] + (uint64_t)e * g.cs_bytes;
            }
        }
    }
}

// STBL_NURSERY (experimental, default off; core/nursery.cu)
void nur_unmap(stbl_model *m, int s);
bool nur_fits(const stbl_model *m, int layer, int e);
NurSlot &nur_assign(stbl_model *m, int s, int layer, int e, int uses);
int nur_take(stbl_model *m);

// An expert is in the cache or (STBL_NURSERY) the nursery.
bool resident(const stbl_model *m, uint64_t key) {
    if (m->cl && cl_owns(m, (int)(key >> 32), (int)(uint32_t)key)) return true;  // cluster support: the worker's (never read here)
    return m->ec.where.count(key) || m->nur_where.count(key);
}

// A prefetch's expert leaves the cache or the nursery, its slot free now or (abandoned reads) once its pieces have landed.
void job_unmap(stbl_model *m, uint64_t key, const PfJob &jb, bool now) {
    if (jb.nur) {
        nur_unmap(m, jb.slot);
        if (now) m->nur_free.push_back(jb.slot);
        return;
    }
    auto w = m->ec.where.find(key);
    if (now) m->free_slots.push_back(w->second.first);
    m->ec.lru.erase(w->second.second);
    m->ec.where.erase(w);
    if (m->evs) evs_drop(m, key);
}

// STBL_PF_ADAPT: a bucket's decayed counts take one more observation (issued, useful pieces, white pieces, white in flight,
// polluting misses).
void pa_note(stbl_model *m, int k, double iss, double use, double white, double ahead, double poll) {
    constexpr double d = 0.99;  // about 70 observations' half-life
    const double x[5] = {iss, use, white, ahead, poll};
    for (int i = 0; i < 5; i++) m->pa_dec[k][i] = m->pa_dec[k][i] * d + x[i];
}

// STBL_PF_ADAPT: a bucket's net value per guess issued (ms, decayed counts, current prices).
double pa_value(const stbl_model *m, int k, bool total = false) {
    const double *q = m->pa_dec[k];
    const double v = q[1] * m->pa_beta - q[2] * m->pa_bw - q[3] * m->pa_gamma - q[4] * 9 * m->pa_beta;
    return total ? v : v / std::max(q[0], 1e-9);
}

// STBL_PF_ADAPT: the read wait of a layer (ms) against its awaited pieces x and the white pieces in flight at its routing z:
// decayed least squares of y ~ a + beta x + gamma z (STBL_PA_CAL: the fit), kept to sane ranges until 200 waits are in.
void pa_fit(stbl_model *m, double xd, double xp, double z, bool sev, double y) {
    constexpr double d = 0.998;
    const double r[4][5] = {{1, xd + xp, z}, {1, (double)sev, xd + xp, z}, {1, (double)sev, xd, xp, z},
                            {1, xd + xp, std::max(0.0, z - 3)}};
    const int K[4] = {3, 4, 5, 3}, bi[4] = {1, 2, 2, 1}, gi[4] = {2, 3, 4, 2};
    ++m->pa_waits;
    for (int f = 0; f < 4; f++) {
        double(*g)[7] = m->pa_g[f];
        const int k = K[f];
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) g[i][j] = g[i][j] * d + r[f][i] * r[f][j];
            g[i][k] = g[i][k] * d + r[f][i] * y;
        }
        if (m->pa_waits < 200) continue;
        double a[6][7];
        memcpy(a, g, sizeof a);
        bool ok = true;
        for (int i = 0; i < k && ok; i++) {
            int pv = i;
            for (int j = i + 1; j < k; j++)
                if (fabs(a[j][i]) > fabs(a[pv][i])) pv = j;
            if (fabs(a[pv][i]) < 1e-9) {
                ok = false;
                break;
            }
            for (int c = 0; c <= k; c++) std::swap(a[i][c], a[pv][c]);
            for (int j = 0; j < k; j++) {
                if (j == i) continue;
                const double fj = a[j][i] / a[i][i];
                for (int c = 0; c <= k; c++) a[j][c] -= fj * a[i][c];
            }
        }
        if (ok) m->pa_fb[f][0] = a[bi[f]][k] / a[bi[f]][bi[f]], m->pa_fb[f][1] = a[gi[f]][k] / a[gi[f]][gi[f]];
    }
    if (m->pa_waits < 200) return;
    const int f = m->pa_cal & 3;
    m->pa_beta = std::min(1.0, std::max(0.02, m->pa_fb[f][0]));
    m->pa_gamma = m->pa_cal & 16 ? 0.0 : std::min(2 * m->pa_beta, std::max(0.0, m->pa_fb[f][1]));
}

// STBL_PF_ADAPT: whether a guess of bucket k is read.
bool pa_admit(stbl_model *m, int k) {
    if (m->pa_off[k]) {
        m->pa_cnt[k][9]++;
        return false;
    }
    if (m->pf_adapt < 2 || m->pa_dec[k][0] < 16 || pa_value(m, k) > 0 || ++m->pa_tick[k] % 16 == 0) return true;
    m->pa_cnt[k][9]++;
    return false;
}

// Cache slot of expert e of a layer, in *ptr. Returns 0 when its bytes are there; 1 when they were
// appended to `ps` (the caller reads them before the slot is used); 2 when a prefetch is still reading
// them (the caller waits for *job, and reads job->ps itself if that read failed). STBL_NURSERY: or its nursery slot (a miss
// with `nursery` goes there when one can be had).
int expert(stbl_model *m, int layer, int e, std::vector<Piece> &ps, const uint8_t **ptr, std::shared_ptr<PfJob> *job,
           bool nursery = false) {
    ExpertCache &ec = m->ec;
    const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
    auto it = ec.where.find(key);
    NurSlot *ns = nullptr;
    if (it == ec.where.end() && m->nur_n)
        if (auto nt = m->nur_where.find(key); nt != m->nur_where.end()) ns = &m->nur[nt->second];
    if (it != ec.where.end() || ns) {
        if (ns) {
            ns->uses++, ns->tick = m->nur_tick;
            *ptr = ns->base;
        } else {
            ec.lru.splice(ec.lru.begin(), ec.lru, it->second.second);
            if (m->evs) evs_front(m, key, it->second.first);
            m->ds_use[it->second.first] = m->ds_tick;  // read by the current call (its callers mark it too)
            *ptr = ec.mem + (uint64_t)it->second.first * ec.slot_bytes;
        }
        auto jt = m->pf_jobs.find(key);
        if (jt == m->pf_jobs.end()) {
            ec.hits++;
            m->nur_stat[2] += ns != nullptr;
            trace_ev(m, ns ? 'N' : 'H', layer, e);
            return 0;
        }
        std::shared_ptr<PfJob> jb = jt->second;
        m->pf_jobs.erase(jt);
        const bool main = layer < m->c.layers;
        // STBL_PF_NOTAKE=1 (default 0; the paper's ablation): a main-model prefetch not yet started is not taken over by the demand
        // reads: it keeps its place in the prefetch queue, and the layer waits for it as for one being read (state 0 or 1)
        const bool queued = m->pf_notake && main && !jb->bg && m->ur;
        int state = queued ? jb->state.load() : 0;
        if ((!queued && jb->state.compare_exchange_strong(state, 5)) || state == 4) {  // not started, or failed
            ps.insert(ps.end(), jb->ps.begin(), jb->ps.end());
            ec.misses++;
            m->blk[1] += main;
            trace_ev(m, 'T', layer, e);
            return 1;
        }
        ec.hits++;
        pf_fate(m, *jb, 1);
        if (state == 2) {
            m->pf[1]++;
            trace_ev(m, 'A', layer, e);
            return 0;
        }
        m->pf[2]++;
        m->blk[2] += main;
        trace_ev(m, 'I', layer, e);
        if (m->pf_defer) {
            jb->urgent = true;
            m->ur->cv.notify_all();
        }
        if (m->pf_dem && m->ur && state == 1) {
            pf_demand(m, jb);
        } else if (jb->bg) {
            {
                std::lock_guard<std::mutex> lk(m->pf_mu);
                pf_promote(m, jb, true);
            }
            if (m->ur) m->ur->cv.notify_all();
        }
        *job = jb;
        return 2;
    }
    ec.misses++;
    if (m->pf_adapt)  // STBL_PF_ADAPT: a miss on an expert evicted for a prefetch's slot
        if (auto pt = m->pa_evicted.find(key); pt != m->pa_evicted.end()) {
            const int bb = pt->second.first;
            if (m->pa_evn - pt->second.second <= 8) {
                m->pa_cnt[bb][8]++;
                pa_note(m, bb, 0, 0, 0, 0, 1);
            }
            m->pa_evicted.erase(pt);
        }
    m->blk[0] += layer < m->c.layers;
    trace_ev(m, 'M', layer, e);
    if (nursery && m->nur_n && nur_fits(m, layer, e)) {
        if (const int s = nur_take(m); s >= 0) {
            NurSlot &x = nur_assign(m, s, layer, e, 1);
            expert_pieces(m, layer, e, x.base, ps, kPiece, &x);
            m->nur_stat[0]++;
            *ptr = x.base;
            return 1;
        }
        m->nur_stat[6]++;
    }
    uint8_t *dst = ec.mem + (uint64_t)take_slot(m) * ec.slot_bytes;
    expert_pieces(m, layer, e, dst, ps);
    ec.lru.push_front(key);
    ec.where[key] = {(int)((dst - ec.mem) / ec.slot_bytes), ec.lru.begin()};
    if (m->evs) evs_front(m, key, (int)((dst - ec.mem) / ec.slot_bytes));
    m->ds_use[(dst - ec.mem) / ec.slot_bytes] = m->ds_tick;
    *ptr = dst;
    return 1;
}
