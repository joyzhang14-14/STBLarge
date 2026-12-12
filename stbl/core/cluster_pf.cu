// Cluster support: the layer-wise prefill split by position between the head and the expert worker.
// prefill.cuh includes it after the recipes' prefill parts and before core/prefill_pass.cu.
//
// Within a layer, a position's front half (mHC, attention, FFN input, routers, shared FFN) needs of the other positions
// only what their own inputs give: their KV rows, the compressor's latents and the index keys. So for a pass of n positions
// the head takes rows [0, M) and the worker rows [M, n), each with the kernels a single machine runs, sub-chunk for
// sub-chunk (M is a multiple of the sub-chunk, so both machines launch the same shapes):
//   head    exports the layer's input of every row (and the mixing coefficients) to the worker, then runs its own rows;
//   worker  computes the context of rows [0, M) (Recipe::pf_split_ctx: no attention, no output), then the whole front
//           half of rows [M, n), writes the layer's state as a pass does, and returns its rows' results;
//   head    imports them, then the routed experts, the sum and the back half of every row as before.
// The worker mirrors the sequence state (it has every row's KV, latents and keys), so the passes of one prefill that
// started at position 0 can all be split; a prefill that continues a sequence the worker has not seen runs on the head.
//
// The data moves by RDMA WRITE between pinned buffers (the control messages by SEND, on the same queue pair).
// STBL_PF_SPLIT: the worker's share of a pass's rows (default 0.4; 0: off). STBL_PF_SPLIT_MIN: the fewest rows of a pass
// that is split (default 512).

#ifdef STBL_HAVE_RDMA
struct ClPfBegin {  // kClPfBegin's payload, kClPfOk's (addr, rkey, err)
    uint64_t addr;
    uint32_t rkey, N, M, S, mode, P0, err, pad;
};

size_t cl_pf_bytes(const stbl_model *m, int n) {
    const Cfg &c = m->c;
    return (size_t)n * c.hc * c.dim * 4 + (size_t)n * c.hc * 4 + (size_t)n * (2 * c.experts + 2 * c.dim) * 4 + (64 << 20);
}

// Both bulk buffers of at least `bytes` (pinned; rx registered for the peer's writes).
void cl_bulk_alloc(Cluster &c, size_t bytes) {
    if (c.bulk_cap >= bytes) return;
    if (c.btx) {
        rdma_dereg_mr(c.btx_mr), rdma_dereg_mr(c.brx_mr);
        CK(cudaFreeHost(c.btx));
        CK(cudaFreeHost(c.brx));
    }
    bytes = (bytes + (64 << 20) - 1) / (64 << 20) * (64 << 20);
    CK(cudaMallocHost(&c.btx, bytes));
    CK(cudaMallocHost(&c.brx, bytes));
    if (!(c.btx_mr = rdma_reg_msgs(c.id, c.btx, bytes)) || !(c.brx_mr = rdma_reg_write(c.id, c.brx, bytes))) cl_fail("registering the prefill buffers with the NIC");
    c.bulk_cap = bytes;
}

// src [0, len) (btx, or the buffer of mr) into the peer's rx buffer; returns when the NIC has sent it all.
void cl_bulk_write(Cluster &c, size_t len, const uint8_t *src = nullptr, const ibv_mr *mr = nullptr) {
    const size_t piece = (size_t)256 << 20;
    if (!src) src = c.btx, mr = c.btx_mr;
    for (size_t at = 0; at < len; at += piece) {
        ibv_sge sge = {(uint64_t)(uintptr_t)(src + at), (uint32_t)std::min(piece, len - at), mr->lkey};
        ibv_send_wr wr = {}, *bad = nullptr;
        wr.opcode = IBV_WR_RDMA_WRITE, wr.sg_list = &sge, wr.num_sge = 1, wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = c.peer_addr + at, wr.wr.rdma.rkey = c.peer_rkey;
        if (ibv_post_send(c.id->qp, &wr, &bad)) cl_fail("posting a prefill write");
        ibv_wc wc;
        if (!cl_poll(c.id->send_cq, wc, 120)) throw std::runtime_error("cluster: a prefill write did not complete");
    }
}

// ---- head ------------------------------------------------------------------------------------------------------------

// The split of a pass of n rows at P0: the first row the worker takes, or n (no split).
int cl_pf_begin(stbl_model *m, PfState &p, int n) {
    Cluster *c = m->cl;
    static const double share = [] { const char *e = getenv("STBL_PF_SPLIT"); return e && e[0] ? atof(e) : 0.4; }();
    static const int min_n = [] { const char *e = getenv("STBL_PF_SPLIT_MIN"); return e && e[0] ? atoi(e) : 512; }();
    if (!c || c->worker || !c->pf_cap || c->pf_refused || share <= 0 || n < min_n || !m->recipe->pf_split() || m->dump_moe || m->dump_attn || p.dump)
        return n;
    if (!p.vl_mask.empty()) return n;  // image positions (stbl_dsv_prefill): the worker has neither their embeddings nor their mask
    const int P0 = m->pos, S = p.sub;
    if (P0 != 0 && (c->mirror_pos != P0 || c->mirror_epoch != m->seq_epoch)) return n;  // a sequence the worker has not followed (the position alone could match another session's)
    int M = (int)((double)n * (1 - share)) / S * S;
    M = std::max(S, std::min(M, (n - 1) / S * S));
    if (M >= n) return n;
    cl_bulk_alloc(*c, cl_pf_bytes(m, n));
    if (const size_t need = (size_t)n * m->c.dim * 4 + (size_t)n * m->c.topk * 8 + (size_t)m->c.experts * 8 + 4096; c->bxn_cap < need) {
        if (c->bxn) {
            rdma_dereg_mr(c->bxn_mr);
            CK(cudaFreeHost(c->bxn));
        }
        CK(cudaMallocHost(&c->bxn, need));
        if (!(c->bxn_mr = rdma_reg_msgs(c->id, c->bxn, need))) cl_fail("registering the prefill request buffer");
        c->bxn_cap = need;
    }
    c->seq++;
    ClMsg *h = cl_head(*c, kClPfBegin);
    ClPfBegin b = {(uint64_t)(uintptr_t)c->brx, c->brx_mr->rkey, (uint32_t)n, (uint32_t)M, (uint32_t)S, (uint32_t)pff_mode(), (uint32_t)P0, 0, 0};
    memcpy(h + 1, &b, sizeof b);
    cl_post_recv(*c);
    cl_send(*c, sizeof(ClMsg) + sizeof b);
    const size_t rlen = cl_recv(*c, 120);
    const ClMsg *r = (const ClMsg *)c->rbuf;
    ClPfBegin o = {};
    if (rlen >= sizeof(ClMsg) + sizeof o) memcpy(&o, r + 1, sizeof o);
    else o.err = 7;
    if (r->kind != kClPfOk || o.err) {
        fprintf(stderr, "stbl: cluster: the worker does not take a split prefill (code %u): the head runs them alone\n", o.err);
        c->pf_refused = true, c->mirror_pos = -1;
        return n;
    }
    c->peer_addr = o.addr, c->peer_rkey = o.rkey;
    c->pf_on = true, c->pf_t0 = std::chrono::steady_clock::now();
    return M;
}

// Layer il's input of every row to the worker: queued behind the stream, sent by a thread once it has been copied.
void cl_pf_export(stbl_model *m, PfState &p, int il, int n) {
    Cluster &c = *m->cl;
    int f32 = 0;
    const size_t len = m->recipe->pf_split_export(m, p, il, n, c.btx, &f32);
    CK(cudaEventRecord(c.ev, m->st));
    cl_post_recv(c);  // the worker's kClPfDone
    c.pf_err.clear();
    c.pf_thread = std::thread([&c, il, f32, len] {
        try {
            for (cudaError_t e; (e = cudaEventQuery(c.ev)) != cudaSuccess;) {
                if (e != cudaErrorNotReady) throw std::runtime_error(std::string("cudaEventQuery: ") + cudaGetErrorString(e));
                std::this_thread::yield();
            }
            cl_bulk_write(c, len);
            c.seq++;
            ClMsg *h = cl_head(c, kClPfLayer);
            h->il = il, h->n = f32;
            const uint64_t l64 = len;
            memcpy(h + 1, &l64, 8);
            cl_send(c, sizeof(ClMsg) + 8);
        } catch (const std::exception &e) {
            c.pf_err = e.what();
        }
    });
}

// The worker's rows [M, n) of layer il into the pass's buffers (queued on the stream; pf_pass synchronizes it before the
// next layer's export, so the receive buffer is not written again before these copies have run).
void cl_pf_import(stbl_model *m, PfState &p, int il, int n, int M) {
    Cluster &c = *m->cl;
    const Cfg &cf = m->c;
    const int S = p.sub, E = cf.experts, W = n - M;
    if (c.pf_thread.joinable()) c.pf_thread.join();
    if (!c.pf_err.empty()) throw std::runtime_error(c.pf_err);
    const auto t0 = std::chrono::steady_clock::now();
    cl_recv(c, 600);
    c.pf_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const ClMsg *r = (const ClMsg *)c.rbuf;
    if (r->kind != kClPfDone || (int)r->il != il) throw std::runtime_error("cluster: the worker's split prefill failed at layer " + std::to_string(il) + " (code " + std::to_string(r->aux) + ")");
    const uint8_t *src = c.brx;
    for (int j0 = M; j0 < n; j0 += S) {  // the FFN input of each sub-chunk: the routed experts' input from it
        const int sn = std::min(S, n - j0);
        CK(cudaMemcpyAsync(p.xn, src + (size_t)(j0 - M) * cf.dim * 4, (size_t)sn * cf.dim * 4, cudaMemcpyHostToDevice, m->st));
        m->recipe->pf_split_xq(m, p, il, j0, sn);
    }
    src += (size_t)W * cf.dim * 4;
    CK(cudaMemcpyAsync(p.shared + (size_t)M * cf.dim, src, (size_t)W * cf.dim * 4, cudaMemcpyHostToDevice, m->st));
    src += (size_t)W * cf.dim * 4;
    memcpy(p.scores_h + (size_t)M * E, src, (size_t)W * E * 4);
    src += (size_t)W * E * 4;
    memcpy(p.scores2_h + (size_t)M * E, src, (size_t)W * E * 4);
    src += (size_t)W * E * 4;
    m->recipe->pf_split_unpack(m, p, il, M, n, src);
}

// Head: rows j0 .. j0 + sn - 1's FFN input (p.xn) kept for the worker's routed experts.
void cl_pf_stash(stbl_model *m, PfState &p, int j0, int sn) {
    CK(cudaMemcpyAsync(m->cl->bxn + (size_t)j0 * m->c.dim * 4, p.xn, (size_t)sn * m->c.dim * 4, cudaMemcpyDeviceToHost, m->st));
}

// Head: layer il's routed experts that the worker holds (rem), with their (position, rank) pairs (by) and routing weights:
// the request goes out on a thread (the head's rows' FFN input, the experts, the pairs); cl_pf_exp_recv takes the outputs.
void cl_pf_exp_send(stbl_model *m, PfState &p, int il, int M, const std::vector<int> &rem, const std::vector<std::vector<std::pair<int, int>>> &by,
                    const std::vector<float> &wpair) {
    Cluster &c = *m->cl;
    const int K = m->c.topk;
    uint8_t *at = c.bxn + (size_t)M * m->c.dim * 4;
    uint32_t np = 0;
    c.pf_yi.clear();
    for (int e : rem) {
        const uint32_t rec[2] = {(uint32_t)e, (uint32_t)by[e].size()};
        memcpy(at, rec, 8), at += 8;
    }
    for (int e : rem)
        for (auto [j, i] : by[e]) {
            const uint32_t jj = (uint32_t)j;
            const float w = wpair[(size_t)j * K + i];
            memcpy(at, &jj, 4), memcpy(at + 4, &w, 4), at += 8;
            c.pf_yi.push_back(j * K + i), np++;
        }
    const size_t len = (size_t)(at - c.bxn);
    cl_post_recv(c);
    c.pf_err.clear();
    const uint32_t ne = (uint32_t)rem.size();
    c.pf_thread = std::thread([&c, il, len, ne, np] {
        try {
            cl_bulk_write(c, len, c.bxn, c.bxn_mr);
            c.seq++;
            ClMsg *h = cl_head(c, kClPfExp);
            h->il = il, h->n = ne, h->npairs = np;
            cl_send(c, sizeof(ClMsg));
        } catch (const std::exception &e) {
            c.pf_err = e.what();
        }
    });
    c.pf_xpairs += np;
}

// Head: the worker's pairs' outputs into their rows of p.eo (queued on the stream).
void cl_pf_exp_recv(stbl_model *m, PfState &p, int il) {
    Cluster &c = *m->cl;
    const int XW = m->c.xw;
    if (c.pf_thread.joinable()) c.pf_thread.join();
    if (!c.pf_err.empty()) throw std::runtime_error(c.pf_err);
    const auto t0 = std::chrono::steady_clock::now();
    cl_recv(c, 600);
    c.pf_xwait += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const ClMsg *r = (const ClMsg *)c.rbuf;
    const size_t np = c.pf_yi.size(), bytes = np * (size_t)XW * 2;
    if (r->kind != kClPfDone || (int)r->il != il || r->npairs != np || bytes > c.bulk_cap)
        throw std::runtime_error("cluster: the worker's routed experts of prefill layer " + std::to_string(il) + " failed (code " + std::to_string(r->aux) + ")");
    if (c.pf_stage_cap < bytes) {
        CK(cudaStreamSynchronize(m->st));
        if (c.pf_stage) CK(cudaFree(c.pf_stage));
        c.pf_stage_cap = bytes + bytes / 4;
        CK(cudaMalloc(&c.pf_stage, c.pf_stage_cap));
    }
    CK(cudaMemcpyAsync(c.pf_stage, c.brx, bytes, cudaMemcpyHostToDevice, m->st));
    std::vector<int> s(64);
    for (size_t q0 = 0; q0 < np; q0 += 64) {  // a bf16 row as XW / 2 floats
        const int cnt = (int)std::min<size_t>(64, np - q0);
        for (int t = 0; t < cnt; t++) s[t] = (int)(q0 + t);
        stbl_rows_copy((float *)p.eo, (const float *)c.pf_stage, c.pf_yi.data() + q0, s.data(), cnt, XW / 2, m->st);
    }
}

void cl_pf_end(stbl_model *m, int P0, int n, bool ok) {
    Cluster &c = *m->cl;
    if (!c.pf_on) return;
    c.pf_on = false;
    if (c.pf_thread.joinable()) c.pf_thread.join();
    try {
        c.seq++;
        ClMsg *h = cl_head(c, kClPfEnd);
        h->n = ok ? n : 0;
        cl_post_recv(c);
        cl_send(c, sizeof(ClMsg));
        cl_recv(c, 120);
        c.mirror_pos = ok ? P0 + n : -1, c.mirror_epoch = m->seq_epoch;
    } catch (...) {
        c.mirror_pos = -1;
        if (ok) throw;
    }
    if (ok) {
        c.pf_passes++, c.pf_rows += n;
        fprintf(stderr, "stbl: cluster: split prefill pass of %d rows in %.2f s; the host waited %.2f s for the worker's rows and %.2f s for its "
                "%llu routed expert pairs\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - c.pf_t0).count(), c.pf_wait,
                c.pf_xwait, (unsigned long long)c.pf_xpairs);
        c.pf_wait = c.pf_xwait = 0, c.pf_xpairs = 0;
    }
}

// ---- worker ----------------------------------------------------------------------------------------------------------


void cl_pf_reply(Cluster &c, ClKind kind, uint32_t il, uint32_t aux, const void *payload, size_t bytes) {
    ClMsg *r = cl_head(c, kind);
    r->il = il, r->aux = aux;
    if (bytes) memcpy(r + 1, payload, bytes);
    cl_post_recv(c);
    cl_send(c, sizeof(ClMsg) + bytes);
}

void cl_pf_worker(stbl_model *m, Cluster &c, const ClMsg &h, size_t len) {
    const Cfg &cf = m->c;
    PfState *pp = m->lwp;
    if (h.kind == kClPfBegin) {
        // Everything a peer sends is checked before it sizes or indexes anything here: the port has no authentication, so
        // the worker must stay memory-safe whatever arrives (docs/cluster/README.md, "Trust").
        ClPfBegin b = {};
        if (len >= sizeof(ClMsg) + sizeof b) memcpy(&b, c.rbuf + sizeof(ClMsg), sizeof b);
        ClPfBegin o = {};
        try {
            if (len < sizeof(ClMsg) + sizeof b) o.err = 6;
            else if (!pp || !m->recipe->pf_split()) o.err = 1;
            else if (pp->sub < 1 || b.S != (uint32_t)pp->sub) o.err = 2;
            else if (pp->cap < 1 || b.N < 1 || b.N > (uint32_t)pp->cap || b.M >= b.N || b.M % b.S) o.err = 3;
            else if (m->pos < 0 || m->ctx < 1 || b.P0 > (uint32_t)m->ctx || b.N > (uint32_t)m->ctx - b.P0 || (b.P0 != 0 && b.P0 != (uint32_t)m->pos)) o.err = 4;
            else if (c.pf_on) o.err = 5;
            else if (b.mode > 2) o.err = 7;  // not an STBL_PF_FAST mode
            if (!o.err) {
                if (b.P0 == 0) stbl_reset(m);
                pff_set((int)b.mode);
                pf_settle(m);
                pf_borrow(m, *pp, (int)b.N);
                cl_bulk_alloc(c, cl_pf_bytes(m, (int)b.N));
                c.peer_addr = b.addr, c.peer_rkey = b.rkey;
                c.pf_on = true, c.pf_N = (int)b.N, c.pf_M = (int)b.M;
                o.addr = (uint64_t)(uintptr_t)c.brx, o.rkey = c.brx_mr->rkey;
            }
        } catch (const std::exception &e) {
            fprintf(stderr, "stbl: cluster worker: split prefill refused: %s\n", e.what());
            o.err = 9;
        }
        return cl_pf_reply(c, kClPfOk, 0, o.err, &o, sizeof o);
    }
    if (h.kind == kClPfEnd) {
        if (c.pf_on) {
            PfState &p = *pp;
            if (h.n == (uint32_t)c.pf_N) {  // the pass succeeded on the head: the sequence moves by the pass's rows (never by a count the peer chose)
                m->undo.clear(), m->undo_used = 0, m->batch_n = 0, m->rec_pend = 0;
                m->pos += c.pf_N;
                m->batch_pos0 = m->pos;
            }
            pf_return(m, p);
            c.pf_on = false;
            fprintf(stderr, "stbl: cluster worker: split pass of %d rows, %d its own: the head's rows' context %.2f s, its own rows %.2f s, state and "
                    "packing %.2f s, the write back %.2f s; routed experts %.2f s, their write back %.2f s\n", c.pf_N, c.pf_N - c.pf_M, c.pf_tw[0],
                    c.pf_tw[1], c.pf_tw[2], c.pf_tw[3], c.pf_tw[4], c.pf_tw[5]);
            std::fill(c.pf_tw, c.pf_tw + 6, 0.0);
        }
        ClPfBegin o = {};
        return cl_pf_reply(c, kClPfOk, 0, 0, &o, sizeof o);
    }
    if (h.kind == kClPfExp) {  // the routed experts this worker holds, for every row of the pass
        uint32_t err = 0;
        uint64_t out = 0;
        try {
            if (!c.pf_on) throw std::runtime_error("no pass open");
            PfState &p = *pp;
            if (h.il >= (uint32_t)cf.layers || m->L[h.il].kind != LayerKind::kMoE) throw std::runtime_error("not a layer a split pass takes");
            if (h.n > (uint32_t)cf.experts || h.npairs > (uint64_t)c.pf_N * cf.topk ||
                (size_t)c.pf_M * cf.dim * 4 + 8 * (size_t)h.n + 8 * (size_t)h.npairs > c.bulk_cap || (size_t)h.npairs * cf.xw * 2 > c.bulk_cap)
                throw std::runtime_error("a request that does not fit the pass");
            const int il = (int)h.il, n = c.pf_N, M = c.pf_M, S = p.sub, ne = (int)h.n, np = (int)h.npairs, XW = cf.xw;
            auto tick = std::chrono::steady_clock::now();
            Layer &L = m->L[il];
            const ExpertOp &xo = *L.xop;
            const uint8_t *src = c.brx;
            for (int j0 = 0; j0 < M; j0 += S) {  // the head's rows' experts' input (this worker's own rows have theirs)
                const int sn = std::min(S, M - j0);
                CK(cudaMemcpyAsync(p.xn, src + (size_t)j0 * cf.dim * 4, (size_t)sn * cf.dim * 4, cudaMemcpyHostToDevice, m->st));
                m->recipe->pf_split_xq(m, p, il, j0, sn);
            }
            const uint32_t *rec = (const uint32_t *)(src + (size_t)M * cf.dim * 4), *pr = rec + 2 * (size_t)ne;
            std::vector<std::tuple<int, int, int, const uint8_t *>> items;  // first pair (in the request's order), pairs, slot
            int q0 = 0;
            for (int x = 0; x < ne; x++) {
                const int e = (int)rec[2 * x], cnt = (int)rec[2 * x + 1];
                auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
                if (it == m->ec.where.end()) throw std::runtime_error("an expert this worker does not hold");
                if (cnt < 1 || cnt > np - q0) throw std::runtime_error("a bad pair count");  // (0 <= q0 <= np: no overflow)
                const uint8_t *slot = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                for (int a0 = 0; a0 < cnt; a0 += 2048) items.emplace_back(q0 + a0, std::min(2048, cnt - a0), 0, slot);
                q0 += cnt;
            }
            if (q0 != np || np > n * cf.topk) throw std::runtime_error("a bad pair count");
            for (size_t a = 0; a < items.size();) {
                std::vector<const uint8_t *> gslot;
                std::vector<int> gq0, gcnt;
                int q = 0, widest = 0;
                CK(cudaStreamSynchronize(m->st));  // the pinned pair arrays are rewritten
                p.mats_used = 0;
                while (a < items.size() && gslot.size() < 64 && q + std::get<1>(items[a]) <= p.pairs_cap) {
                    const auto &[g0, cnt, unused, slot] = items[a++];
                    (void)unused;
                    gslot.push_back(slot), gq0.push_back(q), gcnt.push_back(cnt);
                    widest = std::max(widest, cnt);
                    for (int t = 0; t < cnt; t++, q++) {  // g0 + t < np: the pair arrays [np], the output rows
                        uint32_t j;
                        float w;
                        memcpy(&j, pr + 2 * (size_t)(g0 + t), 4), memcpy(&w, pr + 2 * (size_t)(g0 + t) + 1, 4);
                        if (j >= (uint32_t)n) throw std::runtime_error("a pair past the pass");
                        p.xi_h[q] = (int)j, p.yi_h[q] = g0 + t, p.wts_h[q] = w;  // the output row: the pair's place in the request
                    }
                }
                if (gslot.empty()) throw std::runtime_error("an expert's pairs do not fit the pass's pair arrays");
                CK(cudaMemcpyAsync(p.xi, p.xi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                CK(cudaMemcpyAsync(p.yi, p.yi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                CK(cudaMemcpyAsync(p.wts, p.wts_h, q * sizeof(float), cudaMemcpyHostToDevice, m->st));
                const ExpertBatch b{(int)gslot.size(), widest, q, gslot.data(), gq0.data(), gcnt.data()};
                xo.batch(m, p, L.xs, b, cf.swiglu_limit, m->st);
            }
            out = (uint64_t)np * XW * 2;
            CK(cudaMemcpyAsync(c.btx, p.eo, out, cudaMemcpyDeviceToHost, m->st));
            pf_sync(m, p);
            c.pf_tw[4] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
            tick = std::chrono::steady_clock::now();
            cl_bulk_write(c, out);
            c.pf_tw[5] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();
        } catch (const std::exception &e) {
            fprintf(stderr, "stbl: cluster worker: prefill experts of layer %u: %s\n", h.il, e.what());
            err = 8;
        }
        ClMsg *r = cl_head(c, err ? kClErr : kClPfDone);
        r->il = h.il, r->aux = err, r->npairs = h.npairs;
        cl_post_recv(c);
        cl_send(c, sizeof(ClMsg));
        return;
    }
    // kClPfLayer
    uint32_t err = 0;
    uint64_t out = 0;
    try {
        if (!c.pf_on) throw std::runtime_error("no pass open");
        PfState &p = *pp;
        if (h.il >= (uint32_t)cf.layers || m->L[h.il].kind != LayerKind::kMoE) throw std::runtime_error("not a layer a split pass takes");
        const int il = (int)h.il, n = c.pf_N, M = c.pf_M, S = p.sub, E = cf.experts, W = n - M;
        const bool f32 = h.n != 0;
        Layer &l = m->L[il];
        pff_layer(m);
        const uint8_t *hsrc = c.brx + m->recipe->pf_split_load(m, p, il, c.brx, n);
        m->recipe->pf_layer(m, p, il, n);
        uint8_t *xn_out = c.btx, *sh_out = xn_out + (size_t)W * cf.dim * 4, *sc_out = sh_out + (size_t)W * cf.dim * 4, *sc2_out = sc_out + (size_t)W * E * 4;
        auto tick = std::chrono::steady_clock::now();
        auto lap = [&](int k) {  // (synchronizes: the worker has nothing else queued)
            CK(cudaStreamSynchronize(m->st));
            const auto now = std::chrono::steady_clock::now();
            c.pf_tw[k] += std::chrono::duration<double>(now - tick).count();
            tick = now;
        };
        for (int j0 = 0; j0 < n; j0 += S) {
            const int sn = std::min(S, n - j0);
            m->recipe->pf_split_input(m, p, il, j0, sn, hsrc, f32);
            if (j0 < M) {
                m->recipe->pf_split_ctx(m, p, il, j0, sn, n);
                if (j0 + S >= M) lap(0);
                continue;
            }
            m->recipe->pf_front(m, p, il, j0, sn, n);
            CK(cudaMemcpyAsync(xn_out + (size_t)(j0 - M) * cf.dim * 4, p.xn, (size_t)sn * cf.dim * 4, cudaMemcpyDeviceToHost, m->st));
            if (l.gate16) stbl_pf_strided(p.router, l.gate16, 1, nullptr, p.xn, cf.dim, E, E, cf.dim, sn, 0, 0, m->st);
            else stbl_pf_strided(p.router, l.gate_w, 0, nullptr, p.xn, cf.dim, E, E, cf.dim, sn, 0, 0, m->st);
            route_scores(cf.router, p.router, sn * E, m->st);
            CK(cudaMemcpyAsync(sc_out + (size_t)(j0 - M) * E * 4, p.router, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
            if (il + 1 < cf.layers) {
                const Layer &nx = m->L[il + 1];
                if (nx.gate16) stbl_pf_strided(p.router2, nx.gate16, 1, nullptr, p.xn, cf.dim, E, E, cf.dim, sn, 0, 0, m->st);
                else stbl_pf_strided(p.router2, nx.gate_w, 0, nullptr, p.xn, cf.dim, E, E, cf.dim, sn, 0, 0, m->st);
                CK(cudaMemcpyAsync(sc2_out + (size_t)(j0 - M) * E * 4, p.router2, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
            }
            m->recipe->pf_shared(m, p, il, j0, sn);
        }
        lap(1);
        pf_write_state(m, p, il, n);
        CK(cudaMemcpyAsync(sh_out, p.shared + (size_t)M * cf.dim, (size_t)W * cf.dim * 4, cudaMemcpyDeviceToHost, m->st));
        uint8_t *rest = sc2_out + (size_t)W * E * 4;
        out = (uint64_t)(rest - c.btx) + m->recipe->pf_split_pack(m, p, il, M, n, rest);
        pf_sync(m, p);
        m->ds_tick++;
        lap(2);
        cl_bulk_write(c, out);
        lap(3);
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl: cluster worker: split prefill layer %u: %s\n", h.il, e.what());
        err = 8;
    }
    cl_pf_reply(c, err ? kClErr : kClPfDone, h.il, err, &out, 8);
}

void cl_pf_return(stbl_model *m) { pf_return(m, *m->lwp); }
const bool g_cl_pf_hooked = (g_cl_pf_worker = cl_pf_worker, g_cl_pf_return = cl_pf_return, true);
#else  // built without the headers: the mode is refused, everything else runs as before
int cl_pf_begin(stbl_model *, PfState &, int n) { return n; }
void cl_pf_export(stbl_model *, PfState &, int, int) {}
void cl_pf_import(stbl_model *, PfState &, int, int, int) {}
void cl_pf_stash(stbl_model *, PfState &, int, int) {}
void cl_pf_exp_send(stbl_model *, PfState &, int, int, const std::vector<int> &, const std::vector<std::vector<std::pair<int, int>>> &, const std::vector<float> &) {}
void cl_pf_exp_recv(stbl_model *, PfState &, int) {}
void cl_pf_end(stbl_model *, int, int, bool) {}
#endif
