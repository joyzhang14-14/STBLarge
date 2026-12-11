// Cluster support: the expert worker's transport, the head's remote call and the worker's loop (core/cluster.h).
// model.cu includes it before core/moe_sched.cu, inside the anonymous namespace.

float *dalloc(size_t n);  // core/engine_util.cu
// The worker's side of the split prefill (core/cluster_pf.cu sets it: that file is in the prefill's own namespace).
void (*g_cl_pf_worker)(stbl_model *m, Cluster &c, const ClMsg &h, size_t len) = nullptr;
void (*g_cl_pf_return)(stbl_model *m) = nullptr;
void pf_return_hook(stbl_model *m) { if (g_cl_pf_return) g_cl_pf_return(m); }

#ifdef STBL_HAVE_RDMA
[[noreturn]] void cl_fail(const std::string &what) { throw std::runtime_error("cluster: " + what + " (" + strerror(errno) + ")"); }

size_t cl_cap(const stbl_model *m) {
    const Cfg &c = m->c;
    const size_t req = sizeof(ClMsg) + (size_t)kMaxPos * std::max(c.dim, c.xw) * 4 + (size_t)kMaxPos * c.topk * sizeof(ClPair);
    const size_t rep = std::max(sizeof(ClMsg) + (size_t)kMaxPos * c.topk * c.xw * 4, sizeof(ClMsg) + ((size_t)c.layers * c.experts + 7) / 8);
    return (std::max(req, rep) + 4095) / 4096 * 4096;
}

void cl_buffers(stbl_model *m, Cluster &c) {
    if (!c.sbuf) {
        c.cap = cl_cap(m);
        CK(cudaMallocHost(&c.sbuf, c.cap));
        CK(cudaMallocHost(&c.rbuf, c.cap));
        memset(c.sbuf, 0, c.cap), memset(c.rbuf, 0, c.cap);
        CK(cudaEventCreateWithFlags(&c.ev, cudaEventDisableTiming));
        CK(cudaEventCreate(&c.ev_a));
        CK(cudaEventCreate(&c.ev_b));
    }
    if (!(c.smr = rdma_reg_msgs(c.id, c.sbuf, c.cap)) || !(c.rmr = rdma_reg_msgs(c.id, c.rbuf, c.cap))) cl_fail("registering the buffers with the NIC");
}

ibv_qp_init_attr cl_qp_attr() {
    ibv_qp_init_attr a = {};
    a.cap.max_send_wr = 16, a.cap.max_recv_wr = 4, a.cap.max_send_sge = 1, a.cap.max_recv_sge = 1;
    a.qp_type = IBV_QPT_RC, a.sq_sig_all = 1;
    return a;
}

void cl_post_recv(Cluster &c) {
    if (rdma_post_recv(c.id, nullptr, c.rbuf, c.cap, c.rmr)) cl_fail("posting a receive");
}

// One completion of cq, polled without sleeping; false when none came within `seconds` (0: one look).
bool cl_poll(ibv_cq *cq, ibv_wc &wc, double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t spins = 0;; spins++) {
        const int k = ibv_poll_cq(cq, 1, &wc);
        if (k < 0) cl_fail("polling for a completion");
        if (k == 1) {
            if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error(std::string("cluster: the link failed: ") + ibv_wc_status_str(wc.status));
            return true;
        }
        if (seconds <= 0) return false;
        if ((spins & 1023) == 1023 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
    }
}

void cl_send(Cluster &c, size_t len) {
    if (rdma_post_send(c.id, nullptr, c.sbuf, len, c.smr, 0)) cl_fail("posting a send");
    ibv_wc wc;
    if (!cl_poll(c.id->send_cq, wc, 30)) throw std::runtime_error("cluster: a send did not complete in 30 s");
}

// The next message into rbuf (its header checked); its length. seconds: how long to wait (a worker waits without limit: < 0).
size_t cl_recv(Cluster &c, double seconds) {
    ibv_wc wc;
    while (!cl_poll(c.id->recv_cq, wc, seconds < 0 ? 1.0 : seconds)) {
        if (seconds >= 0) throw std::runtime_error("cluster: no answer from the other machine in " + std::to_string((int)seconds) + " s");
        // a worker waiting for its head: has the head gone? (its disconnect is an event on the connection's own channel)
        rdma_cm_event *ev;
        if (rdma_get_cm_event(c.id->channel, &ev) == 0) {
            const bool gone = ev->event == RDMA_CM_EVENT_DISCONNECTED || ev->event == RDMA_CM_EVENT_DEVICE_REMOVAL;
            rdma_ack_cm_event(ev);
            if (gone) throw std::runtime_error("the head's connection closed");
        }
    }
    const ClMsg *h = (const ClMsg *)c.rbuf;
    if (wc.byte_len < sizeof(ClMsg) || h->magic != kClMagic) throw std::runtime_error("cluster: a message that is not this protocol's");
    return wc.byte_len;
}

ClMsg *cl_head(Cluster &c, ClKind kind) {
    ClMsg *h = (ClMsg *)c.sbuf;
    *h = ClMsg{kClMagic, kind, c.seq, 0, 0, 0, 0, 0};
    return h;
}

// ---- head ------------------------------------------------------------------------------------------------------------

// STBL_CLUSTER_WORKER=ADDR:PORT at open: connect to the worker and take its share (per_layer) from its answer.
size_t cl_pf_bytes(const stbl_model *m, int n);  // core/cluster_pf.cu

// What a head's split prefill holds besides the expert cache (core/cluster_pf.cu): its two pinned bulk buffers, the request
// buffer and the stage of the worker's expert rows, at the largest pass (cap positions: STBL_PREFILL_MAX). The load keeps it out of the
// cache when STBL_CLUSTER_WORKER is set and a pass can be split; 0 otherwise. (Without it a 16,384-position pass on a 128 GB
// DGX Spark with DeepSeek-V4.1-Flash at the default headroom ended in the kernel's out-of-memory kill.)
double cl_pf_load_reserve_gib(const stbl_model *m, int cap) {
    const char *w = getenv("STBL_CLUSTER_WORKER"), *sh = getenv("STBL_PF_SPLIT"), *mn = getenv("STBL_PF_SPLIT_MIN");
    if (!w || !w[0] || cap < 1 || !m->recipe->pf_split() || (sh && sh[0] && atof(sh) <= 0)) return 0;
    const size_t n = (size_t)cap;
    if ((int)n < (mn && mn[0] ? atoi(mn) : 512)) return 0;
    const size_t bulk = (cl_pf_bytes(m, (int)n) + (64 << 20) - 1) / (64 << 20) * (64 << 20);
    const size_t req = n * m->c.dim * 4 + n * m->c.topk * 8 + (size_t)m->c.experts * 8 + 4096;
    const size_t stage = n * m->c.topk * m->c.xw * 2 * 5 / 4;  // every pair of the pass, with the stage's quarter of slack
    return (double)(2 * bulk + req + stage) / (double)(1LL << 30);
}

void cl_connect(stbl_model *m, const char *where) {
    std::string addr(where);
    const size_t colon = addr.rfind(':');
    if (colon == std::string::npos) throw std::runtime_error("STBL_CLUSTER_WORKER wants ADDR:PORT");
    const std::string port = addr.substr(colon + 1);
    addr.resize(colon);
    Cluster *c = new Cluster();
    m->cl = c;
    rdma_addrinfo hints = {}, *res = nullptr;
    hints.ai_port_space = RDMA_PS_TCP;
    if (rdma_getaddrinfo(addr.c_str(), port.c_str(), &hints, &res)) cl_fail("no RDMA route to " + addr);
    ibv_qp_init_attr qa = cl_qp_attr();
    const int rc = rdma_create_ep(&c->id, res, nullptr, &qa);
    rdma_freeaddrinfo(res);
    if (rc) cl_fail("creating the RDMA endpoint");
    cl_buffers(m, *c);
    cl_post_recv(*c);
    if (rdma_connect(c->id, nullptr)) cl_fail("connecting to the worker at " + std::string(where));
    ClMsg *h = cl_head(*c, kClHello);
    h->il = m->c.layers, h->n = m->c.experts, h->npairs = m->c.topk, h->xw = m->c.xw;
    cl_send(*c, sizeof(ClMsg));
    const size_t len = cl_recv(*c, 30);
    const ClMsg *r = (const ClMsg *)c->rbuf;
    const size_t bits = ((size_t)m->c.layers * m->c.experts + 7) / 8;
    if (r->kind != kClInfo || (int)r->il != m->c.layers || (int)r->n != m->c.experts || (int)r->npairs != m->c.topk || (int)r->xw != m->c.xw ||
        len != sizeof(ClMsg) + bits)
        throw std::runtime_error("cluster: the worker holds another model");
    c->owned = (int)r->aux;
    c->pf_cap = (r->seq & 1) != 0;  // the worker can take part of a prefill
    c->own.assign(c->rbuf + sizeof(ClMsg), c->rbuf + sizeof(ClMsg) + bits);
    fprintf(stderr, "stbl: cluster: worker at %s holds %d of the %d routed experts (%.1f GiB); message buffers %zu KiB\n", where, c->owned,
            m->c.layers * m->c.experts, (double)c->owned * m->ec.slot_bytes / (1 << 30), c->cap >> 10);
}

// The request for layer il's pairs on the worker's experts: the expert input is copied to the send buffer behind what the
// stream has queued (moe_xq is written by then), the pairs go in beside it. cl_pump sends it once that copy has run.
void cl_stage(stbl_model *m, int il, int n, std::vector<ClPair> &&pairs) {
    Cluster &c = *m->cl;
    const int XW = m->c.xw;
    if (c.ev_pending) {  // the last call: how long the stream had nothing between its own experts and the worker's rows
        float ms = 0;
        if (cudaEventElapsedTime(&ms, c.ev_a, c.ev_b) == cudaSuccess) c.idle_ms += ms;
        c.ev_pending = false;
    }
    c.seq++;
    ClMsg *h = cl_head(c, kClReq);
    h->il = il, h->n = n, h->npairs = (uint32_t)pairs.size(), h->xw = XW;
    uint8_t *p = c.sbuf + sizeof(ClMsg);
    CK(cudaMemcpyAsync(p, m->moe_xq, (size_t)n * XW * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaEventRecord(c.ev, m->st));
    memcpy(p + (size_t)n * XW * 4, pairs.data(), pairs.size() * sizeof(ClPair));
    c.send_len = sizeof(ClMsg) + (size_t)n * XW * 4 + pairs.size() * sizeof(ClPair);
    c.pairs = std::move(pairs);
    c.staged = true, c.sent = false;
    c.calls++, c.npairs += c.pairs.size();
}

// Sends the staged request once its input has been copied; wait: block for that copy. True once it is sent.
bool cl_pump(stbl_model *m, bool wait) {
    Cluster &c = *m->cl;
    if (!c.staged || c.sent) return c.sent;
    if (wait) {
        const auto t0 = std::chrono::steady_clock::now();
        for (cudaError_t e; (e = cudaEventQuery(c.ev)) != cudaSuccess;)
            if (e != cudaErrorNotReady) CK(e);
        c.stage_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else if (cudaEventQuery(c.ev) != cudaSuccess) {
        return false;
    }
    cl_post_recv(c);
    cl_send(c, c.send_len);
    c.t_sent = std::chrono::steady_clock::now();
    return c.sent = true;
}

// The worker's rows into moe_eo (queued on the stream; the receive buffer is not written again before they have run: the
// next request goes out only after the next layer's router has come back).
void cl_finish(stbl_model *m, int il) {
    Cluster &c = *m->cl;
    if (!c.staged) return;
    cl_pump(m, true);
    CK(cudaEventRecord(c.ev_a, m->st));
    const auto t0 = std::chrono::steady_clock::now();
    const size_t len = cl_recv(c, 30);
    const auto t1 = std::chrono::steady_clock::now();
    c.spin_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    c.rt_ms += std::chrono::duration<double, std::milli>(t1 - c.t_sent).count();
    const ClMsg *r = (const ClMsg *)c.rbuf;
    const int XW = m->c.xw, K = m->c.topk;
    if (r->kind == kClErr) throw std::runtime_error("cluster: the worker could not compute layer " + std::to_string(il) + " (code " + std::to_string(r->aux) + ")");
    if (r->kind != kClRep || r->seq != c.seq || r->npairs != c.pairs.size() || len != sizeof(ClMsg) + c.pairs.size() * (size_t)XW * 4)
        throw std::runtime_error("cluster: the worker's answer does not match the request");
    const uint8_t *rows = c.rbuf + sizeof(ClMsg);
    for (size_t q = 0; q < c.pairs.size(); q++)
        CK(cudaMemcpyAsync(m->moe_eo + ((size_t)c.pairs[q].j * K + c.pairs[q].i) * XW, rows + q * (size_t)XW * 4, (size_t)XW * 4,
                           cudaMemcpyHostToDevice, m->st));
    CK(cudaEventRecord(c.ev_b, m->st));
    c.ev_pending = true;
    c.staged = false;
}

void cl_close(stbl_model *m) {
    Cluster *c = m->cl;
    if (!c) return;
    if (!c->worker && c->id) {
        try {
            cl_head(*c, kClBye);
            cl_send(*c, sizeof(ClMsg));
        } catch (...) {
        }
        if (c->calls)
            fprintf(stderr, "stbl: cluster: %llu remote calls, %.1f pairs each; round trip %.1f us on average (%.1f us of it the host waiting "
                    "with nothing else to do), input copy wait %.1f us a call; the GPU between its own experts and the worker's rows: %.1f us a call\n",
                    (unsigned long long)c->calls, (double)c->npairs / c->calls, 1000 * c->rt_ms / c->calls, 1000 * c->spin_ms / c->calls,
                    1000 * c->stage_ms / c->calls, 1000 * c->idle_ms / c->calls);
    }
    if (c->id) rdma_disconnect(c->id);
    m->cl = nullptr;  // (the endpoint and buffers go with the process)
}

// ---- worker ----------------------------------------------------------------------------------------------------------

// One request: the pairs' outputs, each computed as moe()'s run_set computes a pair (the same kernels, an expert's pairs
// as the columns of one launch), into out [npairs][xw] in the request's order. Returns 0, or an error code for the head.
int cl_compute(stbl_model *m, Cluster &c, const ClMsg &h, const float *xq_host, const ClPair *pairs) {
    const Cfg &cf = m->c;
    const int il = (int)h.il, n = (int)h.n, np = (int)h.npairs, XW = cf.xw;
    if (il < 0 || il >= cf.layers || n < 1 || n > kMaxPos || np < 1 || np > kMaxPos * cf.topk || (int)h.xw != XW) return 1;
    Layer &l = m->L[il];
    if (l.kind != LayerKind::kMoE) return 2;
    const ExpertOp &xo = *l.xop;
    std::vector<int> es;                                 // the experts, in the order they first appear
    std::unordered_map<int, std::vector<int>> by;        // expert -> its pairs (indices into the request)
    std::unordered_map<int, const uint8_t *> ptr;
    for (int q = 0; q < np; q++) {
        const int e = (int)pairs[q].e;
        if (e < 0 || e >= cf.experts || pairs[q].j >= n) return 3;
        if (!by.count(e)) {
            auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
            if (it == m->ec.where.end()) return 4;  // not one of this worker's experts
            ptr[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
            es.push_back(e);
        }
        if (by[e].size() >= 8) return 5;
        by[e].push_back(q);
    }
    CK(cudaMemcpyAsync(c.xq, xq_host, (size_t)n * XW * 4, cudaMemcpyHostToDevice, m->st));
    const bool two = xo.matrices == 2, onout = xo.at == WeightAt::kOnOutput;
    const int NM = two ? 1 : 2;
    const size_t GI = (size_t)(two ? 2 : 1) * cf.inter;
    const uint64_t up = l.xs.mat_at[1], down = l.xs.mat_at[xo.matrices - 1];
    const bool fq = (m->fuse & 2) && cf.inter % 32 == 0;
    int q = 0;  // pairs placed so far in moe_g / moe_u / moe_mid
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
            for (int pq : by[e]) {
                ws.push_back(pairs[pq].w);
                x[g * 8 + col] = c.xq + (size_t)pairs[pq].j * XW;
                y[g * 8 + col] = m->moe_g + (size_t)q * GI;
                if (!two) x[(ne + g) * 8 + col] = c.xq + (size_t)pairs[pq].j * XW, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * cf.inter;
                xd[g * 8 + col] = m->moe_mid + (size_t)q * cf.inter, yd[g * 8 + col] = c.out + (size_t)pq * XW;
                col++, q++;
            }
            nc[g] = col;
            if (!two) nc[ne + g] = col;
        }
        xo.gemv(m, w, nc.data(), x.data(), y.data(), NM * ne, (int)GI, XW);
        for (int a = q0; a < q; a += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - a);
            float *mid = m->moe_mid + (size_t)a * cf.inter;
            const float *wq = onout ? nullptr : ws.data() + (a - q0);
            if (two) xo.act2(mid, m->moe_g + (size_t)a * GI, wq, cnt, cf.swiglu_limit, cf.inter, fq, m->st);
            else xo.act(mid, m->moe_g + (size_t)a * cf.inter, m->moe_u + (size_t)a * cf.inter, wq, cnt, cf.swiglu_limit, cf.inter, fq, m->st);
        }
        if (!fq) xo.mid_quant(m->moe_mid + (size_t)q0 * cf.inter, (q - q0) * cf.inter, m->st);
        xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, XW, cf.inter);
    }
    CK(cudaMemcpyAsync(c.sbuf + sizeof(ClMsg), c.out, (size_t)np * XW * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaEventRecord(c.ev, m->st));
    c.t_sent = std::chrono::steady_clock::now();  // (worker: when the call's kernels were all queued)
    for (cudaError_t e; (e = cudaEventQuery(c.ev)) != cudaSuccess;)  // polled: a blocking wait wakes late
        if (e != cudaErrorNotReady) CK(e);
    return 0;
}

// The worker's loop: one head at a time; when a head says goodbye or its link drops, the worker waits for the next. Its share
// is the main layers' experts its cache holds now (the caller filled it).
void cl_serve(stbl_model *m, const char *addr, int port) {
    const std::string a(addr ? addr : "");
    if (a.empty() || a == "0.0.0.0" || a == "::" || a == "[::]" || a == "*")  // the port has no authentication: one interface only
        throw std::runtime_error("stbl_cluster_serve: give the address of the link to the head, not " + (a.empty() ? std::string("none") : a) +
                                 ": the worker's port has no authentication");
    Cluster *c = new Cluster();
    m->cl = c;
    c->worker = true;
    std::vector<uint8_t> own(((size_t)m->c.layers * m->c.experts + 7) / 8, 0);
    for (auto &kv : m->ec.where) {
        const int il = (int)(kv.first >> 32), e = (int)(uint32_t)kv.first;
        if (il >= m->c.layers || e >= m->c.experts) continue;
        const size_t b = (size_t)il * m->c.experts + e;
        own[b >> 3] |= (uint8_t)(1u << (b & 7)), c->owned++;
    }
    c->xq = dalloc((size_t)kMaxPos * m->c.xw), c->out = dalloc((size_t)kMaxPos * m->c.topk * m->c.xw);
    rdma_addrinfo hints = {}, *res = nullptr;
    hints.ai_flags = RAI_PASSIVE, hints.ai_port_space = RDMA_PS_TCP;
    if (rdma_getaddrinfo(addr, std::to_string(port).c_str(), &hints, &res)) cl_fail(std::string("no RDMA address ") + addr);
    ibv_qp_init_attr qa = cl_qp_attr();
    const int rc = rdma_create_ep(&c->listen, res, nullptr, &qa);
    rdma_freeaddrinfo(res);
    if (rc) cl_fail("creating the listening endpoint");
    if (rdma_listen(c->listen, 1)) cl_fail("listening");
    fprintf(stderr, "stbl: cluster worker: %d of %d routed experts, listening on %s:%d (no authentication: whatever reaches this address "
            "can use the worker)\n", c->owned, m->c.layers * m->c.experts, addr, port);
  for (;;) {  // a head
    if (rdma_get_request(c->listen, &c->id)) cl_fail("taking a connection");
    try {  // a head that fails (a dropped link, a bad message) is closed; the worker waits for the next
        cl_buffers(m, *c);
        cl_post_recv(*c);
        if (rdma_accept(c->id, nullptr)) cl_fail("accepting the head");
        fcntl(c->id->channel->fd, F_SETFL, fcntl(c->id->channel->fd, F_GETFL) | O_NONBLOCK);  // cl_recv looks for a disconnect
        fprintf(stderr, "stbl: cluster worker: a head connected\n");
        uint64_t calls = 0;
        double busy_ms = 0, prep_ms = 0, gpu_ms = 0;
        for (;;) {
            size_t len;
            try {
                len = cl_recv(*c, -1);
            } catch (const std::exception &e) {
                fprintf(stderr, "stbl: cluster worker: %s\n", e.what());
                break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const ClMsg h = *(const ClMsg *)c->rbuf;
            c->seq = h.seq;
            if (h.kind == kClBye) break;
            if (h.kind == kClHello) {
                ClMsg *r = cl_head(*c, kClInfo);
                r->il = m->c.layers, r->n = m->c.experts, r->npairs = m->c.topk, r->xw = m->c.xw, r->aux = (uint32_t)c->owned;
                r->seq = g_cl_pf_worker && m->lwp && m->recipe->pf_split() ? 1 : 0;  // capabilities
                memcpy(c->sbuf + sizeof(ClMsg), own.data(), own.size());
                cl_post_recv(*c);
                cl_send(*c, sizeof(ClMsg) + own.size());
                continue;
            }
            if (h.kind == kClPfBegin || h.kind == kClPfLayer || h.kind == kClPfEnd || h.kind == kClPfExp) {  // the split prefill (core/cluster_pf.cu)
                if (g_cl_pf_worker) {
                    try {
                        g_cl_pf_worker(m, *c, h, len);
                        continue;
                    } catch (const std::exception &e) {
                        fprintf(stderr, "stbl: cluster worker: %s\n", e.what());
                        break;
                    }
                }
            }
            int err = 9;
            size_t out = sizeof(ClMsg);
            if (h.kind == kClReq && h.n >= 1 && h.n <= kMaxPos && h.npairs <= (uint32_t)(kMaxPos * m->c.topk) &&
                len == sizeof(ClMsg) + (size_t)h.n * m->c.xw * 4 + (size_t)h.npairs * sizeof(ClPair)) {
                const float *xq = (const float *)(c->rbuf + sizeof(ClMsg));
                const ClPair *pairs = (const ClPair *)(c->rbuf + sizeof(ClMsg) + (size_t)h.n * m->c.xw * 4);
                try {
                    err = cl_compute(m, *c, h, xq, pairs);
                } catch (const std::exception &e) {
                    fprintf(stderr, "stbl: cluster worker: %s\n", e.what());
                    err = 8;
                }
                if (!err) out += (size_t)h.npairs * m->c.xw * 4;
            }
            ClMsg *r = cl_head(*c, err ? kClErr : kClRep);
            r->il = h.il, r->n = h.n, r->npairs = h.npairs, r->xw = h.xw, r->aux = err;
            const auto t1 = std::chrono::steady_clock::now();
            if (!err) {
                prep_ms += std::chrono::duration<double, std::milli>(c->t_sent - t0).count();
                gpu_ms += std::chrono::duration<double, std::milli>(t1 - c->t_sent).count();
            }
            cl_post_recv(*c);
            cl_send(*c, out);
            calls++;
            busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        fprintf(stderr, "stbl: cluster worker: the head left after %llu calls, %.1f us of work each (%.1f queuing the kernels, %.1f waiting for "
                "the GPU, %.1f sending)\n", (unsigned long long)calls, calls ? 1000 * busy_ms / calls : 0.0, calls ? 1000 * prep_ms / calls : 0.0,
                calls ? 1000 * gpu_ms / calls : 0.0, calls ? 1000 * (busy_ms - prep_ms - gpu_ms) / calls : 0.0);
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl: cluster worker: the head's connection failed: %s\n", e.what());
    }
    if (c->pf_on && m->lwp) {  // a pass the head left open
        try {
            pf_return_hook(m);
        } catch (...) {
        }
        c->pf_on = false;
    }
    if (c->btx) {
        if (c->btx_mr) rdma_dereg_mr(c->btx_mr);
        if (c->brx_mr) rdma_dereg_mr(c->brx_mr);
        cudaFreeHost(c->btx), cudaFreeHost(c->brx);
        c->btx = c->brx = nullptr, c->btx_mr = c->brx_mr = nullptr, c->bulk_cap = 0;
    }
    rdma_disconnect(c->id);
    if (c->smr) rdma_dereg_mr(c->smr);
    if (c->rmr) rdma_dereg_mr(c->rmr);
    rdma_destroy_ep(c->id);
    c->id = nullptr, c->smr = c->rmr = nullptr;
  }
}
#else  // built without the headers: the mode is refused, everything else runs as before
double cl_pf_load_reserve_gib(const stbl_model *, int) { return 0; }
void cl_connect(stbl_model *, const char *) { throw std::runtime_error("STBL_CLUSTER_WORKER: " "this build has no two-machine mode: the librdmacm / libibverbs headers were not found when it was compiled"); }
void cl_stage(stbl_model *, int, int, std::vector<ClPair> &&) {}
bool cl_pump(stbl_model *, bool) { return true; }
void cl_finish(stbl_model *, int) {}
void cl_close(stbl_model *) {}
void cl_serve(stbl_model *, const char *, int) { throw std::runtime_error("stbl_cluster_serve: " "this build has no two-machine mode: the librdmacm / libibverbs headers were not found when it was compiled"); }
#endif
