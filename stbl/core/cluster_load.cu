// Cluster support: a worker's expert cache filled from another machine's drive over RDMA (scripts/cluster/expertd.cpp is
// the other end). model.cu includes it after core/io_uring.cu and core/expert_store.cu, inside the anonymous namespace.
//
// Each listed expert gets a free cache slot and its pieces as expert_pieces cuts them (the reads the local reader would
// make). `threads` connections, spread over the given addresses, each ask for a piece (its codes and its scales in one
// answer), take it into a pinned buffer and land it with the local reader's own copy (land_copy). The experts enter the
// cache once every piece has landed.

#ifdef STBL_HAVE_RDMA
constexpr uint32_t kLdMagic = 0x444c5453;  // "STLD" (scripts/cluster/expertd.cpp)

struct LdReq {  // 96 bytes
    uint32_t magic, seq;
    uint64_t off, bytes, soff, sbytes;
    char name[56];
};
struct LdRep {  // 32 bytes, then bytes + sbytes of payload
    uint32_t magic, seq, err, pad;
    uint64_t bytes, sbytes;
};

// where: "ADDR:PORT[,ADDR:PORT...]". Returns the experts loaded; out (3 values, if given): bytes moved, seconds, pieces.
int cl_netload(stbl_model *m, const char *where, const uint64_t *keys, int n, int threads, double *out) {
    ExpertCache &ec = m->ec;
    std::vector<std::string> addrs;
    for (std::string s(where), part; !s.empty();) {
        const size_t c = s.find(',');
        addrs.push_back(s.substr(0, c));
        s = c == std::string::npos ? "" : s.substr(c + 1);
    }
    if (addrs.empty()) throw std::runtime_error("cluster load: no address");
    std::vector<Piece> ps;
    std::vector<std::pair<uint64_t, int>> got;
    const int groups = (int)m->xg.size();
    for (int i = 0; i < n; i++) {
        const uint64_t key = keys[i];
        const int il = (int)(key >> 32), e = (int)(uint32_t)key;
        if (il < 0 || il >= groups || e < 0 || e >= m->xg[il].experts) continue;
        if (ec.where.count(key) || m->pf_jobs.count(key)) continue;
        int s;
        if (!m->free_slots.empty()) s = m->free_slots.back(), m->free_slots.pop_back();
        else if (m->next_slot < ec.slots) s = m->next_slot++;
        else break;
        expert_pieces(m, il, e, ec.mem + (uint64_t)s * ec.slot_bytes, ps);
        got.push_back({key, s});
    }
    std::unordered_map<int, std::string> name;  // a shard's O_DIRECT descriptor -> its file name
    for (size_t i = 0; i < m->rfd.size() && i < m->f.paths.size(); i++) {
        const std::string &p = m->f.paths[i];
        name[m->rfd[i]] = p.substr(p.rfind('/') + 1);
    }
    for (const Piece &pc : ps)
        if (pc.shost || pc.nur || pc.dir || !name.count(pc.fd) || name[pc.fd].size() >= sizeof(LdReq::name) || pc.bytes > (4u << 20) ||
            pc.sbytes > (1u << 20))
            throw std::runtime_error("cluster load: this model's expert pieces are not supported yet");
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> moved{0}, ns_wait{0}, ns_land{0};
    std::mutex emu;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    auto work = [&](int w) {
        rdma_cm_id *id = nullptr;
        uint8_t *rb = nullptr, *sb = nullptr;
        cudaStream_t st = nullptr;
        try {
            const std::string &a = addrs[w % addrs.size()];
            const size_t colon = a.rfind(':');
            if (colon == std::string::npos) throw std::runtime_error("cluster load: ADDR:PORT wanted, got " + a);
            rdma_addrinfo hints = {}, *res = nullptr;
            hints.ai_port_space = RDMA_PS_TCP;
            if (rdma_getaddrinfo(a.substr(0, colon).c_str(), a.substr(colon + 1).c_str(), &hints, &res)) cl_fail("no RDMA route to " + a);
            ibv_qp_init_attr qa = cl_qp_attr();
            const int rc = rdma_create_ep(&id, res, nullptr, &qa);
            rdma_freeaddrinfo(res);
            if (rc) cl_fail("creating the RDMA endpoint");
            const size_t cap = sizeof(LdRep) + (4u << 20) + (1u << 20);
            CK(cudaMallocHost(&rb, cap));
            CK(cudaMallocHost(&sb, 4096));
            CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            ibv_mr *rmr = rdma_reg_msgs(id, rb, cap), *smr = rdma_reg_msgs(id, sb, 4096);
            if (!rmr || !smr) cl_fail("registering the load buffers");
            if (rdma_connect(id, nullptr)) cl_fail("connecting to the expert server at " + a);
            uint32_t seq = 0;
            for (size_t j; (j = next++) < ps.size();) {
                {
                    std::lock_guard<std::mutex> lk(emu);
                    if (!err.empty()) break;
                }
                const Piece &pc = ps[j];
                LdReq *r = (LdReq *)sb;
                memset(r, 0, sizeof *r);
                r->magic = kLdMagic, r->seq = ++seq, r->off = pc.off, r->bytes = pc.bytes, r->soff = pc.soff, r->sbytes = pc.sbytes;
                snprintf(r->name, sizeof r->name, "%s", name[pc.fd].c_str());
                if (rdma_post_recv(id, nullptr, rb, cap, rmr) || rdma_post_send(id, nullptr, sb, sizeof(LdReq), smr, 0)) cl_fail("asking for a piece");
                ibv_wc wc;
                const auto ta = std::chrono::steady_clock::now();
                if (!cl_poll(id->send_cq, wc, 30) || !cl_poll(id->recv_cq, wc, 60)) throw std::runtime_error("cluster load: the expert server did not answer");
                const LdRep *p = (const LdRep *)rb;
                if (p->magic != kLdMagic || p->seq != seq || p->err || p->bytes != pc.bytes || p->sbytes != pc.sbytes ||
                    wc.byte_len != sizeof(LdRep) + pc.bytes + pc.sbytes)
                    throw std::runtime_error("cluster load: the expert server could not read " + name[pc.fd] + " (code " + std::to_string(p->err) + ")");
                const uint8_t *wdat = rb + sizeof(LdRep);
                const auto tb = std::chrono::steady_clock::now();
                ns_wait += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tb - ta).count();
                if (land_copy(pc, wdat, wdat + pc.bytes, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
                    throw std::runtime_error("cluster load: copying a piece to its slot failed");
                moved += pc.bytes + pc.sbytes;
                ns_land += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tb).count();
            }
        } catch (const std::exception &e) {
            std::lock_guard<std::mutex> lk(emu);
            if (err.empty()) err = e.what();
        }
        if (id) rdma_disconnect(id), rdma_destroy_ep(id);
        if (st) cudaStreamDestroy(st);
        if (rb) cudaFreeHost(rb);
        if (sb) cudaFreeHost(sb);
    };
    std::vector<std::thread> pool;
    const int T = (int)std::max<size_t>(1, std::min<size_t>(threads, ps.size()));
    for (int w = 1; w < T; w++) pool.emplace_back(work, w);
    work(0);
    for (auto &t : pool) t.join();
    if (!err.empty()) {
        for (auto &g : got) m->free_slots.push_back(g.second);
        throw std::runtime_error(err);
    }
    for (auto &[key, s] : got) {
        ec.lru.push_back(key);
        ec.where[key] = {s, std::prev(ec.lru.end())};
        if (m->evs) evs_back(m, key, s);
    }
    if (out) {
        out[0] = (double)moved.load();
        out[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out[2] = (double)ps.size();
        fprintf(stderr, "stbl: cluster load: per piece, %.2f ms waiting for the server and %.2f ms landing it (%d connections)\n",
                ns_wait.load() / 1e6 / std::max<size_t>(1, ps.size()), ns_land.load() / 1e6 / std::max<size_t>(1, ps.size()), T);
    }
    return (int)got.size();
}
#else  // built without the headers: the mode is refused, everything else runs as before
int cl_netload(stbl_model *, const char *, const uint64_t *, int, int, double *) { throw std::runtime_error("stbl_cluster_netload: " "this build has no two-machine mode: the librdmacm / libibverbs headers were not found when it was compiled"); }
#endif
