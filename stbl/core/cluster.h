// Cluster support: a second machine as an expert worker. model.cu includes it after core/engine.h, inside the
// anonymous namespace.
//
// The head runs the whole model. A worker holds a fixed share of every layer's routed experts in its expert cache and
// computes them on request: the head sends a layer's quantized expert input (moe_xq) and the (position, rank, expert,
// routing weight) pairs it routed to the worker's experts, the worker returns one output row a pair, and the head puts each
// row where its own kernels would have written it (moe_eo), before the sum. Each pair is computed by the same kernels as a
// one-position call, so the sum's terms are the ones one machine computes.
//
// Which experts the worker owns is whatever its cache holds when it starts serving: it sends the head a bitmap at the
// handshake (one bit an expert, layer by layer), and cl_owns reads that. The worker's launcher chooses the set (by a rule
// on the ids, or from recorded usage: scripts/cluster/split.py).
//
// Transport: one RC queue pair through librdmacm, SEND / RECV, completions polled without sleeping. Strictly request then
// reply, so one posted receive on each side is always enough.

constexpr uint32_t kClMagic = 0x4c435453;  // "STCL"
enum ClKind : uint32_t { kClHello = 1, kClInfo = 2, kClReq = 3, kClRep = 4, kClBye = 5, kClErr = 6,
                         kClPfBegin = 7, kClPfOk = 8, kClPfLayer = 9, kClPfDone = 10, kClPfEnd = 11, kClPfExp = 12 };  // core/cluster_pf.cu

struct ClMsg {  // 32 bytes, then the payload
    uint32_t magic, kind, seq, il, n, npairs, xw, aux;
};

struct ClPair {  // 12 bytes
    uint16_t j, i;  // position, rank: the row moe_eo[j][i]
    uint32_t e;
    float w;        // the routing weight (kInAct; unused for kOnOutput)
};

struct Cluster {
    rdma_cm_id *id = nullptr, *listen = nullptr;
    ibv_mr *smr = nullptr, *rmr = nullptr;
    uint8_t *sbuf = nullptr, *rbuf = nullptr;  // pinned host memory the GPU copies to and from, cap bytes each
    size_t cap = 0;
    bool worker = false;
    int owned = 0;                // the worker's experts in all
    std::vector<uint8_t> own;     // head: the worker's experts, bit (layer * experts + e)
    cudaEvent_t ev = nullptr;
    uint32_t seq = 0;
    // head: the call in flight
    bool staged = false, sent = false;
    size_t send_len = 0;
    std::vector<ClPair> pairs;
    std::chrono::steady_clock::time_point t_sent;
    // counters
    uint64_t calls = 0, npairs = 0, uses = 0;
    double rt_ms = 0, spin_ms = 0, stage_ms = 0, idle_ms = 0;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;  // head: the stream when its own experts are done, and when the worker's rows are in
    bool ev_pending = false;
    // the split prefill (core/cluster_pf.cu): the bulk buffers (pinned; rx open to the peer's RDMA writes), the peer's rx
    uint8_t *btx = nullptr, *brx = nullptr;
    uint8_t *bxn = nullptr;       // head: its rows' FFN input and the worker's expert pairs of a layer (the routed experts' request)
    ibv_mr *bxn_mr = nullptr;
    size_t bxn_cap = 0;
    void *pf_stage = nullptr;     // head: the worker's expert outputs on the device, before they go to their rows
    size_t pf_stage_cap = 0;
    std::vector<int> pf_yi;       // head: the rows of p.eo the worker's pairs go to, in the request's order
    double pf_xwait = 0;
    uint64_t pf_xpairs = 0;
    size_t bulk_cap = 0;
    ibv_mr *btx_mr = nullptr, *brx_mr = nullptr;
    uint64_t peer_addr = 0;
    uint32_t peer_rkey = 0;
    bool pf_cap = false, pf_refused = false, pf_on = false;  // the worker can; it refused once; a pass is open
    int pf_N = 0, pf_M = 0;
    uint64_t mirror_epoch = 0;  // head: stbl_model::seq_epoch when mirror_pos was set
    long mirror_pos = -1;  // head: the position up to which the worker has the sequence's state (-1: it does not)
    std::thread pf_thread;
    std::string pf_err;
    double pf_wait = 0, pf_tw[6] = {};  // worker: seconds in the head's rows' context, its own rows, state and packing, the write back
    uint64_t pf_passes = 0, pf_rows = 0;
    std::chrono::steady_clock::time_point pf_t0;
    // worker: device buffers
    float *xq = nullptr, *out = nullptr;
};

// Expert e of main layer il is the worker's (head side only).
inline bool cl_owns(const stbl_model *m, int il, int e) {
    const Cluster *c = m->cl;
    if (!c || c->worker || c->own.empty() || il < 0 || il >= m->c.layers || m->L[il].kind != LayerKind::kMoE) return false;
    const size_t b = (size_t)il * m->c.experts + e;
    return (c->own[b >> 3] >> (b & 7)) & 1;
}
