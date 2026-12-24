// engine/routed.h: linear's routed_encode (linear/routed.mm) with the expert store's slot offsets.
#include "engine/routed.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "experts/layout.h"
#include "linear/linear.h"

namespace stbl::mac {
namespace {

using linear::Buf;
using linear::Cfg;
using linear::ExpertLayout;
using linear::Fmt;
using linear::Linear;

// One set of scratch for the process: the dispatches run in GPU order on the one queue (as linear's own).
struct State {
    id<MTLDevice> dev = nil;
    Linear lin;
    int dim = 0, inter = 0;
    id<MTLBuffer> xq = nil, mid = nil, jsmall = nil, jbig = nil, jmid = nil, ind = nil;
};
constexpr int kPos = 16, kTop = 16;
std::mutex g_mu;
std::unique_ptr<State> g_state;

State &state(id<MTLDevice> dev, int dim, int inter) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_state || g_state->dev != dev || g_state->dim < dim || g_state->inter < inter) {
        auto st = std::make_unique<State>();
        st->dev = dev;
        std::string err;
        if (!st->lin.init(dev, &err)) throw std::runtime_error("routed experts: " + err);
        st->dim = dim, st->inter = inter;
        const MTLResourceOptions o = MTLResourceStorageModeShared;
        st->xq = [dev newBufferWithLength:(size_t)kPos * dim * 4 options:o];
        st->mid = [dev newBufferWithLength:(size_t)kPos * kTop * inter * 4 options:o];
        st->jsmall = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(linear::Job) options:o];
        st->jbig = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(linear::Job) options:o];
        st->jmid = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(linear::Job) options:o];
        st->ind = [dev newBufferWithLength:96 options:o];
        if (!st->xq || !st->mid || !st->jsmall || !st->jbig || !st->jmid || !st->ind) throw std::runtime_error("routed experts: alloc");
        g_state = std::move(st);
    }
    return *g_state;
}

// The store's slot (experts/layout.h): w1 | w2 | w3, then from s1 (16 KiB past the codes) s1 | s2 | s3.
ExpertLayout store_layout(int dim, int inter, size_t expert_bytes) {
    namespace X = experts;
    if (dim != X::kHidden || inter != X::kInter) throw std::runtime_error("routed experts: the store's layout is for 5120 x 2304");
    ExpertLayout l;
    l.dim = dim, l.inter = inter;
    l.w1 = X::SlotOffsets::w1, l.w2 = X::SlotOffsets::w2, l.w3 = X::SlotOffsets::w3;
    l.s1 = X::SlotOffsets::s1, l.s2 = X::SlotOffsets::s2, l.s3 = X::SlotOffsets::s3;
    l.slot = expert_bytes;
    if (expert_bytes < X::SlotOffsets::s3 + X::kS13Bytes) throw std::runtime_error("routed experts: slot smaller than the layout");
    return l;
}

}  // namespace

void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass) {
    if (n < 1) return;
    const int dim = cfg.dim, inter = cfg.inter, kt = kMaxTopk;
    if (n > kPos || topk < 1 || topk > kt || kt > kTop) throw std::invalid_argument("routed experts: n / topk / kt");
    id<MTLComputeCommandEncoder> e = step_encoder(s);
    use_reach(e, pool);  // the pool's other slot buffers, reached through it
    State &st = state(pool.device, dim, inter);
    const ExpertLayout lay = store_layout(dim, inter, expert_bytes);
    // Forwards: jobs of 1 column (decode's kernel), of 2 (the row-dot kernel for 2) and of 3 or more (the exact
    // simdgroup-matrix kernel), three tables; each column in decode's order (linear.h kExactCols). Fast mode (the draft
    // head): 1-2 and 3+, as before row-count independence.
    const bool three = !Linear::fast_mode() && n >= 2;
    const int small = three ? 1 : std::min(n, 2), big_min = n >= 3 ? 3 : 0, mid_min = three ? 2 : 0;
    const int njobs = n * topk;
    const Cfg gs = Linear::pick_gate_up(Fmt::FP4, small);
    const Cfg ds = Linear::resolve(Fmt::FP4, dim, inter, small, njobs, Cfg{0, 0, 0, 0});
    const Cfg gm = Linear::pick_gate_up(Fmt::FP4, 2);
    const Cfg dm = Linear::resolve(Fmt::FP4, dim, inter, 2, njobs, Cfg{0, 0, 0, 0});
    const Cfg gb = Linear::pick_gate_up(Fmt::FP4, std::max(n, 3));
    const Cfg db = Linear::resolve(Fmt::FP4, dim, inter, std::max(n, 3), njobs,
                                  Linear::fast_mode() ? Cfg{0, 0, 0, 1} : Cfg{});
    const int dn_small = (dim + Linear::rows_per_threadgroup(ds) - 1) / Linear::rows_per_threadgroup(ds);
    const int dn_mid = (dim + Linear::rows_per_threadgroup(dm) - 1) / Linear::rows_per_threadgroup(dm);
    const int dn_big = (dim + Linear::rows_per_threadgroup(db) - 1) / Linear::rows_per_threadgroup(db);
    const Buf pb{pool, 0}, midb{st.mid, 0}, xqb{st.xq, 0}, js{st.jsmall, 0}, jb{st.jbig, 0}, jm{st.jmid, 0};
    st.lin.expert_jobs(e, Buf{r.w, 0}, Buf{r.hit, 0}, Buf{r.slot, 0}, n, topk, kt, pass, expert_bytes, big_min, js, jb,
                       Buf{st.ind, 0}, inter / 32, dn_small, dn_big, Buf{acts.xn, 0}, xqb, dim, true, mid_min, jm, dn_mid);
    st.lin.expert_gate_up(e, lay, pb, js, njobs, small, xqb, midb, cfg.swiglu_limit, {}, gs, Buf{st.ind, 0});
    if (big_min) st.lin.expert_gate_up(e, lay, pb, jb, njobs, n, xqb, midb, cfg.swiglu_limit, {}, gb, Buf{st.ind, 24});
    if (mid_min) st.lin.expert_gate_up(e, lay, pb, jm, njobs, 2, xqb, midb, cfg.swiglu_limit, {}, gm, Buf{st.ind, 48});
    st.lin.expert_down(e, lay, pb, js, njobs, small, midb, Buf{acts.routed, 0}, ds, Buf{st.ind, 12});
    if (big_min) st.lin.expert_down(e, lay, pb, jb, njobs, n, midb, Buf{acts.routed, 0}, db, Buf{st.ind, 36});
    if (mid_min) st.lin.expert_down(e, lay, pb, jm, njobs, 2, midb, Buf{acts.routed, 0}, dm, Buf{st.ind, 60});
}

}  // namespace stbl::mac
