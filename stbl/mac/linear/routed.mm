// stbl/mac/linear/routed.mm: linear::routed, the routed experts of one layer as the engine calls them
// (docs/mac/engine.md): job tables built on the GPU from the layer's Route, then gate + up + SwiGLU + FP8 quant and down
// on the experts' cache slots, each (position, rank) pair written to its own row of acts.routed.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear.h"
#if __has_include("experts/layout.h")
#include "experts/layout.h"
#endif

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace stbl::mac::linear {

namespace {

// The scratch of routed (one set: routed's dispatches run in GPU order on the engine's one queue, each pass after the
// previous one's kernels).
struct State {
    id<MTLDevice> dev = nil;
    Linear lin;
    int dim = 0, inter = 0;
    id<MTLBuffer> xq = nil, mid = nil, jsmall = nil, jbig = nil, jmid = nil, ind = nil;
};
constexpr int kPos = 16, kTop = 16;  // positions, row stride (kt) of the routing at most
std::mutex g_mu;
std::unique_ptr<State> g_state;

State &state(id<MTLDevice> dev, int dim, int inter) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_state || g_state->dev != dev || g_state->dim < dim || g_state->inter < inter) {
        auto st = std::make_unique<State>();
        st->dev = dev;
        std::string err;
        if (!st->lin.init(dev, &err)) throw std::runtime_error("linear::routed: " + err);
        st->dim = dim, st->inter = inter;
        const MTLResourceOptions o = MTLResourceStorageModeShared;
        st->xq = [dev newBufferWithLength:(size_t)kPos * dim * 4 options:o];
        st->mid = [dev newBufferWithLength:(size_t)kPos * kTop * inter * 4 options:o];
        st->jsmall = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(Job) options:o];
        st->jbig = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(Job) options:o];
        st->jmid = [dev newBufferWithLength:(size_t)kPos * kTop * sizeof(Job) options:o];
        st->ind = [dev newBufferWithLength:96 options:o];
        if (!st->xq || !st->mid || !st->jsmall || !st->jbig || !st->jmid || !st->ind) throw std::runtime_error("linear::routed: alloc");
        g_state = std::move(st);
    }
    return *g_state;
}

}  // namespace

#if __has_include("experts/layout.h")
static_assert(experts::SlotOffsets::w1 == 0 && experts::SlotOffsets::w2 == 5898240 &&
                  experts::SlotOffsets::w3 == 11796480 && experts::SlotOffsets::s1 == 17711104 &&
                  experts::SlotOffsets::s2 == 18079744 && experts::SlotOffsets::s3 == 18448384,
              "ExpertLayout::store() must be the expert store's slot (experts/layout.h)");
#endif

ExpertLayout expert_layout(int dim, int inter, size_t expert_bytes) {
    if (dim != 5120 || inter != 2304) throw std::invalid_argument("linear::routed: the store's slot is for 5120 x 2304");
    const ExpertLayout l = ExpertLayout::store(expert_bytes);
    if (expert_bytes < l.s3 + (uint64_t)inter * dim / 32) throw std::invalid_argument("linear::routed: slot below the layout");
    return l;
}

void routed_encode(id<MTLComputeCommandEncoder> e, int dim, int inter, float limit, int kt, id<MTLBuffer> pool,
                   size_t expert_bytes, int topk, id<MTLBuffer> xn, id<MTLBuffer> out, int n, id<MTLBuffer> w,
                   id<MTLBuffer> hit, id<MTLBuffer> slot, int pass) {
    if (n < 1) return;
    if (n > kPos || topk < 1 || topk > kt || kt > kTop) throw std::invalid_argument("linear::routed: n / topk / kt");
    State &st = state(pool.device, dim, inter);
    use_reach(e, pool);  // the pool's other slot buffers, reached through it
    const ExpertLayout lay = expert_layout(dim, inter, expert_bytes);
    // jobs of 1 or 2 positions and of 3 or more: two tables (the row-dot kernel compiled for 2 and for n columns), each
    // column in decode's order either way (linear.h kExactCols)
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
    st.lin.expert_jobs(e, Buf{w, 0}, Buf{hit, 0}, Buf{slot, 0}, n, topk, kt, pass, expert_bytes, big_min, js, jb,
                       Buf{st.ind, 0}, inter / 32, dn_small, dn_big, Buf{xn, 0}, xqb, dim, true, mid_min, jm, dn_mid);
    // mid rows are the pairs' (j kt + k): the routing's row stride sets them
    ExpertLayout l2 = lay;
    st.lin.expert_gate_up(e, l2, pb, js, njobs, small, xqb, midb, limit, {}, gs, Buf{st.ind, 0});
    if (big_min) st.lin.expert_gate_up(e, l2, pb, jb, njobs, n, xqb, midb, limit, {}, gb, Buf{st.ind, 24});
    if (mid_min) st.lin.expert_gate_up(e, l2, pb, jm, njobs, 2, xqb, midb, limit, {}, gm, Buf{st.ind, 48});
    st.lin.expert_down(e, l2, pb, js, njobs, small, midb, Buf{out, 0}, ds, Buf{st.ind, 12});
    if (big_min) st.lin.expert_down(e, l2, pb, jb, njobs, n, midb, Buf{out, 0}, db, Buf{st.ind, 36});
    if (mid_min) st.lin.expert_down(e, l2, pb, jm, njobs, 2, midb, Buf{out, 0}, dm, Buf{st.ind, 60});
}

#if LINEAR_HAS_ENGINE
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass) {
    routed_encode(step_encoder(s), cfg.dim, cfg.inter, cfg.swiglu_limit, kMaxTopk, pool, expert_bytes, topk, acts.xn,
                  acts.routed, n, r.w, r.hit, r.slot, pass);
}
#endif

}  // namespace stbl::mac::linear
