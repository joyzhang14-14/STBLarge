// Qwen3.8-Flash-Next's routing on the GPU (kq_route.h): the router's softmax, each position's top k, the routed weights and the
// forward's (position, expert) list in one launch, where the forward now takes the scores to the host (core/moe_sched.cu moe():
// the host's top_k, core/router.h route_sum and route_weight). The softmax is ops/router_softmax.cu's k_route_softmax line for
// line (that unit keeps its hooks and state and is not changed; its device code is repeated here); the top k, the sum and the
// weights are the host's comparisons and IEEE single operations in the host's order (__fadd_rn / __fdiv_rn / __fmul_rn: nothing
// contracted), so scores, ids and weights are the host path's bit for bit. A compile unit (not called by the forward yet).
#include "models/qwen4_exp/kq_route.h"
#include "ops/common.cuh"

#include <climits>

namespace {

__device__ __forceinline__ float kq_ex2_approx(float x) {  // ex2.approx.f32 (no ftz) of x * log2 e, as Triton lowers tl.exp
#ifdef STBL_HIP
    return exp2f(__fmul_rn(x, 1.4426950408889634f));
#else
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(x, 1.4426950408889634f)));
    return r;
#endif
}
__device__ __forceinline__ float kq_rcp_approx(float x) {
#ifdef STBL_HIP
    return __frcp_rn(x);
#else
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}

// Block of 8 warps, a row (position) a warp. Lane t holds the row's VPT values at column (i / EPL) * 32 * EPL + t * EPL + i % EPL.
// The softmax as k_route_softmax (variant: EPL, GROUPED, ex, norm). The top K of key = score (+ bias[col]): K rounds of the
// lanes' best untaken (key greater, or equal and the column lower: top_k's comparison), then the xor shuffles 16 .. 1 keep the
// same comparison; lane r keeps round r's score and column. The sum: the K scores added one by one in rank order (SumRule::kRank),
// each lane the same; w = s / (sum + 1e-20) * scale (route_weight). One block with list (rows <= kQwRtRows): the pairs' experts in
// shared memory, each expert's first pair (atomicMin), and per pair its expert's rank among the first occurrences, its column
// among its expert's pairs and its expert's first pair in the list (counts over the <= 128 pairs).
template <int VPT, int EPL, bool GROUPED>
__global__ void __launch_bounds__(256) kq_route_topk(const float *s, float *h, const float *bias, int rows, int K, float scale, int ex,
                                                     int norm, int *ids, float *wo, int *list) {
    pdl_wait();
    constexpr int G = VPT / EPL, E = VPT * 32;
    __shared__ int pe[kQwRtPairsMax], first[E];
    const bool one = list && gridDim.x == 1 && rows <= kQwRtRows;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, t = threadIdx.x & 31;
    if (one)
        for (int e = threadIdx.x; e < E; e += blockDim.x) first[e] = INT_MAX;
    if (row < rows) {
        const size_t base = (size_t)row * E;
        float v[VPT];
#pragma unroll
        for (int i = 0; i < VPT; i++) v[i] = bf16r(s[base + (i / EPL) * 32 * EPL + t * EPL + i % EPL]);
        float m = v[0];
#pragma unroll
        for (int i = 1; i < VPT; i++) m = m > v[i] ? m : v[i];
        m = warp_max(m);
#pragma unroll
        for (int i = 0; i < VPT; i++) {
            const float d = __fsub_rn(v[i], m);
            v[i] = ex == 2 ? kq_ex2_approx(d) : ex == 1 ? __expf(d) : expf(d);
        }
        float sum = 0.f;
        if (GROUPED) {
            float S[G];
#pragma unroll
            for (int g = 0; g < G; g++) {
                S[g] = v[g * EPL];
#pragma unroll
                for (int j = 1; j < EPL; j++) S[g] = __fadd_rn(S[g], v[g * EPL + j]);
                S[g] = warp_sum(S[g]);
            }
#pragma unroll
            for (int hh = G / 2; hh >= 1; hh /= 2)
#pragma unroll
                for (int g = 0; g < hh; g++) S[g] = __fadd_rn(S[g], S[g + hh]);
            sum = S[0];
        } else {
#pragma unroll
            for (int i = 0; i < VPT; i++) sum = __fadd_rn(sum, v[i]);
            sum = warp_sum(sum);
        }
        const float r = norm == 2 ? kq_rcp_approx(sum) : __frcp_rn(sum);
        float key[VPT];
#pragma unroll
        for (int i = 0; i < VPT; i++) {
            const int col = (i / EPL) * 32 * EPL + t * EPL + i % EPL;
            v[i] = norm == 0 ? __fdiv_rn(v[i], sum) : norm == 3 ? div_full(v[i], sum) : __fmul_rn(v[i], r);
            if (h) h[base + col] = v[i];
            key[i] = bias ? __fadd_rn(v[i], bias[col]) : v[i];
        }
        unsigned taken = 0;
        float my_s = 0.f;
        int my_id = -1;
        for (int k = 0; k < K; k++) {
            float bk = -INFINITY, bs = 0.f;
            int bc = INT_MAX;
#pragma unroll
            for (int i = 0; i < VPT; i++) {
                const int col = (i / EPL) * 32 * EPL + t * EPL + i % EPL;
                if (!(taken >> i & 1u) && (key[i] > bk || (key[i] == bk && col < bc))) bk = key[i], bs = v[i], bc = col;
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ok = __shfl_xor_sync(0xffffffffu, bk, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
                const int oc = __shfl_xor_sync(0xffffffffu, bc, o);
                if (ok > bk || (ok == bk && oc < bc)) bk = ok, bs = os, bc = oc;
            }
            if (bc != INT_MAX && t == (bc % (32 * EPL)) / EPL) taken |= 1u << ((bc / (32 * EPL)) * EPL + bc % EPL);
            if (t == k) my_s = bs, my_id = bc;
        }
        float tot = 0.f;  // the scores' sum in rank order (route_sum, kRank)
        for (int k = 0; k < K; k++) tot = __fadd_rn(tot, __shfl_sync(0xffffffffu, my_s, k));
        if (t < K) {
            ids[(size_t)row * K + t] = my_id;
            wo[(size_t)row * K + t] = __fmul_rn(__fdiv_rn(my_s, __fadd_rn(tot, 1e-20f)), scale);
            if (one) pe[row * K + t] = my_id;
        }
    }
    if (!one) {
        if (list && blockIdx.x == 0 && threadIdx.x == 0) list[0] = -1;
        return;
    }
    __syncthreads();
    const int P = rows * K;
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicMin(&first[pe[p]], p);
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = pe[p], f = first[e];
        int u = 0, col = 0, off = 0;
        for (int p2 = 0; p2 < P; p2++) {
            const int e2 = pe[p2], f2 = first[e2];
            u += p2 < f && f2 == p2;  // first occurrences before this expert's
            col += p2 < p && e2 == e;  // this expert's pairs before this one
            off += f2 < f;             // the pairs of the experts before it
        }
        list[kQwRtPairs + off + col] = p;
        if (f == p) list[kQwRtUe + u] = e, list[kQwRtOff + u] = off;
    }
    if (threadIdx.x == 0) {
        int U = 0;
        for (int p2 = 0; p2 < P; p2++) U += first[pe[p2]] == p2;
        list[0] = U, list[kQwRtOff + U] = P;
    }
}

}  // namespace

extern "C" int stbl_qw_route_topk(const float *logits, float *h, const float *bias, int rows, int E, int K, float scale, int variant,
                                  int *ids, float *w, int *list, cudaStream_t st) {
    const int lg = (variant & 15) - 1, ex = (variant >> 4) & 3, norm = (variant >> 6) & 3;
    const bool grouped = variant & 256;
    // E 512 only: the ranks and the sum here are the 4-bit checkpoint's rules (ties to the lower expert, SumRule::kRank); the BF16
    // checkpoint's (torch.topk's order, RankRule::kTorchSorted, and SumRule::kRankTree) are not here, and 256 experts come only with a
    // BF16 checkpoint (Qwen4-35B-A3B), so it is refused until those two rules are
    if (E != 512 || K < 1 || K > kQwRtK || rows < 1 || lg < 0 || lg > 3 || ex > 2 || (variant & ~511) || !logits || !ids || !w)
        return -1;
    const dim3 grid(rows <= kQwRtRows ? 1 : GRID(rows, 8));
    try {
#define RTL(l, gr) launch(kq_route_topk<16, 1 << l, gr>, grid, 256, 0, st, logits, h, bias, rows, K, scale, ex, norm, ids, w, list)
        switch (lg) {
            case 0: grouped ? RTL(0, true) : RTL(0, false); break;
            case 1: grouped ? RTL(1, true) : RTL(1, false); break;
            case 2: grouped ? RTL(2, true) : RTL(2, false); break;
            case 3: grouped ? RTL(3, true) : RTL(3, false); break;
        }
#undef RTL
    } catch (const std::exception &) {
        return -1;
    }
    return 0;
}
