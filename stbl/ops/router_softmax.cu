// The router's softmax scores (Qwen4Exp: 512 experts; Qwen4Moe: 256; logits that the router's linear layer outputs in BF16). A compile unit of
// its own with its state, linked after everything else (Makefile QW_LAST). The recipe declares ScoreFn::kSigmoid and calls
// stbl_router_softmax_set(st, E, variant) at load with its model's stream (again whenever the variant it needs changes); the
// hooks at the top of stbl_sigmoid / stbl_sigmoid_to (ops/router_sigmoid.cu) then queue this instead for the calls on that
// stream (core/moe_sched.cu route_scores, unchanged: a model's routers all run on its stream), and leave every other stream's
// alone, so models open side by side in one process keep their own score functions. Off (no stream set, the default): the hooks
// return 0 after one test and the sigmoid runs as before. The host's top k of the scores
// (ties to the lower expert) and the routed weights s / sum (RouterSpec::sum_rule) stay the core's (core/router.h).
//
// Each row of E values, one warp: v = bf16(logit); lane t holds VPT = E / 32 of them, value i at column
// (i / EPL) * 32 * EPL + t * EPL + i % EPL (run g = i / EPL); m = the max (lane, then xor shuffles 16 .. 1); e_i = exp(v_i - m);
// the sum: flat, the lane's e_i in the order i = 0 .. VPT - 1, then xor shuffles 16 .. 1 (a + b); grouped, each run's EPL values
// in order, each run's sum over the lanes by xor shuffles 16 .. 1, then the runs' sums by halving, S_g += S_{g + G/2} .. down to
// S_0 (G = VPT / EPL runs: for 4, (S_0 + S_2) + (S_1 + S_3)); p_i = e_i / sum or e_i * r. The variant (kernels.h STBL_RS_*)
// picks EPL, the sum, exp (expf; __expf; ex2.approx.f32(x * log2 e)) and the normalization (IEEE division; times the IEEE
// reciprocal; times rcp.approx.ftz; div.full.f32):
// - STBL_RS_TORCH: torch.softmax(logits, dim=-1, dtype=torch.float) on CUDA for 512 or 256 values (the BF16 logits converted to
//   fp32, then aten PersistentSoftmax.cuh softmax_warp_forward: E / 32 values a lane at t + 32 it (WARP_ITERATIONS = E / 32 for
//   E <= 1024; 16 at 512, 8 at 256), std::exp, max and sum by warp_reduce, elements / sum): EPL 1, flat, expf, division
//   (Transformers modeling_qwen4_exp.py Qwen4ExpTextTopKRouter). The other variants: 512 experts only.
// - STBL_RS_VLLM_TRITON: vLLM's router for at most 128 rows of 512 BF16 logits on compute capability 12.x
//   (model_executor/layers/fused_moe/router/fused_topk_router.py vllm_topk_softmax -> _sorted_softmax_topk_kernel, 4 warps:
//   tl.exp(values - tl.max(values)), exps / tl.sum(exps)): taken as Triton's default layout (4 contiguous values a thread,
//   warp w columns 128 w ..), its reduction (thread, warp, then the 4 warps' sums) and lowering (ex2.approx.f32, div.full.f32).
// - STBL_RS_VLLM_CUDA: vLLM's ops.topk_softmax for more rows (csrc/moe/topk_softmax_kernels.cu topkGatingSoftmax, not in the
//   image: 16-byte loads of the BF16 logits, 8 values a load; expf; row_chunk * (1.f / row_sum)): EPL 8, flat, expf, the IEEE
//   reciprocal.
// The two vLLM forms are inferred from the sources named; a probe on their outputs fixes the parameters.
#include "ops/common.cuh"

namespace {

struct RsSet {  // stbl_router_softmax_set: a stream's variant
    cudaStream_t st;
    int E, variant;
};
constexpr int kRsMax = 8;  // models with the softmax open at once
RsSet g_rs[kRsMax];
int g_rs_n = 0;  // none: off

__device__ __forceinline__ float ex2_approx(float x) {  // ex2.approx.f32 (no ftz) of x * log2 e, as Triton lowers tl.exp
#ifdef STBL_HIP  // exp2f is accurate where ex2.approx is not; results can differ from CUDA by ulps (docs/strix-halo.md)
    return exp2f(__fmul_rn(x, 1.4426950408889634f));
#else
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(x, 1.4426950408889634f)));
    return r;
#endif
}
__device__ __forceinline__ float rcp_approx(float x) {
#ifdef STBL_HIP
    return __frcp_rn(x);
#else
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}
__device__ __forceinline__ float div_full(float a, float b) {
#ifdef STBL_HIP
    return __fdiv_rn(a, b);
#else
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}

// h [rows][VPT * 32] = the softmax of bf16(s) by row (h may be s: a warp reads its whole row before it writes).
template <int VPT, int EPL, bool GROUPED>
__global__ void k_route_softmax(float *h, const float *s, int rows, int ex, int norm) {
    pdl_wait();
    constexpr int G = VPT / EPL;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, t = threadIdx.x & 31;
    if (row >= rows) return;
    const size_t base = (size_t)row * VPT * 32;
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
        v[i] = ex == 2 ? ex2_approx(d) : ex == 1 ? __expf(d) : expf(d);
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
    const float r = norm == 2 ? rcp_approx(sum) : __frcp_rn(sum);
#pragma unroll
    for (int i = 0; i < VPT; i++)
        h[base + (i / EPL) * 32 * EPL + t * EPL + i % EPL] =
            norm == 0 ? __fdiv_rn(v[i], sum) : norm == 3 ? div_full(v[i], sum) : __fmul_rn(v[i], r);
}

}  // namespace

extern "C" {

void stbl_router_softmax_set(cudaStream_t st, int E, int variant) {
    const int lg = (variant & 15) - 1, ex = (variant >> 4) & 3;
    if (variant && ((E != 512 && !(E == 256 && variant == STBL_RS_TORCH)) || lg < 0 || lg > 3 || ex > 2 || (variant & ~511)))
        throw std::runtime_error("stbl_router_softmax_set: E " + std::to_string(E) + ", variant " + std::to_string(variant) +
                                 " (512 experts, or 256 with STBL_RS_TORCH; kernels.h STBL_RS_*)");
    int i = 0;
    while (i < g_rs_n && g_rs[i].st != st) i++;
    if (!variant) {
        if (i < g_rs_n) g_rs[i] = g_rs[--g_rs_n];
        return;
    }
    if (i == g_rs_n) {
        if (g_rs_n == kRsMax) throw std::runtime_error("stbl_router_softmax_set: more than " + std::to_string(kRsMax) + " streams");
        g_rs_n++;
    }
    g_rs[i] = {st, E, variant};
}

int stbl_rs_take(float *h, const float *s, int n, cudaStream_t st) {
    if (!g_rs_n) return 0;
    const RsSet *r = g_rs, *end = g_rs + g_rs_n;
    while (r < end && r->st != st) r++;
    if (r == end) return 0;  // another model's router: its own score function
    if (n % r->E) throw std::runtime_error("router softmax: " + std::to_string(n) + " values, not rows of " + std::to_string(r->E));
    const int rows = n / r->E, ex = (r->variant >> 4) & 3, norm = (r->variant >> 6) & 3;
    const bool grouped = r->variant & 256;
#define RSL(l, gr) launch(k_route_softmax<16, 1 << l, gr>, GRID(rows, 8), 256, 0, st, h, s, rows, ex, norm)
    if (r->E == 256) {  // STBL_RS_TORCH only (stbl_router_softmax_set)
        launch(k_route_softmax<8, 1, false>, GRID(rows, 8), 256, 0, st, h, s, rows, ex, norm);
        return 1;
    }
    switch ((r->variant & 15) - 1) {
        case 0: grouped ? RSL(0, true) : RSL(0, false); break;
        case 1: grouped ? RSL(1, true) : RSL(1, false); break;
        case 2: grouped ? RSL(2, true) : RSL(2, false); break;
        case 3: grouped ? RSL(3, true) : RSL(3, false); break;
    }
#undef RSL
    return 1;
}

}  // extern "C"
