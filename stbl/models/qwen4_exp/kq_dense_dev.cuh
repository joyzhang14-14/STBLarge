// Device helpers of Qwen3.8-Flash-Next's dense kernels (models/qwen4_exp/kernels_*.cu): the references' elementwise primitives,
// each named after the implementation whose instructions it reproduces, and the block sum order of b12x's CuTe kernels. The
// two forms of every kernel are template instances (kVllm: the 4-bit checkpoint's vLLM / b12x / Inductor arithmetic; kHf: the
// BF16 checkpoint's Transformers arithmetic), picked on the host by the QwRound field the entry takes.
#pragma once
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

// The sizes the kernels are built for (template instances), config.json's: hidden_size (KQ_DIM: Qwen3.8-Flash-Next 2560,
// Qwen4-35B-A3B 2048), linear_num_value_heads over 16 key heads of 128 (KQ_VH: 48, 32), num_attention_heads over 2 KV heads of 256
// (KQ_QH: 24, 16). An entry takes the model's size and runs its instance (the body sees it as the constant D, V or Q); a size
// without one throws. stbl_qw_shape_ok (kernels_misc.cu) asks the same macros for the load.
#define KQ_SIZE2(name, var, a, b, sym, ...)                                                                             \
    do {                                                                                                                \
        if ((var) == (a)) {                                                                                             \
            constexpr int sym = (a);                                                                                    \
            __VA_ARGS__;                                                                                                \
        } else if ((var) == (b)) {                                                                                      \
            constexpr int sym = (b);                                                                                    \
            __VA_ARGS__;                                                                                                \
        } else {                                                                                                        \
            throw std::runtime_error(std::string("qwen4_exp kernels: ") + name + " " + std::to_string(var) + " has no instance"); \
        }                                                                                                               \
    } while (0)
#define KQ_DIM(dim, ...) KQ_SIZE2("hidden size", dim, 2560, 2048, D, __VA_ARGS__)
#define KQ_VH(vh, ...) KQ_SIZE2("GDN value heads", vh, 48, 32, V, __VA_ARGS__)
#define KQ_QH(qh, ...) KQ_SIZE2("QSA query heads", qh, 24, 16, Q, __VA_ARGS__)
// The 4-bit checkpoint's forms (kVllm) are built for Qwen3.8-Flash-Next's sizes only (their references are its vLLM build's).
constexpr int kVllmDim = 2560;
inline void kq_vllm_only(int dim, const char *entry) {
    if (dim != kVllmDim)
        throw std::runtime_error(std::string(entry) + ": the 4-bit checkpoint's form is built for hidden size 2560, not " + std::to_string(dim));
}

namespace {

constexpr int kVllm = 0, kHf = 1;  // QwRound's kQwFormVllm / kQwFormHf
constexpr int kHc = 4;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float bfw(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }  // a BF16 weight's value
__device__ __forceinline__ uint16_t bf16bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float ex2_approx(float x) {
#ifdef STBL_HIP  // accurate exp2 where CUDA has ex2.approx.ftz; ulp differences possible (docs/strix-halo.md)
    return exp2f(x);
#else
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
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
// exp under fast math (Triton's tl.exp on fp32, CuTe DSL's cute.math.exp(fastmath=True)): ex2.approx(x log2e).
__device__ __forceinline__ float exp_fast(float x) { return ex2_approx(__fmul_rn(x, kLog2e)); }
// sigmoid, CuTe DSL: 1 / (1 + exp(-x, fastmath)), the division IEEE (b12x norm/hyperconnection/_cute.py:49-51).
__device__ __forceinline__ float sig_cute(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, exp_fast(-x))); }
// sigmoid, Triton (tl.sigmoid = 1 / (1 + tl.exp(-x)); fp32 `/` is div.full.f32).
__device__ __forceinline__ float sig_triton(float x) { return div_full(1.f, __fadd_rn(1.f, exp_fast(-x))); }
// torch.sigmoid / F.silu on CUDA (opmath float, libdevice expf, IEEE division).
__device__ __forceinline__ float sig_torch(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float silu_torch(float x) { return __fdiv_rn(x, __fadd_rn(1.f, expf(-x))); }

// The shared expert's mid = SiLU(g) u (stbl_qw_shared_act). kVllm: Inductor's triton_poi_fused_mul_silu_slice (the compile cache's
// cn44gwn...py:24-34): bf16(g / (exp(-g) + 1) * u), libdevice exp, `/` div.full, one rounding; kHf: bf16(bf16(silu(g)) * u)
// (modeling 1025).
template <int M>
__device__ __forceinline__ float shared_act_val(float gv, float u) {
    return M == kVllm ? bf16r(__fmul_rn(div_full(gv, __fadd_rn(expf(-gv), 1.f)), u)) : bf16r(__fmul_rn(bf16r(silu_torch(gv)), u));
}
// The shared expert's output times its gate (stbl_qw_shared_gate): bf16(bf16(sigmoid(sg)) * sh), both forms.
__device__ __forceinline__ float shared_gate_val(float sg, float sh) { return bf16r(__fmul_rn(bf16r(sig_torch(sg)), sh)); }

// The butterfly of b12x's warp_reduce (_lib/intrinsics.py:5795-5806): offsets 1, 2, 4, 8, 16; every lane ends with the sum.
__device__ __forceinline__ float bfly_sum(float v) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// b12x's block_reduce(warp_reduce(v)) over 256 threads (_lib/intrinsics.py:5810-5830): the 8 warps' sums, read by lanes 0..7 of
// every warp (the other lanes 0), butterflied again. Every thread gets the total. sh: 8 floats of shared memory.
__device__ __forceinline__ float block_sum256(float v, float *sh) {
    v = bfly_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float w = (threadIdx.x & 31) < 8 ? sh[threadIdx.x & 31] : 0.f;
    w = bfly_sum(w);
    __syncthreads();
    return w;
}
// The same order for 128 threads (4 warps) or 64 (2): the warps' sums butterflied by the lanes below the warp count.
template <int kWarps>
__device__ __forceinline__ float block_sum(float v, float *sh) {
    v = bfly_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float w = (threadIdx.x & 31) < kWarps ? sh[threadIdx.x & 31] : 0.f;
    w = bfly_sum(w);
    __syncthreads();
    return w;
}

}  // namespace

