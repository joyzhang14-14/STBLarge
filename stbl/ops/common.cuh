// split_engine.py: stbl/kernels.cu lines 13-66, moved verbatim (S1 of the generic-engine migration).
// Included by every kernel compile unit (S10): the device helpers (in each unit's anonymous namespace) and the host
// launch helpers of the C entry points.
#pragma once
#include "kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <stdexcept>
#include <string>

namespace {

// STBL_PDL (Programmatic Dependent Launch): a kernel may be launched while the one before it on the stream is still
// running. Every kernel here calls pdl_wait() before it reads anything an earlier kernel wrote or writes anything:
// it returns once the previous kernel has completed and its writes are visible (a no-op for a plain launch), and then
// lets the next kernel launch. Before it a kernel only reads weights (the GEMVs load their first weight chunk), so
// the arithmetic and its order are those of a plain launch.
__device__ __forceinline__ void pdl_wait() {
#ifndef STBL_HIP  // HIP has no programmatic dependent launch: stream order serializes launches, as a plain CUDA launch does
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// L2 prefetch of the 128-byte line holding p (weights a kernel reads first, before pdl_wait()).
__device__ __forceinline__ void pdl_prefetch(const void *p) {
#ifndef STBL_HIP
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#else
    (void)p;  // a prefetch hint only; dropping it changes no values
#endif
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 2^ceil(log2(t)) for positive normal t, by exponent/mantissa bits (the official fast_log2_ceil).
__device__ __forceinline__ float pow2_ceil(float t) {
    const uint32_t b = __float_as_uint(t);
    const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffffu) != 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ float e8m0(uint8_t s) { return __uint_as_float((uint32_t)s << 23); }
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float e4m3_value(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float)v;
}

__device__ __forceinline__ float e4m3_round(float x) {  // RNE to e4m3, x already within +-448
    return (float)__nv_fp8_e4m3(x);
}

__constant__ float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float fp4_round(float v) {  // v within [-6, 6], ties to even on the e2m1 grid
    const float a = fabsf(v);
    const float step = a < 2.f ? .5f : (a < 4.f ? 1.f : 2.f);
    return copysignf(rintf(a / step) * step, v);
}

}  // namespace

#define GRID(n, b) (((n) + (b) - 1) / (b))

// STBL_PDL=1 launches every kernel of this file with programmatic stream serialization (Programmatic Dependent Launch):
// it may start while the kernel before it on the stream is still running and waits for it in pdl_wait(); in a CUDA
// graph captured from such launches the kernel-to-kernel edges are programmatic. Default on; STBL_PDL=0: plain launches.
static bool pdl_on() {
    static const bool v = [] {
        const char *e = getenv("STBL_PDL");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return v;
}
// An empty grid (no work) is not launched, as before when such a launch failed unnoticed; any other failed launch throws
// (the kernel would not run and its outputs keep their old values). Not covered: the <<<>>> launches outside launch().
template <typename... E, typename... A>
static void launch(void (*k)(E...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A &&...a) {
    if (!grid.x || !grid.y || !grid.z) return;
#ifdef STBL_HIP  // plain launch: HIP has no programmatic stream serialization attribute
    k<<<grid, block, smem, st>>>(static_cast<A &&>(a)...);
    const cudaError_t e = cudaGetLastError();
#else
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = smem, cfg.stream = st;
    cfg.attrs = at, cfg.numAttrs = pdl_on() ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, k, static_cast<A &&>(a)...);
#endif
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("kernel launch failed: ") + cudaGetErrorName(e) + " (grid " + std::to_string(grid.x) + "x" +
                                 std::to_string(grid.y) + "x" + std::to_string(grid.z) + ", block " + std::to_string(block.x) + "x" +
                                 std::to_string(block.y) + "x" + std::to_string(block.z) + ", " + std::to_string(smem) +
                                 " bytes of dynamic shared memory): the kernel got a shape it was not written for (e.g. more "
                                 "than 48 KiB of shared memory without raising its limit, or a grid dimension over the limit), "
                                 "not a machine fault; report it with the model and the settings");
}

// The FP8 128-block activation quantization's divisions as the official Triton kernel (kernels-community/finegrained-fp8 v4,
// fp8_act_quant_inline) compiles them: div.full.f32 (the approximate division; checked against the official kernel's outputs, 11-19:
// the scales equal max|a| * fp32(1/448) at 9,344 of 9,344). STBL_FP8_ACT_DIV=1 (for comparison only): IEEE divisions.
static int fp8_act_div() {
    static const int v = [] {
        const char *e = getenv("STBL_FP8_ACT_DIV");
        return e && e[0] ? atoi(e) : 0;
    }();
    return v;
}
__device__ __forceinline__ float div_full(float a, float b) {
#ifdef STBL_HIP  // IEEE division here; can differ from div.full.f32 in the last ulp (docs/strix-halo.md)
    return __fdiv_rn(a, b);
#else
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
__device__ __forceinline__ float fp8_act_scale(float amax, int div) { return div ? __fdiv_rn(amax, 448.f) : div_full(amax, 448.f); }
// a / max(a_s, 1e-12) (the scale as max.f32 floors it), then the e4m3 conversion (cvt.rn.satfinite: saturating at +-448).
__device__ __forceinline__ uint32_t fp8_act_code(float a, float s, int div) {
    const float d = fmaxf(s, 1e-12f);
    return (uint32_t)__nv_fp8_e4m3(div ? __fdiv_rn(a, d) : div_full(a, d)).__x;
}

// STBL_KOLD=1: the earlier kernels where a faster one with the same arithmetic replaced them (A/B runs); STBL_KOLD=2:
// only those of the latest round (k_gemv_mxfp4_cv, k_gemv_fp8_cv), which kernels_old(2) asks for.
static bool kernels_old(int round = 1) {
    static const int v = [] {
        const char *e = getenv("STBL_KOLD");
        return e ? atoi(e) : 0;
    }();
    return v >= 1 && v <= round;
}
