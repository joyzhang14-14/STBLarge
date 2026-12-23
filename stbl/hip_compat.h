// HIP backend (GPU_BACKEND=hip, -DSTBL_HIP; Makefile): the CUDA names the portable kernels use,
// mapped to HIP equivalents so the units compile unchanged. Loaded by kernels.h before anything
// else; a HIP build never sees <cuda.h> (model.cu guards its include).
//
// What maps how (docs/strix-halo.md has the full status):
//   streams/events/memory/copy/launch  -> hip* equivalents (plain launches: HIP has no
//     programmatic dependent launch, so pdl_wait/pdl_prefetch below are no-ops and stream
//     order alone serializes kernels, exactly as a plain CUDA launch does)
//   cudaFuncSetAttribute               -> shim: the dynamic-shared-memory limit goes to HIP,
//     the L1 carveout preference (no HIP equivalent) is accepted and ignored
//   __nv_bfloat16                      -> HIP native type
//   __nv_fp8_e4m3                      -> software codec here, always on HIP (exact E4M3, RNE,
//     saturating at +-448 as cvt.rn.satfinite does; slower, same codes; see FP8 note below)
//   driver-API band mapping (cuMem*)   -> the call sites are compiled out on HIP (memguard,
//     pf_devtmp, direct slots stay off); the opaque types here only let the headers parse
// PTX tensor-core units (mma.sync block-scaled/BF16/FP8, cp.async) are not mapped at all:
// the HIP link excludes them and core/hip_stubs.cpp fails their entry points clearly.
#pragma once
#ifdef STBL_HIP
#include <hip/hip_runtime.h>
// ROCm 7 renamed the float16 headers and moved the BF16 conversions into hip_bf16.h (the
// __hip_bfloat16 type with its __x member lives there; the legacy hip_bfloat16.h type has a
// `data` member instead). Accept both spellings; audited against the ROCm 7.2.1 headers
// (docs/strix-halo.md, "First-compile audit").
#if __has_include(<hip/hip_bf16.h>)
#include <hip/hip_bf16.h>
#elif __has_include(<hip/hip_bfloat16.hpp>)
#include <hip/hip_bfloat16.hpp>
#else
#error "STBL HIP build needs <hip/hip_bf16.h> (ROCm 7+) or <hip/hip_bfloat16.hpp> (ROCm 6.x) for __hip_bfloat16"
#endif
#include <stddef.h>
#include <stdint.h>

// Warp shuffles/ballot: ROCm's templates take a 64-bit mask and static_assert on narrower
// integer mask types (amd_warp_sync_functions.h, verified on ROCm 10); the portable kernels
// pass CUDA's 32-bit mask literals (0xffffffffu, ~0u). These forwarders widen the mask and
// are defined BEFORE the renaming macros below, so their bodies bind to the HIP templates;
// they keep the CUDA-visible signatures (32-bit mask, 32-bit ballot result) the kernels were
// written against. Wave32 targets (gfx1151) are the intent; a wave64 compile truncates the
// same way and is a compile check only.
template <typename T>
__device__ inline T stbl_hip_shfl_sync(unsigned int mask, T var, int srcLane) {
    return __shfl_sync((unsigned long long)mask, var, srcLane);
}
template <typename T>
__device__ inline T stbl_hip_shfl_sync(unsigned int mask, T var, int srcLane, int width) {
    return __shfl_sync((unsigned long long)mask, var, srcLane, width);
}
template <typename T>
__device__ inline T stbl_hip_shfl_up_sync(unsigned int mask, T var, unsigned int delta) {
    return __shfl_up_sync((unsigned long long)mask, var, delta);
}
template <typename T>
__device__ inline T stbl_hip_shfl_up_sync(unsigned int mask, T var, unsigned int delta, int width) {
    return __shfl_up_sync((unsigned long long)mask, var, delta, width);
}
template <typename T>
__device__ inline T stbl_hip_shfl_down_sync(unsigned int mask, T var, unsigned int delta) {
    return __shfl_down_sync((unsigned long long)mask, var, delta);
}
template <typename T>
__device__ inline T stbl_hip_shfl_down_sync(unsigned int mask, T var, unsigned int delta, int width) {
    return __shfl_down_sync((unsigned long long)mask, var, delta, width);
}
template <typename T>
__device__ inline T stbl_hip_shfl_xor_sync(unsigned int mask, T var, int laneMask) {
    return __shfl_xor_sync((unsigned long long)mask, var, laneMask);
}
template <typename T>
__device__ inline T stbl_hip_shfl_xor_sync(unsigned int mask, T var, int laneMask, int width) {
    return __shfl_xor_sync((unsigned long long)mask, var, laneMask, width);
}
__device__ inline unsigned int stbl_hip_ballot_sync(unsigned int mask, int predicate) {
    return (unsigned int)__ballot_sync((unsigned long long)mask, predicate);
}
#define __shfl_sync stbl_hip_shfl_sync
#define __shfl_up_sync stbl_hip_shfl_up_sync
#define __shfl_down_sync stbl_hip_shfl_down_sync
#define __shfl_xor_sync stbl_hip_shfl_xor_sync
#define __ballot_sync stbl_hip_ballot_sync

// Cache-hint loads: ROCm provides __ldcs/__ldcg only for __half/__half2 pointers (verified on
// ROCm 10), while the portable kernels use them on uint32/uint4/float pointers. These are
// plain loads, which is exactly what ROCm's own __half overloads do; the streaming/caching
// hint has no numeric effect and RDNA has no direct equivalent. __match_any_sync gets the
// same 64-bit-mask widening as the shuffles above.
template <typename T>
__device__ inline T stbl_hip_ldcs(const T* p) { return *p; }
template <typename T>
__device__ inline T stbl_hip_ldcg(const T* p) { return *p; }
template <typename T>
__device__ inline unsigned int stbl_hip_match_any_sync(unsigned int mask, T value) {
    return (unsigned int)__match_any_sync((unsigned long long)mask, value);
}
#define __ldcs stbl_hip_ldcs
#define __ldcg stbl_hip_ldcg
#define __match_any_sync stbl_hip_match_any_sync

// Directed-rounding float add/sub/FMA (__fadd_rd/ru, __fsub_rd/ru, __fmaf_rd/ru): ROCm has no directed FP32
// rounding (RDNA rounds to nearest only), but the certified output-head screening
// (ops/head_screen.cu, ops/head_bf16.cu) needs lower bounds rounded toward -inf and upper
// bounds toward +inf, exactly: round-to-nearest there could exclude the true argmax row
// and silently return a wrong token. These compute the exact sum with integer arithmetic:
// the exact product has a <=48-bit mantissa; product and c are aligned into a 128-bit
// window 72 bits below the coarser operand's LSB, so the coarser operand is exact, the
// finer is exact or one sticky bit, and the magnitude add/subtract is exact in the window.
// The (window, sticky) pair is then rounded to the float grid in software. The rounding is
// exact: bits dropped from the window only set the sticky flag, and the directed decision
// consumes exactly that flag (no double rounding). stbl/test_directed_rounding.cpp checks
// this against a full-width integer reference. Only rd/ru: the only modes the kernels use.
namespace stbl_hip_detail_rnd {
struct FParts { uint32_t m; int e; bool neg; };  // value = m * 2^(e-23); subnormal: e=-126
__device__ inline FParts fsplit(float f) {
    const uint32_t u = __float_as_uint(f);
    FParts p;
    p.neg = (u >> 31) != 0;
    const uint32_t raw = (u >> 23) & 0xffu;
    p.m = u & 0x7fffffu;
    if (raw == 0) p.e = -126;
    else { p.m |= 0x800000u; p.e = (int)raw - 127; }
    return p;
}
__device__ inline int bitlen64(uint64_t v) { return 64 - __builtin_clzll(v); }  // v != 0
__device__ inline int bitlen128(unsigned __int128 v) {
    const uint64_t hi = (uint64_t)(v >> 64);
    return hi ? 128 - __builtin_clzll(hi) : bitlen64((uint64_t)v);
}
// Round the exact magnitude w * 2^sw (+ a positive fraction < 2^sw iff sticky) to float.
__device__ inline float finish(bool neg, unsigned __int128 w, int sw, bool sticky, bool up) {
    if (w == 0) return __uint_as_float(up ? 0u : 0x80000000u);  // reachable only as x + (-x): +0, except toward -inf: -0
    const int L = bitlen128(w);
    int ev = sw + L - 1;
    int eu = ev - 23;
    if (eu < -149) eu = -149;
    const int sh = eu - sw;
    unsigned __int128 idx;
    bool inexact;
    if (sh >= 128) { idx = 0; inexact = true; }  // w > 0 here, and magnitude < 2^eu
    else if (sh >= 0) {
        idx = w >> sh;
        inexact = sticky || (sh > 0 && (w & (((unsigned __int128)1 << sh) - 1)) != 0);
    } else { idx = w << (-sh); inexact = sticky; }
    const bool mag_up = (!neg && up) || (neg && !up);
    if (mag_up && inexact) idx += 1;
    uint32_t bits;
    if (eu == -149) {  // subnormal grid: the index is the encoding (2^23 is the least normal)
        bits = (neg ? 0x80000000u : 0u) | (uint32_t)idx;
    } else {
        if (idx >= (unsigned __int128)(1u << 24)) { idx >>= 1; ev += 1; }
        if (ev > 127) bits = (neg ? 0x80000000u : 0u) | (mag_up ? 0x7f800000u : 0x7f7fffffu);
        else bits = (neg ? 0x80000000u : 0u) | ((uint32_t)(ev + 127) << 23) | ((uint32_t)idx - 0x800000u);
    }
    return __uint_as_float(bits);
}
__device__ inline float fmaf_dir(float a, float b, float c, bool up) {
    const uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b), uc = __float_as_uint(c);
    if (((ua >> 23) & 0xffu) == 0xffu || ((ub >> 23) & 0xffu) == 0xffu || ((uc >> 23) & 0xffu) == 0xffu)
        return __fmaf_rn(a, b, c);  // inf/nan operand: the IEEE result is mode-independent
    const FParts pa = fsplit(a), pb = fsplit(b), pc = fsplit(c);
    const bool sp = pa.neg ^ pb.neg;
    const uint64_t mp = (uint64_t)pa.m * pb.m;   // exact product mantissa, < 2^48
    const int ep = pa.e + pb.e - 46;             // product = mp * 2^ep
    const uint64_t mc = pc.m;                    // c = mc * 2^ec, mc < 2^24
    int ec = pc.e - 23;
    if (mp == 0) {                               // a or b is zero: the exact result is c
        if (mc != 0) return c;
        if (sp == pc.neg) return __uint_as_float(pc.neg ? 0x80000000u : 0u);
        return __uint_as_float(up ? 0u : 0x80000000u);  // opposite-sign zeros cancel
    }
    if (mc == 0) ec = ep;  // c is +-0: the exact result is the product (fine operand is zero)
    uint64_t mC, mF;       // coarse (larger scale) and fine operands
    int sC, sF; bool signC, signF;
    if (ep >= ec) { mC = mp; sC = ep; signC = sp; mF = mc; sF = ec; signF = pc.neg; }
    else          { mC = mc; sC = ec; signC = pc.neg; mF = mp; sF = ep; signF = sp; }
    const int kMargin = 72;
    const int sw = sC - kMargin;  // window LSB scale; coarse fits exactly (mC < 2^48 -> < 2^120)
    const unsigned __int128 wC = (unsigned __int128)mC << kMargin;
    unsigned __int128 wF = 0;
    bool stickyF = false;
    const int shift = sC - sF;
    if (mF != 0) {
        if (shift <= kMargin) wF = (unsigned __int128)mF << (kMargin - shift);
        else {
            const int drop = shift - kMargin;
            if (drop >= 64) stickyF = true;  // mF > 0 dropped whole: its value lies in (0, 2^sw)
            else { wF = mF >> drop; stickyF = (mF & (((uint64_t)1 << drop) - 1)) != 0; }
        }
    }
    unsigned __int128 wD;
    bool sticky, neg;
    if (signC == signF) {
        wD = wC + wF; neg = signC; sticky = stickyF;
    } else {
        const int evC = sC + bitlen64(mC) - 1;  // mC > 0: coarse is the product (mp > 0) or a nonzero c
        const int evF = mF ? sF + bitlen64(mF) - 1 : sC - 1000;
        bool cBigger;
        if (evC != evF) cBigger = evC > evF;
        else cBigger = wC >= wF;  // equal magnitude exponents: shift <= 47, both exact in the window
        const unsigned __int128 wBig = cBigger ? wC : wF;
        const unsigned __int128 wSmall = cBigger ? wF : wC;
        const bool stickySmall = cBigger ? stickyF : false;  // only the fine operand can be sticky
        neg = cBigger ? signC : signF;
        wD = wBig - wSmall;
        if (stickySmall) { wD -= 1; sticky = true; }  // exact magnitude lies just below wD's grid point
        else sticky = false;
    }
    return finish(neg, wD, sw, sticky, up);
}
}  // namespace stbl_hip_detail_rnd
__device__ inline float stbl_hip_fadd_rd(float a, float b) { return stbl_hip_detail_rnd::fmaf_dir(a, 1.0f, b, false); }
__device__ inline float stbl_hip_fadd_ru(float a, float b) { return stbl_hip_detail_rnd::fmaf_dir(a, 1.0f, b, true); }
__device__ inline float stbl_hip_fsub_rd(float a, float b) { return stbl_hip_detail_rnd::fmaf_dir(a, 1.0f, -b, false); }
__device__ inline float stbl_hip_fsub_ru(float a, float b) { return stbl_hip_detail_rnd::fmaf_dir(a, 1.0f, -b, true); }
__device__ inline float stbl_hip_fmaf_rd(float a, float b, float c) { return stbl_hip_detail_rnd::fmaf_dir(a, b, c, false); }
__device__ inline float stbl_hip_fmaf_ru(float a, float b, float c) { return stbl_hip_detail_rnd::fmaf_dir(a, b, c, true); }
// The product rounded on its own. HIP's __fmul_rn is a plain a * b, which clang fuses into a following __fadd_rn
// (v_fmac_f32: one rounding); CUDA's intrinsic is never contracted. The empty asm hides the product from the add.
// "#pragma clang fp contract(off)" is not enough: a negated operand turns the add into a subtraction that fuses again.
__device__ __forceinline__ float stbl_hip_fmul_rn(float a, float b) {
    float p = a * b;
#ifdef __HIP_DEVICE_COMPILE__
    asm("" : "+v"(p));  // register only: no instruction, no memory or wave synchronization
#endif
    return p;
}
#define __fmul_rn stbl_hip_fmul_rn
#define __fadd_rd stbl_hip_fadd_rd
#define __fadd_ru stbl_hip_fadd_ru
#define __fsub_rd stbl_hip_fsub_rd
#define __fsub_ru stbl_hip_fsub_ru
#define __fmaf_rd stbl_hip_fmaf_rd
#define __fmaf_ru stbl_hip_fmaf_ru

typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;
typedef hipError_t cudaError_t;
typedef hipMemcpyKind cudaMemcpyKind;
typedef hipDeviceProp_t cudaDeviceProp;
typedef hipGraph_t cudaGraph_t;
typedef hipGraphExec_t cudaGraphExec_t;
typedef int CUresult;
typedef hipStream_t CUstream;
typedef hipStreamCaptureStatus cudaStreamCaptureStatus;
typedef hipFuncAttributes cudaFuncAttributes;
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorUnknown hipErrorUnknown
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
// ROCm's hipGraphInstantiate takes a node/log buffer; the flags form is hipGraphInstantiateWithFlags.
inline hipError_t stbl_hip_graph_instantiate(hipGraphExec_t *exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
#define cudaGraphInstantiate stbl_hip_graph_instantiate
// hipEventRecordWithFlags returns hipErrorNotSupported on some ROCm versions; the flags are a capture
// hint only, so fall back to a plain record there (graphs stay off on HIP regardless, issue #4).
inline hipError_t stbl_hip_event_record_flags(hipEvent_t e, hipStream_t st, int flags) {
    hipError_t err = hipEventRecordWithFlags(e, st, flags);
    return err == hipErrorNotSupported ? hipEventRecord(e, st) : err;
}
#define cudaEventRecordWithFlags stbl_hip_event_record_flags
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin  // HIP's enum name (verified at ROCm 7.2.1)
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaGetErrorString hipGetErrorString
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocPortable hipHostAllocPortable
// Real functions survive the close ledger's function-like macros, (cudaMallocHost)(...) and #undef.
template<class T> inline hipError_t cudaMalloc(T **p, size_t n) { return hipMalloc((void **)p, n); }
inline hipError_t cudaFree(void *p) { return hipFree(p); }
template<class T> inline hipError_t cudaMallocHost(T **p, size_t n) { return hipHostMalloc((void **)p, n); }
inline hipError_t cudaFreeHost(void *p) { return hipHostFree(p); }
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamDestroy hipStreamDestroy
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetErrorName hipGetErrorName
#define cudaGetLastError hipGetLastError
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
enum { cudaFuncAttributePreferredSharedMemoryCarveout = 1000001, cudaSharedmemCarveoutMaxL1 = 100 };
template <typename F>
inline hipError_t stbl_hip_func_attr(F *f, int attr, int v) {
    if (attr == cudaFuncAttributePreferredSharedMemoryCarveout) return hipSuccess;  // no HIP equivalent
    const hipError_t e = hipFuncSetAttribute((const void *)f, (hipFuncAttribute)attr, v);  // HIP's enum type name (verified on ROCm 10.0/10.2 headers; the CUDA spelling does not exist in HIP)
    // The caller gets the failure here. Left as the thread's last error it would fail the next launch(), whose own
    // check (ops/common.cuh) reads hipGetLastError.
    if (e != hipSuccess) (void)hipGetLastError();
    return e;
}
#define cudaFuncSetAttribute stbl_hip_func_attr
// Driver-API types the band-mapping headers name (bodies compiled out on HIP, see above).
typedef uint64_t CUdeviceptr;
// Stream-ordered 32-bit write (models/mistral_large5/recipe.cu). HIP takes a pointer; the default flag is 0 in both APIs.
#define CU_STREAM_WRITE_VALUE_DEFAULT 0
#define cuStreamWriteValue32(st, ptr, value, flags) hipStreamWriteValue32((st), (void *)(uintptr_t)(ptr), (value), (flags))
typedef uint64_t CUmemGenericAllocationHandle;
struct CUmemAllocationProp {
    uint64_t a[8];
};
struct CUmemAccessDesc {
    uint64_t a[4];
};
// ROCm headers define CUDA_SUCCESS as a macro for hipSuccess (amd_hip_runtime.h, verified on
// ROCm 10); defining our own enumerator then collides. Only supply it when the header did not.
#ifndef CUDA_SUCCESS
enum { CUDA_SUCCESS = 0 };
#endif
// __grid_constant__ is an optional qualifier; dropping it changes no layout or value.
#define __grid_constant__
// BF16: HIP's native type and conversions (same bits as CUDA's). ROCm's header spells the scalar
// rounding conversion without the _rn suffix; the macro after the include is safe either way.
typedef __hip_bfloat16 __nv_bfloat16;
#define __float2bfloat16_rn __float2bfloat16
#if __has_include(<hip/hip_fp16.h>)
#include <hip/hip_fp16.h>  // ROCm 7+ spelling
#elif __has_include(<hip/hip_fp16.hpp>)
#include <hip/hip_fp16.hpp>
#else
#error "STBL HIP build needs <hip/hip_fp16.h> (ROCm 7+) or <hip/hip_fp16.hpp> (ROCm 6.x) for __half"
#endif
// FP8 is always the software codec below on HIP. The native __hip_fp8_e4m3 was checked by
// header read at ROCm 7.2.1, but the first real compile (ROCm 10, MI300X) showed its
// constructors/conversions are host/device-split in ways the portable kernels cannot use
// (no usable default constructor in device code, host-only operator float). The software
// codec is exact (oracle-proven, stbl/test_e4m3_codec.cpp), and the hot FP8 MMA units are
// excluded on HIP regardless; the remaining conversion sites are not hot paths.
// Software E4M3 (bias 7, S.1111.111 = NaN): every finite E4M3 value is exact in binary32, and
// the float->code direction rounds to nearest even, saturating at +-448 (the codes' in-range
// inputs are already within +-448 where the engine converts).
__host__ __device__ __forceinline__ uint32_t stbl_f2u(float f) {
    union { float f; uint32_t u; } c;
    c.f = f;
    return c.u;
}
__host__ __device__ __forceinline__ float stbl_u2f(uint32_t u) {
    union { float f; uint32_t u; } c;
    c.u = u;
    return c.f;
}
struct __nv_fp8_e4m3 {
    uint8_t __x;
    __host__ __device__ __nv_fp8_e4m3() : __x(0) {}
    __host__ __device__ __nv_fp8_e4m3(float v) : __x(stbl_e4m3_code(v)) {}
    __host__ __device__ operator float() const { return stbl_e4m3_value(__x); }
    __host__ __device__ static uint8_t stbl_e4m3_code(float v) {
        uint32_t s = (stbl_f2u(v) >> 24) & 0x80u;
        float a = v < 0.f ? -v : v;
        if (a != a) return (uint8_t)(s | 0x7fu);  // NaN
        if (a >= 464.f) return (uint8_t)(s | 0x7eu);  // saturate (448 is the largest finite code)
        if (a < 0x1p-6f) {  // subnormal step 2^-9; rounding up to 8 lands on the smallest normal's code
            float t = a * 512.f;
            uint32_t n = (uint32_t)t;
            float d = t - (float)n;
            if (d > 0.5f || (d == 0.5f && (n & 1u))) n++;
            return (uint8_t)(s | (n > 8u ? 8u : n));
        }
        uint32_t u = stbl_f2u(a), m = u & 0x7fffffu;
        uint32_t code = ((((u >> 23) & 0xff) - 120u) << 3) | (m >> 20);  // exponent field (bias 7) << 3 | mantissa
        uint32_t rem = m & 0xfffffu;  // dropped bits: half is 0x80000
        if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
        return (uint8_t)(s | (code > 0x7eu ? 0x7eu : code));
    }
    __host__ __device__ static float stbl_e4m3_value(uint8_t c) {
        uint32_t s = (c & 0x80u) ? 0x80000000u : 0u, e = (c >> 3) & 0xf, m = c & 7u;
        if (e == 15 && m == 7) return stbl_u2f(s | 0x7fc00000u);
        if (!e) {
            float r = (float)m * 0x1p-9f;
            return (c & 0x80u) ? -r : r;  // negating +0.0 gives -0.0, keeping code 0x80's sign
        }
        return stbl_u2f(s | ((e + 120u) << 23) | (m << 20));
    }
};
typedef uint16_t __nv_fp8x2_storage_t;
#endif  // STBL_HIP
