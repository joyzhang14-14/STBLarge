// Fake HIP headers for host-only tests (stbl/test_e4m3_codec.cpp and CI dry-runs).
// Not for real builds: real builds use the installed ROCm headers.
#pragma once
#include <cstdint>
typedef void* hipStream_t; typedef void* hipEvent_t; typedef int hipError_t;
typedef int hipMemcpyKind; typedef int hipFuncAttribute;
struct hipDeviceProp_t { int dummy; }; struct hipFuncAttributes { int dummy; };
typedef void* hipGraph_t; typedef void* hipGraphExec_t;
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone=0, hipStreamIsCapturing=1, hipStreamCaptureStatusActive=2 };
enum { hipSuccess=0, hipErrorNotSupported=1, hipErrorInvalidValue=2, hipErrorOutOfMemory=3, hipErrorUnknown=4, hipErrorNotReady=5, hipStreamCaptureModeThreadLocal=0 };
inline hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t*, hipGraph_t, unsigned long long) { return 0; }
inline hipError_t hipEventRecordWithFlags(hipEvent_t, hipStream_t, int) { return 0; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return 0; }
inline hipError_t hipFuncSetAttribute(const void*, hipFuncAttribute, int) { return 0; }
inline hipError_t hipGetLastError() { return 0; }
template <typename T> inline T __shfl_sync(unsigned long long, T v, int, int = 32) { return v; }
template <typename T> inline T __shfl_up_sync(unsigned long long, T v, unsigned int, int = 32) { return v; }
template <typename T> inline T __shfl_down_sync(unsigned long long, T v, unsigned int, int = 32) { return v; }
template <typename T> inline T __shfl_xor_sync(unsigned long long, T v, int, int = 32) { return v; }
inline unsigned long long __ballot_sync(unsigned long long, int) { return 0; }
template <typename T> inline unsigned long long __match_any_sync(unsigned long long, T) { return 0; }
inline unsigned int __float_as_uint(float f) { union { float f; unsigned int u; } v; v.f = f; return v.u; }
inline float __uint_as_float(unsigned int u) { union { float f; unsigned int u; } v; v.u = u; return v.f; }
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
// Declarations only: the host arithmetic oracles never allocate GPU memory.
#include <cstddef>
hipError_t hipMalloc(void **, std::size_t);
hipError_t hipFree(void *);
hipError_t hipHostMalloc(void **, std::size_t);
hipError_t hipHostFree(void *);
