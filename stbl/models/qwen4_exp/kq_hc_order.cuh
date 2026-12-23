// The sum of squares of b12x's Triton grouped RMSNorm (norm/hyperconnection/_kernels.py:40-59, _grouped_rmsnorm_kernel) in the
// order the served build compiled it to (Triton 3.7.1 for sm_121, fp fusion on: BLOCK_H 4096 over the 2560 columns, num_warps
// 8, #blocked sizePerThread 8 / threadsPerWarp 32 / warpsPerCTA 8, so each of the 256 threads holds 2 x 8 columns):
//   - thread t holds columns 8 t .. 8 t + 7 and 2048 + 8 t .. 2048 + 8 t + 7 (0 past column 2559), values v0 .. v15 in that order;
//   - its sum (the PTX's packed f32x2 chain, low lane): s = fma(v0, v0, v1 * v1), then for e = 2, 4, .., 14:
//     s = fma(ve, ve, s), s = s + v(e+1) * v(e+1);
//   - the warp's butterfly over lanes 16, 8, 4, 2, 1 (shfl.sync.bfly, own + partner);
//   - the 8 warps' sums (lane 0 of each, through shared memory) read by lanes 0..7 and butterflied over 4, 2, 1; lane 0's result.
// Functions a host build runs too (a host driver checks them against a transcription of the PTX); the kernel keeps only the loads,
// the shuffles and the shared memory.
#pragma once

#if defined(__CUDACC__) || defined(__CUDA__)
#define HCN_HD __host__ __device__ __forceinline__
#elif defined(__HIP__)
#include <math.h>
#define HCN_HD __host__ __device__ __attribute__((always_inline)) inline
#else
#include <math.h>
#define HCN_HD inline
#endif

namespace hcn {

constexpr int kThreads = 256, kWarps = 8, kPer = 16;

HCN_HD float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}
HCN_HD float add_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
HCN_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

// The column of thread t's value e (0 .. 15).
HCN_HD int col(int t, int e) { return (e < 8 ? 0 : 2048) + 8 * t + (e & 7); }

// Thread t's sum over its values v[0 .. 15] (0 where the column is past the row).
HCN_HD float thread_sum(const float *v) {
    float s = fma_rn(v[0], v[0], mul_rn(v[1], v[1]));
    for (int e = 2; e < kPer; e += 2) {
        s = fma_rn(v[e], v[e], s);
        s = add_rn(s, mul_rn(v[e + 1], v[e + 1]));
    }
    return s;
}

// Host only: the block's total from the 256 threads' sums, the warp butterflies and the 8-lane butterfly as the kernel runs them.
inline float host_block_sum(const float *thr) {
    float w[kWarps];
    for (int wi = 0; wi < kWarps; wi++) {
        float l[32], n[32];
        for (int i = 0; i < 32; i++) l[i] = thr[wi * 32 + i];
        for (int o = 16; o; o >>= 1) {
            for (int i = 0; i < 32; i++) n[i] = add_rn(l[i], l[i ^ o]);
            for (int i = 0; i < 32; i++) l[i] = n[i];
        }
        w[wi] = l[0];
    }
    for (int o = 4; o; o >>= 1) {
        float n[kWarps];
        for (int i = 0; i < kWarps; i++) n[i] = add_rn(w[i], w[i ^ o]);
        for (int i = 0; i < kWarps; i++) w[i] = n[i];
    }
    return w[0];
}

}  // namespace hcn
