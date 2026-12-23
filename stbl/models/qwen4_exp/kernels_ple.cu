// Qwen3.8-Flash-Next: the n-gram layer's (PLE) update of the 4 streams and the BF16 checkpoint's n-gram rows. Two forms
// (models/qwen4_exp/kq_dense_dev.cuh): kVllm as the 4-bit checkpoint is served (b12x sequence/ple/_kernels.py's Triton
// _gated_u_norm and _dilated_conv kernels, 255-414, then Inductor's fp32 X + out with one rounding), kHf as Transformers runs it
// (modeling_qwen4_exp.py Qwen4ExpTextPLELayer 1337-1381 and the decoder layer's add, 1409-1412). Positions go in chunks of
// ring - 9: the first kernel writes each position's normed value U into the ring (row p % R) and its gated value V over its key
// row (key is scratch once its norm is read), the second convolves U over p, p - 3, p - 6, p - 9 and adds. A compile unit.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"

#include <math.h>
#include <stdexcept>

namespace {

constexpr int kSpan = 9;  // (kernel 4 - 1) * dilation 3: the history a position reads
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float sqrt_approx(float x) {  // Triton's tl.sqrt on fp32
#ifdef STBL_HIP
    return __fsqrt_rn(x);
#else
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}

// 1 / rms of a stream's kDim values: kVllm the Triton kernels' sum / kDim (div.full) + eps, rsqrt; kHf torch's mean.
template <int M, int kDim>
__device__ __forceinline__ float inv_rms(float ss) {
    return rsqrtf(__fadd_rn(M == kVllm ? div_full(ss, (float)kDim) : __fmul_rn(ss, 1.f / kDim), kEps));
}

// Block (stream s, position j), 256 threads, columns thread + 256 i. key / query = (1 + w) RMSNorm of the key projection's
// and the stream's segment, BF16; g = their dot / sqrt(hidden): kVllm the fp32 sum of the products / fp32(sqrt(hidden))
// (div.full by that constant, which the compiler folds to one multiply by its fp32 reciprocal: the sum times inv), then sign(g)
// sqrt.approx(max(|g|, 1e-6)), gate = bf16(sigmoid) (_kernels.py:294-305); kHf each product BF16, the sum BF16, times inv
// (torch's tensor / scalar is a times the opmath reciprocal of the scalar), BF16, then sqrt(max(|g|, bf16(1e-6))) (BF16) times
// sign(g), gate = bf16(sigmoid) (modeling 1371-1373). inv = fp32(1 / fp32(sqrt(hidden))), 0.019764235 at 2560: the host's (stbl_qw_ple).
// V = bf16(gate * value) over the key row; U = bf16 (1 + w) RMSNorm of V into ring row (pos0 + j) % R.
template <int M, int kDim>
__global__ void __launch_bounds__(256) kq_ple_gate(float *X, float *key, const float *val, const uint16_t *knorm,
                                                   const uint16_t *qnorm, const uint16_t *unorm, float *ring, int R, int pos0,
                                                   float inv) {
    pdl_wait();
    constexpr int kHcDim = kHc * kDim;
    __shared__ float sh[8];
    constexpr int kI = kDim / 256;
    const int s = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const size_t seg = (size_t)j * kHcDim + s * kDim;
    float kv[kI], qv[kI], sk = 0.f, sqs = 0.f;
#pragma unroll
    for (int i = 0; i < kI; i++) {
        kv[i] = key[seg + t + 256 * i], qv[i] = X[seg + t + 256 * i];
        sk = __fadd_rn(sk, __fmul_rn(kv[i], kv[i])), sqs = __fadd_rn(sqs, __fmul_rn(qv[i], qv[i]));
    }
    const float rk = inv_rms<M, kDim>(block_sum256(sk, sh)), rq = inv_rms<M, kDim>(block_sum256(sqs, sh));
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < kI; i++) {
        const int c = s * kDim + t + 256 * i;
        const float kn = bf16r(__fmul_rn(__fmul_rn(kv[i], rk), __fadd_rn(1.f, bfw(knorm[c]))));
        const float qn = bf16r(__fmul_rn(__fmul_rn(qv[i], rq), __fadd_rn(1.f, bfw(qnorm[c]))));
        dot = __fadd_rn(dot, M == kVllm ? __fmul_rn(kn, qn) : bf16r(__fmul_rn(kn, qn)));
    }
    const float g0 = block_sum256(dot, sh);
    float gate;
    if (M == kVllm) {
        const float g = __fmul_rn(g0, inv);  // div.full by the constant fp32(sqrt(hidden)) as compiled
        const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
        gate = bf16r(sig_triton(__fmul_rn(sg, sqrt_approx(fmaxf(fabsf(g), 1e-6f)))));
    } else {
        const float g = bf16r(__fmul_rn(bf16r(g0), inv));  // fp32(1 / fp32(sqrt(hidden)))
        const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
        gate = bf16r(sig_torch(__fmul_rn(bf16r(sqrtf(fmaxf(fabsf(g), bf16r(1e-6f)))), sg)));
    }
    float v[kI], su = 0.f;
#pragma unroll
    for (int i = 0; i < kI; i++) {
        v[i] = bf16r(__fmul_rn(gate, val[(size_t)j * kDim + t + 256 * i]));
        su = __fadd_rn(su, __fmul_rn(v[i], v[i]));
    }
    const float ru = inv_rms<M, kDim>(block_sum256(su, sh));
    float *u = ring + (size_t)((pos0 + j) % R) * kHcDim + s * kDim;
#pragma unroll
    for (int i = 0; i < kI; i++) {
        const int c = t + 256 * i;
        key[seg + c] = v[i];
        u[c] = bf16r(__fmul_rn(__fmul_rn(v[i], ru), __fadd_rn(1.f, bfw(unorm[s * kDim + c]))));
    }
}

// Channel c (thread) of position j: conv = sum over taps 0..3 of U(p - 9 + 3 tap) w[c][tap] (zeros before position 0), fp32
// from tap 0: kVllm fma per tap (Triton contracts `acc += source * weight`, _kernels.py:369-402), kHf the same order; conv
// BF16; act = kVllm bf16(conv sigmoid(conv)) (tl.sigmoid), kHf bf16(silu(conv)); X = bf16(X + bf16(V + act)).
// A leaf (core/leaf.h; lc its column, lp its position): taps at lp - 9, lp - 6, lp - 3 on its path, its own U from row (pos0 + lc) % R.
template <int M, int kDim>
__global__ void kq_ple_conv(float *X, const float *V, const uint16_t *w, const float *ring, int R, int pos0, int lc, int lp) {
    pdl_wait();
    constexpr int kHcDim = kHc * kDim;
    const int c = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y, p = j == lc ? lp : pos0 + j;
    if (c >= kHcDim) return;
    float a = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; tap++) {
        const int q = p - (3 - tap) * 3;
        const float u = q < 0 ? 0.f : ring[(size_t)((tap == 3 ? pos0 + j : q) % R) * kHcDim + c];
        a = __fmaf_rn(u, bfw(w[(size_t)c * 4 + tap]), a);
    }
    const float cv = bf16r(a);
    const float act = bf16r(M == kVllm ? __fmul_rn(cv, sig_triton(cv)) : silu_torch(cv));
    const size_t at = (size_t)j * kHcDim + c;
    X[at] = bf16r(__fadd_rn(X[at], bf16r(__fadd_rn(V[at], act))));
}

__global__ void kq_ngram_bf16(float *e, const uint16_t *rows, int cnt) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < cnt) e[i] = bfw(rows[i]);
}

}  // namespace

extern "C" {

// key is overwritten (it holds the gated values V after the call); write 0 is not taken (the n-gram layer is never guessed: the
// ring is the only place U goes).
void stbl_qw_ple(float *X, float *key, const float *val, const uint16_t *knorm, const uint16_t *qnorm, const uint16_t *unorm,
                 const uint16_t *conv_w, float *ring, int R, int pos0, int n, int write, int dim, int mode, cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (!write || R <= kSpan) throw std::runtime_error("stbl_qw_ple: the update writes its normed values into a ring of over 9 rows");
    if (lc >= 0 && (lc != n - 1 || n > R - kSpan || lp <= pos0 || lp >= pos0 + lc))
        throw std::runtime_error("stbl_qw_ple: a leaf is the last column of one chunk, at a position of the drafts' after the first");
    if (mode != kHf) kq_vllm_only(dim, "stbl_qw_ple");
    const float sq = (float)sqrt((double)dim), inv = 1.0f / sq;  // the fp32 sqrt(dim) and its fp32 reciprocal
    const int HC = kHc * dim;
    float *V = key;
    for (int j0 = 0; j0 < n; j0 += R - kSpan) {
        const int cnt = n - j0 < R - kSpan ? n - j0 : R - kSpan;
        float *Xc = X + (size_t)j0 * HC, *Vc = V + (size_t)j0 * HC;
        const float *vc = val + (size_t)j0 * dim;
        if (mode == kHf) {
            KQ_DIM(dim, launch(kq_ple_gate<kHf, D>, dim3(kHc, cnt), 256, 0, st, Xc, Vc, vc, knorm, qnorm, unorm, ring, R, pos0 + j0, inv);
                   launch(kq_ple_conv<kHf, D>, dim3(GRID(HC, 256), cnt), 256, 0, st, Xc, (const float *)Vc, conv_w, (const float *)ring, R,
                          pos0 + j0, lc, lp));
        } else {
            launch(kq_ple_gate<kVllm, kVllmDim>, dim3(kHc, cnt), 256, 0, st, Xc, Vc, vc, knorm, qnorm, unorm, ring, R, pos0 + j0, inv);
            launch(kq_ple_conv<kVllm, kVllmDim>, dim3(GRID(HC, 256), cnt), 256, 0, st, Xc, (const float *)Vc, conv_w, (const float *)ring,
                   R, pos0 + j0, lc, lp);
        }
    }
}

void stbl_qw_ngram_bf16(float *e, const uint16_t *rows, int n, int dim, cudaStream_t st) {
    if (n > 0) launch(kq_ngram_bf16, GRID(n * dim, 256), 256, 0, st, e, rows, n * dim);
}

}  // extern "C"
