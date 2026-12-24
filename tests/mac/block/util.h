// Test helpers of the block module: a device and queue (a stand-in until the core module's context is used), shared
// buffers, data generators, a run-and-wait, GPU timing, and pass / fail bookkeeping.
#pragma once
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <functional>
#include <random>
#include <vector>

#include "kernels.h"

struct Env {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    BlkKernels *k = nullptr;
};

inline Env env_open() {
    Env e;
    e.dev = MTLCreateSystemDefaultDevice();
    e.q = [e.dev newCommandQueue];
    char err[1024];
    BlkCfg c;
    e.k = blk_create(e.dev, c, err, sizeof err);
    if (!e.k) {
        fprintf(stderr, "%s\n", err);
        exit(2);
    }
    return e;
}

inline id<MTLBuffer> newbuf(const Env &e, size_t bytes) {
    id<MTLBuffer> b = [e.dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
    memset(b.contents, 0, b.length);
    return b;
}
template <class T>
inline id<MTLBuffer> upload(const Env &e, const std::vector<T> &v) {
    id<MTLBuffer> b = newbuf(e, v.size() * sizeof(T));
    memcpy(b.contents, v.data(), v.size() * sizeof(T));
    return b;
}
inline BlkBuf B(id<MTLBuffer> b, size_t off = 0) { return BlkBuf{b, off}; }
template <class T>
inline T *P(id<MTLBuffer> b) { return (T *)b.contents; }

// encode with f, commit, wait
inline void run(const Env &e, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    id<MTLCommandBuffer> cb = [e.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    f(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
        exit(2);
    }
}
// GPU microseconds per call: reps calls in one encoder (one command buffer), best of `trials` command buffers (15: other jobs on the GPU or memory make single runs noisy)
inline double time_us(const Env &e, int reps, const std::function<void(id<MTLComputeCommandEncoder>)> &f, int trials = 15,
                      MTLDispatchType type = MTLDispatchTypeSerial) {
    double best = 1e30;
    for (int t = 0; t < trials + 1; t++) {
        id<MTLCommandBuffer> cb = [e.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:type];
        for (int r = 0; r < reps; r++) f(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
        if (t > 0 && us < best) best = us;  // the first is a warm-up
    }
    return best;
}

// ---- values ----
inline float bf16r_h(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}
inline uint16_t bf16_bits(float x) {
    float r = bf16r_h(x);
    uint32_t u;
    memcpy(&u, &r, 4);
    return (uint16_t)(u >> 16);
}
inline float bf16_val(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float r;
    memcpy(&r, &u, 4);
    return r;
}
inline uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
inline float e4m3_val(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.f + m / 8.f, e - 7);
    return s ? -v : v;
}
inline float e8m0_val(uint8_t s) { return ldexpf(1.f, (int)s - 127); }

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    double normal() { return std::normal_distribution<double>(0, 1)(g); }
    double uni() { return std::uniform_real_distribution<double>(0, 1)(g); }
    int below(int n) { return (int)(g() % (uint64_t)n); }
};
// activations like a hidden state: normal, sd `sd`, a few outliers 30x, BF16-rounded
inline std::vector<float> hidden(Rng &r, size_t n, float sd) {
    std::vector<float> v(n);
    for (auto &x : v) x = bf16r_h((float)(r.normal() * sd * (r.uni() < 0.002 ? 30 : 1)));
    return v;
}
inline std::vector<uint16_t> bf16_weights(Rng &r, size_t n, float sd) {
    std::vector<uint16_t> v(n);
    for (auto &x : v) x = bf16_bits((float)(r.normal() * sd));
    return v;
}
// round to nearest even on the E4M3 grid, |x| <= 448 (torch's cast to float8_e4m3fn after the clamp)
inline float e4m3_round_h(float x) {
    const float a = fabsf(x);
    float r;
    if (a < 0.015625f) {
        r = nearbyintf(a * 512.f) / 512.f;
    } else {
        uint32_t u = fbits(a);
        u = (u + 0x7ffffu + ((u >> 20) & 1u)) & 0xfff00000u;
        memcpy(&r, &u, 4);
    }
    return copysignf(r, x);
}
inline uint8_t e4m3_code_h(float x) {  // the code of e4m3_round_h(x)
    const float r = e4m3_round_h(x), a = fabsf(r);
    const uint8_t s = signbit(r) ? 0x80 : 0;
    if (a == 0.f) return s;
    if (a < 0.015625f) return s | (uint8_t)(a * 512.f);
    const uint32_t u = fbits(a);
    const int e = (int)((u >> 23) & 0xff) - 127 + 7;
    return s | (uint8_t)((e << 3) | ((u >> 20) & 7));
}
// an FP8 E4M3 weight with UE8M0 32x32 scales like the checkpoint's: normal values within +-448 to codes, scales around 2^-9
inline void fp8_weights(Rng &r, int rows, int k, std::vector<uint8_t> &w, std::vector<uint8_t> &s) {
    w.resize((size_t)rows * k), s.resize((size_t)(rows / 32) * (k / 32));
    for (auto &c : w) c = e4m3_code_h(fminf(fmaxf((float)(r.normal() * 60), -448.f), 448.f));
    for (auto &x : s) x = (uint8_t)(127 - 9 - r.below(3) + 1);
}

// ---- results ----
struct Tally {
    int fails = 0;
    void check(bool ok, const char *what, const char *fmt = "", double a = 0, double b = 0, double c = 0) {
        printf("  %-4s %s", ok ? "ok" : "FAIL", what);
        if (fmt[0]) {
            printf("  ");
            printf(fmt, a, b, c);
        }
        printf("\n");
        if (!ok) fails++;
    }
};
