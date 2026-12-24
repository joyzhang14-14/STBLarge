// Per-call time of one layer's ANE models through the bridge, alone and beside GPU load (a bandwidth-bound stream kernel
// and the engine-like case of both), with the worker thread at a given QoS.
//   test_contend DIR LAYER [qos: 0 default, 1 user-interactive]
#include <pthread.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#include "ane/ane.h"
using namespace stbl::mac;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
static const char *kSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void stream(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = x[i] * 1.0001f + 0.5f; }
kernel void busy(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float a = i * 1e-6f, b = 1.0001f, c = 0.9999f, d = 0.5f;
    for (uint k = 0; k < 4000; k++) { a = fma(a, b, c); d = fma(d, c, a); b = fma(b, d, 1e-7f); }
    o[i] = a + b + d;
}
)";
int main(int argc, char **argv) {
    const std::string dir = argv[1];
    const int L = atoi(argv[2]), qos = argc > 3 ? atoi(argv[3]) : 0;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    std::string err;
    ane::Fn *fi = ane::load(dir + "/L" + std::to_string(L) + "_attn_in.aimodel", nullptr, ane::NEURAL_ENGINE, &err);
    ane::Fn *fo = ane::load(dir + "/L" + std::to_string(L) + "_attn_out.aimodel", nullptr, ane::NEURAL_ENGINE, &err);
    ane::Fn *fs = ane::load(dir + "/L" + std::to_string(L) + "_shared.aimodel", nullptr, ane::NEURAL_ENGINE, &err);
    if (!fi || !fo || !fs) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int S = 512;
    auto B = [&](size_t n) { return [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared]; };
    // BIG=k: the engine's buffers of k chunks, views of the last chunk (does a view's cost grow with its buffer?)
    const int big = getenv("BIG") ? atoi(getenv("BIG")) : 1;
    const size_t c0 = (size_t)(big - 1) * S;
    id<MTLBuffer> X = B(big * S * 5120), QA = B(big * S * 1280), KV = B(big * S * 512), Q = B(big * S * 32768), O = B(big * S * 32768), Y = B(big * S * 5120);
    ane::Value xi = ane::view(X, c0 * 5120 * 2, ane::F16, {S, 5120});
    ane::Value oi[3] = {ane::view(QA, c0 * 1280 * 2, ane::F16, {S, 1280}), ane::view(KV, c0 * 512 * 2, ane::F16, {S, 512}), ane::view(Q, c0 * 32768 * 2, ane::F16, {S, 32768})};
    ane::Value xo = ane::view(O, c0 * 32768 * 2, ane::F16, {S, 32768}), yo = ane::view(Y, c0 * 5120 * 2, ane::F16, {S, 5120});
    NSError *ne = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&ne];
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream"] error:&ne];
    id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"busy"] error:&ne];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const size_t ns = (size_t)1 << 27;
    id<MTLBuffer> sx = [dev newBufferWithLength:ns * 4 options:MTLResourceStorageModePrivate], sy = [dev newBufferWithLength:ns * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ob = [dev newBufferWithLength:(1 << 22) * 4 options:MTLResourceStorageModeShared];
    auto measure = [&](const char *label) {
        std::vector<double> t3[3];
        std::thread w([&] {
            if (qos) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            for (int i = 0; i < 12; i++) {
                auto t = clk::now(); ane::run(fi, &xi, 1, oi, 3, &err); t3[0].push_back(ms(t));
                t = clk::now(); ane::run(fo, &xo, 1, &yo, 1, &err); t3[1].push_back(ms(t));
                t = clk::now(); ane::run(fs, &xi, 1, &yo, 1, &err); t3[2].push_back(ms(t));
            }
        });
        w.join();
        for (auto &v : t3) std::sort(v.begin(), v.end());
        printf("%-34s attn_in %.2f attn_out %.2f shared %.2f ms (medians)\n", label, t3[0][6], t3[1][6], t3[2][6]);
    };
    measure("alone");
    for (int kind = 0; kind < 2; kind++) {
        std::atomic<bool> stop{false};
        std::thread g([&] {
            while (!stop) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                if (kind == 0) {
                    [e setComputePipelineState:ps]; [e setBuffer:sx offset:0 atIndex:0]; [e setBuffer:sy offset:0 atIndex:1];
                    for (int r = 0; r < 4; r++) [e dispatchThreads:MTLSizeMake(ns / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [e setComputePipelineState:pb]; [e setBuffer:ob offset:0 atIndex:0];
                    [e dispatchThreads:MTLSizeMake(1 << 22, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        measure(kind == 0 ? "beside GPU stream (bandwidth)" : "beside GPU fma loop (compute)");
        stop = true; g.join();
    }
    return 0;
}
