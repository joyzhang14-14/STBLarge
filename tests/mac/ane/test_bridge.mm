// The Core AI bridge from Objective-C++: load a model, run it on views of Metal buffers, check against a CPU product,
// time calls, and time it against a busy GPU (does the ANE run beside Metal work, and what does each lose).
//
//   test_bridge MODEL.aimodel M K N [unit 1=ANE] [iters]   (a model of one linear y = x W^T, from micro_linear.py)
//   weights: the model's own; the check runs the same model on the CPU unit, so it checks the bridge, not the math.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <atomic>
#include "ane/ane.h"

using namespace stbl::mac;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }

static const char *kBusy = R"(
#include <metal_stdlib>
using namespace metal;
kernel void busy(device float *o [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float a = i * 1e-6f, b = 1.0001f, c = 0.9999f, d = 0.5f;
    for (uint k = 0; k < iters; k++) { a = fma(a, b, c); d = fma(d, c, a); b = fma(b, d, 1e-7f); }
    o[i] = a + b + d;
}
kernel void stream(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i] * 1.0001f + 0.5f;
}
)";

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: test_bridge MODEL M K N [unit] [iters]\n"); return 2; }
    const char *path = argv[1];
    const int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]);
    const int unit = argc > 5 ? atoi(argv[5]) : 1, iters = argc > 6 ? atoi(argv[6]) : 50;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    std::string err;
    auto t0 = clk::now();
    ane::Fn *f = ane::load(path, nullptr, (ane::Unit)unit, &err);
    if (!f) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    printf("load %.1f ms; input %s output %s\n", ms(t0), ane::io_name(f, false, 0).c_str(), ane::io_name(f, true, 0).c_str());
    ane::Fn *fc = ane::load(path, nullptr, ane::CPU, &err);
    id<MTLBuffer> x = [dev newBufferWithLength:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:(size_t)M * N * 2 + 4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> yc = [dev newBufferWithLength:(size_t)M * N * 2 options:MTLResourceStorageModeShared];
    _Float16 *xp = (_Float16 *)x.contents;
    for (size_t i = 0; i < (size_t)M * K; i++) xp[i] = (_Float16)(sinf((float)i * 0.37f) * 0.5f);
    // an offset output view: y at byte 4096 - checks offsets work
    ane::Value in = ane::view(x, 0, ane::F16, {M, K}), out = ane::view(y, 4096, ane::F16, {M, N}), outc = ane::view(yc, 0, ane::F16, {M, N});
    if (!ane::run(f, &in, 1, &out, 1, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (!ane::run(fc, &in, 1, &outc, 1, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const _Float16 *yp = (const _Float16 *)((uint8_t *)y.contents + 4096), *ycp = (const _Float16 *)yc.contents;
    double md = 0, mx = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) md = fmax(md, fabs((double)yp[i] - (double)ycp[i])), mx = fmax(mx, fabs((double)ycp[i]));
    printf("unit %d vs CPU unit: max |diff| %.3g of max |y| %.3g\n", unit, md, mx);
    // latency
    std::vector<double> ts;
    for (int i = 0; i < iters; i++) {
        auto t = clk::now();
        ane::run(f, &in, 1, &out, 1, &err);
        ts.push_back(ms(t));
    }
    std::sort(ts.begin(), ts.end());
    const double alone = ts[ts.size() / 2];
    printf("ANE call alone: median %.3f ms (min %.3f) %.2f TFLOPS\n", alone, ts[0], 2.0 * M * K * N / alone / 1e9);
    // GPU kernels: compute-bound busy, bandwidth-bound stream
    NSError *ne = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBusy] options:nil error:&ne];
    id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"busy"] error:&ne];
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream"] error:&ne];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const size_t nb = 1 << 22, ns = (size_t)1 << 27;  // 512 MB stream buffers
    id<MTLBuffer> ob = [dev newBufferWithLength:nb * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sx = [dev newBufferWithLength:ns * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sy = [dev newBufferWithLength:ns * 4 options:MTLResourceStorageModePrivate];
    auto gpu_job = [&](bool stream_k) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (stream_k) {
            [e setComputePipelineState:ps];
            [e setBuffer:sx offset:0 atIndex:0];
            [e setBuffer:sy offset:0 atIndex:1];
            for (int r = 0; r < 8; r++) [e dispatchThreads:MTLSizeMake(ns / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t it = 4000;
            [e setComputePipelineState:pb];
            [e setBuffer:ob offset:0 atIndex:0];
            [e setBytes:&it length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    };
    for (int kind = 0; kind < 2; kind++) {
        const char *kn = kind ? "bandwidth (stream 8 x 1 GB)" : "compute (fma loop)";
        std::vector<double> g0;
        for (int i = 0; i < 5; i++) g0.push_back(gpu_job(kind));
        std::sort(g0.begin(), g0.end());
        std::atomic<bool> stop{false};
        std::vector<double> ga;
        std::thread th([&] { while (!stop) ga.push_back(gpu_job(kind)); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        std::vector<double> ta;
        auto tw = clk::now();
        while (ms(tw) < 2000) {
            auto t = clk::now();
            ane::run(f, &in, 1, &out, 1, &err);
            ta.push_back(ms(t));
        }
        stop = true;
        th.join();
        std::sort(ta.begin(), ta.end());
        std::sort(ga.begin(), ga.end());
        printf("GPU %s: alone %.2f ms/job, beside ANE %.2f ms/job; ANE call beside GPU %.3f ms (alone %.3f)\n", kn, g0[g0.size() / 2],
               ga.empty() ? 0 : ga[ga.size() / 2], ta[ta.size() / 2], alone);
    }
    ane::free_fn(f);
    ane::free_fn(fc);
    return 0;
}
