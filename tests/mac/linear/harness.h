// tests/mac/linear/harness.h: a small Metal stand-in for the tests and the benchmark (device, queue, shared buffers,
// one command buffer per run with its GPU time).
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>

#include <functional>
#include <thread>
#include <vector>

#include "mac/linear/linear.h"

namespace lintest {

using namespace stbl::mac::linear;

struct Dev {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    Linear lin;
    bool open() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        q = [dev newCommandQueue];
        std::string err;
        if (!lin.init(dev, &err)) {
            fprintf(stderr, "linear init: %s\n", err.c_str());
            return false;
        }
        return true;
    }
    Buf buf(size_t bytes) {
        Buf b;
        b.buf = [dev newBufferWithLength:(bytes + 15) / 16 * 16 options:MTLResourceStorageModeShared];
        if (!b.buf) {
            fprintf(stderr, "alloc %zu failed\n", bytes);
            exit(1);
        }
        return b;
    }
    template <class T> T *ptr(const Buf &b) { return (T *)((uint8_t *)b.buf.contents + b.off); }
    // encodes f into one compute encoder, commits, waits; returns GPU seconds
    double run(const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        f(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "command buffer error: %s\n", cb.error.localizedDescription.UTF8String);
            exit(1);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
};

// parallel for over [0, n)
inline void pfor(int n, const std::function<void(int)> &f) {
    const int nt = std::max(1, std::min((int)std::thread::hardware_concurrency(), 16));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
            for (int i = t; i < n; i += nt) f(i);
        });
    for (auto &t : th) t.join();
}

}  // namespace lintest
