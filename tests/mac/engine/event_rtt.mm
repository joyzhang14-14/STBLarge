// The GPU <-> host handshake the Mac engine's step depends on (docs/mac/engine.md, "The step", "Measured").
//
//   make -C stbl/mac/engine event_rtt
//
// 1. commit + waitUntilCompleted of one tiny kernel (the earlier port's per-layer round trip: about 120 us on an M5 Pro).
// 2. In one command buffer: kernel, signal R, wait S, kernel; the host spins until R, sets S. The latencies GPU -> host
//    (commit to R seen) and host -> GPU (S set to completion).
// 3. The handshake hidden behind work: kernel, signal R, busy W us, wait S, kernel against the same buffer without the
//    signal and wait, for several W: the time the handshake adds.
// 4. A forward's shape: 40 layers, A us before the signal (attention, router), B after it (shared and hit experts), C
//    after the wait (combine), layers in command buffers of 4 committed two ahead, the host serving each layer's event:
//    the whole time against 40 (A + B + C) of GPU work with no handshake.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <cstdio>
#include <vector>

static const char *kSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void tiny(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1.0f; }
// a dependent chain per thread: about iters * 4 clocks, so its time scales with iters
kernel void busy(device float *x [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float a = x[i], b = 1.0001f;
    for (uint k = 0; k < iters; k++) a = fma(a, b, 1e-7f);
    x[i] = a;
}
)";

static double now_us() {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1000.0;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}
static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}

struct Gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLComputePipelineState> tiny, busy;
    id<MTLBuffer> buf;
    id<MTLSharedEvent> ev;
    uint64_t v = 0;

    void enc_tiny(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:tiny];
        [e setBuffer:buf offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
    }
    void enc_busy(id<MTLCommandBuffer> cb, uint32_t iters) {
        if (!iters) return;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:busy];
        [e setBuffer:buf offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        // one threadgroup per GPU core's worth: the whole GPU busy, like a bandwidth-bound kernel
        [e dispatchThreads:MTLSizeMake(256 * 40, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
    }
    void spin(uint64_t value) {
        while (ev.signaledValue < value) {
        }
    }
};

int main() {
    @autoreleasepool {
        Gpu g;
        g.dev = MTLCreateSystemDefaultDevice();
        if (!g.dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [g.dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        g.tiny = [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny"] error:&err];
        g.busy = [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"busy"] error:&err];
        g.q = [g.dev newCommandQueue];
        g.buf = [g.dev newBufferWithLength:256 * 40 * 4 options:MTLResourceStorageModeShared];
        g.ev = [g.dev newSharedEvent];
        printf("device: %s, working set %.1f GiB\n", g.dev.name.UTF8String, g.dev.recommendedMaxWorkingSetSize / 1073741824.0);

        // calibrate busy: GPU microseconds per 1000 iterations
        double us_per_k = 0;
        {
            std::vector<double> t;
            for (int r = 0; r < 20; r++) {
                id<MTLCommandBuffer> cb = [g.q commandBuffer];
                g.enc_busy(cb, 20000);
                [cb commit];
                [cb waitUntilCompleted];
                t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
            }
            us_per_k = median(t) / 20.0;
            printf("busy kernel: %.2f us per 1000 iterations (GPU time)\n", us_per_k);
        }
        auto iters_for = [&](double us) { return (uint32_t)(us / us_per_k * 1000.0); };

        // 1. commit + wait
        {
            std::vector<double> t;
            for (int r = 0; r < 300; r++) {
                id<MTLCommandBuffer> cb = [g.q commandBuffer];
                g.enc_tiny(cb);
                const double t0 = now_us();
                [cb commit];
                [cb waitUntilCompleted];
                t.push_back(now_us() - t0);
            }
            printf("1. commit + waitUntilCompleted, tiny kernel: p50 %.1f us, p90 %.1f us\n", median(t), pct(t, 0.9));
        }

        // 2. signal / spin / set / wait within one command buffer
        {
            std::vector<double> up, down, total;
            for (int r = 0; r < 300; r++) {
                const uint64_t R = ++g.v, S = ++g.v;
                id<MTLCommandBuffer> cb = [g.q commandBuffer];
                g.enc_tiny(cb);
                [cb encodeSignalEvent:g.ev value:R];
                [cb encodeWaitForEvent:g.ev value:S];
                g.enc_tiny(cb);
                const double t0 = now_us();
                [cb commit];
                g.spin(R);
                const double t1 = now_us();
                g.ev.signaledValue = S;
                [cb waitUntilCompleted];
                const double t2 = now_us();
                up.push_back(t1 - t0), down.push_back(t2 - t1), total.push_back(t2 - t0);
            }
            printf("2. one buffer, tiny, signal R, wait S, tiny: commit -> R seen p50 %.1f us; S set -> completed p50 %.1f us; "
                   "total p50 %.1f us\n", median(up), median(down), median(total));
        }

        // 3. the handshake behind W us of work
        for (double W : {0.0, 25.0, 50.0, 100.0, 200.0}) {
            std::vector<double> with, without, seen_after;
            for (int r = 0; r < 100; r++) {
                for (int hs = 0; hs < 2; hs++) {
                    const uint64_t R = ++g.v, S = ++g.v;
                    id<MTLCommandBuffer> cb = [g.q commandBuffer];
                    g.enc_busy(cb, iters_for(100));
                    if (hs) [cb encodeSignalEvent:g.ev value:R];
                    g.enc_busy(cb, iters_for(W));
                    if (hs) [cb encodeWaitForEvent:g.ev value:S];
                    g.enc_busy(cb, iters_for(100));
                    const double t0 = now_us();
                    [cb commit];
                    if (hs) {
                        g.spin(R);
                        seen_after.push_back(now_us() - t0);
                        g.ev.signaledValue = S;
                    }
                    [cb waitUntilCompleted];
                    (hs ? with : without).push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                }
            }
            printf("3. 100 us, signal, %5.0f us, wait, 100 us: GPU time p50 %.1f us with the handshake, %.1f without: +%.1f us "
                   "(R seen %.1f us after commit)\n", W, median(with), median(without), median(with) - median(without), median(seen_after));
        }

        // 4. a forward's shape
        struct Shape {
            double A, B, C;
            const char *what;
        };
        for (Shape sh : {Shape{250, 120, 30, "decode-like (A 250, B 120, C 30 us)"}, Shape{150, 40, 20, "short layers (A 150, B 40, C 20 us)"},
                         Shape{250, 0, 30, "nothing after the signal (B 0)"}}) {
            const int L = 40, chunk = 4;
            std::vector<double> with, base;
            for (int r = 0; r < 20; r++) {
                for (int hs = 0; hs < 2; hs++) {
                    const uint64_t b0 = g.v;
                    g.v += 2 * L + 2;
                    auto R = [&](int il) { return b0 + 2 * (uint64_t)il + 1; };
                    std::vector<id<MTLCommandBuffer>> cbs;
                    auto encode = [&](int ci) {
                        id<MTLCommandBuffer> cb = [g.q commandBufferWithUnretainedReferences];
                        for (int il = ci * chunk; il < std::min(L, (ci + 1) * chunk); il++) {
                            g.enc_busy(cb, iters_for(sh.A));
                            if (hs) [cb encodeSignalEvent:g.ev value:R(il)];
                            g.enc_busy(cb, iters_for(sh.B));
                            if (hs) [cb encodeWaitForEvent:g.ev value:R(il) + 1];
                            g.enc_busy(cb, iters_for(sh.C));
                        }
                        [cb commit];
                        cbs.push_back(cb);
                    };
                    const double t0 = now_us();
                    encode(0);
                    encode(1);
                    for (int il = 0; il < L; il++) {
                        if (hs) {
                            g.spin(R(il));
                            g.ev.signaledValue = R(il) + 1;
                        }
                        if ((il + 1) % chunk == 0 && (il + 1) / chunk + 1 < (L + chunk - 1) / chunk) encode((il + 1) / chunk + 1);
                    }
                    [cbs.back() waitUntilCompleted];
                    (hs ? with : base).push_back(now_us() - t0);
                }
            }
            printf("4. %s: 40 layers %.2f ms with the handshake, %.2f ms without (+%.1f us per layer)\n", sh.what, median(with) / 1000,
                   median(base) / 1000, (median(with) - median(base)) / L);
        }
    }
    return 0;
}
