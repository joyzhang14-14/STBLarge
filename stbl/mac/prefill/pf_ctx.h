// The prefill module's Metal context: a local stand-in until `core` publishes its context
// (~/src/external/mac-dsv41-shared/core/). It holds what the prefill kernels need: the device, a queue, the
// library compiled from prefill.metal at load (no offline Metal toolchain is needed), and a pipeline cache by name.
// When core's context lands, PfCtx is built from core's device and queue (pf_ctx_init_with) and nothing else changes.
#pragma once
#ifndef __OBJC__
#error "stbl/mac/prefill is Objective-C++ (Metal): include from .mm files"
#endif
#import <Metal/Metal.h>

#include <string>
#include <unordered_map>

namespace stbl::mac::prefill {

struct PfCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;
};

// Device = the system default, a new queue, the library compiled (Metal 4, for the tensor ops of
// MetalPerformancePrimitives). False with *err on failure.
bool pf_ctx_init(PfCtx &c, std::string *err);
// The same on a device and queue that someone else (core) owns.
bool pf_ctx_init_with(PfCtx &c, id<MTLDevice> dev, id<MTLCommandQueue> q, std::string *err);
// The pipeline of a kernel of prefill.metal (compiled once, cached). Throws std::runtime_error when missing.
id<MTLComputePipelineState> pf_pipe(PfCtx &c, const std::string &name);
// A shared-storage buffer of n bytes (n > 0).
id<MTLBuffer> pf_buf(PfCtx &c, size_t n);

}  // namespace stbl::mac::prefill
