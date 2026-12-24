// stbl/mac/core/mac_ctx.h: the Metal context every stbl/mac module uses.
//
// Plain structs and functions; the Metal objects are handed out as they are (id<MTLDevice>, id<MTLBuffer>,
// id<MTLComputeCommandEncoder>, ...), so a module may call Metal directly at any point. Include from Objective-C++
// (.mm) with ARC (-fobjc-arc): the structs hold strong Objective-C references.
//
// What it does:
//   - device + command queues (one main queue, one aux queue for copies/IO-side work);
//   - compiles .metal sources at load (runtime compiler; this Mac has no offline `metal` toolchain installed), with
//     `#include "x.h"` resolved by this file from the given include dirs (textual inlining, each file once), plus
//     preprocessor macros; libraries are cached by (path or key, macros);
//   - compute pipelines cached by (library, function name, function constants);
//   - buffers in shared storage (unified memory: CPU pointer == GPU memory), or wrapping page-aligned host memory
//     without copying (e.g. an mmap'ed region or a posix_memalign'ed slot pool);
//   - one command buffer per step, with a compute encoder handed to whoever encodes next; GPU time of the step from
//     the command buffer's GPUStartTime / GPUEndTime.
//
// Thread safety: ctx_library_* and ctx_pipeline are guarded by a mutex (safe from several threads). A Step is used by
// one thread at a time.
#pragma once

#import <Metal/Metal.h>

#include <stdint.h>

#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace stbl::mac {

// ---------------------------------------------------------------------------------------------------------------------
// Context

struct CtxOptions {
    std::vector<std::string> include_dirs;  // searched for #include "..." in .metal sources (after the source's own dir)
    bool fast_math = false;                 // MTLCompileOptions.mathMode: false = safe (IEEE-ish; default for exactness)
    MTLLanguageVersion language = MTLLanguageVersion3_2;
    bool verbose = false;  // print each compile and its time to stderr
};

struct Ctx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;      // the main queue: steps go here
    id<MTLCommandQueue> aux_queue = nil;  // a second queue (copies, uploads) so they need not wait behind a step
    CtxOptions opt;
    std::mutex mu;  // guards the caches below
    std::map<std::string, id<MTLLibrary>> libs;                  // key: path-or-key + '\0' + macros
    std::map<std::string, id<MTLComputePipelineState>> pipes;    // key: lib address + fn + consts
    size_t bytes_allocated = 0;                                  // ctx_alloc total (not freed buffers subtracted)
};

// Creates the context on the system default device. Throws std::runtime_error when there is no Metal device.
Ctx *ctx_create(const CtxOptions &opt = {});
void ctx_destroy(Ctx *c);

// A process-wide context made on first use with default options plus include dir stbl/mac/core (found next to this
// source file at build time, overridable with STBL_MAC_CORE_DIR). Never destroyed.
Ctx &ctx_default();

// The directory of this source file (stbl/mac/core), as compiled in; STBL_MAC_CORE_DIR overrides.
std::string core_dir();

// ---------------------------------------------------------------------------------------------------------------------
// Libraries and pipelines

struct Macro {
    std::string name, value;  // #define name value
};

// Compiles a .metal file (its #includes inlined from: the file's own dir, Ctx::opt.include_dirs, extra_include_dirs).
// Cached by (path, macros); the file's mtime is not watched. Throws std::runtime_error with the compiler's log on error.
id<MTLLibrary> ctx_library_file(Ctx *c, const std::string &path, const std::vector<Macro> &macros = {},
                                const std::vector<std::string> &extra_include_dirs = {});
// Compiles source text; `key` names it in the cache and in errors. #includes resolved from Ctx::opt.include_dirs and
// extra_include_dirs.
id<MTLLibrary> ctx_library_source(Ctx *c, const std::string &key, const std::string &source,
                                  const std::vector<Macro> &macros = {},
                                  const std::vector<std::string> &extra_include_dirs = {});
// The source after #include inlining (what is handed to the compiler); for debugging and tests.
std::string ctx_preprocess(Ctx *c, const std::string &source, const std::string &own_dir,
                           const std::vector<std::string> &extra_include_dirs = {});

// A function constant ([[function_constant(index)]]).
struct FnConst {
    enum Type : uint8_t { Bool, Int, UInt, Float, UShort, UChar } type = UInt;
    uint32_t index = 0;
    union {
        bool b;
        int32_t i;
        uint32_t u;
        float f;
        uint16_t us;
        uint8_t uc;
    };
    FnConst() : u(0) {}
    static FnConst boolean(uint32_t idx, bool v) { FnConst k; k.type = Bool, k.index = idx, k.b = v; return k; }
    static FnConst i32(uint32_t idx, int32_t v) { FnConst k; k.type = Int, k.index = idx, k.i = v; return k; }
    static FnConst u32(uint32_t idx, uint32_t v) { FnConst k; k.type = UInt, k.index = idx, k.u = v; return k; }
    static FnConst f32(uint32_t idx, float v) { FnConst k; k.type = Float, k.index = idx, k.f = v; return k; }
    static FnConst u16(uint32_t idx, uint16_t v) { FnConst k; k.type = UShort, k.index = idx, k.us = v; return k; }
    static FnConst u8(uint32_t idx, uint8_t v) { FnConst k; k.type = UChar, k.index = idx, k.uc = v; return k; }
};

// The compute pipeline of `fn` in `lib` with the given constants. Cached. Throws on a missing function or a failed
// pipeline build.
id<MTLComputePipelineState> ctx_pipeline(Ctx *c, id<MTLLibrary> lib, const std::string &fn,
                                         const std::vector<FnConst> &consts = {});
// Shorthand: ctx_pipeline(c, ctx_library_file(c, path, macros), fn, consts).
id<MTLComputePipelineState> ctx_pipeline_file(Ctx *c, const std::string &path, const std::string &fn,
                                              const std::vector<FnConst> &consts = {},
                                              const std::vector<Macro> &macros = {});

// ---------------------------------------------------------------------------------------------------------------------
// Buffers (all MTLResourceStorageModeShared, hazard tracking default (tracked) unless `untracked`)

id<MTLBuffer> ctx_alloc(Ctx *c, size_t bytes, const char *label = nullptr, bool untracked = false);
// Wraps host memory without a copy. `ptr` must be page-aligned (16 KiB on Apple silicon) and `bytes` a multiple of
// the page size (rounded up here: the caller's region must extend that far). The memory must outlive the buffer;
// nothing is freed by Metal. Returns nil when Metal refuses (e.g. not aligned).
id<MTLBuffer> ctx_wrap(Ctx *c, void *ptr, size_t bytes, const char *label = nullptr);
// Copies host data into a new shared buffer.
id<MTLBuffer> ctx_upload(Ctx *c, const void *src, size_t bytes, const char *label = nullptr);
inline void *buf_ptr(id<MTLBuffer> b) { return [b contents]; }
template <class T> inline T *buf_as(id<MTLBuffer> b) { return (T *)[b contents]; }
size_t page_size();  // getpagesize(): 16384 here

// ---------------------------------------------------------------------------------------------------------------------
// One step = one command buffer

struct Step {
    Ctx *ctx = nullptr;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;  // the open compute encoder, nil when none
    MTLDispatchType dispatch = MTLDispatchTypeSerial;
    bool committed = false;
    double cpu_t0 = 0, cpu_commit = 0, cpu_done = 0;  // host seconds (mach time): begin, commit, wait returned
};

// Begins a step on the main queue (or `q`). `unretained`: the command buffer does not retain the resources it uses
// (less CPU per encode; the caller keeps them alive until the step completes, which the engine does anyway).
Step step_begin(Ctx *c, bool unretained = true, id<MTLCommandQueue> q = nil);
// The open compute encoder, opening one if needed. Serial by default: each dispatch sees the previous one's writes
// (Metal inserts the barriers for tracked resources; for untracked ones and in concurrent mode, call step_barrier).
id<MTLComputeCommandEncoder> step_encoder(Step &s, MTLDispatchType type = MTLDispatchTypeSerial);
// A buffer-scope memory barrier in the open encoder (needed between dependent dispatches in a concurrent encoder).
void step_barrier(Step &s);
// Ends the open compute encoder (if any) and returns the command buffer, for a module that wants its own blit pass,
// encoder, or event. The next step_encoder opens a new compute encoder.
id<MTLCommandBuffer> step_cmdbuf(Step &s);
// Ends the encoder and commits. Does not wait.
void step_commit(Step &s);
// Waits for a committed step (commits first if needed). Throws std::runtime_error with the command buffer's error
// if the GPU reported one.
void step_wait(Step &s);
// Commit + wait.
inline void step_run(Step &s) { step_wait(s); }
// GPU time of a completed step in milliseconds (GPUEndTime - GPUStartTime). 0 if not completed.
double step_gpu_ms(const Step &s);
// Host time from step_begin to the end of step_wait, ms.
double step_wall_ms(const Step &s);

// ---------------------------------------------------------------------------------------------------------------------
// Dispatch helpers (encode into any compute encoder)

// Sets the pipeline and dispatches `n` threads in 1-D, threadgroups of `tg` (0: the pipeline's
// maxTotalThreadsPerThreadgroup clipped to 256). Uses dispatchThreads (non-uniform threadgroups are fine on Apple GPUs).
void dispatch_1d(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, size_t n, size_t tg = 0);
// dispatchThreadgroups with explicit grid and threadgroup size.
void dispatch_groups(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, MTLSize groups, MTLSize tg);
// Binds buffers at indices 0..n-1 (offset 0).
void set_buffers(id<MTLComputeCommandEncoder> e, std::initializer_list<id<MTLBuffer>> bufs);
// A buffer whose kernels reach other buffers through its pointer (the expert pool's other slot buffers: experts/cache.h,
// CacheConfig::contiguous). buf_reach(b, others) notes them; use_reach(e, b) makes them resident for encoder e
// (useResource, read), as binding b does for b. Without others noted, use_reach does nothing.
void buf_reach(id<MTLBuffer> b, NSArray<id<MTLBuffer>> *others);
void use_reach(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b);
// Binds a small constant struct at `index` (setBytes, <= 4 KiB).
template <class T> inline void set_value(id<MTLComputeCommandEncoder> e, const T &v, uint32_t index) {
    [e setBytes:&v length:sizeof(T) atIndex:index];
}

// Host seconds (monotonic).
double now_s();

}  // namespace stbl::mac
