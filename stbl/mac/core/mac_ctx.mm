// stbl/mac/core/mac_ctx.mm: see mac_ctx.h. Build with -fobjc-arc.
#include "mac_ctx.h"

#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#if !__has_feature(objc_arc)
#error "mac_ctx.mm must be compiled with -fobjc-arc"
#endif

#ifndef STBL_MAC_CORE_SRC_DIR
#define STBL_MAC_CORE_SRC_DIR ""
#endif

namespace stbl::mac {

double now_s() {
    static mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return t;
    }();
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

size_t page_size() { return (size_t)getpagesize(); }

std::string core_dir() {
    if (const char *e = getenv("STBL_MAC_CORE_DIR"); e && e[0]) return e;
    std::string d = STBL_MAC_CORE_SRC_DIR;
    if (d.empty()) {  // fall back to this file's directory as the compiler saw it
        std::string f = __FILE__;
        size_t k = f.rfind('/');
        d = k == std::string::npos ? "." : f.substr(0, k);
    }
    return d;
}

Ctx *ctx_create(const CtxOptions &opt) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("stbl/mac/core: no Metal device");
    Ctx *c = new Ctx();
    c->dev = dev;
    c->queue = [dev newCommandQueueWithMaxCommandBufferCount:64];
    c->aux_queue = [dev newCommandQueue];
    c->queue.label = @"stbl.main";
    c->aux_queue.label = @"stbl.aux";
    c->opt = opt;
    return c;
}

void ctx_destroy(Ctx *c) { delete c; }

Ctx &ctx_default() {
    static Ctx *c = [] {
        CtxOptions o;
        o.include_dirs.push_back(core_dir());
        if (const char *e = getenv("STBL_MAC_VERBOSE"); e && atoi(e)) o.verbose = true;
        return ctx_create(o);
    }();
    return *c;
}

// ---------------------------------------------------------------------------------------------------------------------
// #include inlining

static bool read_file(const std::string &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static std::string dir_of(const std::string &p) {
    size_t k = p.rfind('/');
    return k == std::string::npos ? std::string(".") : p.substr(0, k);
}

static std::string real_path(const std::string &p) {
    char buf[PATH_MAX];
    return realpath(p.c_str(), buf) ? std::string(buf) : p;
}

// Inlines `#include "name"` (quotes only; <...> is left for the Metal compiler: <metal_stdlib> etc.). Each file is
// inlined once per compile (headers here use #pragma once or guards anyway; #pragma once is dropped since the result is
// one translation unit). A #line directive keeps compiler messages pointing at the right file and line.
static void inline_includes(const std::string &src, const std::string &src_name, const std::string &own_dir,
                            const std::vector<std::string> &dirs, std::set<std::string> &seen, std::string &out,
                            int depth) {
    if (depth > 32) throw std::runtime_error("stbl/mac/core: #include nesting too deep in " + src_name);
    std::istringstream in(src);
    std::string line;
    int lineno = 0;
    out += "#line 1 \"" + src_name + "\"\n";
    while (std::getline(in, line)) {
        lineno++;
        size_t p = line.find_first_not_of(" \t");
        bool handled = false;
        if (p != std::string::npos && line[p] == '#') {
            size_t q = line.find_first_not_of(" \t", p + 1);
            if (q != std::string::npos && line.compare(q, 7, "include") == 0) {
                size_t a = line.find('"', q + 7);
                size_t b = a == std::string::npos ? a : line.find('"', a + 1);
                if (a != std::string::npos && b != std::string::npos) {
                    const std::string name = line.substr(a + 1, b - a - 1);
                    std::vector<std::string> search;
                    search.push_back(own_dir);
                    for (auto &d : dirs) search.push_back(d);
                    std::string found, text;
                    for (auto &d : search) {
                        std::string cand = name[0] == '/' ? name : d + "/" + name;
                        if (read_file(cand, text)) {
                            found = real_path(cand);
                            break;
                        }
                    }
                    if (found.empty())
                        throw std::runtime_error("stbl/mac/core: " + src_name + ":" + std::to_string(lineno) +
                                                 ": cannot find #include \"" + name + "\"");
                    if (!seen.count(found)) {
                        seen.insert(found);
                        inline_includes(text, found, dir_of(found), dirs, seen, out, depth + 1);
                    }
                    out += "#line " + std::to_string(lineno + 1) + " \"" + src_name + "\"\n";
                    handled = true;
                }
            } else if (q != std::string::npos && line.compare(q, 6, "pragma") == 0 &&
                       line.find("once", q + 6) != std::string::npos) {
                out += "\n";
                handled = true;
            }
        }
        if (!handled) out += line + "\n";
    }
}

std::string ctx_preprocess(Ctx *c, const std::string &source, const std::string &own_dir,
                           const std::vector<std::string> &extra) {
    std::vector<std::string> dirs = c->opt.include_dirs;
    dirs.insert(dirs.end(), extra.begin(), extra.end());
    std::set<std::string> seen;
    std::string out;
    inline_includes(source, "<source>", own_dir, dirs, seen, out, 0);
    return out;
}

static std::string macro_key(const std::vector<Macro> &m) {
    std::string k;
    for (auto &x : m) k += x.name + "=" + x.value + ";";
    return k;
}

static id<MTLLibrary> compile(Ctx *c, const std::string &key, const std::string &name, const std::string &source,
                              const std::string &own_dir, const std::vector<Macro> &macros,
                              const std::vector<std::string> &extra) {
    const std::string ck = key + '\0' + macro_key(macros);
    {
        std::lock_guard<std::mutex> g(c->mu);
        auto it = c->libs.find(ck);
        if (it != c->libs.end()) return it->second;
    }
    std::vector<std::string> dirs = c->opt.include_dirs;
    dirs.insert(dirs.end(), extra.begin(), extra.end());
    std::set<std::string> seen;
    std::string text;
    inline_includes(source, name, own_dir, dirs, seen, text, 0);

    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = c->opt.language;
    o.mathMode = c->opt.fast_math ? MTLMathModeFast : MTLMathModeSafe;  // macOS 15+
    o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    if (!macros.empty()) {
        NSMutableDictionary *d = [NSMutableDictionary new];
        for (auto &m : macros)
            d[[NSString stringWithUTF8String:m.name.c_str()]] =
                m.value.empty() ? @"1" : [NSString stringWithUTF8String:m.value.c_str()];
        o.preprocessorMacros = d;
    }
    const double t0 = now_s();
    NSError *err = nil;
    id<MTLLibrary> lib = [c->dev newLibraryWithSource:[NSString stringWithUTF8String:text.c_str()]
                                              options:o
                                                error:&err];
    if (!lib) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error("stbl/mac/core: Metal compile of " + name + " failed:\n" + msg);
    }
    if (c->opt.verbose) fprintf(stderr, "[mac_ctx] compiled %s in %.1f ms\n", name.c_str(), (now_s() - t0) * 1e3);
    std::lock_guard<std::mutex> g(c->mu);
    c->libs[ck] = lib;
    return lib;
}

id<MTLLibrary> ctx_library_file(Ctx *c, const std::string &path, const std::vector<Macro> &macros,
                                const std::vector<std::string> &extra) {
    std::string src;
    if (!read_file(path, src)) throw std::runtime_error("stbl/mac/core: cannot read " + path);
    const std::string rp = real_path(path);
    return compile(c, "file:" + rp, rp, src, dir_of(rp), macros, extra);
}

id<MTLLibrary> ctx_library_source(Ctx *c, const std::string &key, const std::string &source,
                                  const std::vector<Macro> &macros, const std::vector<std::string> &extra) {
    return compile(c, "src:" + key, key, source, ".", macros, extra);
}

static std::string const_key(const std::vector<FnConst> &k) {
    std::string s;
    char buf[64];
    for (auto &x : k) {
        snprintf(buf, sizeof buf, "%u:%u:%08x;", x.index, (unsigned)x.type, x.u);
        s += buf;
    }
    return s;
}

id<MTLComputePipelineState> ctx_pipeline(Ctx *c, id<MTLLibrary> lib, const std::string &fn,
                                         const std::vector<FnConst> &consts) {
    char addr[32];
    snprintf(addr, sizeof addr, "%p|", (__bridge void *)lib);
    const std::string key = addr + fn + "|" + const_key(consts);
    {
        std::lock_guard<std::mutex> g(c->mu);
        auto it = c->pipes.find(key);
        if (it != c->pipes.end()) return it->second;
    }
    NSError *err = nil;
    id<MTLFunction> f;
    NSString *name = [NSString stringWithUTF8String:fn.c_str()];
    if (consts.empty()) {
        f = [lib newFunctionWithName:name];
    } else {
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        for (auto &k : consts) {
            MTLDataType t;
            switch (k.type) {
            case FnConst::Bool: t = MTLDataTypeBool; break;
            case FnConst::Int: t = MTLDataTypeInt; break;
            case FnConst::UInt: t = MTLDataTypeUInt; break;
            case FnConst::Float: t = MTLDataTypeFloat; break;
            case FnConst::UShort: t = MTLDataTypeUShort; break;
            default: t = MTLDataTypeUChar; break;
            }
            [cv setConstantValue:&k.u type:t atIndex:k.index];
        }
        f = [lib newFunctionWithName:name constantValues:cv error:&err];
    }
    if (!f)
        throw std::runtime_error("stbl/mac/core: no function " + fn + " in library" +
                                 (err ? std::string(": ") + [[err localizedDescription] UTF8String] : std::string()));
    id<MTLComputePipelineState> p = [c->dev newComputePipelineStateWithFunction:f error:&err];
    if (!p)
        throw std::runtime_error("stbl/mac/core: pipeline " + fn + " failed: " +
                                 (err ? [[err localizedDescription] UTF8String] : "unknown"));
    std::lock_guard<std::mutex> g(c->mu);
    c->pipes[key] = p;
    return p;
}

id<MTLComputePipelineState> ctx_pipeline_file(Ctx *c, const std::string &path, const std::string &fn,
                                              const std::vector<FnConst> &consts, const std::vector<Macro> &macros) {
    return ctx_pipeline(c, ctx_library_file(c, path, macros), fn, consts);
}

// ---------------------------------------------------------------------------------------------------------------------
// Buffers

id<MTLBuffer> ctx_alloc(Ctx *c, size_t bytes, const char *label, bool untracked) {
    MTLResourceOptions o = MTLResourceStorageModeShared;
    if (untracked) o |= MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> b = [c->dev newBufferWithLength:(bytes ? bytes : 16) options:o];
    if (!b) throw std::runtime_error("stbl/mac/core: allocation of " + std::to_string(bytes) + " bytes failed");
    if (label) b.label = [NSString stringWithUTF8String:label];
    std::lock_guard<std::mutex> g(c->mu);
    c->bytes_allocated += bytes;
    return b;
}

id<MTLBuffer> ctx_wrap(Ctx *c, void *ptr, size_t bytes, const char *label) {
    const size_t ps = page_size();
    if (((uintptr_t)ptr % ps) != 0) return nil;
    const size_t len = (bytes + ps - 1) / ps * ps;
    id<MTLBuffer> b = [c->dev newBufferWithBytesNoCopy:ptr
                                                length:len
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    if (b && label) b.label = [NSString stringWithUTF8String:label];
    return b;
}

id<MTLBuffer> ctx_upload(Ctx *c, const void *src, size_t bytes, const char *label) {
    id<MTLBuffer> b = ctx_alloc(c, bytes, label);
    if (bytes) memcpy([b contents], src, bytes);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
// Steps

Step step_begin(Ctx *c, bool unretained, id<MTLCommandQueue> q) {
    Step s;
    s.ctx = c;
    if (!q) q = c->queue;
    s.cb = unretained ? [q commandBufferWithUnretainedReferences] : [q commandBuffer];
    s.cpu_t0 = now_s();
    return s;
}

id<MTLComputeCommandEncoder> step_encoder(Step &s, MTLDispatchType type) {
    if (s.enc && s.dispatch != type) {
        [s.enc endEncoding];
        s.enc = nil;
    }
    if (!s.enc) {
        s.enc = [s.cb computeCommandEncoderWithDispatchType:type];
        s.dispatch = type;
    }
    return s.enc;
}

void step_barrier(Step &s) {
    if (s.enc) [s.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

id<MTLCommandBuffer> step_cmdbuf(Step &s) {
    if (s.enc) {
        [s.enc endEncoding];
        s.enc = nil;
    }
    return s.cb;
}

void step_commit(Step &s) {
    if (s.committed) return;
    step_cmdbuf(s);
    [s.cb commit];
    s.committed = true;
    s.cpu_commit = now_s();
}

void step_wait(Step &s) {
    step_commit(s);
    [s.cb waitUntilCompleted];
    s.cpu_done = now_s();
    if (s.cb.status == MTLCommandBufferStatusError) {
        NSError *e = s.cb.error;
        throw std::runtime_error(std::string("stbl/mac/core: command buffer failed: ") +
                                 (e ? [[e localizedDescription] UTF8String] : "unknown"));
    }
}

double step_gpu_ms(const Step &s) {
    if (!s.cb || s.cb.status != MTLCommandBufferStatusCompleted) return 0;
    return (s.cb.GPUEndTime - s.cb.GPUStartTime) * 1e3;
}

double step_wall_ms(const Step &s) { return s.cpu_done > 0 ? (s.cpu_done - s.cpu_t0) * 1e3 : 0; }

// ---------------------------------------------------------------------------------------------------------------------
// Dispatch helpers

void dispatch_1d(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, size_t n, size_t tg) {
    if (!n) return;
    if (!tg) tg = std::min<size_t>(256, p.maxTotalThreadsPerThreadgroup);
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

void dispatch_groups(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, MTLSize groups, MTLSize tg) {
    if (!groups.width || !groups.height || !groups.depth) return;
    [e setComputePipelineState:p];
    [e dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

static char kReach;
void buf_reach(id<MTLBuffer> b, NSArray<id<MTLBuffer>> *others) {
    // non-atomic: its getter returns the array without retaining and autoreleasing it (the engine threads have no
    // autorelease pool, so each use_reach kept the array, and the buffers in it, alive for good)
    objc_setAssociatedObject(b, &kReach, others, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
void use_reach(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b) {
    if (!b) return;
    NSArray<id<MTLBuffer>> *o = objc_getAssociatedObject(b, &kReach);
    for (id<MTLBuffer> x : o) [e useResource:x usage:MTLResourceUsageRead];
}

void set_buffers(id<MTLComputeCommandEncoder> e, std::initializer_list<id<MTLBuffer>> bufs) {
    NSUInteger i = 0;
    for (id<MTLBuffer> b : bufs) [e setBuffer:b offset:0 atIndex:i++];
}

}  // namespace stbl::mac
