// tests/mac/core/test_ctx.mm: the Metal context. #include inlining (nested, once, from own dir and include dirs),
// macros, function constants and the pipeline cache, shared buffers, wrapped host memory, steps with several encoders,
// GPU timing, compile and pipeline errors. Also measures the per-step overhead (empty step, 100 tiny dispatches) and a
// copy kernel's bandwidth, reported for the notes.
#include "../../../stbl/mac/core/mac_ctx.h"

#include <stdlib.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace stbl::mac;

static int fails = 0;
#define CHECK(c, ...)                                                                                                   \
    do {                                                                                                                \
        if (!(c)) {                                                                                                     \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__), fprintf(stderr, __VA_ARGS__), fprintf(stderr, "\n"); \
            fails++;                                                                                                    \
        }                                                                                                               \
    } while (0)

static void write(const std::string &p, const std::string &s) { std::ofstream(p) << s; }

int main() {
    const char *td = getenv("TMPDIR");
    std::string tmpl = std::string(td && td[0] ? td : "/tmp") + "/stbl_mac_core_XXXXXX";
    std::vector<char> tb(tmpl.begin(), tmpl.end());
    tb.push_back(0);
    const std::string dir = mkdtemp(tb.data());
    mkdir((dir + "/inc").c_str(), 0755);
    write(dir + "/inc/twice.h", "#pragma once\n#include \"leaf.h\"\ninline float twice(float x) { return LEAF_K * x; }\n");
    write(dir + "/inc/leaf.h", "#pragma once\n#define LEAF_K 2.0f\n");
    write(dir + "/k.metal",
          "#include <metal_stdlib>\n#include \"inc/twice.h\"\n#include \"inc/leaf.h\"\n#include \"formats.metal.h\"\n"
          "using namespace metal;\n"
          "constant uint kAdd [[function_constant(0)]];\n"
          "constant bool kNeg [[function_constant(1)]];\n"
          "kernel void f(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
          "  float v = twice(x[i]) + float(kAdd) + float(MACRO_ADD) + stbl_fmt::bf16_to_float(0x3F80);\n"
          "  x[i] = kNeg ? -v : v;\n}\n"
          "kernel void copy(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],\n"
          "                 uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n"
          "kernel void nop(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0) x[0] += 1; }\n");
    Ctx &c = ctx_default();

    // inlining: leaf.h appears once even though included twice
    {
        std::ifstream f(dir + "/k.metal");
        std::string src((std::istreambuf_iterator<char>(f)), {});
        std::string pp = ctx_preprocess(&c, src, dir);
        size_t n = 0, p = 0;
        while ((p = pp.find("#define LEAF_K", p)) != std::string::npos) n++, p++;
        CHECK(n == 1, "leaf.h inlined %zu times", n);
        CHECK(pp.find("namespace stbl_fmt") != std::string::npos, "formats.metal.h not found via include dirs");
    }

    id<MTLLibrary> lib = ctx_library_file(&c, dir + "/k.metal", {{"MACRO_ADD", "100"}});
    id<MTLLibrary> lib2 = ctx_library_file(&c, dir + "/k.metal", {{"MACRO_ADD", "100"}});
    CHECK(lib == lib2, "library cache miss");
    id<MTLComputePipelineState> pa = ctx_pipeline(&c, lib, "f", {FnConst::u32(0, 5), FnConst::boolean(1, false)});
    id<MTLComputePipelineState> pb = ctx_pipeline(&c, lib, "f", {FnConst::u32(0, 7), FnConst::boolean(1, true)});
    id<MTLComputePipelineState> pa2 = ctx_pipeline(&c, lib, "f", {FnConst::u32(0, 5), FnConst::boolean(1, false)});
    CHECK(pa == pa2 && pa != pb, "pipeline cache keys");

    const int N = 1000;
    id<MTLBuffer> x = ctx_alloc(&c, N * 4, "x"), y = ctx_alloc(&c, N * 4, "y");
    for (int i = 0; i < N; i++) buf_as<float>(x)[i] = buf_as<float>(y)[i] = (float)i;
    // wrapped host memory
    const size_t ps = page_size();
    void *host = nullptr;
    posix_memalign(&host, ps, ps);
    for (int i = 0; i < 16; i++) ((float *)host)[i] = 1.0f;
    id<MTLBuffer> w = ctx_wrap(&c, host, 64, "wrapped");
    CHECK(w && buf_ptr(w) == host, "ctx_wrap");
    CHECK(ctx_wrap(&c, (char *)host + 4, 64) == nil, "ctx_wrap accepted an unaligned pointer");

    Step s = step_begin(&c);
    id<MTLComputeCommandEncoder> e = step_encoder(s);
    [e setBuffer:x offset:0 atIndex:0];
    dispatch_1d(e, pa, N);
    dispatch_1d(e, pa, N);  // serial: sees the first
    id<MTLCommandBuffer> cb = step_cmdbuf(s);  // a module's own blit pass between compute passes
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:w range:NSMakeRange(0, 32) value:0];
    [bl endEncoding];
    e = step_encoder(s);
    [e setBuffer:y offset:0 atIndex:0];
    dispatch_1d(e, pb, N, 64);
    step_run(s);
    for (int i = 0; i < N; i++) {
        float v1 = 2 * i + 5 + 100 + 1, v2 = 2 * v1 + 5 + 100 + 1, vb = -(2.0f * i + 7 + 100 + 1);
        CHECK(buf_as<float>(x)[i] == v2, "x[%d] = %g, want %g", i, buf_as<float>(x)[i], v2);
        CHECK(buf_as<float>(y)[i] == vb, "y[%d] = %g, want %g", i, buf_as<float>(y)[i], vb);
        if (fails > 5) break;
    }
    CHECK(((float *)host)[0] == 0 && ((float *)host)[7] == 0 && ((float *)host)[8] == 1, "blit into wrapped buffer");
    CHECK(step_gpu_ms(s) > 0 && step_gpu_ms(s) < 1000, "gpu ms %g", step_gpu_ms(s));

    // errors
    bool threw = false;
    try {
        ctx_library_source(&c, "bad", "kernel void g( { }");
    } catch (const std::exception &ex) {
        threw = strstr(ex.what(), "compile") != nullptr;
    }
    CHECK(threw, "compile error not reported");
    threw = false;
    try {
        ctx_pipeline(&c, lib, "no_such_fn");
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "missing function not reported");
    threw = false;
    try {
        ctx_library_source(&c, "badinc", "#include \"no_such.h\"\n");
    } catch (const std::exception &ex) {
        threw = strstr(ex.what(), "no_such.h") != nullptr;
    }
    CHECK(threw, "missing include not reported");

    // ---- measurements
    id<MTLComputePipelineState> nop = ctx_pipeline(&c, lib, "nop");
    std::vector<double> empty_wall, d100_gpu, d100_wall;
    for (int r = 0; r < 50; r++) {
        Step t = step_begin(&c);
        step_encoder(t);
        step_run(t);
        empty_wall.push_back(step_wall_ms(t));
        Step u = step_begin(&c);
        id<MTLComputeCommandEncoder> ue = step_encoder(u);
        [ue setBuffer:x offset:0 atIndex:0];
        for (int k = 0; k < 100; k++) dispatch_1d(ue, nop, 32, 32);
        step_run(u);
        d100_gpu.push_back(step_gpu_ms(u));
        d100_wall.push_back(step_wall_ms(u));
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const size_t BW = 1ull << 30;  // 1 GiB copy
    id<MTLBuffer> a = ctx_alloc(&c, BW), b = ctx_alloc(&c, BW);
    memset(buf_ptr(a), 1, BW);
    id<MTLComputePipelineState> cp = ctx_pipeline(&c, lib, "copy");
    std::vector<double> bw;
    for (int r = 0; r < 6; r++) {
        Step t = step_begin(&c);
        id<MTLComputeCommandEncoder> te = step_encoder(t);
        set_buffers(te, {a, b});
        dispatch_1d(te, cp, BW / 16, 256);
        step_run(t);
        if (r) bw.push_back(2.0 * BW / (step_gpu_ms(t) * 1e-3) / 1e9);
    }
    printf("ctx: device %s; empty step %.3f ms wall; 100 tiny dispatches %.3f ms GPU, %.3f ms wall; "
           "copy 1 GiB %.0f GB/s (read+write)\n",
           [[c.dev name] UTF8String], med(empty_wall), med(d100_gpu), med(d100_wall), med(bw));
    printf("ctx: %s\n", fails ? "FAIL" : "ok");
    free(host);
    system(("rm -rf '" + dir + "'").c_str());
    return fails ? 1 : 0;
}
