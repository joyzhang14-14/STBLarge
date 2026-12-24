// stbl/mac/linear/linear.mm: pipelines and encoders of the linear kernels (linear.h, linear.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear.h"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace stbl::mac::linear {

namespace {

// linear.metal's text: (1) the library's embedded Metal sources (stbl/mac/Makefile, MAC_METAL: a {name, text} table
// ending with {nullptr, nullptr}), (2) the copy linear's own Makefile embeds, (3) the file beside this source.
struct MetalSource {
    const char *name, *text;
};
}  // namespace
}  // namespace stbl::mac::linear
// a weak empty table: the library's own (strong) definition replaces it when it links one
extern "C" __attribute__((weak)) const stbl::mac::linear::MetalSource stbl_mac_metal_sources[] = {{nullptr, nullptr}};
namespace stbl::mac::linear {
namespace {

#if __has_include("linear_src.inc")
const char *kEmbedded =
#include "linear_src.inc"
    ;
#else
const char *kEmbedded = nullptr;
#endif

std::string load_source() {
    for (const MetalSource *m = stbl_mac_metal_sources; m->name; m++) {
        const size_t n = strlen(m->name);
        if (n >= 12 && strcmp(m->name + n - 12, "linear.metal") == 0) return m->text;
    }
    if (kEmbedded) return kEmbedded;
    std::string path = __FILE__;
    path = path.substr(0, path.find_last_of('/') + 1) + "linear.metal";
    NSString *t = [NSString stringWithContentsOfFile:@(path.c_str()) encoding:NSUTF8StringEncoding error:nil];
    if (!t) throw std::runtime_error("linear: no Metal source (" + path + ")");
    return t.UTF8String;
}

const char *fmt_name(Fmt f) {
    switch (f) {
        case Fmt::FP8: return "fp8";
        case Fmt::FP4: return "fp4";
        case Fmt::BF16: return "bf16";
        case Fmt::F32: return "f32";
    }
    return "?";
}
const char *fmt_enum(Fmt f) {
    switch (f) {
        case Fmt::FP8: return "F_FP8";
        case Fmt::FP4: return "F_FP4";
        case Fmt::BF16: return "F_BF16";
        case Fmt::F32: return "F_F32";
    }
    return "?";
}

// the argument blocks of linear.metal
struct GemvArgs {
    uint64_t w_base, s_base;
    uint32_t rows, k, nblk, x_stride, y_stride, round_out, srow_stride, x_by_yrow, wide_cols;
};
struct GateUpArgs {
    uint64_t w1, s1, w3, s3;
    uint32_t inter, k, nblk, x_stride, mid_stride, srow_stride;
    float limit;
    uint32_t debug;
};

void fail(std::string *err, const std::string &m) {
    if (err) *err = m;
}

}  // namespace

struct Linear::Impl {
    std::string source;
    std::mutex mu;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
};

bool Linear::init(id<MTLDevice> dev, std::string *err) {
    dev_ = dev;
    if (!impl_) impl_ = new Impl;
    try {
        impl_->source = load_source();
    } catch (std::exception &x) {
        return fail(err, x.what()), false;
    }
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    o.languageVersion = MTLLanguageVersion4_0;
    NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(impl_->source.c_str()) options:o error:&e];
    if (!lib) return fail(err, e ? e.localizedDescription.UTF8String : "linear.metal: compile failed"), false;
    auto make = [&](const char *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> f = [lib newFunctionWithName:@(name)];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) fail(err, std::string("linear: no pipeline ") + name);
        return p;
    };
    act_quant_ = make("lin_act_quant_fp8");
    bw_ = make("lin_bw_read");
    bw4_ = make("lin_bw_read4");
    bw8_ = make("lin_bw_read8");
    swiglu_ = make("lin_swiglu_quant");
    prep_ = make("lin_route_prep");
    if (!act_quant_ || !bw_ || !bw4_ || !bw8_ || !swiglu_ || !prep_) return false;
    return true;
}

int Linear::cols_instance(int ncol) {
    static const int k[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (int c : k)
        if (ncol <= c) return c;
    throw std::invalid_argument("linear: more than 16 columns");
}

id<MTLComputePipelineState> Linear::pipeline(const char *kind, Fmt fmt, int g, int rs, int nc, std::string *err) {
    char name[96];
    const bool tc = strcmp(kind, "tcgu") == 0 || strcmp(kind, "tcdn") == 0;
    const bool wide = strcmp(kind, "wide") == 0;
    const bool mma = strcmp(kind, "mma") == 0 || strcmp(kind, "gumma") == 0;
    const bool xmma = strcmp(kind, "xmma") == 0 || strcmp(kind, "guxmma") == 0;  // g: G (lanes 32 / G), rs: NSG / KS
    if (wide) snprintf(name, sizeof name, "lin_wide_%s_r%d_t%d", fmt_name(fmt), rs, nc);
    else if (xmma) snprintf(name, sizeof name, "lin_%s_%s_l%d_s%d_r%d", kind, fmt_name(fmt), 32 / g, rs, nc);  // nc: R row tiles
    else if (tc) snprintf(name, sizeof name, "lin_%s_m%d_s%d_k%d", kind, rs, nc, g ? g : 64);
    else if (mma) snprintf(name, sizeof name, "lin_%s_%s_r%d_t%d", kind, fmt_name(fmt), rs, nc);
    else snprintf(name, sizeof name, "lin_%s_%s_g%d_r%d_c%d", kind, fmt_name(fmt), g, rs, nc);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->pipes.find(name);
    if (it != impl_->pipes.end()) return it->second;
    char inst[160];
    if (wide)
        snprintf(inst, sizeof inst, "\nLIN_WIDE(%s, %s, %d, %d)\n", fmt_enum(fmt), fmt_name(fmt), rs, nc);
    else if (xmma)
        snprintf(inst, sizeof inst, "\n%s(%s, %s, %d, %d, %d)\n", strcmp(kind, "xmma") == 0 ? "LIN_XMMA" : "LIN_GU_XMMA",
                 fmt_enum(fmt), fmt_name(fmt), 32 / g, rs, nc);
    else if (tc)
        snprintf(inst, sizeof inst, "\nLIN_TC(%d, %d, %d)\n", rs, nc, g ? g : 64);
    else if (mma)
        snprintf(inst, sizeof inst, "\n%s(%s, %s, %d, %d)\n", strcmp(kind, "mma") == 0 ? "LIN_MMA" : "LIN_GU_MMA",
                 fmt_enum(fmt), fmt_name(fmt), rs, nc);
    else snprintf(inst, sizeof inst, "\n%s(%s, %s, %d, %d, %d)\n", strcmp(kind, "gemv") == 0 ? "LIN_GEMV" : "LIN_GU",
                  fmt_enum(fmt), fmt_name(fmt), g, rs, nc);
    std::string src = impl_->source + inst;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    o.languageVersion = MTLLanguageVersion4_0;
    NSError *e = nil;
    id<MTLLibrary> lib = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    id<MTLFunction> f = lib ? [lib newFunctionWithName:@(name)] : nil;
    id<MTLComputePipelineState> p = f ? [dev_ newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) {
        fail(err, std::string(name) + ": " + (e ? e.localizedDescription.UTF8String : "no function"));
        return nil;
    }
    impl_->pipes[name] = p;
    return p;
}

// Built-in choices (bench_linear tunes them; docs/mac/linear.md has the table). L = 32 / G lanes per row.
bool Linear::mma_ok(Fmt fmt, int k) {
    if (fmt == Fmt::F32) return false;
    return k % (fmt == Fmt::FP4 ? 128 : 64) == 0;
}

namespace {
thread_local bool g_fast = false;

// Fast mode's choice (Linear::FastScope): the kernels as before row-count independence (f6a1f4a), so the
// layer-wise prefill's state is what it was. Measured on the M5 Max (bench_linear tune, docs/mac/linear.md): one row:
// the row-dot kernel with 32 lanes per row; two rows: the same (FP8 / FP4) or the simdgroup-matrix kernel (BF16); more:
// the simdgroup-matrix kernel, one row tile per threadgroup (four above 8 columns on large matrices), its simdgroups
// splitting k 8 ways on small grids, 4 else.
Cfg pick_fast(Fmt fmt, int rows, int k, int ncol, int njobs) {
    const int nblk = k / 32;
    Cfg c;
    const bool mma = Linear::mma_ok(fmt, k) && (ncol >= 3 || (ncol == 2 && fmt == Fmt::BF16));
    if (mma && fmt == Fmt::FP4 && ncol > 8 && k % 128 == 0) {  // FP4 at 9-16 columns: matmul2d (faster only there)
        c.mma = 2, c.g = 128, c.rs = 16, c.nsg = 8;
        return c;
    }
    if (mma) {
        c.mma = 1;
        c.rs = ncol > 8 && (long)rows * njobs >= 2048 ? (fmt == Fmt::FP4 ? 2 : 4) : 1;
        const int nch = k / (fmt == Fmt::FP4 ? 128 : 64);
        const long tiles = (long)(rows + 8 * c.rs - 1) / (8 * c.rs) * njobs;
        c.nsg = tiles < 400 ? 8 : fmt == Fmt::FP4 ? 2 : 4;
        while (c.nsg > 1 && c.nsg > nch) c.nsg /= 2;
        return c;
    }
    c.mma = 0;
    c.g = nblk >= 16 ? 1 : nblk >= 8 ? 4 : 8;  // 32 lanes per row (k 512+), 8 lanes (k 256), 4 lanes
    if (fmt == Fmt::FP4 && nblk == 72) c.g = ncol == 1 ? 4 : 2;  // routed down: 8 lanes (9 blocks each), 16 at two
    c.rs = fmt == Fmt::BF16 && ncol == 1 ? 2 : 1;
    c.nsg = ncol == 1 ? 4 : 2;
    // small grids: fewer rows per threadgroup so that the grid fills the GPU
    while (c.nsg > 1 && (long)(rows + c.nsg * c.g * c.rs - 1) / (c.nsg * c.g * c.rs) * njobs < 160) c.nsg /= 2;
    return c;
}

Cfg pick_gate_up_fast(Fmt fmt, int ncol) {
    Cfg c;
    if (ncol > 8 && fmt == Fmt::FP4) {  // matmul2d: BM 16 columns, 8 simdgroups, k steps of 128 (faster only here)
        c.mma = 2, c.g = 128, c.rs = 16, c.nsg = 8;
        return c;
    }
    if (ncol >= 3) {  // simdgroup-matrix: R tiles per simdgroup, NSG = (8 / R) x the k split (4)
        c.mma = 1, c.rs = ncol > 8 ? (fmt == Fmt::FP4 ? 2 : 4) : 1;
        c.nsg = 8 / c.rs * (fmt == Fmt::FP4 ? 2 : 4);  // the k split: 2 (FP4) or 4 ways
        return c;
    }
    c.mma = 0;
    if (fmt == Fmt::FP4) {  // routed: 32 lanes x 4 rows at one column, 16 lanes x 1 row at two
        c.g = ncol == 1 ? 1 : 2;
        c.rs = ncol == 1 ? 4 : 1;
    } else {  // shared (FP8): 8 lanes, 1 row at one column, 4 at two
        c.g = 4;
        c.rs = ncol == 1 ? 1 : 4;
    }
    c.nsg = 64 / (c.g * c.rs);
    return c;
}
}  // namespace

void Linear::set_fast_mode(bool on) { g_fast = on; }
bool Linear::fast_mode() { return g_fast; }

// The row-dot kernel's G at one column: 32 lanes per row for k of 512 and more, 8 at k 256, 4 below; the routed down
// projection (FP4, k 2304) 8 lanes (9 blocks each).
int Linear::decode_g(Fmt fmt, int k) {
    const int nblk = k / 32;
    if (fmt == Fmt::FP4 && nblk == 72) return 4;
    return nblk >= 16 ? 1 : nblk >= 8 ? 4 : 8;
}

// Measured on the M5 Max (bench_linear tune, docs/mac/linear.md). Up to kExactCols columns: the row-dot kernel with
// decode's G (row-count independence), RS / NSG by column count. More: the simdgroup-matrix kernel, one row tile per
// threadgroup (four on large matrices), its simdgroups splitting k 8 ways on small grids, 4 else; FP4 the matmul2d one.
Cfg Linear::pick(Fmt fmt, int rows, int k, int ncol, int njobs) {
    if (fast_mode()) return pick_fast(fmt, rows, k, ncol, njobs);
    Cfg c;
    if (ncol > kExactCols && mma_ok(fmt, k)) {
        if (fmt == Fmt::FP4 && k % 128 == 0) {  // FP4 at 9-16 columns: matmul2d (faster only there)
            c.mma = 2, c.g = 128, c.rs = 16, c.nsg = 8;
            return c;
        }
        c.mma = 1;
        c.rs = (long)rows * njobs >= 2048 ? (fmt == Fmt::FP4 ? 2 : 4) : 1;
        const int nch = k / (fmt == Fmt::FP4 ? 128 : 64);
        const long tiles = (long)(rows + 8 * c.rs - 1) / (8 * c.rs) * njobs;
        c.nsg = tiles < 400 ? 8 : fmt == Fmt::FP4 ? 2 : 4;
        while (c.nsg > 1 && c.nsg > nch) c.nsg /= 2;
        return c;
    }
    if (ncol >= 3 && ncol <= kExactCols) {  // decode's order on simdgroup matrices: NSG simdgroups split the blocks (NSG divides 32 / G)
        // 8 simdgroups at 32 lanes, 4 at 8; two row tiles per simdgroup (x read once for 16 rows) for FP4 (the routed
        // down projection), the BF16 head and wo_a from 6 columns (M5 Max, tests/mac/linear/bench_linear tune with
        // LIN_TUNE_G)
        c.mma = 3, c.g = decode_g(fmt, k), c.rs = 1;
        c.nsg = c.g == 1 ? 8 : 4;
        if (fmt == Fmt::FP4) c.rs = 2, c.nsg = ncol <= 4 ? 8 : 4;
        else if ((fmt == Fmt::BF16 && (long)rows * njobs >= 65536) || (fmt == Fmt::FP8 && k == 4096 && ncol >= 6))
            c.rs = 2, c.nsg = 8;
        while (c.nsg > 1 && ((32 / c.g) % c.nsg || c.nsg > k / 32)) c.nsg /= 2;
        return c;
    }
    c.mma = 0;
    c.g = decode_g(fmt, k);
    c.rs = fmt == Fmt::BF16 && ncol == 1 ? 2 : 1;
    c.nsg = ncol == 1 ? 4 : 2;
    // small grids: fewer rows per threadgroup so that the grid fills the GPU
    while (c.nsg > 1 && (long)(rows + c.nsg * c.g * c.rs - 1) / (c.nsg * c.g * c.rs) * njobs < 160) c.nsg /= 2;
    return c;
}

// Up to kExactCols columns the row-dot kernel with decode's G: the routed experts (FP4) 32 lanes per row, the shared
// expert (FP8) 8 lanes. More: the simdgroup-matrix kernel (matmul2d for FP4).
Cfg Linear::pick_gate_up(Fmt fmt, int ncol) {
    if (fast_mode()) return pick_gate_up_fast(fmt, ncol);
    Cfg c;
    if (ncol > kExactCols && fmt == Fmt::FP4) {  // matmul2d: BM 16 columns, 8 simdgroups, k steps of 128
        c.mma = 2, c.g = 128, c.rs = 16, c.nsg = 8;
        return c;
    }
    if (ncol > kExactCols) {  // simdgroup-matrix: R tiles per simdgroup, NSG = (8 / R) x the k split (4)
        c.mma = 1, c.rs = 4;
        c.nsg = 8 / c.rs * 4;
        return c;
    }
    if (ncol >= 3) {  // decode's order on simdgroup matrices: 2 row tiles per simdgroup, 4 tile slots x KS k parts (FP4 4, FP8 2)
        c.mma = 3, c.g = fmt == Fmt::FP4 ? 1 : 4, c.rs = 2;
        c.nsg = 4 * (fmt == Fmt::FP4 ? 4 : 2);
        return c;
    }
    c.mma = 0;
    if (fmt == Fmt::FP4) {  // routed: 32 lanes x 4 rows at one column, 2 above
        c.g = 1;
        c.rs = ncol == 1 ? 4 : 2;
    } else {  // shared (FP8): 8 lanes, 1 row at one column, 4 at two
        c.g = 4;
        c.rs = ncol == 1 ? 1 : 4;
    }
    c.nsg = 64 / (c.g * c.rs);
    return c;
}

namespace {
// a job table passed inline (setBytes, at most 4 KB: 18 jobs)
void set_inline_jobs(id<MTLComputeCommandEncoder> enc, const std::vector<Job> &jobs, int index) {
    [enc setBytes:jobs.data() length:jobs.size() * sizeof(Job) atIndex:index];
}
}  // namespace

Cfg Linear::resolve(Fmt fmt, int rows, int k, int max_ncol, int njobs, Cfg cfg) {
    const Cfg d = pick(fmt, rows, k, max_ncol, njobs);
    if (cfg.mma < 0) cfg.mma = d.mma;
    if (cfg.mma && cfg.mma != 3 && !mma_ok(fmt, k)) throw std::invalid_argument("linear::gemv: no simdgroup-matrix kernel for the shape");
    if (cfg.mma != d.mma) {  // the other kernel's defaults
        const Cfg o = cfg.mma == 3 ? Cfg{decode_g(fmt, k), 1, 4, 3} : cfg.mma == 2 ? Cfg{128, 16, 8, 2} : cfg.mma ? Cfg{0, 1, 4, 1} : Cfg{1, 1, 2, 0};
        if (!cfg.g) cfg.g = o.g;
        if (!cfg.rs) cfg.rs = o.rs;
        if (!cfg.nsg) cfg.nsg = o.nsg;
    }
    if (!cfg.g) cfg.g = d.g;
    if (!cfg.rs) cfg.rs = d.rs;
    if (!cfg.nsg) cfg.nsg = d.nsg;
    return cfg;
}

int Linear::rows_per_threadgroup(const Cfg &c) {
    return c.mma == 3 ? 8 * c.rs : c.mma == 2 ? 64 : c.mma ? 8 * c.rs : c.nsg * c.g * c.rs;
}

void Linear::encode_gemv(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base,
                         Buf sbuf, uint64_t s_base, Buf jobs, const void *inline_jobs, int njobs, int max_ncol, Buf x,
                         int x_stride, Buf y, int y_stride, bool round_bf16, bool x_by_yrow, Cfg cfg, Buf indirect) {
    if (k % 32 || rows <= 0 || njobs <= 0 || max_ncol < 1)
        throw std::invalid_argument("linear::gemv: bad shape");
    if (max_ncol > kMaxCols) {  // many columns: each output as the 16-column call gives it
        encode_gemv_wide(enc, fmt, rows, k, wbuf, w_base, sbuf, s_base, inline_jobs, njobs, max_ncol, x, x_stride, y, y_stride,
                         round_bf16, x_by_yrow, cfg, indirect);
        return;
    }
    cfg = resolve(fmt, rows, k, max_ncol, njobs, cfg);
    std::string err;
    id<MTLComputePipelineState> p;
    int per_tg;
    if (cfg.mma == 2) {  // FP4 on the matrix units: BM = rs columns, 64 rows a threadgroup
        if (fmt != Fmt::FP4 || k % 64 || max_ncol > cfg.rs) throw std::invalid_argument("linear::gemv: matmul2d config");
        p = pipeline("tcdn", fmt, cfg.g, cfg.rs, cfg.nsg, &err);
        per_tg = 64;
    } else if (cfg.mma == 3) {  // decode's order on simdgroup matrices: NSG divides the lanes per row
        if (cfg.nsg < 1 || cfg.nsg > 8 || (32 / cfg.g) % cfg.nsg || max_ncol > kExactCols ||
            (cfg.rs != 1 && cfg.rs != 2))  // R row tiles (4 spills; test_rowcount covers 1 and 2)
            throw std::invalid_argument("linear::gemv: exact simdgroup-matrix config");
        p = pipeline("xmma", fmt, cfg.g, cfg.nsg, cfg.rs, &err);
        per_tg = 8 * cfg.rs;
    } else if (cfg.mma) {
        if (cfg.nsg > 8 || cfg.rs > 4) throw std::invalid_argument("linear::gemv: simdgroup-matrix config");
        p = pipeline("mma", fmt, 0, cfg.rs, max_ncol > 8 ? 2 : 1, &err);
        per_tg = 8 * cfg.rs;
    } else {
        p = pipeline("gemv", fmt, cfg.g, cfg.rs, cols_instance(max_ncol), &err);
        per_tg = cfg.nsg * cfg.g * cfg.rs;
    }
    if (!p) throw std::runtime_error(err);
    GemvArgs a = {};
    a.w_base = w_base, a.s_base = s_base;
    a.rows = rows, a.k = k, a.nblk = k / 32, a.x_stride = x_stride, a.y_stride = y_stride;
    a.round_out = round_bf16, a.srow_stride = k / 32, a.x_by_yrow = x_by_yrow;
    [enc setComputePipelineState:p];
    [enc setBuffer:wbuf.buf offset:wbuf.off atIndex:0];
    [enc setBuffer:(sbuf.buf ? sbuf.buf : wbuf.buf) offset:(sbuf.buf ? sbuf.off : wbuf.off) atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:y.buf offset:y.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    if (inline_jobs) [enc setBytes:inline_jobs length:njobs * sizeof(Job) atIndex:5];
    else [enc setBuffer:jobs.buf offset:jobs.off atIndex:5];
    if (indirect.buf)
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect.buf indirectBufferOffset:indirect.off
                              threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
    else
        [enc dispatchThreadgroups:MTLSizeMake((rows + per_tg - 1) / per_tg, njobs, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}

// ncol > 16 columns in whole groups of 16, column c reading x row c and writing y row c (the inline jobs' xrow / yrow
// are the identity): the configuration of a 16-column call (so its NSG, the split of k, that fixes each output's sum
// order); the simdgroup-matrix kernel over 8 CT columns a threadgroup (lin_gemv_wide: the same sums), else the 16-column
// calls one after the other.
void Linear::encode_gemv_wide(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                              uint64_t s_base, const void *inline_jobs, int njobs, int ncol, Buf x, int x_stride, Buf y,
                              int y_stride, bool round_bf16, bool x_by_yrow, Cfg cfg, Buf indirect) {
    if (ncol % kMaxCols || !inline_jobs || x_by_yrow || indirect.buf)
        throw std::invalid_argument("linear::gemv: more than 16 columns only in groups of 16, inline jobs, x row = column");
    cfg = resolve(fmt, rows, k, kMaxCols, njobs, cfg);
    std::vector<Job> jb((const Job *)inline_jobs, (const Job *)inline_jobs + njobs);
    for (Job &j : jb) {
        j.ncol = kMaxCols;
        for (int c = 0; c < kMaxCols; c++) j.xrow[c] = c, j.yrow[c] = c;
    }
    // row tiles, column tiles per threadgroup (test_wide: 4, 2 the fastest; 0 column tiles: calls of 16)
    static const int wr = [] { const char *v = getenv("STBL_LIN_WIDE_R"); return v && *v ? atoi(v) : 4; }();
    static const int wt = [] { const char *v = getenv("STBL_LIN_WIDE_CT"); return v && *v ? atoi(v) : 2; }();
    if (cfg.mma != 1 || wt <= 0) {
        for (int c0 = 0; c0 < ncol; c0 += kMaxCols)
            encode_gemv(enc, fmt, rows, k, wbuf, w_base, sbuf, s_base, {}, jb.data(), njobs, kMaxCols,
                        Buf{x.buf, x.off + (uint64_t)c0 * x_stride * 4}, x_stride, Buf{y.buf, y.off + (uint64_t)c0 * y_stride * 4},
                        y_stride, round_bf16, false, cfg);
        return;
    }
    if (cfg.nsg > 8 || wr * wt > 16) throw std::invalid_argument("linear::gemv: wide config");
    std::string err;
    id<MTLComputePipelineState> p = pipeline("wide", fmt, 0, wr, wt, &err);
    if (!p) throw std::runtime_error(err);
    GemvArgs a = {};
    a.w_base = w_base, a.s_base = s_base;
    a.rows = rows, a.k = k, a.nblk = k / 32, a.x_stride = x_stride, a.y_stride = y_stride;
    a.round_out = round_bf16, a.srow_stride = k / 32, a.x_by_yrow = 0, a.wide_cols = ncol;
    [enc setComputePipelineState:p];
    [enc setBuffer:wbuf.buf offset:wbuf.off atIndex:0];
    [enc setBuffer:(sbuf.buf ? sbuf.buf : wbuf.buf) offset:(sbuf.buf ? sbuf.off : wbuf.off) atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:y.buf offset:y.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc setBytes:jb.data() length:njobs * sizeof(Job) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 8 * wr - 1) / (8 * wr), njobs, (ncol + 8 * wt - 1) / (8 * wt))
        threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}

void Linear::gemv_jobs(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                       uint64_t s_base, Buf jobs, int njobs, int max_ncol, Buf x, int x_stride, Buf y, int y_stride,
                       bool round_bf16, Cfg cfg, bool x_by_yrow) {
    encode_gemv(enc, fmt, rows, k, wbuf, w_base, sbuf, s_base, jobs, nullptr, njobs, max_ncol, x, x_stride, y, y_stride,
                round_bf16, x_by_yrow, cfg);
}

void Linear::gemv(id<MTLComputeCommandEncoder> enc, const Matrix &m, Buf x, int x_stride, Buf y, int y_stride, int ncol,
                  bool round_bf16, Cfg cfg) {
    gemv_grouped(enc, m, m.rows, 0, x, x_stride, y, y_stride, ncol, round_bf16, cfg);
}

void Linear::gemv_grouped(id<MTLComputeCommandEncoder> enc, const Matrix &m, int rows_per_group, int group_x_stride,
                          Buf x, int x_stride, Buf y, int y_stride, int ncol, bool round_bf16, Cfg cfg) {
    if (rows_per_group <= 0 || m.rows % rows_per_group || ncol < 1)
        throw std::invalid_argument("linear::gemv_grouped: bad shape");
    if (m.fmt == Fmt::FP8 && rows_per_group != m.rows && rows_per_group % 32)
        throw std::invalid_argument("linear: FP8 groups of 32-row blocks");
    const int groups = m.rows / rows_per_group;
    if (groups > 18) throw std::invalid_argument("linear::gemv_grouped: at most 18 groups");
    const uint64_t esz = m.fmt == Fmt::FP8 ? 1 : m.fmt == Fmt::BF16 ? 2 : m.fmt == Fmt::F32 ? 4 : 0;
    const uint64_t row_bytes = m.fmt == Fmt::FP4 ? (uint64_t)m.k / 2 : (uint64_t)m.k * esz;
    std::vector<Job> jobs(groups);
    for (int g = 0; g < groups; g++) {
        Job &j = jobs[g];
        j.woff = (uint64_t)g * rows_per_group * row_bytes;
        j.soff = m.fmt == Fmt::FP8   ? (uint64_t)g * (rows_per_group / 32) * (m.k / 32)
                 : m.fmt == Fmt::FP4 ? (uint64_t)g * rows_per_group * (m.k / 32)
                                     : 0;
        j.ncol = std::min(ncol, kMaxCols), j.yoff = g * rows_per_group, j.xoff = g * group_x_stride;
        for (int c = 0; c < std::min(ncol, kMaxCols); c++) j.xrow[c] = c, j.yrow[c] = c, j.weight[c] = 1.f;
    }
    encode_gemv(enc, m.fmt, rows_per_group, m.k, m.w, 0, m.s, 0, {}, jobs.data(), groups, ncol, x, x_stride, y, y_stride,
                round_bf16, false, cfg);
}

void Linear::gemv_multi(id<MTLComputeCommandEncoder> enc, const Matrix *m, const Buf *y, const int *y_stride, int nm,
                        Buf x, int x_stride, int ncol, bool round_bf16, Cfg cfg) {
    if (nm < 1 || nm > 18 || ncol < 1) throw std::invalid_argument("linear::gemv_multi: bad shape");
    // one weight buffer, one scale buffer, one output buffer bound: matrices are addressed by their offsets in them
    id<MTLBuffer> wb = m[0].w.buf, sb = m[0].s.buf ? m[0].s.buf : m[0].w.buf, yb = y[0].buf;
    int rows = 0;
    std::vector<Job> jobs(nm);
    for (int i = 0; i < nm; i++) {
        if (m[i].fmt != m[0].fmt || m[i].k != m[0].k || m[i].w.buf != wb || (m[i].s.buf ? m[i].s.buf : wb) != sb ||
            y[i].buf != yb || y[i].off % 4 || y_stride[i] != y_stride[0])
            throw std::invalid_argument("linear::gemv_multi: matrices must share format, k, buffers and y stride");
        Job &j = jobs[i];
        j.woff = m[i].w.off, j.soff = m[i].s.buf ? m[i].s.off : 0;
        if (y[i].off / 4 > 0xffffffffull) throw std::invalid_argument("linear::gemv_multi: y offset beyond 16 GB");
        j.ncol = std::min(ncol, kMaxCols), j.rows = m[i].rows, j.yoff = (uint32_t)(y[i].off / 4);
        for (int c = 0; c < std::min(ncol, kMaxCols); c++) j.xrow[c] = c, j.yrow[c] = c, j.weight[c] = 1.f;
        rows = std::max(rows, m[i].rows);
    }
    Buf wbuf{wb, 0}, sbuf{sb, 0};
    // y bound at offset 0; job i's yoff is y[i]'s offset in floats
    encode_gemv(enc, m[0].fmt, rows, m[0].k, wbuf, 0, sbuf, 0, {}, jobs.data(), nm, ncol, x, x_stride, Buf{yb, 0},
                y_stride[0], round_bf16, false, cfg);
}

namespace {
void encode_gate_up(Linear &L, id<MTLComputeCommandEncoder> enc, Fmt fmt, Buf w1b, Buf s1b, Buf w3b, Buf s3b,
                    const GateUpArgs &a, Buf jobs, const std::vector<Job> *inline_jobs, int njobs, int max_ncol, Buf x,
                    Buf mid, Buf gu, Cfg cfg, Buf indirect = {}) {
    const int nc = Linear::cols_instance(max_ncol);
    Cfg d = Linear::pick_gate_up(fmt, max_ncol);
    if (cfg.mma < 0) cfg.mma = d.mma;
    if (cfg.mma != d.mma)
        d = cfg.mma == 3 ? Cfg{Linear::decode_g(fmt, a.k), 1, 16, 3} : cfg.mma == 2 ? Cfg{128, 16, 8, 2} : cfg.mma ? Cfg{0, 2, 8, 1} : Cfg{2, 1, 32, 0};
    if (!cfg.g) cfg.g = d.g;
    if (!cfg.rs) cfg.rs = d.rs;
    if (!cfg.nsg) cfg.nsg = d.nsg;
    std::string err;
    id<MTLComputePipelineState> p;
    if (cfg.mma == 3) {  // decode's order on simdgroup matrices: 8 / R tile slots x KS k parts, KS dividing the lanes
        const int R = cfg.rs, ks = cfg.nsg * R / 8;
        if ((R != 1 && R != 2) || cfg.nsg * R % 8 || ks < 1 || ks > 4 || (32 / cfg.g) % ks || max_ncol > kExactCols)
            throw std::invalid_argument("linear: gate_up exact simdgroup-matrix config");
        p = L.pipeline("guxmma", fmt, cfg.g, ks, R, &err);
    } else if (cfg.mma == 2) {
        if (fmt != Fmt::FP4 || a.k % 64 || max_ncol > cfg.rs) throw std::invalid_argument("linear: gate_up matmul2d config");
        p = L.pipeline("tcgu", fmt, cfg.g, cfg.rs, cfg.nsg, &err);
    } else if (cfg.mma) {
        const int nt = 8 / cfg.rs;
        if (cfg.rs > 4 || 8 % cfg.rs || cfg.nsg % nt || cfg.nsg / nt > 4 || !Linear::mma_ok(fmt, a.k))
            throw std::invalid_argument("linear: gate_up simdgroup-matrix config");
        p = L.pipeline("gumma", fmt, 0, cfg.rs, max_ncol > 8 ? 2 : 1, &err);
    } else {
        cfg.nsg = 64 / (cfg.g * cfg.rs);
        if (cfg.nsg * cfg.g * cfg.rs != 64 || cfg.nsg > 32) throw std::invalid_argument("linear: gate_up config");
        p = L.pipeline("gate_up", fmt, cfg.g, cfg.rs, nc, &err);
    }
    if (!p) throw std::runtime_error(err);
    [enc setComputePipelineState:p];
    [enc setBuffer:w1b.buf offset:w1b.off atIndex:0];
    [enc setBuffer:s1b.buf offset:s1b.off atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:mid.buf offset:mid.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    if (inline_jobs) set_inline_jobs(enc, *inline_jobs, 5);
    else [enc setBuffer:jobs.buf offset:jobs.off atIndex:5];
    [enc setBuffer:(gu.buf ? gu.buf : mid.buf) offset:(gu.buf ? gu.off : mid.off) atIndex:6];
    [enc setBuffer:w3b.buf offset:w3b.off atIndex:7];
    [enc setBuffer:s3b.buf offset:s3b.off atIndex:8];
    if (indirect.buf)
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect.buf indirectBufferOffset:indirect.off
                              threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
    else
        [enc dispatchThreadgroups:MTLSizeMake(a.inter / 32, njobs, 1) threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}
}  // namespace

void Linear::expert_gate_up(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                            int max_ncol, Buf x, Buf mid, float limit, Buf debug_gu, Cfg cfg, Buf indirect) {
    if (lay.inter % 32 || lay.dim % 32 || max_ncol < 1 || max_ncol > kMaxCols)
        throw std::invalid_argument("linear::expert_gate_up: bad shape");
    GateUpArgs a = {};
    a.w1 = lay.w1, a.s1 = lay.s1, a.w3 = lay.w3, a.s3 = lay.s3;
    a.inter = lay.inter, a.k = lay.dim, a.nblk = lay.dim / 32, a.x_stride = lay.dim, a.mid_stride = lay.inter;
    a.srow_stride = lay.dim / 32, a.limit = limit, a.debug = debug_gu.buf != nil;
    encode_gate_up(*this, enc, Fmt::FP4, slots, slots, slots, slots, a, jobs, nullptr, njobs, max_ncol, x, mid,
                   debug_gu, cfg, indirect);
}

void Linear::expert_down(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                         int max_ncol, Buf mid, Buf y, Cfg cfg, Buf indirect) {
    encode_gemv(enc, Fmt::FP4, lay.dim, lay.inter, slots, lay.w2, slots, lay.s2, jobs, nullptr, njobs, max_ncol, mid,
                lay.inter, y, lay.dim, true, true, cfg, indirect);
}

void Linear::swiglu_quant(id<MTLComputeCommandEncoder> enc, Buf gu, int inter, Buf mid, int mid_stride, int ncol,
                          float limit) {
    if (inter % 32 || ncol < 1) throw std::invalid_argument("linear::swiglu_quant: bad shape");
    uint32_t a[4] = {(uint32_t)inter, (uint32_t)mid_stride, 0, 0};
    memcpy(&a[3], &limit, 4);
    [enc setComputePipelineState:swiglu_];
    [enc setBuffer:gu.buf offset:gu.off atIndex:0];
    [enc setBuffer:mid.buf offset:mid.off atIndex:1];
    [enc setBytes:a length:sizeof a atIndex:2];
    [enc dispatchThreads:MTLSizeMake(inter, ncol, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Linear::shared_gate_up(id<MTLComputeCommandEncoder> enc, const Matrix &w1, const Matrix &w3, Buf x, int x_stride,
                            Buf mid, int mid_stride, int ncol, float limit, Buf debug_gu, Cfg cfg, Buf scratch) {
    if (w1.fmt != Fmt::FP8 || w3.fmt != Fmt::FP8 || w1.rows != w3.rows || w1.k != w3.k || w1.rows % 32 ||
        ncol < 1 || ncol > kMaxCols)
        throw std::invalid_argument("linear::shared_gate_up: bad shape");
    if (scratch.buf && ncol > (fast_mode() ? 2 : kExactCols) && w1.w.buf == w3.w.buf && (w1.s.buf == w3.s.buf)) {
        const int inter = w1.rows;
        const Matrix m[2] = {w1, w3};
        const Buf y[2] = {scratch, Buf{scratch.buf, scratch.off + (uint64_t)inter * 4}};
        const int ys[2] = {2 * inter, 2 * inter};
        gemv_multi(enc, m, y, ys, 2, x, x_stride, ncol, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        swiglu_quant(enc, scratch, inter, mid, mid_stride, ncol, limit);
        return;
    }
    GateUpArgs a = {};
    a.inter = w1.rows, a.k = w1.k, a.nblk = w1.k / 32, a.x_stride = x_stride, a.mid_stride = mid_stride;
    a.srow_stride = w1.k / 32, a.limit = limit, a.debug = debug_gu.buf != nil;
    std::vector<Job> jobs(1);
    jobs[0].ncol = ncol;
    for (int c = 0; c < ncol; c++) jobs[0].xrow[c] = c, jobs[0].yrow[c] = c, jobs[0].weight[c] = 1.f;
    encode_gate_up(*this, enc, Fmt::FP8, w1.w, w1.s, w3.w, w3.s, a, {}, &jobs, 1, ncol, x, mid, debug_gu, cfg);
}

void Linear::expert_jobs(id<MTLComputeCommandEncoder> enc, Buf w, Buf hit, Buf slot, int n, int topk, int kt, int pass,
                         uint64_t expert_bytes, int big_min, Buf jobs_small, Buf jobs_big, Buf ind, int gu_x,
                         int dn_small, int dn_big, Buf x, Buf xq, int dim, bool quant, int mid_min, Buf jobs_mid,
                         int dn_mid) {
    if (n < 1 || topk < 1 || n * topk > 256 || topk > kt || dim % 32 || (mid_min > 0 && !jobs_mid.buf))
        throw std::invalid_argument("linear::expert_jobs");
    struct {
        uint64_t expert_bytes;
        uint32_t n, topk, kt, pass, dim, quant, big_min, mid_min, gu_x, dn_small, dn_big, dn_mid;
    } a = {expert_bytes, (uint32_t)n, (uint32_t)topk, (uint32_t)kt, (uint32_t)pass, (uint32_t)dim, quant ? 1u : 0u,
           (uint32_t)big_min, (uint32_t)std::max(mid_min, 0), (uint32_t)gu_x, (uint32_t)dn_small, (uint32_t)dn_big,
           (uint32_t)dn_mid};
    [enc setComputePipelineState:prep_];
    [enc setBuffer:w.buf offset:w.off atIndex:0];
    [enc setBuffer:hit.buf offset:hit.off atIndex:1];
    [enc setBuffer:slot.buf offset:slot.off atIndex:2];
    [enc setBuffer:jobs_small.buf offset:jobs_small.off atIndex:3];
    [enc setBuffer:(jobs_big.buf ? jobs_big.buf : jobs_small.buf) offset:(jobs_big.buf ? jobs_big.off : jobs_small.off)
            atIndex:4];
    [enc setBuffer:ind.buf offset:ind.off atIndex:5];
    [enc setBuffer:(x.buf ? x.buf : ind.buf) offset:(x.buf ? x.off : 0) atIndex:6];
    [enc setBuffer:(xq.buf ? xq.buf : ind.buf) offset:(xq.buf ? xq.off : 0) atIndex:7];
    [enc setBytes:&a length:sizeof a atIndex:8];
    [enc setBuffer:(jobs_mid.buf ? jobs_mid.buf : jobs_small.buf) offset:(jobs_mid.buf ? jobs_mid.off : jobs_small.off)
            atIndex:9];
    const int qtg = quant ? (n * dim + 255) / 256 : 0;
    [enc dispatchThreadgroups:MTLSizeMake(1 + qtg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Linear::act_quant_fp8(id<MTLComputeCommandEncoder> enc, Buf src, Buf dst, int n) {
    if (n % 32) throw std::invalid_argument("linear::act_quant_fp8: n % 32");
    const uint32_t un = n;
    [enc setComputePipelineState:act_quant_];
    [enc setBuffer:src.buf offset:src.off atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&un length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Linear::bw_read(id<MTLComputeCommandEncoder> enc, Buf src, uint64_t bytes, Buf sink, int threads, int variant) {
    const uint64_t n4 = bytes / 16;
    [enc setComputePipelineState:variant == 2 ? bw8_ : variant ? bw4_ : bw_];
    [enc setBuffer:src.buf offset:src.off atIndex:0];
    [enc setBuffer:sink.buf offset:sink.off atIndex:1];
    [enc setBytes:&n4 length:8 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Linear::prepare(std::string *err) {
    // the model's shapes (docs/mac/linear.md): dense FP8 at k 5120 / 1280 / 4096 / 8192 / 2304, BF16 / F32 at 5120,
    // routed FP4 down at k 2304, gate/up FP4 and FP8, for every column count
    const int ks[][3] = {{(int)Fmt::FP8, 1280, 5120},  {(int)Fmt::FP8, 32768, 1280}, {(int)Fmt::FP8, 512, 5120},
                         {(int)Fmt::FP8, 1024, 4096},  {(int)Fmt::FP8, 5120, 8192},  {(int)Fmt::FP8, 5120, 2304},
                         {(int)Fmt::FP8, 2304, 5120},  {(int)Fmt::BF16, 129280, 5120}, {(int)Fmt::BF16, 384, 5120},
                         {(int)Fmt::FP4, 5120, 2304}};
    // both choices: forwards' and fast mode's (the prompt pass, the draft head; FastScope)
    const bool was_fast = fast_mode();
    struct Restore {
        bool v;
        ~Restore() { set_fast_mode(v); }
    } restore{was_fast};
    for (const bool fast : {false, true})
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
        set_fast_mode(fast);
        for (auto &s : ks) {
            const Cfg c = pick((Fmt)s[0], s[1], s[2], nc, s[0] == (int)Fmt::FP4 ? 6 : 1);
            if (c.mma == 3   ? !pipeline("xmma", (Fmt)s[0], c.g, c.nsg, c.rs, err)
                : c.mma == 2 ? !pipeline("tcdn", (Fmt)s[0], c.g, c.rs, c.nsg, err)
                : c.mma    ? !pipeline("mma", (Fmt)s[0], 0, c.rs, nc > 8 ? 2 : 1, err)
                           : !pipeline("gemv", (Fmt)s[0], c.g, c.rs, nc, err))
                return false;
        }
        for (Fmt f : {Fmt::FP4, Fmt::FP8}) {
            const Cfg c = pick_gate_up(f, nc);
            if (c.mma == 3   ? !pipeline("guxmma", f, c.g, c.nsg * c.rs / 8, c.rs, err)
                : c.mma == 2 ? !pipeline("tcgu", f, c.g, c.rs, c.nsg, err)
                : c.mma    ? !pipeline("gumma", f, 0, c.rs, nc > 8 ? 2 : 1, err)
                           : !pipeline("gate_up", f, c.g, c.rs, nc, err))
                return false;
        }
    }
    return true;
}

}  // namespace stbl::mac::linear
