// Private kc10 GPU module. Reuse the PDL implementation with module-local host state.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdexcept>

#include "core/kc10_api.h"
#define pdl_on kc10_pdl_enabled
#include "ops/common.cuh"
#undef pdl_on

namespace {

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return *(const uint32_t *)p; }

struct P7Mat {
    const uint8_t *codes, *base;
    const uint32_t *rowoff;
    const uint16_t *cur;
    const uint8_t *exc;
    const float *ws;
};
struct P7Cols {
    P7Mat m[16];
    const uint8_t *x[16][8];
    float *y[16][8];
    int nc[16];
};

}  // namespace

#include "core/kc10_layout.h"

namespace {
// Seven aligned carrier words reconstruct eight native B registers. fix's four
// bytes correspond to the four byte lanes, each with one toggle per B register.
__device__ __forceinline__ uint32_t kc10_fix(const P7Mat &m, size_t tile, unsigned lane) {
    const uint32_t *h = m.rowoff + tile * 3;
    const uint32_t start = h[0], a = h[1], b = h[2];
    const uint32_t bit = 1u << lane, below = bit - 1;
    const uint32_t pos = start + __popc(a & below) + 2 * __popc(b & below) + __popc((a & b) & below);
    const uint32_t *p = (const uint32_t *)m.exc + (pos >> 2);
    const uint32_t record = __funnelshift_r(p[0], p[1], (pos & 3) * 8);
    const uint32_t single = 1u << (record & 31);
    const uint32_t pair = single | (1u << ((record >> 8) & 31));
    return (b & bit) ? ((a & bit) ? record : pair) : ((a & bit) ? single : 0u);
}
__device__ __forceinline__ void kc10_words(uint32_t (&w)[8], const P7Mat &m, size_t tile,
                                            unsigned lane, uint32_t base) {
    const uint32_t *p = (const uint32_t *)m.codes + tile * 224;
    const uint4 lo = __ldcs((const uint4 *)p + lane);
    const uint2 mid = __ldcs((const uint2 *)(p + 128) + lane);
    const uint32_t hi = __ldcs(p + 192 + lane);
    const uint32_t fix = kc10_fix(m, tile, lane);
    const uint32_t packed[7] = {lo.x, lo.y, lo.z, lo.w, mid.x, mid.y, hi};
    constexpr uint32_t hole = 0x40404040u;
    uint32_t last = 0;
#pragma unroll
    for (int q = 0; q < 7; ++q) {
        const uint32_t h = packed[q] & hole;
        last |= q == 6 ? h << 1 : h >> (6 - q);
        w[q] = ((packed[q] & ~hole) + base) ^ ((fix << (6 - q)) & hole);
    }
    w[7] = (last + base) ^ ((fix >> 1) & hole);
}

template <bool Raw, int Blocks>
__global__ void __launch_bounds__(256) k_kc10_cols(const __grid_constant__ P7Cols a, int k, int ro) {
    extern __shared__ float part[];
    const int expert = blockIdx.y, n0 = blockIdx.x * 8, nblk = Blocks ? Blocks : k / 128;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const P7Mat &m = a.m[expert];
    const size_t first = (size_t)blockIdx.x * nblk;
    pdl_prefetch(m.codes + (first + (warp < nblk ? warp : 0)) * (Raw ? 1024 : 896));
    pdl_wait();
    const int nc = a.nc[expert];
    if (!nc) return;
    const uint8_t *x = g < nc ? a.x[expert][g] : nullptr;
    const uint32_t base = Raw ? 0 : m.base[n0 + g] * 0x01010101u;
    for (int kb = warp; kb < nblk; kb += 8) {
        uint32_t w[8];
        if constexpr (Raw) {
            const uint4 *p = (const uint4 *)m.codes + (first + kb) * 64 + lane;
            const uint4 lo = __ldcs(p), hi = __ldcs(p + 32);
            w[0]=lo.x; w[1]=lo.y; w[2]=lo.z; w[3]=lo.w;
            w[4]=hi.x; w[5]=hi.y; w[6]=hi.z; w[7]=hi.w;
        } else kc10_words(w, m, first + kb, lane, base);
        float d[4] = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = size_t(kb)*128 + kk*32 + 4*t;
            mma_e4m3(d, x ? ld32(x+off) : 0u, 0u, x ? ld32(x+off+16) : 0u, 0u, w[2*kk], w[2*kk+1]);
        }
        if (x) {
            const float as = ((const float *)(x + k))[kb];
            float *dst = part + (kb * 8 + g) * 8 + 2*t;
            dst[0] = __fmul_rn(d[0], as);
            dst[1] = __fmul_rn(d[1], as);
        }
    }
    __syncthreads();
    const int c = threadIdx.x / 8, r = threadIdx.x % 8;
    if (c >= nc) return;
    const float *ws = m.ws + size_t(n0 / 128) * nblk;
    float acc = 0.f;
    for (int kb = 0; kb < nblk; ++kb)
        acc = __fmaf_rn(part[(kb*8+c)*8+r], ws[kb], acc);
    a.y[expert][c][n0+r] = ro ? bf16r(acc) : acc;
}

template <bool Raw>
void kc10_launch(const P7Cols &a, int count, int rows, int k, int ro, cudaStream_t st) {
    auto fn = k == 4096 ? k_kc10_cols<Raw,32> : k == 2048 ? k_kc10_cols<Raw,16> : k_kc10_cols<Raw,0>;
    launch(fn, dim3(rows / 8, count), 256, size_t(k / 128)*64*sizeof(float), st, a, k, ro);
}
}

template <bool raw>
static int kc10_dispatch(const void *const *w, const int *nc, const float *const *x, float *const *y,
                         int n, int rows, int k, int ro, cudaStream_t st) {
    if (rows <= 0 || k <= 0 || rows % 128 || k % 128) return 0;
    for (int i = 0; i < n; ++i) if (nc[i] < 0 || nc[i] > 8) return 0;
    const auto l = kc10::layout(rows, k, raw);
    for (int first = 0; first < n; first += 16) {
        P7Cols a{};
        const int count = n-first < 16 ? n-first : 16;
        for (int j = 0; j < count; ++j) {
            const int i = first+j;
            const auto mb = (const uint8_t *)w[i];
            a.m[j] = {mb+l.codes, mb+l.base, (const uint32_t *)(mb+l.directory), nullptr, mb+l.side, (const float *)mb};
            a.nc[j] = nc[i];
            for (int c = 0; c < nc[i]; ++c) {
                a.x[j][c] = (const uint8_t *)x[i*8+c]; a.y[j][c] = y[i*8+c];
            }
        }
        kc10_launch<raw>(a, count, rows, k, ro, st);
    }
    return 1;
}

// Round 10 test ABI: 2 = packed slot, 3 = native-order uncompressed control.
extern "C" int stbl_kc10_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y,
                             int n, int rows, int k, int ro, cudaStream_t st, int variant) {
    if (variant == 2) return kc10_dispatch<false>(w,nc,x,y,n,rows,k,ro,st);
    if (variant == 3) return kc10_dispatch<true>(w,nc,x,y,n,rows,k,ro,st);
    return 0;
}

#include "core/kc11_meta.h"
extern "C" uint64_t stbl_kc11_index(const uint8_t *w, int rows, int k, uint8_t *dst) {
    if (rows <= 0 || k <= 0 || rows % 128 || k % 128 || uint64_t(rows)*k > UINT32_MAX) return 0;
    if (dst && w) kc11::index_matrix(w, rows, k, dst);
    return kc11::record_bytes(rows, k);
}

extern "C" int stbl_gemv_fp8b_cols_kc10(const void *const *w, const int *nc, const float *const *x, float *const *y,
                                         int n, int rows, int k, int ro, cudaStream_t st) {
    return kc10_dispatch<false>(w,nc,x,y,n,rows,k,ro,st);
}

namespace {
__device__ __forceinline__ void kc11_group(const uint8_t *src, uint8_t *slot, const uint8_t *meta, kc10::Layout l,
                                          int rows, int k, unsigned first, unsigned cap, unsigned group, unsigned *sizes) {
    unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    unsigned tile = 8*group + warp;
    unsigned r = tile/(k/128)*8 + lane/4, c = tile%(k/128)*128 + 4*(lane%4);
    const unsigned b = meta[r], base = b*0x01010101u;
    const uint32_t *v = (const uint32_t *)(src + (uint64_t(r)*k - first) + c);
    uint32_t w[8], fix = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        unsigned x = v[4*q];
        w[q] = (x & 0x80808080u) | (((x | 0x80808080u)-base) & 0x3f3f3f3fu);
        fix |= (((x ^ (w[q]+base)) >> 6) & 0x01010101u) << q;
    }
    unsigned n = __popc(fix);
    unsigned a = __ballot_sync(~0u, n == 1 || n >= 3), d = __ballot_sync(~0u, n >= 2);
    if (!lane) sizes[warp] = __popc(a) + 2*__popc(d) + __popc(a&d);
    __syncthreads();
    const uint32_t *prefix = (const uint32_t *)(meta+rows);
    unsigned start = prefix[group];
    if (start > cap || prefix[group+1] > cap) asm volatile("trap;");
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < warp) start += sizes[i];
    if (warp == 7 && start + sizes[7] != prefix[group+1]) asm volatile("trap;");
    __syncthreads();
    if (!lane) {
        uint32_t *dir = (uint32_t *)(slot+l.directory)+3*tile;
        dir[0] = start; dir[1] = a; dir[2] = d;
    }
    if (tile%(k/128) == 0 && lane%4 == 0) slot[l.base+r] = b;
    if (!tile) for (unsigned i = l.base+rows+lane; i < l.codes; i+=32) slot[i] = 0;
    if (tile+1 == l.tiles && lane < 8) slot[l.side+prefix[group+1]+lane] = 0;
#pragma unroll
    for (int q = 0; q < 7; ++q) w[q] |= ((w[7] >> (q == 6 ? 7 : q)) & 0x01010101u) << 6;
    uint32_t *p = (uint32_t *)(slot+l.codes)+224*tile;
    ((uint4 *)p)[lane] = make_uint4(w[0],w[1],w[2],w[3]);
    ((uint2 *)(p+128))[lane] = make_uint2(w[4],w[5]);
    p[192+lane] = w[6];
    unsigned below = (1u<<lane)-1;
    uint8_t *out = slot+l.side+start+__popc(a&below)+2*__popc(d&below)+__popc(a&d&below);
    if (n >= 3) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = uint8_t(fix >> (8*j));
    } else if (n) {
        out[0] = __ffs(fix)-1;
        if (n == 2) out[1] = __ffs(fix & (fix-1))-1;
    }
}

__global__ void k_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, kc10::Layout l,
                            int rows, int k, unsigned first, unsigned bytes, unsigned cap) {
    __shared__ unsigned sizes[8];
    for (unsigned g = blockIdx.x; g < bytes/8192; g += gridDim.x)
        kc11_group(src,slot,meta,l,rows,k,first,cap,first/8192+g,sizes);
}

__global__ void k_kc11_back(P7Mat m, uint8_t *dst, int k, unsigned first, unsigned bytes) {
    unsigned local = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (local >= bytes/1024) return;
    unsigned tile = first/1024+local, r = tile/(k/128)*8+lane/4, c = tile%(k/128)*128+4*(lane%4);
    uint32_t w[8];
    kc10_words(w, m, tile, lane, m.base[r]*0x01010101u);
    for (int q = 0; q < 8; ++q) *(uint32_t *)(dst + (uint64_t(r)*k-first) + c+16*q) = w[q];
}
}

extern "C" int stbl_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, int rows, int k,
                              unsigned first, unsigned bytes, unsigned cap, int max_blocks, cudaStream_t st) {
    if (!src || !slot || !meta || rows<=0 || k<=0 || rows%128 || k%128 || !bytes ||
        first%(8ull*k) || bytes%(8ull*k) || first%8192 || bytes%8192 ||
        uint64_t(first)+bytes > uint64_t(rows)*k) return cudaErrorInvalidValue;
    (void)cudaGetLastError();  // the reader may have polled a pending event
    unsigned blocks = bytes/8192;
    if (max_blocks > 0 && unsigned(max_blocks) < blocks) blocks = max_blocks;
    k_kc11_pack<<<blocks,256,0,st>>>(src,slot,meta,kc10::layout(rows,k,false),rows,k,first,bytes,cap);
    return cudaGetLastError();
}

// Rare landing fallback: FP8 is readable on the CPU but its stage has no device alias.
extern "C" int stbl_kc11_pack_host(const uint8_t *host, uint8_t *slot, const uint8_t *meta, int rows, int k,
                                   unsigned first, unsigned bytes, unsigned cap, int max_blocks, cudaStream_t st) {
    uint8_t *tmp = nullptr;
    int e = cudaMalloc(&tmp,bytes);
    if (e) return e;
    e = cudaMemcpyAsync(tmp,host,bytes,cudaMemcpyHostToDevice,st);
    if (!e) e = stbl_kc11_pack(tmp,slot,meta,rows,k,first,bytes,cap,max_blocks,st);
    const int freed = cudaFree(tmp);  // legacy cudaMalloc allocation, wait before recycling
    return e ? e : freed;
}

// Synchronous, used only by STBL_CACHE_CHECK after the landing event, on the reader thread. Nothing in it may end the main
// thread's CUDA graph capture (a device-wide synchronization, the legacy stream, cudaFree's implicit synchronization): the
// read back runs on the thread's own non-blocking stream into a device buffer the thread keeps (a piece is at most 2 MiB; left
// to the process's end). The piece has landed (its event); a slot read may fetch the aligned word on the next piece's
// boundary, bytes the next piece's landing writes and this decode does not use. A failure is named (the first 8): the cache
// check counts it as a difference.
extern "C" int stbl_kc11_back(const uint8_t *slot, uint8_t *host, int rows, int k, unsigned first, unsigned bytes) {
    const auto l = kc10::layout(rows,k,false);
    P7Mat m{slot+l.codes,slot+l.base,(const uint32_t *)(slot+l.directory),nullptr,slot+l.side,(const float *)slot};
    thread_local cudaStream_t st = nullptr;
    thread_local uint8_t *tmp = nullptr;
    thread_local unsigned cap = 0;
    cudaError_t e = st ? cudaSuccess : cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (!e && cap < bytes) {  // (a larger piece than the buffer: a new one, the old left as it is)
        const unsigned want = bytes > (2u << 20) ? bytes : 2u << 20;
        e = cudaMalloc(&tmp, want);
        cap = e ? 0 : want;
    }
    if (!e) {
        (void)cudaGetLastError();  // the reader may have polled a pending event (as stbl_kc11_pack)
        k_kc11_back<<<(bytes+8191)/8192,256,0,st>>>(m,tmp,k,first,bytes);
        e = cudaGetLastError();
        if (!e) e = cudaMemcpyAsync(host,tmp,bytes,cudaMemcpyDeviceToHost,st);
        if (!e) e = cudaStreamSynchronize(st);
    }
    static int named = 0;
    if (e && __atomic_fetch_add(&named, 1, __ATOMIC_RELAXED) < 8) fprintf(stderr, "kc10: cache check: read back failed (%s)\n", cudaGetErrorName(e));
    return int(e);
}

// R14: one warp owns a full x64 entropy cursor range (32 KiB). Its 32
// variable-length steps stay in order. Eight warps cover a 256 KiB stripe.
#define gd kc14_entropy
#define gdec_build_gt kc14_build_gt
#include "core/gdec_gt.h"
#undef gdec_build_gt
#undef gd

namespace {
__global__ void __launch_bounds__(256) k_kc14_fused(const uint8_t *input, const uint32_t *table,
        uint8_t *slot, const uint8_t *meta, kc10::Layout l, int rows, unsigned k, int lgk,
        unsigned first_row, unsigned piece_rows, unsigned cap) {
    __shared__ uint32_t gt[2048], exchange[8][8][32], fixes[256][32];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32, t = lane % 4;
    for (unsigned j = tid; j < 2048; j += 256) gt[j] = table[j];
    __syncthreads();
    const unsigned physical_k = 1u << lgk, stripe_rows = (256u << 10) >> lgk;
    const unsigned blocks_per_row = k / 128;
    const uint32_t *prefix = (const uint32_t *)(meta + rows);
    for (unsigned stripe = blockIdx.x; stripe * stripe_rows < piece_rows; stripe += gridDim.x) {
        const unsigned row0 = first_row + stripe * stripe_rows;
        const unsigned tile0 = row0 / 8 * blocks_per_row;
        const unsigned valid = min(stripe_rows, piece_rows - stripe * stripe_rows);
        kc14_entropy::PieceDesc d{};
        d.in = input; d.lgk = lgk;
        kc14_entropy::XLane x;
        kc14_entropy::x_init<64>(x,d,stripe*8+warp,lane);
        // Preserve the entropy cursor across all 32 steps. At each step four
        // producer lanes hold the 128 bytes of a row block in linear order.
        for (unsigned step = 0; step < 32; ++step) {
            uint32_t raw[4], fw[8], unused = 0;
            kc14_entropy::x_dec<64,0>(x,d,gt,step,raw,fw,unused);
#pragma unroll
            for (int j = 0; j < 8; ++j) exchange[warp][j][lane ^ (j & 3)] = fw[j];
            __syncwarp();
            const unsigned r = first_row + (x.pv >> lgk);
            const unsigned col = x.pv & (physical_k - 1);
            if (r < row0 + valid && col < k) {
                const unsigned tile = r/8 * blocks_per_row + col/128, ml = (r%8)*4+t;
                const unsigned b = meta[r], base = b * 0x01010101u;
                uint32_t w[8], fix = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const unsigned j = 4*(q%2) + t, src = (lane & ~3u) + q/2;
                    const uint32_t v = exchange[warp][j][src ^ t];
                    w[q] = (v & 0x80808080u) | (((v | 0x80808080u)-base) & 0x3f3f3f3fu);
                    fix |= (((v ^ (w[q]+base)) >> 6) & 0x01010101u) << q;
                }
#pragma unroll
                for (int q = 0; q < 7; ++q) w[q] |= ((w[7] >> (q == 6 ? 7 : q)) & 0x01010101u) << 6;
                uint32_t *p = (uint32_t *)(slot+l.codes) + size_t(tile)*224;
                ((uint4 *)p)[ml] = make_uint4(w[0],w[1],w[2],w[3]);
                ((uint2 *)(p+128))[ml] = make_uint2(w[4],w[5]);
                p[192+ml] = w[6];
                const unsigned local = tile - tile0;
                fixes[local][ml ^ ((local & 7)*4)] = fix;
                if (!col) slot[l.base+r] = b;
            }
            __syncwarp();
            x.pv += 1024;  // x_put<0> normally advances this after writing FP8
        }
        __syncthreads();
        // One warp owns all eight directory entries of a prefix group. All
        // lanes see the same start/end and validate before any side write.
        for (unsigned local = 8*warp; local < valid/8*blocks_per_row; local += 64) {
            const unsigned group = (tile0+local)/8, limit = prefix[group+1];
            unsigned pos = prefix[group];
            if (pos > limit || limit > cap) asm volatile("trap;");
#pragma unroll 1
            for (unsigned z = 0; z < 8; ++z) {
                const uint32_t fix = fixes[local+z][lane ^ (z*4)];
                const int n = __popc(fix);
                const unsigned a = __ballot_sync(~0u,n == 1 || n >= 3);
                const unsigned b = __ballot_sync(~0u,n >= 2);
                const unsigned size = __popc(a)+2*__popc(b)+__popc(a&b);
                if (size > limit-pos || (z == 7 && size != limit-pos)) asm volatile("trap;");
                const unsigned tile = tile0+local+z;
                if (!lane) {
                    uint32_t *dir = (uint32_t *)(slot+l.directory)+3*tile;
                    dir[0]=pos; dir[1]=a; dir[2]=b;
                }
                const unsigned below = (1u<<lane)-1;
                uint8_t *out = slot+l.side+pos+__popc(a&below)+2*__popc(b&below)+__popc((a&b)&below);
                if (n >= 3) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) out[j] = uint8_t(fix >> (8*j));
                } else if (n) {
                    out[0] = __ffs(fix)-1;
                    if (n == 2) out[1] = __ffs(fix & (fix-1))-1;
                }
                if (!tile) for (unsigned j = l.base+rows+lane; j < l.codes; j+=32) slot[j]=0;
                if (tile+1 == l.tiles && lane < 8) slot[l.side+limit+lane]=0;
                pos += size;
            }
        }
        __syncthreads();  // all fix consumers done before this CTA takes another stripe
    }
}
} // namespace

// Host helper in the same object as its private gdec_core.h instantiation.
extern "C" __attribute__((visibility("hidden"))) void stbl_kc14_make_tables(const void *tables, int n, uint32_t *out) {
    for (int i = 0; i < n; ++i) kc14_build_gt(static_cast<const ent::Table *>(tables)[i],out+size_t(i)*2048);
}

// The encoder uses lgk for the physical x64 row stride. Engine pieces use k ==
// 1<<lgk. A padded coded fixture can also land the exact logical edge matrix.
extern "C" int stbl_kc14_fused(const uint8_t *in, const uint32_t *gt, uint8_t *slot, const uint8_t *meta,
        int rows, int k, int lgk, unsigned first, unsigned bytes, unsigned cap, int max_blocks, cudaStream_t st) {
    if (!in || !gt || !slot || !meta || rows <= 0 || rows%128 || (lgk != 11 && lgk != 12) ||
        k <= 0 || k > (1<<lgk) || k%128 || !bytes || first%(8*k) || bytes%(8*k) ||
        first%8192 || bytes%8192 || uint64_t(first)+bytes > uint64_t(rows)*k ||
        uint64_t(bytes/k)*(1<<lgk) > (2u<<20) || max_blocks <= 0) return cudaErrorInvalidValue;
    unsigned stripes = ((uint64_t(bytes/k)<<lgk)+(256u<<10)-1)/(256u<<10);
    (void)cudaGetLastError();
    k_kc14_fused<<<(stripes < unsigned(max_blocks) ? stripes : unsigned(max_blocks)),256,0,st>>>(in,gt,slot,meta,kc10::layout(rows,k,false),
                                                                   rows,k,lgk,first/k,bytes/k,cap);
    return cudaGetLastError();
}

// Test-only resource query for this exact binary and the currently selected device.
extern "C" int stbl_kc14_resources(int *regs, int *smem, int *blocks, int *max_threads) {
    cudaFuncAttributes attr{};
    int device = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (!e) e = cudaFuncGetAttributes(&attr,(const void *)k_kc14_fused);
    if (!e) e = cudaDeviceGetAttribute(max_threads,cudaDevAttrMaxThreadsPerMultiProcessor,device);
    if (!e) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,k_kc14_fused,256,0);
    if (!e) { *regs = attr.numRegs; *smem = int(attr.sharedSizeBytes); }
    return int(e);
}
