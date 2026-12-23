// gdec_core.h: the decode logic of the GPU entropy-decode microbenchmark (stblarge-gdec-bench-1127; design: notes
// scripts/lossless/gdec-1127/设计-2026-11-27.md). One code path for the CUDA kernels (gdbench.cu) and the host (gdtest.cpp,
// which runs the kernels' work loop on the CPU and checks it byte for byte): every function is GD_HD (__host__ __device__
// under nvcc, plain static inline under a host compiler); only the aligned loads / stores differ (GD_LD32 / GD_LD128 / GD_ST*).
//
// Input: a coded piece of 2 MiB FP8 values (2,097,152), 32 sub-blocks of 64 Ki values. Two layouts, S = code streams per
// sub-block (stream s codes the sub-block's values s L .. (s + 1) L - 1, L = 64 Ki / S, LSB first, the code of the table):
//   S = 4   the engine's format as is (ent_format.h, glm-final 43da5de: u32 len[4] | streams | raw plane);
//   S >= 16 the dense-cursor variant, only in this benchmark's samples (gdec_host.h writes it): a sub-block starts 4-aligned:
//           u16 end[S]   stream s ends at data + end[s] (starts at data + end[s - 1], 0 for s = 0; the raw plane at data + end[S - 1])
//           u32 esc0     the 7-bit form's escapes in the matrix before this sub-block
//           u16 epre[S]  escapes in the sub-block before stream s
//           u8  base[nr] the 7-bit window base of the sub-block's nr = 64 Ki / k rows
//           data: the streams, then the raw plane (32 KiB), then 0..3 bytes to the next 4-aligned sub-block.
//   Raw plane (both): byte q of each 32 values = nibble of value q | nibble of value q + 16 << 4, nibble = sign << 3 | mantissa.
// Outputs: FP8 (the checkpoint's bytes), or the 7-bit form of p7_format.h format 1 (glm-p7-kb 7741b97): per 128-value block
// 64 B nibbles (value 2j | 2j + 1 << 4) + 4 x 12 B 3-bit indices (exponent - row base, 7 = escape), escapes' bytes in row order
// in exc, base[rows], rowoff[rows + 1]. For S = 4 the 7-bit side data (row bases, each stream's first escape) comes from
// arrays beside the piece (PieceDesc::base_in / esc_in); for S >= 16 from the sub-block header.
// Decode table GT (built from the code lengths, 2048 x u32): the next 11 bits -> up to 3 symbols' exponents (bits 0..11, 4
// each), their count (12..13), the code bits of the first 1 / 2 / 3 of them (14..17 / 18..21 / 22..25).
#pragma once
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define GD_HD __host__ __device__ __forceinline__
#define GD_UNROLL _Pragma("unroll")
#elif defined(__HIP__)
#define GD_HD __host__ __device__ __attribute__((always_inline)) inline
#define GD_UNROLL _Pragma("unroll")
#else
#define GD_HD static inline
#define GD_UNROLL
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define GD_LDN32(p) __ldg((const unsigned int *)(p))  // the read-only (non-coherent) path: second-version kernels' inputs
#define GD_LDN128(p, o_)                              \
    do {                                              \
        const uint4 x_ = __ldg((const uint4 *)(p));   \
        (o_)[0] = x_.x, (o_)[1] = x_.y, (o_)[2] = x_.z, (o_)[3] = x_.w; \
    } while (0)
#define GD_LD32(p) (*(const uint32_t *)(p))
#define GD_LD128(p, w)                                \
    do {                                              \
        const uint4 x_ = *(const uint4 *)(p);         \
        (w)[0] = x_.x, (w)[1] = x_.y, (w)[2] = x_.z, (w)[3] = x_.w; \
    } while (0)
#define GD_ST128(p, w) (*(uint4 *)(p) = make_uint4((w)[0], (w)[1], (w)[2], (w)[3]))
#define GD_ST32(p, v) (*(uint32_t *)(p) = (v))
#else
#define GD_LDN32(p) gd::host_ld32(p)
#define GD_LDN128(p, w) memcpy((w), (p), 16)
#define GD_LD32(p) gd::host_ld32(p)
#define GD_LD128(p, w) memcpy((w), (p), 16)
#define GD_ST128(p, w) memcpy((p), (w), 16)
#define GD_ST32(p, v) gd::host_st32((p), (v))
#endif

namespace gd {

constexpr uint32_t kVals = 2u << 20, kSub = 1u << 16, kNSub = 32, kMaxLen = 11, kMagicD = 0x47440000u;  // "GD" << 16 | S
constexpr uint32_t kHdr = 144;  // sizeof(ent::PieceHdr): magic, table, nsub, n, crc, off[32] at byte 16

#if !defined(__CUDA_ARCH__)
static inline uint32_t host_ld32(const void *p) {
    uint32_t x;
    memcpy(&x, p, 4);
    return x;
}
static inline void host_st32(void *p, uint32_t v) { memcpy(p, &v, 4); }
#endif

// A u32 / u16 at any byte address, by aligned 4-byte loads (the GPU cannot load unaligned words).
GD_HD uint32_t ldu32(const uint8_t *p) {
    const uintptr_t a = (uintptr_t)p;
    const uint8_t *w = (const uint8_t *)(a & ~(uintptr_t)3);
    const uint32_t s = (uint32_t)(a & 3) * 8, lo = GD_LD32(w);
    return s ? (lo >> s) | (GD_LD32(w + 4) << (32 - s)) : lo;
}
GD_HD uint32_t ldu16(const uint8_t *p) {  // p 2-aligned
    const uintptr_t a = (uintptr_t)p;
    return (GD_LD32((const uint8_t *)(a & ~(uintptr_t)3)) >> ((a & 2) * 8)) & 0xffffu;
}
// 16 bytes at any address into 4 words (5 aligned loads when unaligned).
GD_HD void ld16u(const uint8_t *p, uint32_t *w) {
    const uintptr_t a = (uintptr_t)p;
    const uint8_t *q = (const uint8_t *)(a & ~(uintptr_t)3);
    const uint32_t s = (uint32_t)(a & 3) * 8;
    uint32_t x[5];
    for (int j = 0; j < 4; j++) x[j] = GD_LD32(q + 4 * j);
    if (!s) {
        for (int j = 0; j < 4; j++) w[j] = x[j];
        return;
    }
    x[4] = GD_LD32(q + 16);
    for (int j = 0; j < 4; j++) w[j] = (x[j] >> s) | (x[j + 1] << (32 - s));
}

// The bit reader: RD-byte aligned loads (RD 4 or 16) into a word queue, 32 bits at a time into a 64-bit buffer.
template <int RD>
struct Rd {
    uint64_t b, q0, q1;
    uint32_t c, qn;
    const uint8_t *p;
};
template <int RD>
GD_HD void rd_load(Rd<RD> &r) {
    if (RD == 16) {
        uint32_t w[4];
        GD_LD128(r.p, w);
        r.q0 = w[0] | (uint64_t)w[1] << 32, r.q1 = w[2] | (uint64_t)w[3] << 32, r.qn = 4;
    } else {
        r.q0 = GD_LD32(r.p), r.q1 = 0, r.qn = 1;
    }
    r.p += RD;
}
template <int RD>
GD_HD void rd_pop(Rd<RD> &r) { r.q0 = (r.q0 >> 32) | (r.q1 << 32), r.q1 >>= 32, r.qn--; }
template <int RD>
GD_HD void rd_refill(Rd<RD> &r) {  // r.c <= 31
    if (!r.qn) rd_load(r);
    r.b |= (r.q0 & 0xffffffffu) << r.c, r.c += 32;
    rd_pop(r);
}
template <int RD>
GD_HD void rd_init(Rd<RD> &r, const uint8_t *start) {
    const uintptr_t a = (uintptr_t)start;
    r.p = (const uint8_t *)(a & ~(uintptr_t)(RD - 1));
    rd_load(r);
    for (uint32_t k = (uint32_t)(a & (RD - 1)) >> 2; k; k--) rd_pop(r);
    r.b = 0, r.c = 0;
    rd_refill(r);
    const uint32_t sb = (uint32_t)(a & 3) * 8;
    r.b >>= sb, r.c -= sb;
}

// 32 symbols (exponents) from r: values 0..15 in e[0] (4 bits each), 16..31 in e[1]. MULTI: up to 3 a lookup; else 1.
template <bool MULTI, int RD>
GD_HD void dec32(Rd<RD> &r, const uint32_t *gt, uint64_t *e) {
    uint64_t lo = 0, hi = 0;
    uint32_t got = 0;
    while (got < 32) {
        if (r.c < kMaxLen) rd_refill(r);
        const uint32_t x = gt[r.b & ((1u << kMaxLen) - 1)];
        uint32_t ns = MULTI ? (x >> 12) & 3 : 1;
        if (ns > 32 - got) ns = 32 - got;
        const uint32_t nb = (x >> (10 + 4 * ns)) & 15, sy = x & ((1u << (4 * ns)) - 1);
        if (got < 16) {
            lo |= (uint64_t)sy << (4 * got);
            if (got + ns > 16) hi |= (uint64_t)sy >> (64 - 4 * got);
        } else {
            hi |= (uint64_t)sy << (4 * (got - 16));
        }
        r.b >>= nb, r.c -= nb, got += ns;
    }
    e[0] = lo, e[1] = hi;
}

GD_HD uint32_t spread4(uint32_t x) { return (x & 0xf) | (x & 0xf0) << 4 | (x & 0xf00) << 8 | (x & 0xf000) << 12; }

// The group's 32 FP8 bytes (8 words) from its exponents and raw plane words.
GD_HD void fp8_words(const uint64_t *e, const uint32_t *rw, uint32_t *o) {
    for (int j = 0; j < 4; j++) {
        const uint32_t lo = rw[j] & 0x0f0f0f0fu, hi = (rw[j] >> 4) & 0x0f0f0f0fu;
        const uint32_t el = spread4((uint32_t)(e[0] >> (16 * j)) & 0xffff), eh = spread4((uint32_t)(e[1] >> (16 * j)) & 0xffff);
        o[j] = ((lo & 0x08080808u) << 4) | (el << 3) | (lo & 0x07070707u);
        o[4 + j] = ((hi & 0x08080808u) << 4) | (eh << 3) | (hi & 0x07070707u);
    }
}

// The 7-bit form of one 32-value group (chunk c of its 128-value block): 16 nibble bytes (p7 order), 3 index words, escapes.
// Returns the escapes written at exc + ne.
GD_HD uint32_t p7_group(const uint64_t *e, const uint32_t *rw, const uint32_t *fw, uint32_t base, uint8_t *blk, int c, uint8_t *exc,
                        uint32_t ne) {
    uint32_t nib[4];
    for (int h = 0; h < 2; h++)  // values 0..15 (low nibbles) then 16..31 (high nibbles): raw words 2m, 2m + 1 -> p7 word m
        for (int m = 0; m < 2; m++) {
            uint32_t v2[2];
            for (int u = 0; u < 2; u++) {
                const uint32_t x = (h ? rw[2 * m + u] >> 4 : rw[2 * m + u]) & 0x0f0f0f0fu;
                const uint32_t y = (x | (x >> 4)) & 0x00ff00ffu;
                v2[u] = (y & 0xff) | ((y >> 8) & 0xff00);
            }
            nib[2 * h + m] = v2[0] | v2[1] << 16;
        }
    GD_ST128(blk + 16 * c, nib);
    uint32_t iw[3] = {0, 0, 0};
    GD_UNROLL
    for (int i = 0; i < 32; i++) {
        const uint32_t ex = (uint32_t)(e[i >> 4] >> (4 * (i & 15))) & 15, d = ex - base, idx = d < 7 ? d : 7;
        const int p = 3 * i;
        iw[p >> 5] |= idx << (p & 31);
        if ((p & 31) > 29) iw[(p >> 5) + 1] |= idx >> (32 - (p & 31));
        if (idx == 7) exc[ne++] = (uint8_t)(fw[i >> 2] >> (8 * (i & 3)));  // the value's FP8 byte (little-endian words)
    }
    uint8_t *ix = blk + 64 + 12 * c;
    GD_ST32(ix, iw[0]), GD_ST32(ix + 4, iw[1]), GD_ST32(ix + 8, iw[2]);
    return ne;
}

// What the kernels need of one piece.
struct PieceDesc {
    const uint8_t *in;      // the coded piece (16-aligned, readable 64 B past its end)
    uint8_t *out;           // FP8: its 2 MiB
    uint8_t *codes;         // 7-bit: the matrix's arrays (codes, base, rowoff, exc)
    uint8_t *base_out;
    uint32_t *rowoff;
    uint8_t *exc;
    const uint8_t *base_in;   // S = 4: the matrix's row bases
    const uint32_t *esc_in;   // S = 4: this piece's 128 streams' first escape (matrix-relative)
    uint32_t v0;              // the piece's first value in its matrix
    uint32_t lgk, rows;       // log2 of the row length; the matrix's rows
    uint32_t table;           // its decode table among the launch's
    uint64_t release_ns;      // arrival, relative to the launch's time zero
};

// Where stream `sid` of a piece starts: its first byte, its raw plane's first byte, and (7-bit) its first escape and the
// sub-block's row bases (dense) or nothing (S = 4).
struct Loc {
    const uint8_t *q, *raw, *bsub;
    uint32_t esc;
};
template <int S>
GD_HD Loc locate(const PieceDesc &d, uint32_t sid) {
    constexpr uint32_t L = kSub / S;
    const uint32_t sb = sid / S, s = sid % S;
    const uint8_t *sub = d.in + ldu32(d.in + 16 + 4 * sb);
    Loc o;
    if (S == 4) {
        uint32_t ln[4], at = 0;
        for (int i = 0; i < 4; i++) ln[i] = ldu32(sub + 4 * i);
        for (uint32_t i = 0; i < s; i++) at += ln[i];
        const uint8_t *data = sub + 16;
        o.q = data + at, o.raw = data + ln[0] + ln[1] + ln[2] + ln[3] + s * L / 2, o.bsub = nullptr;
        o.esc = d.esc_in ? d.esc_in[sid] : 0;
    } else {
        const uint32_t nr = kSub >> d.lgk;
        const uint8_t *data = sub + 4 * S + 4 + nr;
        o.q = data + (s ? ldu16(sub + 2 * (s - 1)) : 0), o.raw = data + ldu16(sub + 2 * (S - 1)) + s * L / 2;
        o.bsub = sub + 4 * S + 4;
        o.esc = GD_LD32(sub + 2 * S) + ldu16(sub + 2 * S + 4 + 2 * s);
    }
    return o;
}

// One thread's work: streams (part * 32 + lane) * I + i, i < I, of piece d, interleaved by 32-value groups.
// OUT 0: FP8; 1: the 7-bit form; 2: a diagnostic (timing only, output not a decode): decode without reading the raw plane or
// storing, one word a stream (the groups' FP8 words xor-ed) at the stream's first output byte.
template <int S, int I, int RD, bool MULTI, int OUT>
GD_HD void thread_work(const PieceDesc &d, const uint32_t *gt, uint32_t part, uint32_t lane) {
    constexpr uint32_t L = kSub / S, G = L / 32;
    Rd<RD> rd[I];
    const uint8_t *raw[I];
    const uint8_t *bsub[I];
    uint32_t v[I], ne[I], cb[I], xo = 0;
    GD_UNROLL
    for (int i = 0; i < I; i++) {
        const uint32_t sid = (part * 32 + lane) * I + i;
        const Loc o = locate<S>(d, sid);
        rd_init(rd[i], o.q);
        raw[i] = o.raw, bsub[i] = o.bsub, ne[i] = o.esc, cb[i] = 0;
        v[i] = sid * L;  // its first value in the piece (sub-block sid / S, stream sid % S)
    }
    const uint32_t k = 1u << d.lgk;
    for (uint32_t g = 0; g < G; g++) {
        GD_UNROLL
        for (int i = 0; i < I; i++) {
            uint64_t e[2];
            uint32_t rw[4], fw[8];
            dec32<MULTI>(rd[i], gt, e);
            if (OUT == 2)
                rw[0] = rw[1] = rw[2] = rw[3] = 0;
            else
                ld16u(raw[i] + 16 * g, rw);
            fp8_words(e, rw, fw);
            const uint32_t pv = v[i] + 32 * g;
            if (OUT == 0) {
                GD_ST128(d.out + pv, fw);
                GD_ST128(d.out + pv + 16, fw + 4);
            } else if (OUT == 2) {
                for (int j = 0; j < 8; j++) xo ^= fw[j];
            } else {
                const uint32_t mv = d.v0 + pv, r = mv >> d.lgk, col = mv & (k - 1);
                if (col == 0 || g == 0) {
                    const uint32_t sr = (mv & (kSub - 1)) >> d.lgk;  // the row within the sub-block
                    cb[i] = S == 4 ? d.base_in[r] : bsub[i][sr];
                }
                if (col == 0) d.rowoff[r] = ne[i], d.base_out[r] = (uint8_t)cb[i];
                uint8_t *blk = d.codes + (size_t)r * (k / 128) * 112 + (col >> 7) * 112;
                ne[i] = p7_group(e, rw, fw, cb[i], blk, (int)((col >> 5) & 3), d.exc, ne[i]);
            }
        }
    }
    if (OUT == 1)
        for (int i = 0; i < I; i++)
            if (d.v0 + v[i] + L == (d.rows << d.lgk)) d.rowoff[d.rows] = ne[i];
    if (OUT == 2) GD_ST32(d.out + v[0], xo);
}

// ---- Second version (11-27): the loads leave the serial chain -------------------------------------------------------------
// Version 1 loads a stream's next 16 bytes when its queue runs dry and uses them at once, and loads a group's raw plane right
// before using it; a warp waits at the branch's join for any lane's load, so nearly every lookup waits on memory. Here every
// load is issued one chunk / one group before its use (registers double-buffered), on the read-only path:
//   p: version 1's 64-bit bit buffer and table use, plus the prefetches;
//   q (LEAN): the prefetches plus a shorter lookup: a 32-bit window by a funnel shift of two words, the whole lookup's code bits
//      read from bits 26..29 of the table entry (gt_aug, filled when the table is copied to shared memory), the symbols put into
//      a 128-bit accumulator from the top without branches (after exactly 32 symbols it holds values 0..31 in order), and the
//      last 1..2 lookups of a group clamped as in version 1. The 7-bit form's indices are computed four values a word (p7_group_v).
// Same input formats and outputs as version 1, byte for byte.

GD_HD uint32_t fsr(uint32_t lo, uint32_t hi, uint32_t s) {  // the low word of (hi:lo) >> s, s < 32
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, s);
#else
    return (uint32_t)((((uint64_t)hi << 32) | lo) >> s);
#endif
}
GD_HD int ctz32(uint32_t x) {  // x != 0
#if defined(__CUDA_ARCH__)
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}

// A GT entry with the whole lookup's code bits (cum of its ns symbols) in bits 26..29.
GD_HD uint32_t gt_aug(uint32_t x) {
    const uint32_t ns = (x >> 12) & 3;
    return (x & 0x03ffffffu) | ((x >> (10 + 4 * ns)) & 15) << 26;
}

// p's reader: version 1's R16 queue (q0, q1, qn) plus the next 16 bytes n[4], loaded when the queue is refilled from them.
struct RdP {
    uint64_t b, q0, q1;
    uint32_t c, qn, n[4];
    const uint8_t *p;  // the next 16-byte chunk to load into n
};
GD_HD void rdp_next(RdP &r) {
    GD_LDN128(r.p, r.n);
    r.p += 16;
}
GD_HD void rdp_pop(RdP &r) { r.q0 = (r.q0 >> 32) | (r.q1 << 32), r.q1 >>= 32, r.qn--; }
GD_HD void rdp_refill(RdP &r) {  // r.c <= 31
    if (!r.qn) {
        r.q0 = r.n[0] | (uint64_t)r.n[1] << 32, r.q1 = r.n[2] | (uint64_t)r.n[3] << 32, r.qn = 4;
        rdp_next(r);
    }
    r.b |= (r.q0 & 0xffffffffu) << r.c, r.c += 32;
    rdp_pop(r);
}
GD_HD void rdp_init(RdP &r, const uint8_t *start) {
    const uintptr_t a = (uintptr_t)start;
    r.p = (const uint8_t *)(a & ~(uintptr_t)15);
    uint32_t w[4];
    GD_LDN128(r.p, w);
    r.p += 16;
    r.q0 = w[0] | (uint64_t)w[1] << 32, r.q1 = w[2] | (uint64_t)w[3] << 32, r.qn = 4;
    for (uint32_t k = (uint32_t)(a & 15) >> 2; k; k--) rdp_pop(r);
    rdp_next(r);
    r.b = 0, r.c = 0;
    rdp_refill(r);
    const uint32_t sb = (uint32_t)(a & 3) * 8;
    r.b >>= sb, r.c -= sb;
}
template <bool MULTI>
GD_HD void dec32p(RdP &r, const uint32_t *gt, uint64_t *e) {  // dec32 with RdP
    uint64_t lo = 0, hi = 0;
    uint32_t got = 0;
    while (got < 32) {
        if (r.c < kMaxLen) rdp_refill(r);
        const uint32_t x = gt[r.b & ((1u << kMaxLen) - 1)];
        uint32_t ns = MULTI ? (x >> 12) & 3 : 1;
        if (ns > 32 - got) ns = 32 - got;
        const uint32_t nb = (x >> (10 + 4 * ns)) & 15, sy = x & ((1u << (4 * ns)) - 1);
        if (got < 16) {
            lo |= (uint64_t)sy << (4 * got);
            if (got + ns > 16) hi |= (uint64_t)sy >> (64 - 4 * got);
        } else {
            hi |= (uint64_t)sy << (4 * (got - 16));
        }
        r.b >>= nb, r.c -= nb, got += ns;
    }
    e[0] = lo, e[1] = hi;
}

// q's reader: the window words w0, w1 (bits pos.. of w0 first), the current chunk's remaining words (q0, q1, qn) and the
// next chunk n[4].
struct RdQ {
    uint64_t q0, q1;
    uint32_t w0, w1, pos, qn, n[4];
    const uint8_t *p;
};
GD_HD uint32_t rdq_word(RdQ &r) {
    if (!r.qn) {
        r.q0 = r.n[0] | (uint64_t)r.n[1] << 32, r.q1 = r.n[2] | (uint64_t)r.n[3] << 32, r.qn = 4;
        GD_LDN128(r.p, r.n);
        r.p += 16;
    }
    const uint32_t w = (uint32_t)r.q0;
    r.q0 = (r.q0 >> 32) | (r.q1 << 32), r.q1 >>= 32, r.qn--;
    return w;
}
GD_HD void rdq_init(RdQ &r, const uint8_t *start) {
    const uintptr_t a = (uintptr_t)start;
    r.p = (const uint8_t *)(a & ~(uintptr_t)15);
    uint32_t w[4];
    GD_LDN128(r.p, w);
    GD_LDN128(r.p + 16, r.n);
    r.p += 32;
    r.q0 = w[0] | (uint64_t)w[1] << 32, r.q1 = w[2] | (uint64_t)w[3] << 32, r.qn = 4;
    for (uint32_t k = (uint32_t)(a & 15) >> 2; k; k--) r.q0 = (r.q0 >> 32) | (r.q1 << 32), r.q1 >>= 32, r.qn--;
    r.w0 = rdq_word(r), r.w1 = rdq_word(r), r.pos = (uint32_t)(a & 3) * 8;
}
GD_HD void rdq_skip(RdQ &r, uint32_t nb) {  // nb <= 11
    r.pos += nb;
    if (r.pos >= 32) r.pos -= 32, r.w0 = r.w1, r.w1 = rdq_word(r);
}
// 32 symbols from r with an augmented table: values 0..15 in e[0], 16..31 in e[1] (as dec32).
GD_HD void dec32q(RdQ &r, const uint32_t *gt, uint64_t *e) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, got = 0;
    while (got < 30) {  // a whole lookup (at most 3 symbols) cannot pass 32
        const uint32_t x = gt[fsr(r.w0, r.w1, r.pos) & ((1u << kMaxLen) - 1)];
        const uint32_t s = 4 * ((x >> 12) & 3);
        a0 = fsr(a0, a1, s), a1 = fsr(a1, a2, s), a2 = fsr(a2, a3, s), a3 = fsr(a3, x, s);
        rdq_skip(r, x >> 26);
        got += s >> 2;
    }
    while (got < 32) {  // the group's last symbols: only as many as are left
        const uint32_t x = gt[fsr(r.w0, r.w1, r.pos) & ((1u << kMaxLen) - 1)];
        uint32_t ns = (x >> 12) & 3;
        if (ns > 32 - got) ns = 32 - got;
        const uint32_t s = 4 * ns;
        a0 = fsr(a0, a1, s), a1 = fsr(a1, a2, s), a2 = fsr(a2, a3, s), a3 = fsr(a3, x, s);
        rdq_skip(r, (x >> (10 + s)) & 15);
        got += ns;
    }
    e[0] = a0 | (uint64_t)a1 << 32, e[1] = a2 | (uint64_t)a3 << 32;
}

// p7_group with the indices four values a word: exponent byte e, D = (e | 0x80) - base (no borrow: base <= 9) & 0x7f is
// e - base when e >= base and >= 0x77 otherwise; an escape is D >= 7, i.e. bit 7 of D + 0x79; index = (D | 7 on escapes) & 7.
GD_HD uint32_t p7_group_v(const uint32_t *rw, const uint32_t *fw, uint32_t base, uint8_t *blk, int c, uint8_t *exc, uint32_t ne) {
    uint32_t nib[4];
    for (int h = 0; h < 2; h++)
        for (int m = 0; m < 2; m++) {
            uint32_t v2[2];
            for (int u = 0; u < 2; u++) {
                const uint32_t x = (h ? rw[2 * m + u] >> 4 : rw[2 * m + u]) & 0x0f0f0f0fu;
                const uint32_t y = (x | (x >> 4)) & 0x00ff00ffu;
                v2[u] = (y & 0xff) | ((y >> 8) & 0xff00);
            }
            nib[2 * h + m] = v2[0] | v2[1] << 16;
        }
    GD_ST128(blk + 16 * c, nib);
    const uint32_t B = base * 0x01010101u;
    uint32_t ck[8], em[8];
    GD_UNROLL
    for (int j = 0; j < 8; j++) {  // fw[j]: values 4j .. 4j + 3
        const uint32_t D = ((((fw[j] >> 3) & 0x0f0f0f0fu) | 0x80808080u) - B) & 0x7f7f7f7fu, m = (D + 0x79797979u) & 0x80808080u;
        uint32_t x = (D | ((m >> 7) * 7u)) & 0x07070707u;
        x = (x | (x >> 5)) & 0x003f003fu;
        ck[j] = (x | (x >> 10)) & 0xfffu, em[j] = m;
    }
    uint8_t *ix = blk + 64 + 12 * c;  // value i's index at bit 3i of the 96-bit word: chunk j at bit 12j
    GD_ST32(ix, ck[0] | ck[1] << 12 | ck[2] << 24);
    GD_ST32(ix + 4, ck[2] >> 8 | ck[3] << 4 | ck[4] << 16 | ck[5] << 28);
    GD_ST32(ix + 8, ck[5] >> 4 | ck[6] << 8 | ck[7] << 20);
    for (int j = 0; j < 8; j++)
        for (uint32_t m = em[j]; m; m &= m - 1) exc[ne++] = (uint8_t)(fw[j] >> (8 * (ctz32(m) >> 3)));
    return ne;
}

// One thread, one stream (sid = part * 32 + lane), loads ahead. LEAN: q, else p. OUT as thread_work (2: diagnostic).
template <int S, bool LEAN, int OUT>
GD_HD void thread_work2(const PieceDesc &d, const uint32_t *gt, uint32_t part, uint32_t lane) {
    constexpr uint32_t L = kSub / S, G = L / 32;
    const uint32_t sid = part * 32 + lane, v = sid * L, k = 1u << d.lgk;
    const Loc o = locate<S>(d, sid);
    RdP rp;
    RdQ rq;
    if (LEAN)
        rdq_init(rq, o.q);
    else
        rdp_init(rp, o.q);
    const uintptr_t ra = (uintptr_t)o.raw;
    const uint8_t *rq_at = (const uint8_t *)(ra & ~(uintptr_t)3);
    const uint32_t rsh = (uint32_t)(ra & 3) * 8;
    uint32_t rn[5] = {0, 0, 0, 0, 0}, ne = o.esc, cb = 0, xo = 0;
    if (OUT != 2)
        for (int j = 0; j < 5; j++) rn[j] = GD_LDN32(rq_at + 4 * j);  // group 0's raw words
    for (uint32_t g = 0; g < G; g++) {
        uint32_t rw[4], fw[8];
        for (int j = 0; j < 4; j++) rw[j] = fsr(rn[j], rn[j + 1], rsh);
        if (OUT != 2) {
            rq_at += 16;  // the next group's (past the plane's end on the last group: inside the piece's slack, unused)
            for (int j = 0; j < 5; j++) rn[j] = GD_LDN32(rq_at + 4 * j);
        }
        uint64_t e[2];
        if (LEAN)
            dec32q(rq, gt, e);
        else
            dec32p<true>(rp, gt, e);
        fp8_words(e, rw, fw);
        const uint32_t pv = v + 32 * g;
        if (OUT == 0) {
            GD_ST128(d.out + pv, fw);
            GD_ST128(d.out + pv + 16, fw + 4);
        } else if (OUT == 2) {
            for (int j = 0; j < 8; j++) xo ^= fw[j];
        } else {
            const uint32_t mv = d.v0 + pv, r = mv >> d.lgk, col = mv & (k - 1);
            if (col == 0 || g == 0) cb = S == 4 ? d.base_in[r] : o.bsub[(mv & (kSub - 1)) >> d.lgk];
            if (col == 0) d.rowoff[r] = ne, d.base_out[r] = (uint8_t)cb;
            uint8_t *blk = d.codes + (size_t)r * (k / 128) * 112 + (col >> 7) * 112;
            ne = LEAN ? p7_group_v(rw, fw, cb, blk, (int)((col >> 5) & 3), d.exc, ne) : p7_group(e, rw, fw, cb, blk, (int)((col >> 5) & 3), d.exc, ne);
        }
    }
    if (OUT == 1 && d.v0 + v + L == (d.rows << d.lgk)) d.rowoff[d.rows] = ne;
    if (OUT == 2) GD_ST32(d.out + v, xo);
}

// ---- Third version (11-27): the X layout, a warp's 32 streams interleaved by 32-value groups ------------------------------
// The third run showed the whole-GPU rate is held by the raw plane's loads and the output's stores, one stream's stretch a lane
// (a store instruction's 32 addresses one stream's output apart). X keeps the dense-cursor header and the raw plane as they are
// and changes only which values a stream codes: in a sub-block, stream s = 32 c + l codes groups c 32 G + 32 g + l, g < G
// (G = L / 32 groups a stream), so at each step the warp's 32 lanes decode 32 consecutive groups: their raw plane loads are 512
// consecutive bytes and their output stores 1 KiB (7-bit: 8 consecutive 112-byte blocks). Header (magic kMagicX | S, S >= 64):
//   u16 end[S], u32 esc0, u16 epre[S] (escapes in the sub-block before stream s's first group), u8 base[nr], data: the streams,
//   then zero bytes up to a 16-byte boundary (from the piece's start), then the raw plane (32 KiB).
// A step's escapes: each lane counts its group's, the warp adds them up in lane order (the caller: shuffles on the GPU, a loop on
// the host), the lane writes from esc0 + epre[32 c] + the earlier steps' and lanes' escapes.
// Sparse streams (S = 4 / 16, fourth version): the same lane order over a span of 32 streams x L values = W = 32 / S sub-blocks
// (the warp's task `part` = span part): a span starts at off[part W] with u16 len[32] (each stream's bytes), then the streams, zero
// bytes to a 16-byte boundary, the span's raw plane; no 7-bit side data inside (as S = 4: row bases and escapes beside the piece).
constexpr uint32_t kMagicX = 0x47580000u;  // "GX" << 16 | S

struct XLane {
    RdQ r;
    const uint8_t *rawp, *bsub;  // the lane's next group's raw plane bytes; the sub-block's row bases
    uint32_t pv, ne0, rn[4];     // the lane's current group's first value in the piece; the warp's first escape; its raw words
};
template <int S>
GD_HD void x_init(XLane &x, const PieceDesc &d, uint32_t part, uint32_t lane) {
    if constexpr (S < 32) {  // sparse streams: the warp's span, sub-blocks part W .. (gdec_host.h encode_xs)
        constexpr uint32_t W = 32 / S, L = kSub / S;
        const uint8_t *sp = d.in + ldu32(d.in + 16 + 4 * (part * W)), *data = sp + 64;
        uint32_t at = 0, tot = 0;
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t n = ldu16(sp + 2 * i);
            at += i < lane ? n : 0, tot += n;
        }
        rdq_init(x.r, data + at);
        const uint8_t *raw = d.in + (((uint32_t)(data - d.in) + tot + 15) & ~15u);
        x.rawp = raw + 16 * lane, x.bsub = nullptr, x.pv = part * 32 * L + 32 * lane;
        x.ne0 = d.esc_in ? d.esc_in[part * 128 / S] : 0;  // the escapes before the span: esc_in holds them every 16 Ki values
        GD_LDN128(x.rawp, x.rn);
        return;
    }
    constexpr uint32_t G = kSub / S / 32;
    const uint32_t sid = part * 32 + lane, sb = sid / S, s = sid % S, c = s / 32, nr = kSub >> d.lgk;
    const uint8_t *sub = d.in + ldu32(d.in + 16 + 4 * sb), *data = sub + 4 * S + 4 + nr;
    rdq_init(x.r, data + (s ? ldu16(sub + 2 * (s - 1)) : 0));
    const uint8_t *raw = d.in + (((uint32_t)(data - d.in) + ldu16(sub + 2 * (S - 1)) + 15) & ~15u);
    const uint32_t gi = c * 32 * G + lane;
    x.rawp = raw + 16 * gi, x.bsub = sub + 4 * S + 4, x.pv = sb * kSub + 32 * gi;
    x.ne0 = GD_LD32(sub + 2 * S) + ldu16(sub + 2 * S + 4 + 2 * (32 * c));
    GD_LDN128(x.rawp, x.rn);
}
// The escapes of one 32-value group (its FP8 words) under row base `base` (p7_group_v's rule).
GD_HD uint32_t p7_nesc(const uint32_t *fw, uint32_t base) {
    const uint32_t B = base * 0x01010101u;
    uint32_t n = 0;
    for (int j = 0; j < 8; j++) {
        const uint32_t D = ((((fw[j] >> 3) & 0x0f0f0f0fu) | 0x80808080u) - B) & 0x7f7f7f7fu, m = (D + 0x79797979u) & 0x80808080u;
        uint32_t c = m >> 7;  // one bit a byte
        c = (c + (c >> 8)) & 0x00ff00ffu;
        n += (c + (c >> 16)) & 0xffu;
    }
    return n;
}
// Step g, first half: decode the lane's group (FP8 words fw, raw words rw), prefetch its next group's raw plane; 7-bit: the row
// base (cb) and the group's escapes (returned).
template <int S, int OUT>
GD_HD uint32_t x_dec(XLane &x, const PieceDesc &d, const uint32_t *gt, uint32_t g, uint32_t *rw, uint32_t *fw, uint32_t &cb) {
    constexpr uint32_t G = kSub / S / 32;
    for (int j = 0; j < 4; j++) rw[j] = x.rn[j];
    x.rawp += 512;
    if (g + 1 < G) GD_LDN128(x.rawp, x.rn);
    uint64_t e[2];
    dec32q(x.r, gt, e);
    fp8_words(e, rw, fw);
    if (OUT != 1) return 0;
    cb = S < 32 ? d.base_in[(d.v0 + x.pv) >> d.lgk] : x.bsub[(x.pv & (kSub - 1)) >> d.lgk];
    return p7_nesc(fw, cb);
}
// Step g, second half: store the group; ne = the escapes before it (7-bit), n = its own.
template <int OUT>
GD_HD void x_put(XLane &x, const PieceDesc &d, const uint32_t *rw, const uint32_t *fw, uint32_t cb, uint32_t ne, uint32_t n) {
    if (OUT == 0) {
        GD_ST128(d.out + x.pv, fw);
        GD_ST128(d.out + x.pv + 16, fw + 4);
    } else {
        const uint32_t k = 1u << d.lgk, mv = d.v0 + x.pv, r = mv >> d.lgk, col = mv & (k - 1);
        if (col == 0) d.rowoff[r] = ne, d.base_out[r] = (uint8_t)cb;
        uint8_t *blk = d.codes + (size_t)r * (k / 128) * 112 + (col >> 7) * 112;
        p7_group_v(rw, fw, cb, blk, (int)((col >> 5) & 3), d.exc, ne);
        if (mv + 32 == (d.rows << d.lgk)) d.rowoff[d.rows] = ne + n;
    }
    x.pv += 1024;
}

// ---- Fourth version (11-27): whole-sector stores, the 7-bit form from the exponents ---------------------------------------
// FP8: a step's 32 groups are 1 KiB; lane l < 16 sends its group's second 16 B to lane l + 16 and gets that lane's first 16 B
// (a shuffle on the GPU), so that each of the two store instructions writes 512 consecutive bytes (whole 32-byte sectors):
// first lanes 0..15 their own first halves and lanes 16..31 group l - 16's second halves, then lanes 0..15 group l + 16's
// first halves and lanes 16..31 their own second halves. x4_send: what the lane sends; x4_store: both stores and the step.
GD_HD void x4_send(uint32_t lane, const uint32_t *fw, uint32_t *s) {
    for (int j = 0; j < 4; j++) s[j] = lane < 16 ? fw[4 + j] : fw[j];
}
GD_HD void x4_store(XLane &x, const PieceDesc &d, uint32_t lane, const uint32_t *fw, const uint32_t *r) {
    const bool lo = lane < 16;
    uint32_t v1[4], v2[4];
    for (int j = 0; j < 4; j++) v1[j] = lo ? fw[j] : r[j], v2[j] = lo ? r[j] : fw[4 + j];
    uint8_t *a1 = d.out + (x.pv - 32 * lane) + 32 * (lane & 15) + (lo ? 0 : 16);
    GD_ST128(a1, v1);
    GD_ST128(a1 + 512, v2);
    x.pv += 1024;
}
// 7-bit (lean): the row base comes one step ahead (cbn, loaded with the raw plane's prefetch); the 3-bit indices (iw, 96 bits) and
// the escape masks (em, bit 7 of byte b of em[j] = value 4 j + b escapes) are computed once, from the 4-bit exponents (bytes by
// spread4, as fp8_words's) without FP8 bytes; an escape's FP8 byte is built when it is stored. Same output as p7_group_v.
template <int S>
GD_HD uint32_t x4_base(const XLane &x, const PieceDesc &d, uint32_t pv) {
    return S < 32 ? d.base_in[(d.v0 + pv) >> d.lgk] : x.bsub[(pv & (kSub - 1)) >> d.lgk];
}
template <int S>
GD_HD uint32_t x4_dec7(XLane &x, const PieceDesc &d, const uint32_t *gt, uint32_t g, uint32_t &cbn, uint32_t *rw, uint64_t *e, uint32_t *iw,
                       uint32_t *em, uint32_t &cb) {
    constexpr uint32_t G = kSub / S / 32;
    for (int j = 0; j < 4; j++) rw[j] = x.rn[j];
    cb = cbn;
    x.rawp += 512;
    if (g + 1 < G) {
        GD_LDN128(x.rawp, x.rn);
        cbn = x4_base<S>(x, d, x.pv + 1024);
    }
    dec32q(x.r, gt, e);
    const uint32_t B = cb * 0x01010101u;
    uint32_t ck[8], n = 0;
    GD_UNROLL
    for (int j = 0; j < 8; j++) {
        const uint32_t ex = spread4((uint32_t)(e[j >> 2] >> (16 * (j & 3))) & 0xffff);
        const uint32_t D = ((ex | 0x80808080u) - B) & 0x7f7f7f7fu, m = (D + 0x79797979u) & 0x80808080u;
        uint32_t y = (D | ((m >> 7) * 7u)) & 0x07070707u;
        y = (y | (y >> 5)) & 0x003f003fu;
        ck[j] = (y | (y >> 10)) & 0xfffu, em[j] = m;
        uint32_t c = m >> 7;
        c = (c + (c >> 8)) & 0x00ff00ffu;
        n += (c + (c >> 16)) & 0xffu;
    }
    iw[0] = ck[0] | ck[1] << 12 | ck[2] << 24;
    iw[1] = ck[2] >> 8 | ck[3] << 4 | ck[4] << 16 | ck[5] << 28;
    iw[2] = ck[5] >> 4 | ck[6] << 8 | ck[7] << 20;
    return n;
}
// The lean 7-bit store: nibbles, indices, escapes (from exc + ne), the row's base / first escape on its first group.
GD_HD void x4_put7(XLane &x, const PieceDesc &d, const uint32_t *rw, const uint64_t *e, const uint32_t *iw, const uint32_t *em, uint32_t cb, uint32_t ne,
                   uint32_t n) {
    const uint32_t k = 1u << d.lgk, mv = d.v0 + x.pv, r = mv >> d.lgk, col = mv & (k - 1);
    if (col == 0) d.rowoff[r] = ne, d.base_out[r] = (uint8_t)cb;
    uint8_t *blk = d.codes + (size_t)r * (k / 128) * 112 + (col >> 7) * 112;
    const int c = (int)((col >> 5) & 3);
    uint32_t nib[4];
    for (int h = 0; h < 2; h++)
        for (int m = 0; m < 2; m++) {
            uint32_t v2[2];
            for (int u = 0; u < 2; u++) {
                const uint32_t q = (h ? rw[2 * m + u] >> 4 : rw[2 * m + u]) & 0x0f0f0f0fu;
                const uint32_t y = (q | (q >> 4)) & 0x00ff00ffu;
                v2[u] = (y & 0xff) | ((y >> 8) & 0xff00);
            }
            nib[2 * h + m] = v2[0] | v2[1] << 16;
        }
    GD_ST128(blk + 16 * c, nib);
    uint8_t *ix = blk + 64 + 12 * c;
    GD_ST32(ix, iw[0]), GD_ST32(ix + 4, iw[1]), GD_ST32(ix + 8, iw[2]);
    uint32_t o = ne;
    for (int j = 0; j < 8; j++)
        for (uint32_t m = em[j]; m; m &= m - 1) {
            const uint32_t i = 4 * j + (ctz32(m) >> 3), q = i & 15;
            const uint32_t nb = ((rw[q >> 2] >> (8 * (q & 3) + (i >= 16 ? 4 : 0))) & 15), ex = (uint32_t)(e[i >> 4] >> (4 * (i & 15))) & 15;
            d.exc[o++] = (uint8_t)((nb & 8) << 4 | ex << 3 | (nb & 7));
        }
    if (mv + 32 == (d.rows << d.lgk)) d.rowoff[d.rows] = ne + n;
    x.pv += 1024;
}

}  // namespace gd
