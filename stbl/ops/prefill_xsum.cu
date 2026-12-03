// STBL_PF_XSUM (default 0: off): the layer-wise prefill's routed-expert GEMMs of MXFP4 weights on the tensor cores, every
// output bit for bit what the tree GEMM (prefill_tree.cu, k_pf_tree2) gives. A compile unit of its own (linked last, Makefile
// KERNEL_LAST): its kernels, the switch and its state, so that no other unit's code or layout changes; the recipe calls the
// C entry points below (kernels.h).
//
// Why it is exact. A block of 32 inputs x_i (FP8-quantized: E4M3 values times a power of two) and E2M1 weights f_i. With
// t = 2^(floor(log2 max|x|) - 17), X_i = x_i / t is an integer, |X_i| < 2^18, and W_i = 2 f_i is an integer, |W_i| <= 12;
// let 2^v be the largest power of two dividing every X_i. Each product x_i f_i is an integer multiple of U = 2^v t / 2, and
// so is every node of the tree (its first level fma(x_i, f_i, x_{i+16} f_{i+16}), then the pairwise sums), with magnitude
// at most sum |x_i f_i| <= B U, B = 12 sum |X_i| / 2^v. When B <= 2^24 every node is n U with |n| <= 2^24, which binary32
// holds exactly (U is far above 2^-149), so every rounding of the tree is exact and the tree gives S t / 2, S = sum X_i W_i.
// The tensor cores give S exactly (three s8 MMAs, one per 8-bit limb of X, in int32: |S| < 2^31); S = n' 2^v with
// |n'| <= B, so i2f(S) is exact and i2f(S) * (t / 2) is the tree's value; times the block's E8M0 scale and added in block
// order, as the tree does. B depends on the inputs only: the quantization flags a (position, block) with B > 2^24, an
// input that is not finite, or a block it cannot write as integers, and for those the GEMM takes the tree's own arithmetic
// for the block (tree_block: k_pf_tree2's FMT 2 instruction for instruction), computed for a stage of the tile up front
// (the stage's flagged blocks' inputs come into shared memory with the rest of the stage; the CTA computes their values for
// the tile's rows, then the block-order sums take them where the block's value goes), so the tensor-core loop never runs a
// tree itself. A scale that is not finite needs nothing apart: the exact value times it is the tree's value times it (equal
// finite values, or zero of either sign: times inf the same default NaN, times a finite scale a zero that the sum, which
// starts at +0 and is never -0, absorbs). A stage with more than kFix flagged blocks redoes its tile on the first
// version's path (tree_block in the loop). So the outputs are the tree GEMM's whatever the inputs.
// STBL_PF_XSUM=1: on. =2 (check): the tree GEMMs run as before and give the outputs; the new path runs beside them into
// scratch and every value is compared (the inputs' quantization, gate / up, the SwiGLU's quantization, down), the counts in
// the line printed at the end of each pass.
// A launch whose widest expert item has at most kNarrow positions (a quarter of the GEMM's column tile) goes to the tree GEMM
// whole, =1 and =2 alike (=2 then compares only the launches =1 gives the new path): there both GEMMs read each weight tile
// once, and the tile's other columns would be copies of the last one. Either way a launch takes one of the two paths, whose
// outputs are the same bit for bit. DeepSeek-V4.1-Flash's recipe sets STBL_PF_XSUM=1 when it is not set (stbl_pf_ds_defaults).
#include "ops/common.cuh"

#include <stdio.h>

#include <algorithm>

namespace {

struct PfMat {  // the layout of PfMat (ops/prefill_tree.cu)
    const uint8_t *w, *s;
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};

// The switch's state (this compile unit only). Buffers in the prefill's borrowed device memory (stbl_pf_xsum_bufs).
struct XsState {
    int mode = -1;
    int8_t *in_l = nullptr, *mid_l = nullptr;  // limbs: [N][3][dim] (the routed experts' input, by position), [pairs][3][inter]
    float *in_t = nullptr, *mid_t = nullptr;   // t / 2 per block (negative: the block goes to the tree)
    unsigned long long *cnt = nullptr;         // [0] input blocks flagged, [1] mid blocks flagged, [2] xq differ, [3] gate / up, [4] mid, [5] down;
                                               // [8..10] gate / up, [11..13] down: stages with flagged blocks, those blocks, tiles redone (XsArgs::st)
    float *xq_s = nullptr, *gu_s = nullptr, *mid_s = nullptr;  // =2: scratch
    uint16_t *eo_s = nullptr;
    const void *g = nullptr, *u = nullptr;     // =2: the prefill's gate / up outputs, redirected to gu_s
    size_t gu_bytes = 0;
    int N = 0, S = 0, pairs = 0, dim = 0, inter = 0;
    long long in_blocks = 0, mid_blocks = 0, items = 0, npairs = 0, passes = 0;
    long long hist[2049] = {};  // expert items by their positions (pairs)
    bool warned = false;
    int order = 0;  // the GEMM's grid: 0 row tiles fastest, 1 column tiles fastest (STBL_PF_XSUM_ORDER; stbl_pf_xsum_order)
    long long launches[2] = {}, narrow[2] = {};  // gate / up, down: GEMM launches of the pass, those given to the tree GEMM by kNarrow
} g_xs;

__device__ __forceinline__ bool finite32(float x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; }

// ---------------------------------------------------------------- the inputs' quantization (k_act_quant_fp8) with the limbs
// One warp per block of 32, lane i value i: q = the FP8 quantization of v exactly as k_act_quant_fp8 (act_quant.cu) writes it,
// then X = q / t, its three limbs, and the flag (B > 2^24, a value not finite, or q not t's integer multiple).
__global__ void k_xs_quant(float *dst, const float *src, int nblocks, int k, int8_t *L, float *th, unsigned long long *flagged) {
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float v = src[(size_t)b * 32 + lane];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const float q = bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
    dst[(size_t)b * 32 + lane] = q;
    const float m = warp_max(fabsf(q));
    const int eb = (int)((__float_as_uint(m) >> 23) & 0xffu);
    bool ok = finite32(q) && finite32(m);
    int X = 0;
    float t = 0.f;
    if (ok && m != 0.f) {
        ok = eb >= 19;
        const float u = __fmul_rn(q, __uint_as_float((uint32_t)max(271 - eb, 1) << 23));  // q 2^(144 - eb): exact
        X = __float2int_rn(u);
        ok = ok && __int2float_rn(X) == u && X < 262144 && X > -262144;
        t = __uint_as_float((uint32_t)max(eb - 18, 1) << 23);  // 2^(eb - 145) = t / 2
    }
    if (!ok) X = 0;
    int tz = X ? __ffs(X) - 1 : 32, sum = X < 0 ? -X : X;
    for (int o = 16; o > 0; o >>= 1) {
        tz = min(tz, __shfl_xor_sync(0xffffffffu, tz, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const bool all_ok = __all_sync(0xffffffffu, ok);
    const bool flag = !all_ok || 12LL * sum > (1LL << (24 + tz));
    if (flag) X = 0;
    const int l0 = (int)(int8_t)(uint8_t)(X & 0xff), r1 = (X - l0) / 256, l1 = (int)(int8_t)(uint8_t)(r1 & 0xff), l2 = (r1 - l1) / 256;
    const int nb = k / 32, row = b / nb, kb = b % nb;
    int8_t *Lr = L + (size_t)row * 3 * k + (size_t)kb * 32 + lane;
    Lr[0] = (int8_t)l0, Lr[k] = (int8_t)l1, Lr[2 * k] = (int8_t)l2;
    if (lane == 0) {
        th[(size_t)row * nb + kb] = flag ? -1.f : t;
        if (flag) atomicAdd(flagged, 1ull);
    }
}

// ---------------------------------------------------------------- the GEMM
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    const uint64_t t = (uint64_t)b << 32 | a;
    uint32_t out = 0;
    for (int i = 0; i < 4; i++) {
        const uint32_t c = (sel >> (4 * i)) & 0xfu;
        uint32_t byte = (uint32_t)(t >> (8 * (c & 7u))) & 0xffu;
        if (c & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
        out |= byte << (8 * i);
    }
    return out;
#endif
}
// 4 E2M1 codes (the low 16 bits; code j in bits 4j..4j+3) -> 4 int8 of 2 x the value: the magnitudes {0,1,2,3,4,6,8,12} by
// the low 3 bits from a table, their negatives likewise, a byte mask from each code's sign bit (prmt's sign mode) picks.
__device__ __forceinline__ uint32_t dec4(uint32_t h) {
    const uint32_t sel = h & 0x7777u, m = prmt(h, h << 4, 0x9D8Cu);
    return (prmt(0x03020100u, 0x0C080604u, sel) & ~m) | (prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel) & m);
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
#elif defined(ES_EMU)
    const int z[4] = {0, 0, 0, 0};
    es_emu_mma(d, a, b, z);
#else
    for (int i = 0; i < 4; i++) d[i] = (int)(a[i] ^ b[i & 1]);
#endif
}
__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint4 *)dst = *(const uint4 *)src;
#endif
}
__device__ __forceinline__ void cp4(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint32_t *)dst = *(const uint32_t *)src;
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

// The tree GEMM's arithmetic for one block of one row and one column (k_pf_tree2, FMT 2): codes (16 bytes), the input's 32
// values, the block's scale; tab: the E2M1 values (kFp4, or its copy in shared memory: the same values).
__device__ __noinline__ float tree_block(const uint8_t *codes, const float *x, float sc, const float *tab) {
    float wf[32], p[16];
#pragma unroll
    for (int q = 0; q < 16; q++) {
        const uint32_t b = codes[q];
        wf[2 * q] = tab[b & 15], wf[2 * q + 1] = tab[b >> 4];
    }
#pragma unroll
    for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(x[i], wf[i], __fmul_rn(x[i + 16], wf[i + 16]));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
    return __fmul_rn(p[0], sc);
}

// Where a GEMM writes (=2 sends the new path's outputs to scratch): 0 M.y; 1 M.y moved from [b0, b0 + span) to a0 (or b1 to
// a1), the same rows; 2 row r of a2 (r: the column's input row; yi not used).
struct XsOut {
    int mode;
    const char *b0, *b1;
    char *a0, *a1, *a2;
    size_t span;
};

constexpr int kBM = 128, kBN = 64, kKB = 4;
constexpr int kWP = 64 + 16, kLP = 128 + 16;
constexpr int kFix = 8;  // a stage's flagged (column, block)s whose tree values the CTA computes up front (more: the tile is redone, INL)
constexpr int kNarrow = kBN / 4;  // a launch whose widest item has at most this many positions: the tree GEMM (file head)
// A stage (two in flight): codes, scales, limbs, t / 2 [column][block], the flagged blocks' inputs [kFix][32], each (column, block)'s
// slot, each slot's block, the slots taken. Then, once: the stage's tree values [kFix][kBM], the E2M1 table.
constexpr int kOffS = kBM * kWP, kOffL = kOffS + kBM * 4, kOffT = kOffL + kBN * 3 * kLP, kOffX = kOffT + kBN * 16, kOffI = kOffX + kFix * 128,
              kOffK = kOffI + kBN * kKB, kOffC = kOffK + 16, kStage = kOffC + 16;
constexpr int kOffF = 2 * kStage, kOffP = kOffF + kFix * kBM * 4, kSmem = kOffP + 64;

struct XsArgs {
    const PfMat *mats;
    int rows, k, ldx, ldy, order;
    const float *xbase, *th;
    const int8_t *L;
    unsigned long long *st;  // [0] stages with flagged blocks, [1] those blocks (per CTA), [2] tiles redone (gate / up; down: [3..5])
    XsOut out;
};

// A CTA's tile: rows r0 .. r0 + 127 of matrix z, columns c0 .. c0 + 63; 8 warps, each 32 x 32 (2 x 4 m16n8 tiles); per stage 4 blocks
// (K = 128) of weights, scales, limbs and t / 2 through shared memory, two stages in flight (cp.async). Per block: three MMAs (limbs), S in
// int32, then the block's value (file head); the values added in block order. Needs rows % 128 == 0, k % 128 == 0, 16-byte aligned codes,
// limbs and inputs, 4-byte aligned scales.
// INL = false (the tensor-core path): t / 2 of a stage comes into a register a stage before the stage is loaded, so the load knows the
//   flagged (column, block)s (t / 2 < 0): each takes a slot (kFix at most) and its 32 inputs come with the stage. Once the stage is in, the
//   CTA computes tree_block (codes, inputs and table from shared memory) of every slot for the tile's 128 rows; a flagged block's value is
//   that. A stage with more than kFix: returns false (nothing written; the caller redoes the tile with INL = true).
// INL = true (the first version's path): a flagged block, or a scale that is not finite, computes tree_block in the loop (inputs from
//   global memory).
template <bool OBF, bool INL>
__device__ __forceinline__ bool xs_tile(const XsArgs &a, int rt, int ct, int z) {
    extern __shared__ __align__(16) uint8_t sm[];
    const PfMat &M = a.mats[z];
    const int c0 = ct * kBN, r0 = rt * kBM, nblk = a.k / 32, nst = nblk / kKB;
    const size_t xoff = (size_t)(M.x - a.xbase) / (size_t)a.ldx;  // the matrix's first input row
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    auto in_row = [&](int c) { return (size_t)(M.xi ? M.xi[c] : c); };  // the column's row of x (from M.x)
    // INL = false: this thread's (column, block) of every stage (column e / 4, block e % 4) and its t / 2
    const int e = threadIdx.x, ecl = e >> 2, ekb = e & 3;
    const size_t erow = INL ? 0 : (xoff + in_row(min(c0 + ecl, M.n - 1))) * nblk + ekb;
    float *fx = (float *)(sm + kOffF);
    const float *fp4 = (const float *)(sm + kOffP);
    auto load = [&](int s, int buf, float tv) {
        const int kb0 = s * kKB;
        uint8_t *base = sm + buf * kStage;
        for (int i = threadIdx.x; i < kBM * 4; i += 256) {
            const int r = i >> 2, q = i & 3;
            cp16(base + r * kWP + q * 16, M.w + ((size_t)(r0 + r) * nblk + kb0) * 16 + q * 16);
        }
        for (int i = threadIdx.x; i < kBM; i += 256) cp4(base + kOffS + i * 4, M.s + (size_t)(r0 + i) * nblk + kb0);
        for (int i = threadIdx.x; i < kBN * 24; i += 256) {
            const int cl = i / 24, rem = i % 24, l = rem >> 3, q = rem & 7;
            const size_t row = xoff + in_row(min(c0 + cl, M.n - 1));
            cp16(base + kOffL + (cl * 3 + l) * kLP + q * 16, a.L + row * 3 * a.k + (size_t)l * a.k + (size_t)kb0 * 32 + q * 16);
        }
        if constexpr (INL) {
            for (int i = threadIdx.x; i < kBN; i += 256) {
                const size_t row = xoff + in_row(min(c0 + i, M.n - 1));
                cp16(base + kOffT + i * 16, a.th + row * nblk + kb0);
            }
        } else {
            if (c0 + ecl >= M.n) tv = 0.f;  // a column past the matrix's (a copy of its last, never written): no slot, the exact path
            ((float *)(base + kOffT))[e] = tv;  // column e / 4, block e % 4: the layout above
            if (tv < 0.f) {
                const int j = atomicAdd((int *)(base + kOffC), 1);
                if (j < kFix) {
                    base[kOffI + e] = (uint8_t)j, base[kOffK + j] = (uint8_t)ekb;
                    const float *x = M.x + in_row(min(c0 + ecl, M.n - 1)) * a.ldx + (size_t)(kb0 + ekb) * 32;
                    for (int q = 0; q < 8; q++) cp16(base + kOffX + j * 128 + q * 16, x + q * 4);
                }
            }
        }
        cp_commit();
    };
    float tn = 0.f;  // t / 2 of the stage after the one being loaded
    if constexpr (!INL) {
        if (threadIdx.x < 16) ((float *)(sm + kOffP))[threadIdx.x] = kFp4[threadIdx.x];
        if (threadIdx.x == 0) *(int *)(sm + kOffC) = 0, *(int *)(sm + kStage + kOffC) = 0;
        __syncthreads();
        load(0, 0, a.th[erow]);
        if (nst > 1) tn = a.th[erow + kKB];
    } else {
        load(0, 0, 0.f);
    }
    for (int s = 0, buf = 0; s < nst; s++, buf ^= 1) {
        const int kb0 = s * kKB;
        if (s + 1 < nst) {
            load(s + 1, buf ^ 1, tn);
            if (!INL && s + 2 < nst) tn = a.th[erow + (size_t)(s + 2) * kKB];
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        uint8_t *base = sm + buf * kStage;
        if constexpr (!INL) {
            const int nf = *(const int *)(base + kOffC);
            if (nf > kFix) {  // more flagged blocks than slots: the caller redoes the tile on the first version's path
                cp_wait<0>();
                __syncthreads();
                if (threadIdx.x == 0) atomicAdd(a.st + (OBF ? 5 : 2), 1ull);
                return false;
            }
            if (nf) {  // the slots' tree values for the tile's rows (k_pf_tree2's arithmetic; codes, inputs and table from shared memory)
                for (int i = threadIdx.x; i < nf * kBM; i += 256) {
                    const int j = i / kBM, rl = i % kBM, kbl = base[kOffK + j];
                    fx[i] = tree_block(base + rl * kWP + kbl * 16, (const float *)(base + kOffX + j * 128), e8m0(base[kOffS + rl * 4 + kbl]), fp4);
                }
                if (threadIdx.x == 0) atomicAdd(a.st + (OBF ? 3 : 0), 1ull), atomicAdd(a.st + (OBF ? 4 : 1), (unsigned long long)nf);
                __syncthreads();
            }
        }
#pragma unroll 1
        for (int kbl = 0; kbl < kKB; kbl++) {
            uint32_t A[2][4];
            float ws[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm * 32 + mt * 16 + g;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t *wr = base + (ra + 8 * h) * kWP + kbl * 16;
                    const uint32_t w0 = *(const uint32_t *)(wr + (t >> 1) * 4), w1 = *(const uint32_t *)(wr + 8 + (t >> 1) * 4);
                    A[mt][h] = dec4((t & 1) ? w0 >> 16 : w0 & 0xffffu);
                    A[mt][2 + h] = dec4((t & 1) ? w1 >> 16 : w1 & 0xffffu);
                    ws[mt][h] = e8m0(base[kOffS + (ra + 8 * h) * 4 + kbl]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int cb = wn * 32 + nt * 8;
                const uint8_t *lb = base + kOffL + (cb + g) * 3 * kLP + kbl * 32 + t * 4;
                uint32_t B[3][2];
#pragma unroll
                for (int l = 0; l < 3; l++) B[l][0] = *(const uint32_t *)(lb + l * kLP), B[l][1] = *(const uint32_t *)(lb + l * kLP + 16);
                const float th0 = *(const float *)(base + kOffT + (cb + 2 * t) * 16 + kbl * 4);
                const float th1 = *(const float *)(base + kOffT + (cb + 2 * t + 1) * 16 + kbl * 4);
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int c[3][4];
#pragma unroll
                    for (int l = 0; l < 3; l++) mma_s8(c[l], A[mt], B[l]);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float tv = (i & 1) ? th1 : th0, sc = ws[mt][i >> 1];
                        const int cl = cb + 2 * t + (i & 1), rl = wm * 32 + mt * 16 + g + (i >> 1) * 8;
                        float f;
                        if constexpr (INL) {
                            if (tv < 0.f || !finite32(sc)) {  // the tree's arithmetic in the loop (the first version's path)
                                const int col = c0 + cl;
                                f = col < M.n ? tree_block(base + rl * kWP + kbl * 16, M.x + in_row(col) * a.ldx + (size_t)(kb0 + kbl) * 32, sc, kFp4) : 0.f;
                            } else {
                                const int S = c[0][i] + c[1][i] * 256 + c[2][i] * 65536;
                                f = __fmul_rn(__fmul_rn(__int2float_rn(S), tv), sc);
                            }
                        } else {
                            if (tv < 0.f) {  // flagged: the tree's value, computed for this stage above
                                f = fx[base[kOffI + cl * kKB + kbl] * kBM + rl];
                            } else {
                                const int S = c[0][i] + c[1][i] * 256 + c[2][i] * 65536;
                                f = __fmul_rn(__fmul_rn(__int2float_rn(S), tv), sc);
                            }
                        }
                        acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], f);
                    }
                }
            }
        }
        if (!INL && threadIdx.x == 0) *(int *)(base + kOffC) = 0;  // this buffer's slots start again (everyone read the count before)
        __syncthreads();
    }
    char *y = (char *)M.y;
    if (a.out.mode == 1) {
        if ((const char *)M.y >= a.out.b0 && (const char *)M.y < a.out.b0 + a.out.span) y = a.out.a0 + ((const char *)M.y - a.out.b0);
        else if ((const char *)M.y >= a.out.b1 && (const char *)M.y < a.out.b1 + a.out.span) y = a.out.a1 + ((const char *)M.y - a.out.b1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8, col = c0 + wn * 32 + nt * 8 + 2 * t + (i & 1);
                if (col >= M.n) continue;
                const float v = bf16r(acc[mt][nt][i]);
                const size_t at = (a.out.mode == 2 ? xoff + col : (size_t)(M.yi ? M.yi[col] : col)) * a.ldy + row;
                char *yy = a.out.mode == 2 ? a.out.a2 : y;
                if (OBF) ((__nv_bfloat16 *)yy)[at] = __float2bfloat16_rn(v);
                else ((float *)yy)[at] = v;
            }
    return true;
}
template <bool OBF>
__device__ __noinline__ void xs_tile_tree(XsArgs a, int rt, int ct, int z) {
    xs_tile<OBF, true>(a, rt, ct, z);
}
// grid z: the matrix; x / y: row tiles and column tiles (a.order 0: row tiles fastest, so a column tile's inputs stay in L2 while the
// matrix's row tiles pass over them; 1: column tiles fastest).
template <bool OBF>
__global__ void __launch_bounds__(256, 1) k_xs_gemm(XsArgs a) {
    pdl_wait();
    const int rt = a.order ? blockIdx.y : blockIdx.x, ct = a.order ? blockIdx.x : blockIdx.y, z = blockIdx.z;
    if (ct * kBN >= a.mats[z].n) return;
    if (!xs_tile<OBF, false>(a, rt, ct, z)) xs_tile_tree<OBF>(a, rt, ct, z);
}

// =2: values of a (rows of cols, contiguous) that differ bit for bit from b's (row bi ? bi[r] : r), counted.
__global__ void k_xs_cmp(const void *a, const void *b, const int *bi, long rows, int cols, int esz, unsigned long long *cnt) {
    pdl_wait();
    unsigned long long d = 0;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < rows * cols; i += (long)gridDim.x * blockDim.x) {
        const long r = i / cols, j = i % cols, rb = bi ? bi[r] : r;
        if (esz == 4) d += ((const uint32_t *)a)[i] != ((const uint32_t *)b)[rb * cols + j];
        else d += ((const uint16_t *)a)[i] != ((const uint16_t *)b)[rb * cols + j];
    }
    if (d) atomicAdd(cnt, d);
}

void quant(float *dst, const float *src, size_t n, int k, int8_t *L, float *th, unsigned long long *flagged, cudaStream_t st) {
    const int nb = (int)(n / 32);
    launch(k_xs_quant, GRID(nb, 8), 256, 0, st, dst, src, nb, k, L, th, flagged);
}
void cmp(const void *a, const void *b, const int *bi, long rows, int cols, int esz, unsigned long long *cnt, cudaStream_t st) {
    const long n = rows * cols;
    launch(k_xs_cmp, (unsigned)std::min<long>(GRID(n, 256), 4096), 256, 0, st, a, b, bi, rows, cols, esz, cnt);
}
// The GEMM's shared memory (kSmem): granted once; not granted (a device with less): the tree GEMM runs (stbl_pf_tree), with a line.
bool smem_ok() {
    static int ok = -1;
    if (ok < 0) {
        ok = cudaFuncSetAttribute(k_xs_gemm<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess &&
             cudaFuncSetAttribute(k_xs_gemm<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            fprintf(stderr, "stbl: xsum: the tensor-core GEMM's %d bytes of shared memory were not granted; the tree GEMM runs\n", kSmem);
        }
    }
    return ok;
}
bool gemm_ok(int rows, int k) { return rows % kBM == 0 && k % (32 * kKB) == 0 && (size_t)stbl_pf_mat_bytes() == sizeof(PfMat) && smem_ok(); }
void gemm(const void *mats, int nmats, int max_cols, int rows, int k, int ldx, int ldy, int obf, const float *xbase, const int8_t *L, const float *th,
          const XsOut &out, cudaStream_t st) {
    const int ord = g_xs.order;
    const dim3 grid = ord ? dim3(GRID(max_cols, kBN), rows / kBM, nmats) : dim3(rows / kBM, GRID(max_cols, kBN), nmats);
    const XsArgs a = {(const PfMat *)mats, rows, k, ldx, ldy, ord, xbase, th, L, g_xs.cnt + 8, out};
    if (obf) launch(k_xs_gemm<true>, grid, 256, kSmem, st, a);
    else launch(k_xs_gemm<false>, grid, 256, kSmem, st, a);
}
size_t up256(size_t b) { return (b + 255) & ~(size_t)255; }

}  // namespace

extern "C" {

int stbl_pf_xsum_mode(void) {
    if (g_xs.mode < 0) {
        const char *e = getenv("STBL_PF_XSUM");
        const int v = e && e[0] ? atoi(e) : 0;
        g_xs.mode = v == 1 || v == 2 ? v : 0;
        const char *o = getenv("STBL_PF_XSUM_ORDER");
        g_xs.order = o && atoi(o) == 1 ? 1 : 0;
    }
    return g_xs.mode;
}

// The GEMM's grid order (0 row tiles fastest, the default; 1 column tiles fastest): set >= 0 sets it (benchmarks); returns it.
int stbl_pf_xsum_order(int set) {
    stbl_pf_xsum_mode();
    if (set == 0 || set == 1) g_xs.order = set;
    return g_xs.order;
}

size_t stbl_pf_xsum_bytes(int N, int S, int pairs, int dim, int inter) {
    size_t b = up256((size_t)N * 3 * dim) + up256((size_t)N * (dim / 32) * 4) + up256((size_t)pairs * 3 * inter) + up256((size_t)pairs * (inter / 32) * 4) + 256;
    if (stbl_pf_xsum_mode() == 2)
        b += up256((size_t)S * dim * 4) + up256((size_t)2 * pairs * inter * 4) + up256((size_t)pairs * inter * 4) + up256((size_t)pairs * dim * 2);
    return b;
}

void stbl_pf_xsum_bufs(void *base, int N, int S, int pairs, int dim, int inter, const float *g, const float *u) {
    XsState &x = g_xs;
    x.N = N, x.S = S, x.pairs = pairs, x.dim = dim, x.inter = inter, x.g = g, x.u = u, x.gu_bytes = (size_t)pairs * inter * 4;
    char *p = (char *)base;
    auto take = [&](size_t b) {
        char *r = p;
        if (p) p += up256(b);
        return r;
    };
    x.in_l = (int8_t *)take((size_t)N * 3 * dim);
    x.in_t = (float *)take((size_t)N * (dim / 32) * 4);
    x.mid_l = (int8_t *)take((size_t)pairs * 3 * inter);
    x.mid_t = (float *)take((size_t)pairs * (inter / 32) * 4);
    x.cnt = (unsigned long long *)take(256);  // zeroed with the rest of the prefill's buffers (pf_alloc)
    if (stbl_pf_xsum_mode() == 2) {
        x.xq_s = (float *)take((size_t)S * dim * 4);
        x.gu_s = (float *)take((size_t)2 * pairs * inter * 4);
        x.mid_s = (float *)take((size_t)pairs * inter * 4);
        x.eo_s = (uint16_t *)take((size_t)pairs * dim * 2);
    }
}

// The routed experts' input of rows j0 .. j0 + sn - 1 (from the FFN input xn): =1 into xq with the limbs; =2 into scratch
// with the limbs, compared with xq (which k_act_quant_fp8 wrote).
void stbl_pf_xsum_in(float *xq, const float *xn, int j0, int sn, int dim, cudaStream_t st) {
    XsState &x = g_xs;
    const size_t n = (size_t)sn * dim;
    quant(x.mode == 2 ? x.xq_s : xq, xn, n, dim, x.in_l + (size_t)j0 * 3 * dim, x.in_t + (size_t)j0 * (dim / 32), x.cnt + 0, st);
    x.in_blocks += (long long)(n / 32);
    if (x.mode == 2) cmp(x.xq_s, xq, nullptr, sn, dim, 4, x.cnt + 2, st);
}

// Gate and up of a group (the tree GEMM's records mats, its call's shape): =1 into the records' outputs; =2 into scratch,
// compared with the tree GEMM's (rows 0 .. q - 1 of g and u). Widest item at most kNarrow positions: the tree GEMM (file head).
void stbl_pf_xsum_gu(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *xq, int q, cudaStream_t st) {
    XsState &x = g_xs;
    x.launches[0]++;
    const bool narrow = max_cols <= kNarrow;
    x.narrow[0] += narrow;
    if (narrow || !gemm_ok(rows, k)) {
        if (x.mode == 1) stbl_pf_tree(mats, nmats, max_cols, 2, tr, rows, k, k, rows, 1, 0, st);
        return;
    }
    XsOut o = {};
    if (x.mode == 2) o = {1, (const char *)x.g, (const char *)x.u, (char *)x.gu_s, (char *)x.gu_s + x.gu_bytes, nullptr, x.gu_bytes};
    gemm(mats, nmats, max_cols, rows, k, k, rows, 0, xq, x.in_l, x.in_t, o, st);
    if (x.mode == 2) {
        cmp(x.gu_s, x.g, nullptr, q, rows, 4, x.cnt + 3, st);
        cmp((const char *)x.gu_s + x.gu_bytes, x.u, nullptr, q, rows, 4, x.cnt + 3, st);
    }
}

// The SwiGLU's output (count values from mid): =1 quantized in place with the limbs; =2 quantized into scratch with the limbs
// (stbl_pf_xsum_mid_cmp compares it once k_act_quant_fp8 quantized mid).
void stbl_pf_xsum_mid(float *mid, int count, cudaStream_t st) {
    XsState &x = g_xs;
    quant(x.mode == 2 ? x.mid_s : mid, mid, (size_t)count, x.inter, x.mid_l, x.mid_t, x.cnt + 1, st);
    x.mid_blocks += count / 32;
}
void stbl_pf_xsum_mid_cmp(const float *mid, int count, cudaStream_t st) {
    if (g_xs.mode == 2) cmp(g_xs.mid_s, mid, nullptr, count / g_xs.inter, g_xs.inter, 4, g_xs.cnt + 4, st);
}

// Down of a group (records mats; inputs mid, the pairs' outputs eo rows yi): =1 into eo; =2 into scratch row by pair,
// compared with eo's rows yi. Widest item at most kNarrow positions: the tree GEMM (file head).
void stbl_pf_xsum_dn(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *mid, const int *yi, int q, void *eo,
                     cudaStream_t st) {
    XsState &x = g_xs;
    x.launches[1]++;
    const bool narrow = max_cols <= kNarrow;
    x.narrow[1] += narrow;
    if (narrow || !gemm_ok(rows, k)) {
        if (x.mode == 1) stbl_pf_tree(mats, nmats, max_cols, 2, tr, rows, k, k, rows, 1, 1, st);
        return;
    }
    XsOut o = {};
    if (x.mode == 2) o.mode = 2, o.a2 = (char *)x.eo_s;
    gemm(mats, nmats, max_cols, rows, k, k, rows, 1, mid, x.mid_l, x.mid_t, o, st);
    if (x.mode == 2) cmp(x.eo_s, eo, yi, q, rows, 2, x.cnt + 5, st);
}

// A group's expert items (their positions), for the line at the pass's end.
void stbl_pf_xsum_items(const int *cnt, int ne) {
    for (int i = 0; i < ne; i++) {
        g_xs.items++, g_xs.npairs += cnt[i];
        g_xs.hist[std::min(std::max(cnt[i], 0), 2048)]++;
    }
}

// The pass's line (stderr), then the counts start again.
void stbl_pf_xsum_report(cudaStream_t st) {
    XsState &x = g_xs;
    unsigned long long c[14] = {};
    if (x.cnt) {
        cudaMemcpyAsync(c, x.cnt, sizeof c, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        cudaMemsetAsync(x.cnt, 0, sizeof c, st);
    }
    x.passes++;
    long long p50 = 0, p90 = 0, mx = 0, run = 0, w[5] = {};
    const int edge[5] = {16, 64, 256, 1024, 2049};
    for (int n = 0; n <= 2048; n++) {
        if (!x.hist[n]) continue;
        run += x.hist[n];
        if (!p50 && run * 2 >= x.items) p50 = n;
        if (!p90 && run * 10 >= x.items * 9) p90 = n;
        mx = n;
        int b = 0;
        while (n >= edge[b]) b++;
        w[b] += x.hist[n] * n;
    }
    const double pp = x.npairs ? 100.0 / x.npairs : 0;
    fprintf(stderr, "stbl: STBL_PF_XSUM=%d: pass %lld: inputs %lld blocks, %llu to the tree (%.4f%%); SwiGLU outputs %lld blocks, %llu to the tree "
            "(%.4f%%); expert items %lld, %lld positions, per item p50 %lld / p90 %lld / max %lld; positions in items of [1,16) %.1f%%, "
            "[16,64) %.1f%%, [64,256) %.1f%%, [256,1024) %.1f%%, [1024,2048] %.1f%%",
            x.mode, x.passes, x.in_blocks, c[0], x.in_blocks ? 100.0 * c[0] / x.in_blocks : 0.0, x.mid_blocks, c[1],
            x.mid_blocks ? 100.0 * c[1] / x.mid_blocks : 0.0, x.items, x.npairs, p50, p90, mx, w[0] * pp, w[1] * pp, w[2] * pp, w[3] * pp, w[4] * pp);
    if (x.mode == 2) fprintf(stderr, "; check: inputs %llu differ, gate/up %llu, SwiGLU quantization %llu, down %llu", c[2], c[3], c[4], c[5]);
    fprintf(stderr, "\n");
    fprintf(stderr, "stbl: xsum tree blocks: pass %lld: gate/up %llu stages computed %llu blocks up front, %llu tiles redone in the loop; "
            "down %llu stages computed %llu blocks up front, %llu tiles redone in the loop (order %d)\n", x.passes, c[8], c[9], c[10], c[11], c[12], c[13], x.order);
    fprintf(stderr, "stbl: xsum narrow launches: pass %lld: gate/up %lld of %lld, down %lld of %lld to the tree GEMM (widest item at most %d positions)\n",
            x.passes, x.narrow[0], x.launches[0], x.narrow[1], x.launches[1], kNarrow);
    x.in_blocks = x.mid_blocks = x.items = x.npairs = 0;
    for (auto &h : x.hist) h = 0;
    x.launches[0] = x.launches[1] = x.narrow[0] = x.narrow[1] = 0;
}

// DeepSeek-V4.1-Flash's recipe defaults (DsRecipe::load at kConfig): STBL_PF_XSUM not set (or empty) -> 1, STBL_PF_STRIDED not set
// (or empty) -> 2, each written into the environment and into its switch (prefill_strided.cu read its variable when the library
// was loaded), with a line on stderr; a value set is used as is, with no line.
void stbl_pf_ds_defaults(void) {
    const char *e = getenv("STBL_PF_XSUM");
    if (!e || !e[0]) {
        setenv("STBL_PF_XSUM", "1", 1);
        stbl_pf_xsum_mode();  // the grid order, read once with the mode
        g_xs.mode = 1;
        fprintf(stderr, "stbl: STBL_PF_XSUM: 1 (DeepSeek-V4.1-Flash's recipe default, not set; a value set is used as is)\n");
    }
    const char *s = getenv("STBL_PF_STRIDED");
    if (!s || !s[0]) {
        setenv("STBL_PF_STRIDED", "2", 1);
        stbl_pf_strided_mode(2);
        fprintf(stderr, "stbl: STBL_PF_STRIDED: 2 (DeepSeek-V4.1-Flash's recipe default, not set; a value set is used as is)\n");
    }
}

}  // extern "C"
