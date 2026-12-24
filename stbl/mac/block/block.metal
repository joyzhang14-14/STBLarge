// The block module's kernels (stbl/mac/block/kernels.h has the API and the math each follows).
// Compiled at load from source with MTLMathModeSafe; FP contraction is off so that a * b + c is two roundings, as in
// torch and the CUDA engine (stbl/ops/hc_mhc.cu, norm.cu, swiglu.cu, moe_sum.cu). Where a kernel wants an FMA it writes fma().
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

constant constexpr int HC = 4;           // hc_mult
constant constexpr int MIX = (2 + HC) * HC;  // 24 mixes
constant constexpr int MAXP = 16;        // rows per call (decode 1, verify up to 16)
// The row-count bucket a pipeline is specialised for (1, 2, 4, 8, 16; unset: 16): the per-row loops below run to NB with
// `if (p < np)` inside, so they unroll and the per-row accumulators stay in registers. A row's arithmetic is the same in
// every bucket.
constant int NPB [[function_constant(0)]];
constant int NB = is_function_constant_defined(NPB) ? NPB : MAXP;

// ---- formats -------------------------------------------------------------------------------------------------------------

// bf16 round to nearest even of a float, kept as float (torch's .to(bfloat16)). NaN kept NaN.
static inline float bf16r(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;  // inf / nan
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(u);
}
static inline float bf16_to_f(ushort b) { return as_type<float>((uint)b << 16); }

// E4M3 (fn) code to float: the code's 7 low bits as a half's exponent and mantissa give value * 2^-8 (normals and
// subnormals alike; codes 0x7f / 0xff, NaN in E4M3, do not occur in the checkpoint).
static inline float e4m3_f(uchar c) {
    const ushort h = (ushort)(((ushort)(c & 0x80) << 8) | ((ushort)(c & 0x7f) << 7));
    return (float)as_type<half>(h) * 256.0f;
}
static inline float e8m0_f(uchar s) { return as_type<float>((uint)s << 23); }

// 2^ceil(log2(t)) for positive normal t (the official fast_round_scale)
static inline float pow2_ceil(float t) {
    const uint b = as_type<uint>(t);
    const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffffu) != 0 ? 1 : 0);
    return as_type<float>((uint)(e + 127) << 23);
}

// round to nearest even on the E4M3 grid, |x| <= 448 (torch's cast to float8_e4m3fn after the clamp)
static inline float e4m3_round(float x) {
    const float a = fabs(x);
    float r;
    if (a < 0.015625f) {  // below 2^-6: subnormal grid, step 2^-9
        r = rint(a * 512.0f) * (1.0f / 512.0f);
    } else {
        uint u = as_type<uint>(a);
        u = (u + 0x7ffffu + ((u >> 20) & 1u)) & 0xfff00000u;  // keep 3 mantissa bits
        r = as_type<float>(u);
    }
    return copysign(r, x);
}
// the E4M3 code of e4m3_round(x)'s value (x within +-448)
static inline uchar e4m3_code(float x) {
    const float r = e4m3_round(x);
    const float a = fabs(r);
    uchar s = signbit(r) ? 0x80 : 0;
    if (a == 0.0f) return s;
    if (a < 0.015625f) return s | (uchar)(a * 512.0f);
    const uint u = as_type<uint>(a);
    const int e = (int)((u >> 23) & 0xff) - 127 + 7;
    return s | (uchar)((e << 3) | ((u >> 20) & 7));
}

// ---- embedding -----------------------------------------------------------------------------------------------------------

// h[p][j][d] = table[tok[p]][d] for every copy j; pre_mix[p] = (1, 0, 0, 0)
kernel void blk_embed(device const ushort *table [[buffer(0)]], device const int *tok [[buffer(1)]],
                      device float *h [[buffer(2)]], device float *pre_mix [[buffer(3)]], constant int &dim [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int d = (int)gid.x, p = (int)gid.y;
    if (d >= dim) return;
    const float v = bf16_to_f(table[(size_t)tok[p] * dim + d]);
    for (int j = 0; j < HC; j++) h[((size_t)p * HC + j) * dim + d] = v;
    if (d < HC) pre_mix[p * HC + d] = d == 0 ? 1.0f : 0.0f;
}

// ---- mHC -----------------------------------------------------------------------------------------------------------------

// The mixes' dot products: threadgroup (c, r) takes columns [c * 1024, c * 1024 + 1024) of row r < MIX of fn (row MIX: the
// sum of squares) for the np positions of x [np][n]; part[p][r][c]. 256 threads, each 4 consecutive columns.
// front (blk_hc_front): row MIX + 1 also computes hc_pre with pre_in for columns [c * 1024, + 1024) of one copy (c < dim /
// 1024): t0[p][d] = bf16(sum_j pre_in[p][j] * x[p][j][d]) (blk_hc_pre_norm's arithmetic) and part2[p][c] its sum of squares.
kernel void blk_hc_dot(device const float *x [[buffer(0)]], device const float *fn [[buffer(1)]],
                       device float *part [[buffer(2)]], constant int &n [[buffer(3)]], constant int &np [[buffer(4)]],
                       device const float *pre_in [[buffer(5)]], device float *t0 [[buffer(6)]], device float *part2 [[buffer(7)]],
                       constant int &dim [[buffer(8)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint2 ntg [[threadgroups_per_grid]]) {
    const int c = (int)tg.x, r = (int)tg.y, nch = (int)ntg.x;
    threadgroup float red[8][MAXP];
    if (r == MIX + 1) {  // hc_pre
        if (c * 1024 >= dim) return;
        float ss[MAXP];
        for (int p = 0; p < NB; p++) ss[p] = 0.0f;
        const int d0 = c * 1024 + (int)t * 4;
        for (int p = 0; p < NB; p++) if (p < np) {
            device const float *xp = x + (size_t)p * HC * dim;
            const float p0 = pre_in[p * HC + 0], p1 = pre_in[p * HC + 1], p2 = pre_in[p * HC + 2], p3 = pre_in[p * HC + 3];
            const float4 a0 = *(device const float4 *)(xp + d0), a1 = *(device const float4 *)(xp + dim + d0);
            const float4 a2 = *(device const float4 *)(xp + 2 * dim + d0), a3 = *(device const float4 *)(xp + 3 * dim + d0);
            float4 v;
            for (int e = 0; e < 4; e++) {
                float s = p0 * a0[e];
                s = s + p1 * a1[e];
                s = s + p2 * a2[e];
                s = s + p3 * a3[e];
                v[e] = bf16r(s);
                ss[p] = fma(v[e], v[e], ss[p]);
            }
            *(device float4 *)(t0 + (size_t)p * dim + d0) = v;
        }
        for (int p = 0; p < NB; p++) if (p < np) {
            const float s = simd_sum(ss[p]);
            if (lane == 0) red[sg][p] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)t < np) {
            float s = 0.0f;
            for (int w = 0; w < 8; w++) s += red[w][t];
            part2[(size_t)t * 8 + c] = s;
        }
        return;
    }
    const int i = c * 1024 + (int)t * 4;
    float acc[MAXP];
    for (int p = 0; p < NB; p++) acc[p] = 0.0f;
    if (i < n) {
        float4 f;
        if (r < MIX) f = *(device const float4 *)(fn + (size_t)r * n + i);
        for (int p = 0; p < NB; p++) if (p < np) {
            const float4 v = *(device const float4 *)(x + (size_t)p * n + i);
            const float4 w = r < MIX ? f : v;
            acc[p] = fma(w.w, v.w, fma(w.z, v.z, fma(w.y, v.y, w.x * v.x)));
        }
    }
    for (int p = 0; p < NB; p++) if (p < np) {
        const float s = simd_sum(acc[p]);
        if (lane == 0) red[sg][p] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)t < np) {
        float s = 0.0f;
        for (int w = 0; w < 8; w++) s += red[w][t];
        part[((size_t)t * (MIX + 1) + r) * nch + c] = s;
    }
}

// The official hc_split_sinkhorn for position p by threads t < 32 of a threadgroup (all its threads call this: one barrier):
// lane j * 4 + k holds comb[j][k]; sums gathered by shuffles in index order (as stbl/ops/hc_mhc.cuh hc_sinkhorn_warp).
static inline void sinkhorn(device const float *part, device const float *scale, device const float *base, device float *pre,
                            device float *post, device float *comb, int n, int nch, int iters, float norm_eps, float hc_eps,
                            uint p, uint t, threadgroup float *mixes) {
    if ((int)t <= MIX) {
        float s = 0.0f;
        device const float *q = part + ((size_t)p * (MIX + 1) + t) * nch;
        for (int c = 0; c < nch; c++) s += q[c];
        mixes[t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= 32) return;
    const uint lane = t;
    const float sq = precise::rsqrt(mixes[MIX] / (float)n + norm_eps);
    const int j = (int)lane / HC, k = (int)lane % HC;
    if ((int)lane < HC) {
        const float a = (mixes[lane] * sq) * scale[0] + base[lane];
        pre[p * HC + lane] = precise::divide(1.0f, 1.0f + precise::exp(-a)) + hc_eps;
        const float b = (mixes[lane + HC] * sq) * scale[1] + base[lane + HC];
        post[p * HC + lane] = precise::divide(2.0f, 1.0f + precise::exp(-b));
    }
    const bool on = (int)lane < HC * HC;
    float c = on ? (mixes[2 * HC + lane] * sq) * scale[2] + base[2 * HC + lane] : 0.0f;
    const int jj = on ? j : 0;
    float mx = -INFINITY;
    for (int q = 0; q < HC; q++) mx = fmax(mx, simd_shuffle(c, (ushort)(jj * HC + q)));
    c = precise::exp(c - mx);
    float sum = 0.0f;
    for (int q = 0; q < HC; q++) sum += simd_shuffle(c, (ushort)(jj * HC + q));
    c = precise::divide(c, sum) + hc_eps;
    const int kk = on ? k : 0;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.0f;
            for (int q = 0; q < HC; q++) sum += simd_shuffle(c, (ushort)(jj * HC + q));
            c = precise::divide(c, sum + hc_eps);
        }
        sum = 0.0f;
        for (int q = 0; q < HC; q++) sum += simd_shuffle(c, (ushort)(q * HC + kk));
        c = precise::divide(c, sum + hc_eps);
    }
    if (on) comb[p * HC * HC + lane] = c;
}

kernel void blk_hc_sinkhorn(device const float *part [[buffer(0)]], device const float *scale [[buffer(1)]],
                            device const float *base [[buffer(2)]], device float *pre [[buffer(3)]],
                            device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                            constant int &n [[buffer(6)]], constant int &nch [[buffer(7)]], constant int &iters [[buffer(8)]],
                            constant float &norm_eps [[buffer(9)]], constant float &hc_eps [[buffer(10)]],
                            uint p [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float mixes[MIX + 1];
    sinkhorn(part, scale, base, pre, post, comb, n, nch, iters, norm_eps, hc_eps, p, t, mixes);
}

// blk_hc_front's second pass, grid (1 + dim / 1024, np), 256 threads: threadgroup (0, p) the Sinkhorn of position p;
// (1 + c, p) the norm of columns [c * 1024, + 1024): xn = bf16(w * (t0 * rsqrt(sum of part2[p][0..] in order / dim + eps)))
// (and with flags bit 0 xq = act_quant(xn) per 32, as blk_act_quant).
kernel void blk_hc_finish(device const float *part [[buffer(0)]], device const float *scale [[buffer(1)]],
                          device const float *base [[buffer(2)]], device float *pre [[buffer(3)]],
                          device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                          constant int &n [[buffer(6)]], constant int &nch [[buffer(7)]], constant int &iters [[buffer(8)]],
                          constant float &norm_eps [[buffer(9)]], constant float &hc_eps [[buffer(10)]],
                          device const float *t0 [[buffer(11)]], device const float *part2 [[buffer(12)]],
                          device const ushort *w [[buffer(13)]], device float *xn [[buffer(14)]], device float *xq [[buffer(15)]],
                          constant int &dim [[buffer(16)]], constant int &flags [[buffer(17)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const int p = (int)tg.y;
    if (tg.x == 0) {
        threadgroup float mixes[MIX + 1];
        sinkhorn(part, scale, base, pre, post, comb, n, nch, iters, norm_eps, hc_eps, (uint)p, t, mixes);
        return;
    }
    const int c = (int)tg.x - 1;
    float tot = 0.0f;
    for (int i = 0; i < dim / 1024; i++) tot += part2[(size_t)p * 8 + i];
    const float r = precise::rsqrt(tot / (float)dim + norm_eps);
    for (int j = 0; j < 4; j++) {
        const int d = c * 1024 + 256 * j + (int)t;
        const float v = bf16r(bf16_to_f(w[d]) * (t0[(size_t)p * dim + d] * r));
        xn[(size_t)p * dim + d] = v;
        if (flags & 1) {  // 32 consecutive values per simdgroup
            const float amax = fmax(simd_max(fabs(v)), 1e-4f);
            const float s = pow2_ceil(amax * (1.0f / 448.0f));
            xq[(size_t)p * dim + d] = e4m3_round(fmin(fmax(precise::divide(v, s), -448.0f), 448.0f)) * s;
        }
    }
}

// hc_pre then RMSNorm, one threadgroup (256) per position: t[d] = bf16(sum_j pre[j] * x[j][d]) (products rounded, added in j
// order from 0), xn[d] = bf16(w[d] * (t[d] * rsqrt(mean(t^2) + eps))). t0 (optional, may be the null buffer flag): t itself.
kernel void blk_hc_pre_norm(device const float *x [[buffer(0)]], device const float *pre [[buffer(1)]],
                            device const ushort *w [[buffer(2)]], device float *xn [[buffer(3)]],
                            device float *t0 [[buffer(4)]], constant int &dim [[buffer(5)]], constant float &eps [[buffer(6)]],
                            constant int &flags [[buffer(7)]],  // bit 0: write t0; bit 1: no norm (xn untouched)
                            uint p [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tv[5120];  // dim <= 5120
    threadgroup float red[8];
    const float p0 = pre[p * HC + 0], p1 = pre[p * HC + 1], p2 = pre[p * HC + 2], p3 = pre[p * HC + 3];
    device const float *xp = x + (size_t)p * HC * dim;
    float ss = 0.0f;
    for (int d = (int)t; d < dim; d += 256) {
        float s = p0 * xp[d];
        s = s + p1 * xp[dim + d];
        s = s + p2 * xp[2 * dim + d];
        s = s + p3 * xp[3 * dim + d];
        s = bf16r(s);
        tv[d] = s;
        ss = fma(s, s, ss);
        if (flags & 1) t0[(size_t)p * dim + d] = s;
    }
    if (flags & 2) return;
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float r = precise::rsqrt(tot / (float)dim + eps);
    for (int d = (int)t; d < dim; d += 256) xn[(size_t)p * dim + d] = bf16r(bf16_to_f(w[d]) * (tv[d] * r));
}

// RMSNorm alone: out = bf16(w * (x * rsqrt(mean(x^2) + eps))), one threadgroup per row
kernel void blk_rms_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                         device float *out [[buffer(2)]], constant int &dim [[buffer(3)]], constant float &eps [[buffer(4)]],
                         uint p [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const float *xr = x + (size_t)p * dim;
    float ss = 0.0f;
    for (int d = (int)t; d < dim; d += 256) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float r = precise::rsqrt(tot / (float)dim + eps);
    for (int d = (int)t; d < dim; d += 256) out[(size_t)p * dim + d] = bf16r(bf16_to_f(w[d]) * (xr[d] * r));
}

// hc_post, optionally with the MoE combine in front. out[p][j][d] = bf16(post[j] * y[d] + sum_i comb[i][j] * res[i][d])
// (each product rounded, the i sum from 0 in order, then post's product added), where y = sub[p][d] or, with combine,
// y = bf16((sum of the routed outputs in ascending expert id, from 0) + shared[p][d]).
kernel void blk_hc_post(device const float *sub [[buffer(0)]], device const float *res [[buffer(1)]],
                        device const float *post [[buffer(2)]], device const float *comb [[buffer(3)]],
                        device float *out [[buffer(4)]], constant int &dim [[buffer(5)]],
                        device const float *routed [[buffer(6)]], device const int *ids [[buffer(7)]],
                        device const float *shared [[buffer(8)]], constant int &K [[buffer(9)]],  // K routed (0: no combine)
                        device float *ycomb [[buffer(10)]], constant int &flags [[buffer(11)]],     // bit 0: write y; bit 1: as given order
                        constant int &ld [[buffer(12)]],  // slots per row of routed and ids (>= K)
                        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int)gid.x, p = (int)gid.y;
    if (d >= dim) return;
    float y;
    if (K > 0) {
        int ord[8];
        for (int s = 0; s < K; s++) ord[s] = s;
        if (!(flags & 2)) {  // ascending expert id (the official MoE.forward loop over experts)
            for (int s = 0; s < K; s++) {
                const int e = ids[p * ld + s];
                int rk = 0;
                for (int q = 0; q < K; q++) {
                    const int f = ids[p * ld + q];
                    rk += (f < e || (f == e && q < s)) ? 1 : 0;
                }
                ord[rk] = s;
            }
        }
        float v = 0.0f;
        for (int s = 0; s < K; s++) v += routed[((size_t)p * ld + ord[s]) * dim + d];
        y = bf16r(v + shared[(size_t)p * dim + d]);
        if (flags & 1) ycomb[(size_t)p * dim + d] = y;
    } else {
        y = sub[(size_t)p * dim + d];
    }
    device const float *rp = res + (size_t)p * HC * dim;
    device const float *cp = comb + p * HC * HC;
    const float r0 = rp[d], r1 = rp[dim + d], r2 = rp[2 * dim + d], r3 = rp[3 * dim + d];
    for (int j = 0; j < HC; j++) {
        float s = cp[0 * HC + j] * r0;
        s = s + cp[1 * HC + j] * r1;
        s = s + cp[2 * HC + j] * r2;
        s = s + cp[3 * HC + j] * r3;
        out[((size_t)p * HC + j) * dim + d] = bf16r(post[p * HC + j] * y + s);
    }
}

// ---- BF16 GEMV (router, output head) -------------------------------------------------------------------------------------

// One row of a BF16 matrix dotted with np fp32 vectors by one simdgroup: lane l takes elements 8 (l + 32 i) .. + 7, adding
// each product by fma in that order; then simd_sum. Every caller computing a row goes through here, so a row's value is the
// same bit for bit whichever kernel or batch computes it (the head screen relies on it).
static inline void dot_bf16_row(device const ushort *wr, device const float *x, int k, int np, uint lane, thread float *acc) {
    for (int p = 0; p < NB; p++) if (p < np) acc[p] = 0.0f;
    for (int i = (int)lane * 8; i < k; i += 256) {
        const uint4 wv = *(device const uint4 *)(wr + i);
        float w[8];
        w[0] = as_type<float>(wv.x << 16), w[1] = as_type<float>(wv.x & 0xffff0000u);
        w[2] = as_type<float>(wv.y << 16), w[3] = as_type<float>(wv.y & 0xffff0000u);
        w[4] = as_type<float>(wv.z << 16), w[5] = as_type<float>(wv.z & 0xffff0000u);
        w[6] = as_type<float>(wv.w << 16), w[7] = as_type<float>(wv.w & 0xffff0000u);
        for (int p = 0; p < NB; p++) if (p < np) {
            device const float4 *xp = (device const float4 *)(x + (size_t)p * k + i);
            const float4 a = xp[0], b = xp[1];
            float s = acc[p];
            s = fma(w[0], a.x, s); s = fma(w[1], a.y, s); s = fma(w[2], a.z, s); s = fma(w[3], a.w, s);
            s = fma(w[4], b.x, s); s = fma(w[5], b.y, s); s = fma(w[6], b.z, s); s = fma(w[7], b.w, s);
            acc[p] = s;
        }
    }
    for (int p = 0; p < NB; p++) if (p < np) acc[p] = simd_sum(acc[p]);
}

// Rows per simdgroup of blk_gemv_bf16 (the loads of x shared by RR weight rows).
constant int RR = 1;  // 2 or 4 (x loads shared) measured slower at 4..16 rows: register pressure

static inline float bf16_lo(uint v) { return as_type<float>(v << 16); }
static inline float bf16_hi(uint v) { return as_type<float>(v & 0xffff0000u); }

// y[p][r] = W[r] . x[p] (W BF16 [rows][k], k % 256 == 0; rows % 4 == 0 when RR is 4), RR rows per simdgroup, 8 simdgroups
// per threadgroup. Each row's arithmetic is dot_bf16_row's (same products, same fma order per lane, same simd_sum).
// mode 0: plain; 1: router scores sqrt(softplus(.)) (torch's softplus, threshold 20).
kernel void blk_gemv_bf16(device const ushort *W [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]], constant int &rows [[buffer(3)]], constant int &k [[buffer(4)]],
                          constant int &np [[buffer(5)]], constant int &mode [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int r0 = ((int)tg * 8 + (int)sg) * RR;
    if (r0 >= rows) return;
    float acc[4][MAXP];
    for (int q = 0; q < RR; q++)
        for (int p = 0; p < NB; p++) acc[q][p] = 0.0f;
    for (int i = (int)lane * 8; i < k; i += 256) {
        uint4 wv[4];
        for (int q = 0; q < RR; q++) wv[q] = *(device const uint4 *)(W + (size_t)(r0 + q) * k + i);
        for (int p = 0; p < NB; p++) if (p < np) {
            device const float4 *xp = (device const float4 *)(x + (size_t)p * k + i);
            const float4 a = xp[0], b = xp[1];
            for (int q = 0; q < RR; q++) {
                float s = acc[q][p];
                s = fma(bf16_lo(wv[q].x), a.x, s); s = fma(bf16_hi(wv[q].x), a.y, s);
                s = fma(bf16_lo(wv[q].y), a.z, s); s = fma(bf16_hi(wv[q].y), a.w, s);
                s = fma(bf16_lo(wv[q].z), b.x, s); s = fma(bf16_hi(wv[q].z), b.y, s);
                s = fma(bf16_lo(wv[q].w), b.z, s); s = fma(bf16_hi(wv[q].w), b.w, s);
                acc[q][p] = s;
            }
        }
    }
    for (int q = 0; q < RR; q++)
        for (int p = 0; p < NB; p++) if (p < np) {
            float v = simd_sum(acc[q][p]);
            if (lane == 0) {
                if (mode == 1) {
                    if (!(v > 20.0f)) {
                        const float e = precise::exp(v);
                        const float u = 1.0f + e;
                        v = u == 1.0f ? e : precise::log(u) * precise::divide(e, u - 1.0f);  // log1p(e)
                    }
                    v = precise::sqrt(v);
                }
                y[(size_t)p * rows + r0 + q] = v;
            }
        }
}

// Router scores sqrt(softplus(W[r] . x[p])) with k split in 4 (more threadgroups than one simdgroup per row gives a 3.9 MB
// matrix): threadgroup of 256 = 2 rows x 4 slices of k / 4 (k % 1024 == 0), one simdgroup each, lanes as dot_bf16_row;
// the 4 slice sums added in slice order. A row's value does not depend on np.
kernel void blk_router_scores(device const ushort *W [[buffer(0)]], device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]], constant int &rows [[buffer(3)]], constant int &k [[buffer(4)]],
                              constant int &np [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg * 2 + (int)sg / 4, sl = (int)sg % 4, len = k / 4, c0 = sl * len;
    threadgroup float red[8][MAXP];
    float acc[MAXP];
    for (int p = 0; p < NB; p++) acc[p] = 0.0f;
    if (r < rows) {
        device const ushort *wr = W + (size_t)r * k;
        for (int i = c0 + (int)lane * 8; i < c0 + len; i += 256) {
            const uint4 wv = *(device const uint4 *)(wr + i);
            for (int p = 0; p < NB; p++) if (p < np) {
                device const float4 *xp = (device const float4 *)(x + (size_t)p * k + i);
                const float4 a = xp[0], b = xp[1];
                float s = acc[p];
                s = fma(bf16_lo(wv.x), a.x, s); s = fma(bf16_hi(wv.x), a.y, s); s = fma(bf16_lo(wv.y), a.z, s); s = fma(bf16_hi(wv.y), a.w, s);
                s = fma(bf16_lo(wv.z), b.x, s); s = fma(bf16_hi(wv.z), b.y, s); s = fma(bf16_lo(wv.w), b.z, s); s = fma(bf16_hi(wv.w), b.w, s);
                acc[p] = s;
            }
        }
    }
    for (int p = 0; p < NB; p++) if (p < np) {
        const float v = simd_sum(acc[p]);
        if (lane == 0) red[sg][p] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sl == 0 && (int)lane < np && r < rows) {
        float v = red[sg][lane];
        v = v + red[sg + 1][lane];
        v = v + red[sg + 2][lane];
        v = v + red[sg + 3][lane];
        if (!(v > 20.0f)) {
            const float e = precise::exp(v);
            const float u = 1.0f + e;
            v = u == 1.0f ? e : precise::log(u) * precise::divide(e, u - 1.0f);  // log1p(e)
        }
        y[(size_t)lane * rows + r] = precise::sqrt(v);
    }
}

// ---- router top-k --------------------------------------------------------------------------------------------------------

// Top K (<= 16) of s + bias over E (<= 512) experts by one simdgroup, ties to the lower expert (the CUDA engine's top_k):
// sel[0 .. K) best first (every lane gets them).
static inline void topk_simd(device const float *sp, device const float *bias, int E, int K, uint lane, thread int *sel) {
    float key[16];
    const int per = (E + 31) / 32;
    for (int i = 0; i < per; i++) {
        const int e = (int)lane + 32 * i;
        key[i] = e < E ? sp[e] + bias[e] : -INFINITY;
    }
    uint taken = 0;
    for (int t = 0; t < K; t++) {
        float bv = -INFINITY;
        int be = 0x7fffffff;
        for (int i = 0; i < per; i++) {  // e ascending: the first of equal keys stays
            const int e = (int)lane + 32 * i;
            if (e < E && !(taken & (1u << i)) && (key[i] > bv || be == 0x7fffffff)) bv = key[i], be = e;
        }
        const float m = simd_max(bv);
        const int win = simd_min(bv == m ? be : 0x7fffffff);
        if ((win & 31) == (int)lane) taken |= 1u << (win / 32);
        sel[t] = win;
    }
}

// Gate.forward's selection and weights, one simdgroup per position: ids[p * ld + t] best first, w = s / (sum of the K
// scores added in rank order from 0, + 1e-20) * scale (the CUDA engine's route_sum kRank and route_weight).
kernel void blk_router_topk(device const float *s [[buffer(0)]], device const float *bias [[buffer(1)]],
                            device int *ids [[buffer(2)]], device float *wout [[buffer(3)]], constant int &E [[buffer(4)]],
                            constant int &K [[buffer(5)]], constant float &scale [[buffer(6)]], constant int &ld [[buffer(7)]],
                            uint p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *sp = s + (size_t)p * E;
    int sel[16];
    topk_simd(sp, bias, E, K, lane, sel);
    float sum = 0.0f;
    for (int t = 0; t < K; t++) sum += sp[sel[t]];
    if (lane == 0)
        for (int t = 0; t < K; t++) {
            float w = sp[sel[t]];
            w = precise::divide(w, sum + 1e-20f);
            w = w * scale;
            ids[p * ld + t] = sel[t];
            wout[p * ld + t] = w;
        }
}

// The next layer's guesses (the CUDA engine's interleave_topk): each position's top `top` of s + bias (simdgroup p), then
// every position's best, every second best, ... without repeats: guess[0] = count (<= maxg), guess[1 ..] the experts.
// One threadgroup of 32 np threads.
kernel void blk_guess(device const float *s [[buffer(0)]], device const float *bias [[buffer(1)]], device int *guess [[buffer(2)]],
                      constant int &E [[buffer(3)]], constant int &top [[buffer(4)]], constant int &np [[buffer(5)]],
                      constant int &maxg [[buffer(6)]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int all[MAXP][16];
    int sel[16];
    topk_simd(s + (size_t)sg * E, bias, E, top, lane, sel);
    if (lane == 0)
        for (int q = 0; q < top; q++) all[sg][q] = sel[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t != 0) return;
    int cnt = 0;
    for (int q = 0; q < top; q++)
        for (int p = 0; p < np; p++) {
            const int e = all[p][q];
            bool seen = false;
            for (int i = 0; i < cnt; i++) seen = seen || guess[1 + i] == e;
            if (!seen && cnt < maxg) guess[1 + cnt++] = e;
        }
    guess[0] = cnt;
}

// ---- FP8 (E4M3, UE8M0 32x32 scales) --------------------------------------------------------------------------------------

// act_quant(x, 32, ue8m0) and back: per 32 values s = 2^ceil(log2(max(amax, 1e-4) / 448)), x -> e4m3(x / s) * s.
// One simdgroup per block of 32. mode 1: the input is the SwiGLU of g (buffer 0) and u (buffer 3) first:
// v = bf16(silu(min(g, limit)) * clamp(u, -limit, limit)) (the shared Expert.forward's x before w2: no routing weight).
kernel void blk_act_quant(device const float *x [[buffer(0)]], device float *xq [[buffer(1)]],
                          constant int &nblk [[buffer(2)]], device const float *u [[buffer(3)]],
                          constant int &mode [[buffer(4)]], constant float &limit [[buffer(5)]],
                          uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int b = (int)gid / 32;
    if (b >= nblk) return;
    const size_t i = (size_t)b * 32 + lane;
    float v = x[i];
    if (mode == 1) {
        float g = v, uv = u[i];
        if (limit > 0.0f) {
            uv = fmin(fmax(uv, -limit), limit);
            g = fmin(g, limit);
        }
        v = bf16r(precise::divide(g, 1.0f + precise::exp(-g)) * uv);
    }
    const float amax = fmax(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    xq[i] = e4m3_round(fmin(fmax(precise::divide(v, s), -448.0f), 448.0f)) * s;
}

// y[p][r] = sum over 32-column blocks b of (sum_i xq[p][32b + i] * w[r][32b + i]) * scale[r / 32][b], one simdgroup per
// row; lane l takes blocks l, l + 32, ...: its 32 products added in column order (fma), scaled, added to its total; then
// simd_sum. Two matrices in one dispatch (W0 rows first, then W1; W1 may be W0 with rows1 0). round: bf16 output.
kernel void blk_gemv_fp8(device const uchar *W0 [[buffer(0)]], device const uchar *S0 [[buffer(1)]],
                         device const uchar *W1 [[buffer(2)]], device const uchar *S1 [[buffer(3)]],
                         device const float *xq [[buffer(4)]], device float *y0 [[buffer(5)]], device float *y1 [[buffer(6)]],
                         constant int &rows0 [[buffer(7)]], constant int &rows1 [[buffer(8)]], constant int &k [[buffer(9)]],
                         constant int &np [[buffer(10)]], constant int &round_out [[buffer(11)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    int r = (int)tg * 8 + (int)sg;
    if (r >= rows0 + rows1) return;
    device const uchar *W = W0, *S = S0;
    device float *y = y0;
    int rows = rows0;
    if (r >= rows0) r -= rows0, W = W1, S = S1, y = y1, rows = rows1;
    const int nb = k / 32;
    device const uchar *wr = W + (size_t)r * k;
    device const uchar *sr = S + (size_t)(r / 32) * nb;
    float acc[MAXP];
    for (int p = 0; p < NB; p++) if (p < np) acc[p] = 0.0f;
    for (int b = (int)lane; b < nb; b += 32) {
        const uint4 c0 = *(device const uint4 *)(wr + b * 32), c1 = *(device const uint4 *)(wr + b * 32 + 16);
        float w[32];
        const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        for (int q = 0; q < 8; q++)
            for (int z = 0; z < 4; z++) w[q * 4 + z] = e4m3_f((uchar)(cw[q] >> (8 * z)));
        const float sc = e8m0_f(sr[b]);
        for (int p = 0; p < NB; p++) if (p < np) {
            device const float4 *xp = (device const float4 *)(xq + (size_t)p * k + b * 32);
            float s = 0.0f;
            for (int q = 0; q < 8; q++) {
                const float4 a = xp[q];
                s = fma(w[4 * q], a.x, s); s = fma(w[4 * q + 1], a.y, s); s = fma(w[4 * q + 2], a.z, s); s = fma(w[4 * q + 3], a.w, s);
            }
            acc[p] = acc[p] + s * sc;
        }
    }
    for (int p = 0; p < NB; p++) if (p < np) {
        const float v = simd_sum(acc[p]);
        if (lane == 0) y[(size_t)p * rows + r] = round_out ? bf16r(v) : v;
    }
}

// ---- output head: argmax, top-k, screen ----------------------------------------------------------------------------------

// a better than b: greater value, or equal and lower index (NaN never better)
static inline bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// part[p][c] = (best value, its row) over chunk c of position p's logits; grid (nch, np), 256 threads
kernel void blk_argmax_part(device const float *y [[buffer(0)]], device float2 *part [[buffer(1)]], constant int &rows [[buffer(2)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const int c = (int)tg.x, p = (int)tg.y, nch = (int)ntg.x;
    const int len = (rows + nch - 1) / nch, r0 = c * len, r1 = min(rows, r0 + len);
    device const float *yp = y + (size_t)p * rows;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int r = r0 + (int)t; r < r1; r += 256)
        if (better(yp[r], r, bv, bi)) bv = yp[r], bi = r;
    threadgroup float sv[8];
    threadgroup int si[8];
    const float m = simd_max(bv);
    const int mi = simd_min(bv == m ? bi : 0x7fffffff);
    if (lane == 0) sv[sg] = m, si[sg] = mi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float v = sv[0];
        int id = si[0];
        for (int w = 1; w < 8; w++)
            if (better(sv[w], si[w], v, id)) v = sv[w], id = si[w];
        part[(size_t)p * nch + c] = float2(v, as_type<float>(id));
    }
}
// oid[p], oval[p]: the row and value of the best of the parts
kernel void blk_argmax_fin(device const float2 *part [[buffer(0)]], device int *oid [[buffer(1)]], constant int &nch [[buffer(2)]],
                           device float *oval [[buffer(3)]],
                           uint p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = (int)lane; c < nch; c += 32) {
        const float2 q = part[(size_t)p * nch + c];
        const int qi = as_type<int>(q.y);
        if (better(q.x, qi, bv, bi)) bv = q.x, bi = qi;
    }
    const float m = simd_max(bv);
    const int mi = simd_min(bv == m ? bi : 0x7fffffff);
    if (lane == 0) oid[p] = mi, oval[p] = m;
}

// Top kk (<= 64) of position p's values in chunk c: threadgroup of 256, kk rounds of a threadgroup argmax over the values
// not yet taken (each thread keeps its own best not-taken candidate list implicitly by a threshold: (value, index) strictly
// worse than the last pick). Writes cv/ci [p][c][kk] best first. Inputs: rows values y[p][rows] or, in the merge pass
// (merge != 0), the candidates cv/ci of the parts as values with their own indices.
kernel void blk_topk_part(device const float *y [[buffer(0)]], device const int *yi [[buffer(1)]],
                          device float *ov [[buffer(2)]], device int *oi [[buffer(3)]],
                          constant int &rows [[buffer(4)]], constant int &kk [[buffer(5)]], constant int &merge [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int c = (int)tg.x, p = (int)tg.y, nch = (int)ntg.x;
    const int len = (rows + nch - 1) / nch, r0 = c * len, r1 = min(rows, r0 + len);
    device const float *yp = y + (size_t)p * rows;
    device const int *ip = merge ? yi + (size_t)p * rows : nullptr;
    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup float lastv;
    threadgroup int lasti;
    float lv = INFINITY;
    int li = -1;  // the last pick: candidates must be worse than it
    for (int q = 0; q < kk; q++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int r = r0 + (int)t; r < r1; r += 256) {
            const float v = yp[r];
            const int id = merge ? ip[r] : r;
            if (id < 0) continue;
            if (better(lv, li, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
        }
        const float m = simd_max(bv);
        const int mi = simd_min(bv == m ? bi : 0x7fffffff);
        if (lane == 0) sv[sg] = m, si[sg] = mi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float v = sv[0];
            int id = si[0];
            for (int w = 1; w < 8; w++)
                if (better(sv[w], si[w], v, id)) v = sv[w], id = si[w];
            lastv = v, lasti = id;
            ov[((size_t)p * nch + c) * kk + q] = v;
            oi[((size_t)p * nch + c) * kk + q] = id == 0x7fffffff ? -1 : id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lv = lastv, li = lasti;
    }
}

// The head's screening copy at load, in the checkpoint's FP8 layout (so linear's FP8 GEMV reads it): per 32 x 32 tile
// s = 2^ceil(log2(max(amax, 1e-4) / 448)), q = e4m3(w / s) (the CUDA engine's stbl_quant_fp8_tiles). Threadgroup (tc, tr),
// 256 threads, 4 values each.
kernel void blk_head_quant(device const ushort *W [[buffer(0)]], device uchar *Q [[buffer(1)]], device uchar *S [[buffer(2)]],
                           constant int &k [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tc = (int)tg.x, tr = (int)tg.y, nt = k / 32;
    threadgroup float part[8];
    float v[4], amax = 0.0f;
    for (int q = 0; q < 4; q++) {
        const int e = (int)t * 4 + q, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        v[q] = bf16_to_f(W[(size_t)r * k + c]);
        amax = fmax(amax, fabs(v[q]));
    }
    amax = simd_max(amax);
    if ((t & 31) == 0) part[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = 0.0f;
    for (int i = 0; i < 8; i++) amax = fmax(amax, part[i]);
    const float s = pow2_ceil(fmax(amax, 1e-4f) * (1.0f / 448.0f));
    if (t == 0) S[(size_t)tr * nt + tc] = (uchar)(as_type<uint>(s) >> 23);
    for (int q = 0; q < 4; q++) {
        const int e = (int)t * 4 + q, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        Q[(size_t)r * k + c] = e4m3_code(fmin(fmax(v[q] / s, -448.0f), 448.0f));
    }
}

// Each row's bound cb[r] >= |w - q| + gamma (|w| + |q|) (see blk_head_screen in kernels.h), from float sums with a margin
// covering their own rounding. One simdgroup per row.
kernel void blk_head_bound(device const ushort *W [[buffer(0)]], device const uchar *Q [[buffer(1)]], device const uchar *S [[buffer(2)]],
                           device float *cb [[buffer(3)]], constant int &rows [[buffer(4)]], constant int &k [[buffer(5)]],
                           constant float &gamma [[buffer(6)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg * 8 + (int)sg;
    if (r >= rows) return;
    float d2 = 0.0f, w2 = 0.0f, q2 = 0.0f;
    for (int i = (int)lane; i < k; i += 32) {
        const float v = bf16_to_f(W[(size_t)r * k + i]);
        const float qv = e4m3_f(Q[(size_t)r * k + i]) * e8m0_f(S[(size_t)(r / 32) * (k / 32) + i / 32]);
        const float dd = v - qv;
        d2 = fma(dd, dd, d2), w2 = fma(v, v, w2), q2 = fma(qv, qv, q2);
    }
    d2 = simd_sum(d2), w2 = simd_sum(w2), q2 = simd_sum(q2);
    if (lane == 0) cb[r] = (precise::sqrt(d2) + gamma * (precise::sqrt(w2) + precise::sqrt(q2))) * 1.001f + 1e-30f;
}

// z[p][r] = q[r] . x[p] with q the screening copy (E4M3, UE8M0 32 x 32 tiles): one simdgroup per row, lane l takes
// blocks l, l + 32, ...: products added in column order (fma) then scaled and added to its total; then simd_sum.
kernel void blk_head_z(device const uchar *Q [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *x [[buffer(2)]],
                       device float *z [[buffer(3)]], constant int &rows [[buffer(4)]], constant int &k [[buffer(5)]],
                       constant int &np [[buffer(6)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const int r = (int)tg * 8 + (int)sg;
    if (r >= rows) return;
    const int nb = k / 32;
    device const uchar *qr = Q + (size_t)r * k;
    device const uchar *sr = S + (size_t)(r / 32) * nb;
    float acc[MAXP];
    for (int p = 0; p < NB; p++) if (p < np) acc[p] = 0.0f;
    for (int b = (int)lane; b < nb; b += 32) {
        const uint4 c0 = *(device const uint4 *)(qr + b * 32), c1 = *(device const uint4 *)(qr + b * 32 + 16);
        float w[32];
        const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        for (int q = 0; q < 8; q++)
            for (int zz = 0; zz < 4; zz++) w[q * 4 + zz] = e4m3_f((uchar)(cw[q] >> (8 * zz)));
        const float sc = e8m0_f(sr[b]);
        for (int p = 0; p < NB; p++) if (p < np) {
            device const float4 *xp = (device const float4 *)(x + (size_t)p * k + b * 32);
            float s = 0.0f;
            for (int q = 0; q < 8; q++) {
                const float4 a = xp[q];
                s = fma(w[4 * q], a.x, s); s = fma(w[4 * q + 1], a.y, s); s = fma(w[4 * q + 2], a.z, s); s = fma(w[4 * q + 3], a.w, s);
            }
            acc[p] = acc[p] + s * sc;
        }
    }
    for (int p = 0; p < NB; p++) if (p < np) {
        const float v = simd_sum(acc[p]);
        if (lane == 0) z[(size_t)p * rows + r] = v;
    }
}

constant constexpr float kTiny = 1e-30f;  // covers the dot products' underflow (flushed subnormals included)

// xn[p] >= |x[p]| (rounded up by a margin), and per chunk c the greatest lower bound z - cb |x| of its rows: part[p][c].
// grid (nch, np), 256 threads. The norm is recomputed by every threadgroup (k values, cheap) so no extra dispatch.
kernel void blk_screen_lo(device const float *z [[buffer(0)]], device const float *cb [[buffer(1)]], device const float *x [[buffer(2)]],
                          device float *part [[buffer(3)]], device float *xn [[buffer(4)]], constant int &rows [[buffer(5)]],
                          constant int &k [[buffer(6)]], device int *count [[buffer(7)]],  // zeroed here for blk_screen_select
                          uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int c = (int)tg.x, p = (int)tg.y, nch = (int)ntg.x;
    threadgroup float red[8];
    float s = 0.0f;
    for (int i = (int)t; i < k; i += 256) s = fma(x[(size_t)p * k + i], x[(size_t)p * k + i], s);
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float X = precise::sqrt(tot) * 1.001f + 1e-30f;  // >= |x|: the float sum's rounding is far below 1e-3
    if (c == 0 && t == 0) xn[p] = X, count[p] = 0;
    const int len = (rows + nch - 1) / nch, r0 = c * len, r1 = min(rows, r0 + len);
    device const float *zp = z + (size_t)p * rows;
    float a = -INFINITY;
    for (int r = r0 + (int)t; r < r1; r += 256) {
        const float e = cb[r] * X;
        a = fmax(a, (zp[r] - e * 1.0001f) - fabs(zp[r]) * 1e-6f - kTiny);  // rounded down by a margin
    }
    a = simd_max(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread has read red's sums
    if (lane == 0) red[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float m = red[0];
        for (int i = 1; i < 8; i++) m = fmax(m, red[i]);
        part[(size_t)p * nch + c] = m;
    }
}

// The candidates: rows whose upper bound z + cb |x| (rounded up) reaches L, the largest lower bound. cand[p][< cap], count[p].
kernel void blk_screen_select(device const float *z [[buffer(0)]], device const float *cb [[buffer(1)]],
                              device const float *xn [[buffer(2)]], device const float *part [[buffer(3)]],
                              device int *cand [[buffer(4)]], device atomic_int *count [[buffer(5)]],
                              constant int &rows [[buffer(6)]], constant int &nparts [[buffer(7)]], constant int &cap [[buffer(8)]],
                              uint2 gid [[thread_position_in_grid]], uint2 tpg [[threads_per_grid]]) {
    const int p = (int)gid.y;
    float L = -INFINITY;
    for (int i = 0; i < nparts; i++) L = fmax(L, part[(size_t)p * nparts + i]);
    const float X = xn[p];
    device const float *zp = z + (size_t)p * rows;
    for (int r = (int)gid.x; r < rows; r += (int)tpg.x) {
        const float e = cb[r] * X;
        if ((zp[r] + e * 1.0001f) + fabs(zp[r]) * 1e-6f + kTiny >= L) {
            const int i = atomic_fetch_add_explicit(&count[p], 1, memory_order_relaxed);
            if (i < cap) cand[(size_t)p * cap + i] = r;
        }
    }
}

// The candidates' exact values (dot_bf16_row, as blk_gemv_bf16 computes them) and per threadgroup c of position p the best
// (lowest row on ties) of its share: part[p][c] = (value, row bits). More candidates than cap: every row instead (exact).
// grid (nch, np), 256 threads (8 simdgroups); simdgroup s of threadgroup c takes candidates c * 8 + s, + 8 nch, ...
kernel void blk_screen_rows(device const ushort *W [[buffer(0)]], device const float *x [[buffer(1)]],
                            device const int *cand [[buffer(2)]], device const int *count [[buffer(3)]],
                            device float2 *part [[buffer(4)]], constant int &rows [[buffer(5)]], constant int &k [[buffer(6)]],
                            constant int &cap [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const int c = (int)tg.x, p = (int)tg.y, nch = (int)ntg.x;
    const int cnt = count[p];
    const bool all = cnt > cap;
    const int n = all ? rows : cnt;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    device const float *xp = x + (size_t)p * k;
    for (int i = c * 8 + (int)sg; i < n; i += 8 * nch) {
        const int r = all ? i : cand[(size_t)p * cap + i];
        float acc[MAXP];
        dot_bf16_row(W + (size_t)r * k, xp, k, 1, lane, acc);
        if (better(acc[0], r, bv, bi)) bv = acc[0], bi = r;
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0) sv[sg] = bv, si[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int w = 1; w < 8; w++)
            if (better(sv[w], si[w], bv, bi)) bv = sv[w], bi = si[w];
        part[(size_t)p * nch + c] = float2(bv, as_type<float>(bi));
    }
}
// oid[p], oval[p]: the row and value from blk_screen_rows' parts (blk_argmax_fin's reduction)
kernel void blk_screen_fin(device const float2 *part [[buffer(0)]], device int *oid [[buffer(1)]],
                           device float *oval [[buffer(2)]], constant int &nch [[buffer(3)]],
                           uint p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = (int)lane; c < nch; c += 32) {
        const float2 q = part[(size_t)p * nch + c];
        const int qi = as_type<int>(q.y);
        if (better(q.x, qi, bv, bi)) bv = q.x, bi = qi;
    }
    const float m = simd_max(bv);
    const int mi = simd_min(bv == m ? bi : 0x7fffffff);
    if (lane == 0) oid[p] = mi, oval[p] = m;
}
