// DSpark drafter kernels (stbl/mac/dspark). Activations FP32 holding the official BF16 values where the official model
// rounds (bf16r); weights in their stored formats: FP8 E4M3 with 32x32 UE8M0 scales, FP4 E2M1 with per-32 UE8M0 scales,
// BF16. At most 8 positions a call (the engine's kMaxPos).
#include <metal_stdlib>
using namespace metal;

// ---- formats ------------------------------------------------------------------------------------------
inline float bf16r(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
inline float bf16f(ushort b) { return as_type<float>(uint(b) << 16); }
inline float e8m0(uchar s) { return as_type<float>(uint(s) << 23); }  // s = 0 (2^-127) is never a weight scale
// E4M3 through the half with the same bits shifted (its subnormals land on half's normals): times 2^8 for the bias
inline float e4m3(uint b) { return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 7)))) * 256.0f; }
constant float kFp4[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// E2M1 through the half with its bits shifted (exponent 0 lands on half's subnormals): 2^-14 times the value, exactly; the
// 2^14 goes into the block's scale (kFp4Unit)
inline float fp4h(uint w, uint i) {
    const uint n = (w >> (4 * i)) & 15u;
    return float(as_type<half>(ushort(((n & 7u) << 9) | ((n & 8u) << 12))));
}
constant float kFp4Unit = 16384.0f;
// round to E4M3 (nearest even) a value in [-448, 448]
inline float e4m3_round(float v) {
    const float a = fabs(v);
    if (a == 0.0f) return v;
    int e;
    frexp(a, e);
    const int ex = max(e - 1, -6);
    const float step = ldexp(1.0f, ex - 3);
    return copysign(rint(a / step) * step, v);
}
inline float silu(float g) { return g / (1.0f + exp(-g)); }

struct GemvArgs {
    uint R, K, n, xs, ys, grp, round_out, pad;  // rows, columns, positions, x / y position strides, rows per input group (0: none)
};

// ---- dense products ------------------------------------------------------------------------------------
// y[j][r] = sum_k e4m3(W[r][k]) e8m0(S[r / 32][k / 32]) x[j][xoff(r) + k], one simdgroup a pair of rows, 16 bytes a lane a step;
// xoff(r) = (r / grp) * K (wo_a's block-diagonal groups) or 0.
kernel void gemv_fp8(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *x [[buffer(2)]],
                     device float *y [[buffer(3)]], constant GemvArgs &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 8 + sg) * 2;
    if (r0 >= a.R) return;
    const uint nr = min(2u, a.R - r0), K = a.K, kb = K / 32;
    float acc[2][8];
    for (uint q = 0; q < 2; q++)
        for (uint j = 0; j < 8; j++) acc[q][j] = 0.f;
    const uint xoff = a.grp ? (r0 / a.grp) * K : 0;  // a pair never straddles a group (grp even)
    for (uint k0 = lane * 16; k0 < K; k0 += 512) {
        float xv[8][16];
        for (uint j = 0; j < a.n; j++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)j * a.xs + xoff + k0);
            for (uint t = 0; t < 4; t++) {
                const float4 v = xp[t];
                xv[j][4 * t] = v.x, xv[j][4 * t + 1] = v.y, xv[j][4 * t + 2] = v.z, xv[j][4 * t + 3] = v.w;
            }
        }
        for (uint q = 0; q < nr; q++) {
            const ulong r = r0 + q;
            const uint4 wb = *(device const uint4 *)(W + r * K + k0);
            const float sc = e8m0(S[(r / 32) * kb + k0 / 32]);
            float w[16];
            for (uint t = 0; t < 4; t++) {
                const uint u = wb[t];
                w[4 * t] = e4m3(u & 0xff), w[4 * t + 1] = e4m3((u >> 8) & 0xff), w[4 * t + 2] = e4m3((u >> 16) & 0xff), w[4 * t + 3] = e4m3(u >> 24);
            }
            for (uint j = 0; j < a.n; j++) {
                float s = 0.f;
                for (uint i = 0; i < 16; i++) s += w[i] * xv[j][i];
                acc[q][j] += s * sc;
            }
        }
    }
    for (uint q = 0; q < nr; q++)
        for (uint j = 0; j < a.n; j++) {
            const float v = simd_sum(acc[q][j]);
            if (lane == 0) y[(ulong)j * a.ys + r0 + q] = a.round_out ? bf16r(v) : v;
        }
}

// The same products specialized on the position count NP and the rows a simdgroup takes RS (function constants): each lane
// holds its 8 columns of the NP inputs in registers and runs them over RS rows, so a weight byte costs 4 NP / RS bytes of
// activation reads (from the cache) instead of 4 NP / 2. Threadgroups of 8 simdgroups: 8 RS rows.
constant uint NP [[function_constant(0)]];
constant uint RS [[function_constant(1)]];
kernel void gemv_fp8_np(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]], device const float *x [[buffer(2)]],
                        device float *y [[buffer(3)]], constant GemvArgs &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 8 + sg) * RS;
    if (r0 >= a.R) return;
    const uint K = a.K, kb = K / 32;
    float acc[16][8];
    for (uint q = 0; q < RS; q++)
        for (uint j = 0; j < NP; j++) acc[q][j] = 0.f;
    const uint xoff = a.grp ? (r0 / a.grp) * K : 0;  // RS rows never straddle a group (grp % RS == 0)
    for (uint k0 = lane * 8; k0 < K; k0 += 256) {
        float xv[8][8];
        for (uint j = 0; j < NP; j++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)j * a.xs + xoff + k0);
            const float4 u = xp[0], v = xp[1];
            xv[j][0] = u.x, xv[j][1] = u.y, xv[j][2] = u.z, xv[j][3] = u.w, xv[j][4] = v.x, xv[j][5] = v.y, xv[j][6] = v.z, xv[j][7] = v.w;
        }
        for (uint q = 0; q < RS; q++) {
            const ulong r = r0 + q;
            if (r >= a.R) break;
            const uint2 wb = *(device const uint2 *)(W + r * K + k0);
            const float sc = e8m0(S[(r / 32) * kb + k0 / 32]);
            float w[8];
            w[0] = e4m3(wb.x & 0xff), w[1] = e4m3((wb.x >> 8) & 0xff), w[2] = e4m3((wb.x >> 16) & 0xff), w[3] = e4m3(wb.x >> 24);
            w[4] = e4m3(wb.y & 0xff), w[5] = e4m3((wb.y >> 8) & 0xff), w[6] = e4m3((wb.y >> 16) & 0xff), w[7] = e4m3(wb.y >> 24);
            for (uint j = 0; j < NP; j++) {
                float s = 0.f;
                for (uint i = 0; i < 8; i++) s += w[i] * xv[j][i];
                acc[q][j] += s * sc;
            }
        }
    }
    for (uint q = 0; q < RS; q++) {
        if (r0 + q >= a.R) break;
        for (uint j = 0; j < NP; j++) {
            const float v = simd_sum(acc[q][j]);
            if (lane == 0) y[(ulong)j * a.ys + r0 + q] = a.round_out ? bf16r(v) : v;
        }
    }
}
kernel void gemv_bf16_np(device const ushort *W [[buffer(0)]], device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                         constant GemvArgs &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * 8 + sg) * RS;
    if (r0 >= a.R) return;
    float acc[16][8];
    for (uint q = 0; q < RS; q++)
        for (uint j = 0; j < NP; j++) acc[q][j] = 0.f;
    for (uint k0 = lane * 8; k0 < a.K; k0 += 256) {
        float xv[8][8];
        for (uint j = 0; j < NP; j++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)j * a.xs + k0);
            const float4 u = xp[0], v = xp[1];
            xv[j][0] = u.x, xv[j][1] = u.y, xv[j][2] = u.z, xv[j][3] = u.w, xv[j][4] = v.x, xv[j][5] = v.y, xv[j][6] = v.z, xv[j][7] = v.w;
        }
        for (uint q = 0; q < RS; q++) {
            const ulong r = r0 + q;
            if (r >= a.R) break;
            const uint4 wb = *(device const uint4 *)(W + r * a.K + k0);
            float w[8];
            for (uint t = 0; t < 4; t++) w[2 * t] = as_type<float>(wb[t] << 16), w[2 * t + 1] = as_type<float>(wb[t] & 0xffff0000u);
            for (uint j = 0; j < NP; j++) {
                float s = 0.f;
                for (uint i = 0; i < 8; i++) s += w[i] * xv[j][i];
                acc[q][j] += s;
            }
        }
    }
    for (uint q = 0; q < RS; q++) {
        if (r0 + q >= a.R) break;
        for (uint j = 0; j < NP; j++) {
            const float v = simd_sum(acc[q][j]);
            if (lane == 0) y[(ulong)j * a.ys + r0 + q] = a.round_out ? bf16r(v) : v;
        }
    }
}

// y[j][r] = sum_k bf16(W[r][k]) x[j][k], one simdgroup a row, 8 values a lane a step.
kernel void gemv_bf16(device const ushort *W [[buffer(0)]], device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                      constant GemvArgs &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong r = tg * 8 + sg;
    if (r >= a.R) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint k0 = lane * 8; k0 < a.K; k0 += 256) {
        const uint4 wb = *(device const uint4 *)(W + r * a.K + k0);
        float w[8];
        for (uint t = 0; t < 4; t++) w[2 * t] = as_type<float>(wb[t] << 16), w[2 * t + 1] = as_type<float>(wb[t] & 0xffff0000u);
        for (uint j = 0; j < a.n; j++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)j * a.xs + k0);
            const float4 u = xp[0], v = xp[1];
            acc[j] += w[0] * u.x + w[1] * u.y + w[2] * u.z + w[3] * u.w + w[4] * v.x + w[5] * v.y + w[6] * v.z + w[7] * v.w;
        }
    }
    for (uint j = 0; j < a.n; j++) {
        const float v = simd_sum(acc[j]);
        if (lane == 0) y[(ulong)j * a.ys + r] = a.round_out ? bf16r(v) : v;
    }
}

// ---- routed experts (FP4) ---------------------------------------------------------------------------
struct ExpArgs {
    ulong slot;        // bytes a slot (one expert: w1, w3, w2 each codes then scales)
    ulong w1, w1s, w3, w3s, w2, w2s;  // offsets in a slot
    uint dim, inter, K, P;            // hidden, intermediate, top k, pairs (positions * K)
    float limit, pad0;
};

// The routed experts grouped by expert: groups[0] = U distinct experts, then per group u (10 ints): its expert, its pair
// count, its pairs p = position * K + rank (positions ascending). Threadgroup (row block, u): the expert's rows are read
// once for all its pairs.
// Gate and up of group u on xq (the FP8-quantized FFN input), SwiGLU with the clamps, times each pair's routing weight,
// BF16 (the official Expert: w1 / w3 outputs BF16, x = weight * silu(gate) * up, .to(bf16)) into mid[p].
kernel void expert_gate_up(device const uchar *E [[buffer(0)]], device const int *groups [[buffer(1)]], device const float *wts [[buffer(2)]],
                           device const float *xq [[buffer(3)]], device float *mid [[buffer(4)]], constant ExpArgs &a [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 8 + sg, u = tg.y;
    if (r >= a.inter || u >= uint(groups[0])) return;
    device const int *g = groups + 1 + u * 10;
    const uint cnt = uint(g[1]);
    device const uchar *slot = E + (ulong)g[0] * a.slot;
    const uint rb = a.dim / 2, nb = a.dim / 32;
    device const uchar *c1 = slot + a.w1 + (ulong)r * rb, *c3 = slot + a.w3 + (ulong)r * rb;
    device const uchar *s1 = slot + a.w1s + (ulong)r * nb, *s3 = slot + a.w3s + (ulong)r * nb;
    float ga[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ua[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint b = lane; b < nb; b += 32) {
        const uint4 q1 = *(device const uint4 *)(c1 + b * 16), q3 = *(device const uint4 *)(c3 + b * 16);
        const float sc1 = e8m0(s1[b]) * kFp4Unit, sc3 = e8m0(s3[b]) * kFp4Unit;
        float v1[32], v3[32];  // the block's 32 values of each, decoded once for all the group's pairs
        for (uint t = 0; t < 4; t++)
            for (uint i = 0; i < 8; i++) v1[8 * t + i] = fp4h(q1[t], i), v3[8 * t + i] = fp4h(q3[t], i);
        for (uint c = 0; c < cnt; c++) {
            device const float4 *xp = (device const float4 *)(xq + (ulong)(g[2 + c] / a.K) * a.dim + b * 32);
            float a1 = 0.f, a3 = 0.f;
            for (uint t = 0; t < 8; t++) {
                const float4 x = xp[t];
                a1 += v1[4 * t] * x.x + v1[4 * t + 1] * x.y + v1[4 * t + 2] * x.z + v1[4 * t + 3] * x.w;
                a3 += v3[4 * t] * x.x + v3[4 * t + 1] * x.y + v3[4 * t + 2] * x.z + v3[4 * t + 3] * x.w;
            }
            ga[c] += a1 * sc1, ua[c] += a3 * sc3;
        }
    }
    for (uint c = 0; c < cnt; c++) {
        float gv = simd_sum(ga[c]), uv = simd_sum(ua[c]);
        if (lane == 0) {
            const uint p = uint(g[2 + c]);
            gv = bf16r(gv), uv = bf16r(uv);
            if (a.limit > 0) uv = clamp(uv, -a.limit, a.limit), gv = min(gv, a.limit);
            mid[(ulong)p * a.inter + r] = bf16r(wts[p] * (silu(gv) * uv));
        }
    }
}

// eo[p][r] = bf16(w2 row r of group u's expert . midq[p]) for each pair p of the group
kernel void expert_down(device const uchar *E [[buffer(0)]], device const int *groups [[buffer(1)]], device const float *midq [[buffer(3)]],
                        device float *eo [[buffer(4)]], constant ExpArgs &a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 8 + sg, u = tg.y;
    if (r >= a.dim || u >= uint(groups[0])) return;
    device const int *g = groups + 1 + u * 10;
    const uint cnt = uint(g[1]);
    device const uchar *slot = E + (ulong)g[0] * a.slot;
    const uint rb = a.inter / 2, nb = a.inter / 32;
    device const uchar *c2 = slot + a.w2 + (ulong)r * rb, *s2 = slot + a.w2s + (ulong)r * nb;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint b = lane; b < nb; b += 32) {
        const uint4 q = *(device const uint4 *)(c2 + b * 16);
        const float sc = e8m0(s2[b]) * kFp4Unit;
        float v[32];
        for (uint t = 0; t < 4; t++)
            for (uint i = 0; i < 8; i++) v[8 * t + i] = fp4h(q[t], i);
        for (uint c = 0; c < cnt; c++) {
            device const float4 *xp = (device const float4 *)(midq + (ulong)g[2 + c] * a.inter + b * 32);
            float s = 0.f;
            for (uint t = 0; t < 8; t++) {
                const float4 x = xp[t];
                s += v[4 * t] * x.x + v[4 * t + 1] * x.y + v[4 * t + 2] * x.z + v[4 * t + 3] * x.w;
            }
            acc[c] += s * sc;
        }
    }
    for (uint c = 0; c < cnt; c++) {
        const float v = simd_sum(acc[c]);
        if (lane == 0) eo[(ulong)g[2 + c] * a.dim + r] = bf16r(v);
    }
}

inline void route_one(device const float *sc, device const float *bias, device int *ids, device float *wts, uint E, uint K, uint n, float scale,
                      uint j);
// The router: scores [n][E] (the gate's FP32 products) -> sqrt(softplus), top K of score + bias (ties to the lower index),
// weights score / (sum in rank order + 1e-20) * route_scale. One thread a position.
kernel void route_topk(device const float *sc [[buffer(0)]], device const float *bias [[buffer(1)]], device int *ids [[buffer(2)]],
                       device float *wts [[buffer(3)]], constant uint4 &a [[buffer(4)]], constant float &scale [[buffer(5)]],
                       device int *groups [[buffer(6)]], uint j [[thread_position_in_threadgroup]]) {
    const uint E = a.x, K = a.y, n = a.z;
    route_one(sc, bias, ids, wts, E, K, n, scale, j);
    threadgroup_barrier(mem_flags::mem_device);
    if (j != 0) return;
    // the distinct experts in order of first use, each with its pairs
    int U = 0;
    for (uint p = 0; p < n * K; p++) {
        const int e = ids[p];
        int u = 0;
        while (u < U && groups[1 + u * 10] != e) u++;
        if (u == U) groups[1 + u * 10] = e, groups[2 + u * 10] = 0, U++;
        const int c = groups[2 + u * 10]++;
        groups[3 + u * 10 + c] = int(p);
    }
    groups[0] = U;
}
inline void route_one(device const float *sc, device const float *bias, device int *ids, device float *wts, uint E, uint K, uint n, float scale,
                      uint j) {
    if (j >= n) return;
    device const float *s = sc + (ulong)j * E;
    float v[8];
    int id[8];
    for (uint i = 0; i < K; i++) v[i] = -INFINITY, id[i] = 0x7fffffff;
    for (uint e = 0; e < E; e++) {
        const float x = s[e];
        float sp;
        if (x > 20.0f) sp = x;
        else {
            const float t = exp(x), u = 1.0f + t;
            sp = u == 1.0f ? t : log(u) * (t / (u - 1.0f));  // log1p(t)
        }
        const float score = sqrt(sp), key = score + bias[e];
        // insert (key, e) into the sorted list; equal keys keep the lower index first
        if (!(key > v[K - 1])) continue;
        uint q = K - 1;
        while (q > 0 && key > v[q - 1]) {
            v[q] = v[q - 1], id[q] = id[q - 1];
            q--;
        }
        v[q] = key, id[q] = int(e);
    }
    float sum = 0.f, sv[8];
    for (uint i = 0; i < K; i++) {
        const float x = s[id[i]];
        const float t = exp(x), u = 1.0f + t;
        const float sp = x > 20.0f ? x : (u == 1.0f ? t : log(u) * (t / (u - 1.0f)));
        sv[i] = sqrt(sp), sum += sv[i];
    }
    for (uint i = 0; i < K; i++) {
        float w = sv[i];
        w /= sum + 1e-20f;
        w *= scale;
        ids[j * K + i] = id[i], wts[j * K + i] = w;
    }
}

// out[j][d] = bf16(sum over ranks of eo + shared)
kernel void moe_sum(device const float *eo [[buffer(0)]], device const float *sh [[buffer(1)]], device float *out [[buffer(2)]],
                    constant uint4 &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint dim = a.x, K = a.y, d = g.x, j = g.y;
    if (d >= dim) return;
    float v = 0.f;
    for (uint i = 0; i < K; i++) v += eo[((ulong)j * K + i) * dim + d];
    out[(ulong)j * dim + d] = bf16r(v + sh[(ulong)j * dim + d]);
}

// the shared expert's SwiGLU: mid = bf16(silu(min(g, l)) * clamp(u, -l, l))
kernel void swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]], device float *mid [[buffer(2)]],
                   constant float &limit [[buffer(3)]], constant uint &count [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float gv = g[i], uv = u[i];
    if (limit > 0) uv = clamp(uv, -limit, limit), gv = min(gv, limit);
    mid[i] = bf16r(silu(gv) * uv);
}

// ---- elementwise ------------------------------------------------------------------------------------
// act_quant(x, 32, ue8m0, inplace): one simdgroup a block of 32 (count % 32 == 0)
kernel void act_quant(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &count [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    const float v = i < count ? x[i] : 0.f;
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) ? 1 : 0);
    const float s = ldexp(1.0f, e);
    if (i < count) y[i] = bf16r(e4m3_round(clamp(v / s, -448.0f, 448.0f)) * s);
}

// RMSNorm: out = bf16(w * (x * rsqrt(mean(x^2) + eps))), one threadgroup a row
kernel void rms_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
                     constant uint &dim [[buffer(3)]], constant float &eps [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    device const float *xr = x + (ulong)row * dim;
    float s = 0.f;
    for (uint i = tid; i < dim; i += tpg) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < (tpg + 31) / 32 ? part[lane] : 0.f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(part[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) out[(ulong)row * dim + i] = bf16r(w[i] * (xr[i] * r));
}

// RoPE on the last `rope` dims of each head: adjacent pairs times (cos, sin) of position j (cs [n][rope]: cos, sin pairs),
// conjugated when inverse; BF16
struct RopeArgs {
    uint xs, heads, width, rope, inverse, n;
};
kernel void rope(device float *x [[buffer(0)]], device const float *cs [[buffer(1)]], constant RopeArgs &a [[buffer(2)]],
                 uint2 g [[thread_position_in_grid]]) {
    const uint pairs = a.rope / 2, i = g.x, j = g.y;
    if (i >= a.heads * pairs || j >= a.n) return;
    const uint h = i / pairs, p = i % pairs;
    device float *v = x + (ulong)j * a.xs + (ulong)h * a.width + (a.width - a.rope) + 2 * p;
    const float c = cs[j * a.rope + 2 * p], s0 = cs[j * a.rope + 2 * p + 1], s = a.inverse ? -s0 : s0;
    const float x0 = v[0], x1 = v[1];
    v[0] = bf16r(x0 * c - x1 * s);
    v[1] = bf16r(x0 * s + x1 * c);
}

// ---- hyper-connections -------------------------------------------------------------------------------
// part[j][m][c] = fn[m] . x[j] over column chunk c of HC_CH (m < mix), part[j][mix][c] = x[j] . x[j] over the chunk
// (x: [n][hc * dim]); threadgroup (m, c). hc_split adds the chunks in order.
constant uint HC_CH = 16;
kernel void hc_dot(device const float *x [[buffer(0)]], device const float *fn [[buffer(1)]], device float *part [[buffer(2)]],
                   constant uint4 &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint N = a.x, mix = a.y, n = a.z, m = tg.x, c = tg.y, tid = tid2.x;
    const uint n4 = N / 4, per = n4 / HC_CH, i0 = c * per, i1 = c + 1 == HC_CH ? n4 : i0 + per;
    threadgroup float red[8][8];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    device const float4 *f4 = (device const float4 *)(fn + (ulong)m * N);
    for (uint i = i0 + tid; i < i1; i += 256) {
        const float4 fv0 = m < mix ? f4[i] : float4(0.f);
        for (uint j = 0; j < n; j++) {
            const float4 xv = ((device const float4 *)(x + (ulong)j * N))[i];
            const float4 fv = m < mix ? fv0 : xv;
            acc[j] += fv.x * xv.x + fv.y * xv.y + fv.z * xv.z + fv.w * xv.w;
        }
    }
    for (uint j = 0; j < n; j++) {
        const float s = simd_sum(acc[j]);
        if (lane == 0) red[sg][j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) {
        float t = 0.f;
        for (uint w = 0; w < 8; w++) t += red[w][tid];
        part[(tid * 32 + m) * HC_CH + c] = t;
    }
}

// The official hc_split_sinkhorn after the mixes' products: one thread a position.
struct HcArgs {
    uint hc, dim, iters, n;
    float norm_eps, hc_eps, pad0, pad1;
};
kernel void hc_split(device const float *part [[buffer(0)]], device const float *scale [[buffer(1)]], device const float *base [[buffer(2)]],
                     device float *pre [[buffer(3)]], device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                     constant HcArgs &a [[buffer(6)]], uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // one simdgroup a position: lane m < mix + 1 adds its chunks; lane r * hc + q holds comb[r][q] (rows and columns gathered
    // by shuffles, added in index order as the reference's loops)
    const uint hc = a.hc, mix = (2 + hc) * hc;
    float mine = 0.f;
    if (lane <= mix)
        for (uint c = 0; c < HC_CH; c++) mine += part[(j * 32 + lane) * HC_CH + c];
    const float ss = simd_shuffle(mine, ushort(mix));
    const float sq = rsqrt(ss / float(hc * a.dim) + a.norm_eps);
    const float m_pre = simd_shuffle(mine, ushort(min(lane, 31u))), m_post = simd_shuffle(mine, ushort(min(lane + hc, 31u)));
    if (lane < hc) {
        pre[j * hc + lane] = 1.0f / (1.0f + exp(-(m_pre * sq * scale[0] + base[lane]))) + a.hc_eps;
        post[j * hc + lane] = 2.0f / (1.0f + exp(-(m_post * sq * scale[1] + base[lane + hc])));
    }
    const bool on = lane < hc * hc;
    const uint r = on ? lane / hc : 0, q = on ? lane % hc : 0;
    const float mc = simd_shuffle(mine, ushort(min(2 * hc + lane, 31u)));
    float cv = on ? mc * sq * scale[2] + base[2 * hc + lane] : 0.f;
    float mx = -INFINITY;
    for (uint k = 0; k < hc; k++) mx = max(mx, simd_shuffle(cv, ushort(r * hc + k)));
    cv = exp(cv - mx);
    float sum = 0.f;
    for (uint k = 0; k < hc; k++) sum += simd_shuffle(cv, ushort(r * hc + k));
    cv = cv / sum + a.hc_eps;
    for (uint it = 0; it < a.iters; it++) {
        if (it > 0) {
            sum = 0.f;
            for (uint k = 0; k < hc; k++) sum += simd_shuffle(cv, ushort(r * hc + k));
            cv /= sum + a.hc_eps;
        }
        sum = 0.f;
        for (uint k = 0; k < hc; k++) sum += simd_shuffle(cv, ushort(k * hc + q));
        cv /= sum + a.hc_eps;
    }
    if (on) comb[j * hc * hc + lane] = cv;
}

// out[j][d] = bf16(sum_c pre[j][c] x[j][c][d])
kernel void hc_pre(device const float *x [[buffer(0)]], device const float *pre [[buffer(1)]], device float *out [[buffer(2)]],
                   constant uint2 &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint hc = a.x, dim = a.y, d = g.x, j = g.y;
    if (d >= dim) return;
    float s = 0.f;
    for (uint c = 0; c < hc; c++) s += pre[j * hc + c] * x[((ulong)j * hc + c) * dim + d];
    out[(ulong)j * dim + d] = bf16r(s);
}

// out[j][c][d] = bf16(post[j][c] sub[j][d] + sum_a comb[j][a][c] res[j][a][d])
kernel void hc_post(device const float *sub [[buffer(0)]], device const float *res [[buffer(1)]], device const float *post [[buffer(2)]],
                    device const float *comb [[buffer(3)]], device float *out [[buffer(4)]], constant uint2 &a [[buffer(5)]],
                    uint2 g [[thread_position_in_grid]]) {
    const uint hc = a.x, dim = a.y, i = g.x, j = g.y;
    if (i >= hc * dim) return;
    const uint c = i / dim, d = i % dim;
    float s = 0.f;
    for (uint q = 0; q < hc; q++) s += comb[j * hc * hc + q * hc + c] * res[((ulong)j * hc + q) * dim + d];
    out[((ulong)j * hc + c) * dim + d] = bf16r(post[j * hc + c] * sub[(ulong)j * dim + d] + s);
}

// The embedding rows of the block's tokens into each of the hc copies
kernel void embed(device const ushort *table [[buffer(0)]], device const int *tok [[buffer(1)]], device float *h [[buffer(2)]],
                  constant uint2 &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint hc = a.x, dim = a.y, d = g.x, j = g.y;
    if (d >= dim) return;
    const float v = bf16f(table[(ulong)tok[j] * dim + d]);
    for (uint c = 0; c < hc; c++) h[((ulong)j * hc + c) * dim + d] = v;
}

// The draft head's input from the target: mh[ring row of position][t] = bf16(mean of the hc copies of the stream h[j]) for target layer t
struct MeanArgs {
    uint hc, dim, t, T, row0, n, rows, pad;  // rows: the ring's (row (row0 + j) % rows)
};
kernel void hc_mean(device const float *h [[buffer(0)]], device float *mh [[buffer(1)]], constant MeanArgs &a [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
    const uint d = g.x, j = g.y;
    if (d >= a.dim || j >= a.n) return;
    float s = 0.f;
    for (uint c = 0; c < a.hc; c++) s += h[((ulong)j * a.hc + c) * a.dim + d];
    mh[((ulong)((a.row0 + j) % a.rows) * a.T + a.t) * a.dim + d] = bf16r(s / float(a.hc));
}

// rows j of src into rows slot[j] of dst (width floats each)
kernel void scatter_rows(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], device const int *slot [[buffer(2)]],
                         constant uint &width [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= width) return;
    dst[(ulong)slot[g.y] * width + g.x] = src[(ulong)g.y * width + g.x];
}

// ---- attention ---------------------------------------------------------------------------------------
// Query j, heads 8g .. 8g + 7 (a simdgroup a head for the softmax): keys = the window slots 0 .. nwin - 1 then the block's n
// rows (k and v the same vector: MQA, so a row loaded once serves the 8 heads), softmax with each head's sink, BF16
// probabilities times v (the official kernel casts them to BF16 for the PV product), BF16 out.
struct AttnArgs {
    uint heads, d, nwin, n;
    float scale, pad0, pad1, pad2;
};
kernel void attn(device const float *q [[buffer(0)]], device const float *win [[buffer(1)]], device const float *kvs [[buffer(2)]],
                 device const float *sink [[buffer(3)]], device float *o [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h0 = tg.x * 8, j = tg.y, D = a.d, nk = a.nwin + a.n, tid = tid2.x;
    threadgroup float qs[8][512];
    threadgroup float sc[8][160];
    threadgroup float den[8];
    for (uint i = tid; i < 8 * D; i += 256) qs[i / D][i % D] = q[((ulong)j * a.heads + h0 + i / D) * D + i % D];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < nk; t += 8) {
        device const float *row = t < a.nwin ? win + (ulong)t * D : kvs + (ulong)(t - a.nwin) * D;
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint i = lane; i < D; i += 32) {
            const float v = row[i];
            for (uint h = 0; h < 8; h++) s[h] += qs[h][i] * v;
        }
        for (uint h = 0; h < 8; h++) {
            const float v = simd_sum(s[h]);
            if (lane == 0) sc[h][t] = v * a.scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // simdgroup sg: head h0 + sg
        float m = -1e30f;
        for (uint t = lane; t < nk; t += 32) m = max(m, sc[sg][t]);
        m = simd_max(m);
        float sum = 0.f;
        for (uint t = lane; t < nk; t += 32) {
            const float p = exp(sc[sg][t] - m);
            sum += p;
            sc[sg][t] = bf16r(p);
        }
        sum = simd_sum(sum);
        if (lane == 0) den[sg] = sum + exp(sink[h0 + sg] - m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 256) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint t = 0; t < nk; t++) {
            device const float *row = t < a.nwin ? win + (ulong)t * D : kvs + (ulong)(t - a.nwin) * D;
            const float v = row[i];
            for (uint h = 0; h < 8; h++) acc[h] += sc[h][t] * v;
        }
        for (uint h = 0; h < 8; h++) o[((ulong)j * a.heads + h0 + h) * D + i] = bf16r(acc[h] / den[h]);
    }
}

// ---- the draft's pick ----
// The Markov context of draft k on the device: the BF16 embedding row of the token before it (the round's token for k = 0,
// else the id draft k - 1 picked), so that the picks chain on the GPU with no host round trip.
kernel void markov_ctx(device const ushort *table [[buffer(0)]], device const int *tok [[buffer(1)]], device const int *pick [[buffer(2)]],
                       device float *ctx [[buffer(3)]], constant uint2 &a [[buffer(4)]], uint d [[thread_position_in_grid]]) {
    const uint R = a.x, k = a.y;
    if (d >= R) return;
    const int id = k == 0 ? tok[0] : pick[k - 1];
    ctx[k * R + d] = bf16f(table[(ulong)id * R + d]);
}
// row + bias over V: the argmax (ties to the lower id) and the top two values; one threadgroup of 1024
inline void amax2_merge(thread float &v, thread int &i, thread float &v2, float bv, int bi, float bv2) {
    if (bv > v || (bv == v && bi < i)) {
        v2 = max(v, bv2), v = bv, i = bi;
    } else {
        v2 = max(v2, bv);
    }
}
kernel void argmax2(device const float *row [[buffer(0)]], device const float *bias [[buffer(1)]], device int *out_id [[buffer(2)]],
                    device float *out_v [[buffer(3)]], constant uint &V [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32], sv2[32];
    threadgroup int si[32];
    float v = -INFINITY, v2 = -INFINITY;
    int id = 0x7fffffff;
    for (uint e = tid; e < V; e += 1024) amax2_merge(v, id, v2, row[e] + bias[e], int(e), -INFINITY);
    for (uint o = 16; o > 0; o >>= 1) {
        const float bv = simd_shuffle_down(v, o), bv2 = simd_shuffle_down(v2, o);
        const int bi = simd_shuffle_down(id, o);
        if (lane + o < 32) amax2_merge(v, id, v2, bv, bi, bv2);
    }
    if (lane == 0) sv[sg] = v, si[sg] = id, sv2[sg] = v2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        v = sv[lane], id = si[lane], v2 = sv2[lane];
        for (uint o = 16; o > 0; o >>= 1) {
            const float bv = simd_shuffle_down(v, o), bv2 = simd_shuffle_down(v2, o);
            const int bi = simd_shuffle_down(id, o);
            if (lane + o < 32) amax2_merge(v, id, v2, bv, bi, bv2);
        }
        if (lane == 0) *out_id = id, out_v[0] = v, out_v[1] = v2;
    }
}

// ---- the draft head's MXFP4 screen (the CUDA engine's STBL_DS_SCREEN, ops/draft_screen.cu) -----------------------------
// At load: the FP8 copy (32 x 32 tiles) as MXFP4 (codes [V][k / 2], value 2i in the low nibble; UE8M0 scales [V][k / 32]),
// one simdgroup a 32-value block; and per row the bound cb[r] of |q8_r - q4_r| (Cauchy-Schwarz with the FP32 roundings),
// one simdgroup a row. Per draft: A = the MXFP4 copy's scores (linear's FP4 gemv); per pick, the rows whose window
// A + B +- c cb |xq| reaches the second-largest window bottom are computed exactly from the FP8 copy, and their argmax and
// top two are the pick (c = 0.1, the drafter's calibration: a window, not a proof, as the CUDA engine's).
inline float fp4_round(float a) {  // |v| <= 6 to E2M1, nearest (ties to the even code)
    return a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f : a < 1.75f ? 1.5f : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
}
kernel void quant_mx4(device const uchar *q [[buffer(0)]], device const uchar *scale [[buffer(1)]], device uchar *codes [[buffer(2)]],
                      device uchar *s4 [[buffer(3)]], constant uint2 &a [[buffer(4)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = a.x, k = a.y, nblk = k / 32;
    const ulong b = gid / 32;
    if (b >= (ulong)rows * nblk) return;
    const uint r = uint(b / nblk), kb = uint(b % nblk);
    const float v = e4m3(q[b * 32 + lane]) * e8m0(scale[(ulong)(r / 32) * nblk + kb]);
    const float am = max(simd_max(fabs(v)), 6.f * exp2(-126.f));
    const uint bits = as_type<uint>(am * (1.0f / 6.0f));
    const int e = int((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) ? 1 : 0);
    const float sc = ldexp(1.0f, e);
    const float m = fp4_round(min(fabs(v) / sc, 6.f));
    uint c = m <= 2.f ? uint(m * 2.f) : (m <= 4.f ? uint(m) + 2u : 7u);
    if (v < 0.f && m > 0.f) c |= 8u;
    const uint hi = simd_shuffle_down(c, 1);
    if (!(lane & 1)) codes[b * 16 + lane / 2] = uchar(c | hi << 4);
    if (lane == 0) s4[b] = uchar(e + 127);
}
kernel void ds_bound(device const uchar *q [[buffer(0)]], device const uchar *scale [[buffer(1)]], device const uchar *codes [[buffer(2)]],
                     device const uchar *s4 [[buffer(3)]], device float *cb [[buffer(4)]], constant uint2 &a [[buffer(5)]],
                     uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = a.x, k = a.y, nblk = k / 32, r = gid / 32;
    if (r >= rows) return;
    float d2 = 0.f, a2 = 0.f, b2 = 0.f;
    for (uint i = lane; i < k; i += 32) {
        const float x = e4m3(q[(ulong)r * k + i]) * e8m0(scale[(ulong)(r / 32) * nblk + i / 32]);
        const uchar cc = codes[((ulong)r * k + i) / 2];
        const float y = kFp4[(i & 1) ? cc >> 4 : cc & 15] * e8m0(s4[(ulong)r * nblk + i / 32]);
        d2 += (x - y) * (x - y), a2 += x * x, b2 += y * y;
    }
    d2 = simd_sum(d2), a2 = simd_sum(a2), b2 = simd_sum(b2);
    if (lane == 0) {
        const float n = float(k / 32 + 8), u = 1.0f / 16777216.0f, gamma = n * u / (1 - n * u);
        cb[r] = (sqrt(d2) + gamma * (sqrt(a2) + sqrt(b2))) * (1.0f + 1e-4f);  // FP32 here (no FP64 on the GPU): a margin up
    }
}
// |xq_j| rounded up, one threadgroup a row
kernel void row_norm(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant uint &k [[buffer(2)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    float s = 0.f;
    for (uint i = tid; i < k; i += 256) s += x[(ulong)row * k + i] * x[(ulong)row * k + i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.f;
        for (uint w = 0; w < 8; w++) t += part[w];
        out[row] = sqrt(t) * (1.0f + 1e-5f);
    }
}
struct ScreenArgs {
    uint rows, k, nparts, pad;
    float c, pad0, pad1, pad2;
};
inline void top2_merge(thread float &v1, thread float &v2, float w1, float w2) {
    const float lo = min(v1, w1);
    v1 = max(v1, w1), v2 = max(lo, max(v2, w2));
}
// per threadgroup the two largest window bottoms A + B - c cb X of its rows -> part[2 tg], part[2 tg + 1]
kernel void ds_lo(device const float *A [[buffer(0)]], device const float *bias [[buffer(1)]], device const float *cb [[buffer(2)]],
                  device const float *xnorm [[buffer(3)]], device float *part [[buffer(4)]], constant ScreenArgs &a [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const float X = a.c * xnorm[0];
    float v1 = -INFINITY, v2 = -INFINITY;
    for (uint r = tg * 256 + tid; r < a.rows; r += a.nparts * 256) top2_merge(v1, v2, A[r] + bias[r] - cb[r] * X, -INFINITY);
    for (uint o = 16; o > 0; o >>= 1) top2_merge(v1, v2, simd_shuffle_xor(v1, o), simd_shuffle_xor(v2, o));
    threadgroup float s1[8], s2[8];
    if (lane == 0) s1[sg] = v1, s2[sg] = v2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 1; i < 8; i++) top2_merge(v1, v2, s1[i], s2[i]);
        part[2 * tg] = v1, part[2 * tg + 1] = v2;
    }
}
// the candidates: rows whose window top A + B + c cb X reaches the second-largest bottom -> cand[count++]
kernel void ds_select(device const float *A [[buffer(0)]], device const float *bias [[buffer(1)]], device const float *cb [[buffer(2)]],
                      device const float *xnorm [[buffer(3)]], device const float *part [[buffer(4)]], constant ScreenArgs &a [[buffer(5)]],
                      device int *cand [[buffer(6)]], device atomic_int *count [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float T;
    if (tid == 0) {
        float v1 = -INFINITY, v2 = -INFINITY;
        for (uint p = 0; p < a.nparts; p++) top2_merge(v1, v2, part[2 * p], part[2 * p + 1]);
        T = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float X = a.c * xnorm[0], t = T;
    for (uint r = tg * 256 + tid; r < a.rows; r += a.nparts * 256)
        if (A[r] + bias[r] + cb[r] * X >= t) cand[atomic_fetch_add_explicit(count, 1, memory_order_relaxed)] = int(r);
}
// the candidates' exact values from the FP8 copy (per 32-value block: products, times the tile scale) + bias; one
// simdgroup a candidate
kernel void ds_rows(device const uchar *w [[buffer(0)]], device const uchar *scale [[buffer(1)]], device const float *x [[buffer(2)]],
                    device const float *bias [[buffer(3)]], device const int *cand [[buffer(4)]], device const int *count [[buffer(5)]],
                    device float *val [[buffer(6)]], constant ScreenArgs &a [[buffer(7)]], uint gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint nthreads [[threads_per_grid]]) {
    const uint nblk = a.k / 32, cnt = uint(count[0]);
    for (uint i = gid / 32; i < cnt; i += nthreads / 32) {
        const uint r = uint(cand[i]);
        device const uchar *wr = w + (ulong)r * a.k;
        float acc = 0.f;
        for (uint kb = lane; kb < nblk; kb += 32) {
            const uint4 b0 = *(device const uint4 *)(wr + kb * 32), b1 = *(device const uint4 *)(wr + kb * 32 + 16);
            device const float4 *xp = (device const float4 *)(x + kb * 32);
            float s = 0.f;
            for (uint t = 0; t < 8; t++) {
                const uint u = t < 4 ? b0[t] : b1[t - 4];
                const float4 xv = xp[t];
                s += e4m3(u & 0xff) * xv.x + e4m3((u >> 8) & 0xff) * xv.y + e4m3((u >> 16) & 0xff) * xv.z + e4m3(u >> 24) * xv.w;
            }
            acc += s * e8m0(scale[(ulong)(r / 32) * nblk + kb]);
        }
        acc = simd_sum(acc);
        if (lane == 0) val[i] = acc + bias[r];
    }
}
// argmax (ties to the lower id) and top two over the candidates; one threadgroup of 1024
kernel void ds_reduce(device const float *val [[buffer(0)]], device const int *cand [[buffer(1)]], device const int *count [[buffer(2)]],
                      device int *out_id [[buffer(3)]], device float *out_v [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32], sv2[32];
    threadgroup int si[32];
    const uint cnt = uint(count[0]);
    float v = -INFINITY, v2 = -INFINITY;
    int id = 0x7fffffff;
    for (uint i = tid; i < cnt; i += 1024) amax2_merge(v, id, v2, val[i], cand[i], -INFINITY);
    for (uint o = 16; o > 0; o >>= 1) {
        const float bv = simd_shuffle_down(v, o), bv2 = simd_shuffle_down(v2, o);
        const int bi = simd_shuffle_down(id, o);
        if (lane + o < 32) amax2_merge(v, id, v2, bv, bi, bv2);
    }
    if (lane == 0) sv[sg] = v, si[sg] = id, sv2[sg] = v2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        v = sv[lane], id = si[lane], v2 = sv2[lane];
        for (uint o = 16; o > 0; o >>= 1) {
            const float bv = simd_shuffle_down(v, o), bv2 = simd_shuffle_down(v2, o);
            const int bi = simd_shuffle_down(id, o);
            if (lane + o < 32) amax2_merge(v, id, v2, bv, bi, bv2);
        }
        if (lane == 0) *out_id = id == 0x7fffffff ? 0 : id, out_v[0] = v, out_v[1] = v2;
    }
}
