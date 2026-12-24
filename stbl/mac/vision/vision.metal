// The vision tower's kernels (stbl/mac/vision): DeepSeek-V4.1's ViT + Aligner as models/deepseek_v41/vision_cuda.cu
// computes it, in the same BF16 roundings. The dense products are the prefill module's pf_gemm (BF16 x BF16 on the
// matrix units, FP32 sums); this file has the element-wise steps and the bidirectional attention.
//
// Layouts: activations row-major [N][cols] (N the image's ViT patches); Q, K, V head-major [heads][Np][64] (Np = N
// rounded up to 64, the rows past N zero); the attention writes O row-major [N][heads * 64] (the CUDA engine's hnd_to_nhd
// folded in).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bf16r(float v) { return float(bfloat(v)); }  // round to BF16, nearest even

// patches FP32 [N][k] -> BF16 [N][kp] (columns k .. kp - 1 zero: pf_gemm takes K % 64 == 0)
kernel void v_patches_bf16(device const float *src [[buffer(0)]], device bfloat *dst [[buffer(1)]], constant uint3 &p [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {  // p: N, k, kp
    const uint r = i / p.z, c = i % p.z;
    if (r >= p.x) return;
    dst[i] = c < p.y ? bfloat(src[(size_t)r * p.y + c]) : bfloat(0.f);
}

// x[r][c] = bf16(y[r][c] + bias[c]) (nn.Linear: the bias added in FP32 to the FP32 product, rounded once)
kernel void v_bias(device const float *y [[buffer(0)]], device const bfloat *bias [[buffer(1)]], device bfloat *x [[buffer(2)]],
                   constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {  // p: rows, cols
    if (i >= p.x * p.y) return;
    x[i] = bfloat(y[i] + float(bias[i % p.y]));
}

// x = bf16(x + bf16(y + bias)) (x = x + wo(o))
kernel void v_bias_res(device const float *y [[buffer(0)]], device const bfloat *bias [[buffer(1)]], device bfloat *x [[buffer(2)]],
                       constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.y) return;
    x[i] = bfloat(float(x[i]) + bf16r(y[i] + float(bias[i % p.y])));
}

// x = bf16(x + y), y FP32 holding BF16 values (a round_out product)
kernel void v_add_res(device const float *y [[buffer(0)]], device bfloat *x [[buffer(1)]], constant uint &n [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    x[i] = bfloat(float(x[i]) + y[i]);
}

// out[r][c] = bf16(x[r][c] * rsqrt(mean(x[r]^2) + eps) * w[c]); a threadgroup of 256 a row
kernel void v_rmsnorm(device const bfloat *x [[buffer(0)]], device const float *w [[buffer(1)]], device bfloat *out [[buffer(2)]],
                      constant uint2 &p [[buffer(3)]], constant float &eps [[buffer(4)]],  // p: rows, dim
                      uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float inv;
    device const bfloat *xr = x + (size_t)r * p.y;
    float ss = 0.f;
    for (uint c = t; c < p.y; c += 256) {
        const float v = float(xr[c]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float tot = 0.f;
        for (int i = 0; i < 8; i++) tot += part[i];
        inv = precise::rsqrt(tot / float(p.y) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = inv;
    for (uint c = t; c < p.y; c += 256) out[(size_t)r * p.y + c] = bfloat(float(xr[c]) * sc * w[c]);
}

// QKV [N][3 H D] (FP32 product) + bias, rounded once, into Q, K, V [H][Np][D]; 2D RoPE on Q and K as vision.py: pairs
// (k, k + D/2) for k < D/2, angle h_idx * inv_freq[k] for k < D/4, w_idx * inv_freq[k - D/4] after. One thread a (k, pos, head).
kernel void v_qkv_rope(device const float *qkv [[buffer(0)]], device const bfloat *bias [[buffer(1)]], device const float *inv_freq [[buffer(2)]],
                       device bfloat *Q [[buffer(3)]], device bfloat *K [[buffer(4)]], device bfloat *V [[buffer(5)]],
                       constant uint4 &p [[buffer(6)]],  // n_h, n_w, H, Np
                       uint3 g [[thread_position_in_grid]]) {
    constexpr int D = 64, R = D / 2, HALF = R / 2;
    const uint k = g.x, tok = g.y, h = g.z, N = p.x * p.y;
    if (k >= (uint)R || tok >= N || h >= p.z) return;
    const uint hd = p.z * D, hi = tok / p.y, wi = tok % p.y;
    const float ang = k < (uint)HALF ? float(hi) * inv_freq[k] : float(wi) * inv_freq[k - HALF];
    const float sn = precise::sin(ang), cs = precise::cos(ang);
    device const float *row = qkv + (size_t)tok * 3 * hd;
    const size_t dst = ((size_t)h * p.w + tok) * D;
    {
        const uint c0 = h * D + k, c1 = c0 + R;
        const float x0 = bf16r(row[c0] + float(bias[c0])), x1 = bf16r(row[c1] + float(bias[c1]));
        Q[dst + k] = bfloat(x0 * cs - x1 * sn);
        Q[dst + k + R] = bfloat(x1 * cs + x0 * sn);
    }
    {
        const uint c0 = hd + h * D + k, c1 = c0 + R;
        const float x0 = bf16r(row[c0] + float(bias[c0])), x1 = bf16r(row[c1] + float(bias[c1]));
        K[dst + k] = bfloat(x0 * cs - x1 * sn);
        K[dst + k + R] = bfloat(x1 * cs + x0 * sn);
    }
    {
        const uint c0 = 2 * hd + h * D + k, c1 = c0 + R;
        V[dst + k] = bfloat(row[c0] + float(bias[c0]));
        V[dst + k + R] = bfloat(row[c1] + float(bias[c1]));
    }
}

// Bidirectional attention over one image's patches, each head on its own, in FlashAttention-2's form (vision_attn.cu):
// per key tile, S = q k^T (unscaled, FP32), running max m, p = exp2(S * sl2 - m * sl2), the earlier tiles' sum and output
// rescaled by exp2((m_old - m) * sl2), l summed from the FP32 p, the output accumulated from bf16(p) . V; at the end
// o = bf16(acc / l). sl2 = scale * log2(e), scale = 1 / sqrt(64). A threadgroup: 64 queries of one head, 4 SIMD groups;
// key tiles of 64. Both products on the matrix units (matmul2d), the softmax in threadgroup memory.
kernel void v_attn(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]], device const bfloat *v [[buffer(2)]],
                   device bfloat *o [[buffer(3)]], constant uint4 &p [[buffer(4)]],  // n, Np, H, sl2 (float bits)
                   uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BQ = 64, BK = 64, HD = 64, NSG = 4;
    threadgroup float S[BQ * BK];
    threadgroup bfloat P[BQ * BK];
    threadgroup float cfr[BQ], mr[BQ], lr[BQ];
    const int n = (int)p.x, Np = (int)p.y, h = (int)tg.y, q0 = (int)tg.x * BQ;
    const float sl2 = as_type<float>(p.w);
    const size_t base = (size_t)h * Np * HD;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Qt((device bfloat *)q + base, dextents<int32_t, 2>(HD, Np));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Kt((device bfloat *)k + base, dextents<int32_t, 2>(HD, Np));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Vt((device bfloat *)v + base, dextents<int32_t, 2>(HD, Np));
    tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline> Pt(P, extents<int32_t, BK, BQ>());
    constexpr auto dS = matmul2d_descriptor(BQ, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<NSG>> opS;
    matmul2d<dO, execution_simdgroups<NSG>> opO;
    auto tQ = Qt.template slice<HD, BQ>(0, q0);
    auto sT = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(Kt.template slice<HD, BK>(0, 0)), float>();
    auto oT = opO.template get_destination_cooperative_tensor<decltype(Pt), decltype(Vt.template slice<HD, BK>(0, 0)), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i)
        if (oT.is_valid_element(i)) oT[i] = 0.f;
    if (sg == 0 && lane < 32) {
        mr[lane] = -INFINITY, mr[lane + 32] = -INFINITY;
        lr[lane] = 0.f, lr[lane + 32] = 0.f;
    }
    const int tiles = (n + BK - 1) / BK;
    for (int it = 0; it < tiles; it++) {
        const int k0 = it * BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the tile before is read (P by opO, S by the softmax)
        auto tK = Kt.template slice<HD, BK>(0, k0);
        opS.run(tQ, tK, sT);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (!sT.is_valid_element(i)) continue;
            const auto idx = sT.get_multidimensional_index(i);  // [0] key, [1] query
            S[idx[1] * BK + idx[0]] = sT[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int rr = 0; rr < BQ / NSG; rr++) {  // SIMD group sg: rows sg * 16 .. sg * 16 + 15; a lane two keys of each
            const int r = (int)sg * (BQ / NSG) + rr;
            const bool in0 = k0 + (int)lane < n, in1 = k0 + (int)lane + 32 < n;
            const float s0 = in0 ? S[r * BK + lane] : -INFINITY, s1 = in1 ? S[r * BK + lane + 32] : -INFINITY;
            const float mt = simd_max(max(s0, s1));
            const float mo = mr[r], mn = max(mo, mt);
            const float cf = it ? exp2((mo - mn) * sl2) : 0.f;
            const float ms = mn == -INFINITY ? 0.f : mn * sl2;
            const float p0 = in0 ? exp2(s0 * sl2 - ms) : 0.f, p1 = in1 ? exp2(s1 * sl2 - ms) : 0.f;
            P[r * BK + lane] = bfloat(p0);
            P[r * BK + lane + 32] = bfloat(p1);
            const float ps = simd_sum(p0 + p1);
            if (lane == 0) {
                lr[r] = it ? lr[r] * cf + ps : ps;
                mr[r] = mn;
                cfr[r] = cf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (it) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (!oT.is_valid_element(i)) continue;
                const auto idx = oT.get_multidimensional_index(i);  // [0] dim, [1] query
                oT[i] *= cfr[idx[1]];
            }
        }
        auto tV = Vt.template slice<HD, BK>(0, k0);
        opO.run(Pt, tV, oT);
    }
    const int H = (int)p.z;
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        const auto idx = oT.get_multidimensional_index(i);
        const int qi = q0 + idx[1];
        if (qi >= n) continue;
        const float l = lr[idx[1]];
        const float inv = (l == 0.f || l != l) ? 1.f : 1.f / l;
        o[(size_t)qi * H * HD + h * HD + idx[0]] = bfloat(oT[i] * inv);
    }
}

// SwiGLU: gu [N][2 I] (FP32 holding BF16 values) -> mid [N][I] = bf16(bf16(silu(g)) * u)
kernel void v_swiglu(device const float *gu [[buffer(0)]], device bfloat *mid [[buffer(1)]], constant uint2 &p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {  // p: N, I
    const uint r = i / p.y, c = i % p.y;
    if (r >= p.x) return;
    const float g = gu[(size_t)r * 2 * p.y + c], u = gu[(size_t)r * 2 * p.y + p.y + c];
    mid[i] = bfloat(bf16r(g / (1.f + precise::exp(-g))) * u);
}

// The Aligner's r x r unfold (F.pad then F.unfold): dst [gh * gw][D * r * r], column d * r * r + dr * r + dc
kernel void v_unfold(device const bfloat *src [[buffer(0)]], device bfloat *dst [[buffer(1)]], constant uint4 &p [[buffer(2)]],
                     constant uint2 &g [[buffer(3)]], uint i [[thread_position_in_grid]]) {  // p: n_h, n_w, D, r; g: gh, gw
    const uint rr = p.w * p.w, cols = p.z * rr;
    const uint col = i % cols, blk = i / cols;
    if (blk >= g.x * g.y) return;
    const uint bw = blk % g.y, bh = blk / g.y, d = col / rr, rem = col % rr, dr = rem / p.w, dc = rem % p.w;
    const uint ih = bh * p.w + dr, iw = bw * p.w + dc;
    dst[i] = (ih < p.x && iw < p.y) ? src[((size_t)ih * p.y + iw) * p.z + d] : bfloat(0.f);
}

// erf in FP32 (Metal has none): Abramowitz and Stegun 7.1.26, absolute error under 1.5e-7, far below the BF16 rounding
// of the GELU's output
inline float erf_f(float x) {
    const float ax = fabs(x), t = 1.f / (1.f + 0.3275911f * ax);
    const float y = 1.f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t *
                              precise::exp(-ax * ax);
    return x >= 0.f ? y : -y;
}

// x = bf16(gelu(bf16(y + bias))), exact (erf) GELU
kernel void v_bias_gelu(device const float *y [[buffer(0)]], device const bfloat *bias [[buffer(1)]], device bfloat *x [[buffer(2)]],
                        constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.y) return;
    const float v = bf16r(y[i] + float(bias[i % p.y]));
    x[i] = bfloat(0.5f * v * (1.f + erf_f(v * 0.7071067811865475244f)));
}
