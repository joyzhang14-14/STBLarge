// DeepSeek-V4.1 attention kernels (stbl/mac/attn). Compiled at load with the safe math mode (no fast math): the
// rounding points (bf16, FP8 E4M3, FP4 E2M1) follow the official inference/model.py and kernel.py, so the divisions,
// exp and rsqrt must be the precise ones.
//
// Activations are float buffers holding bf16-representable values where the official keeps bf16. Caches hold bf16
// bits (ushort). Weights stay in the checkpoint's formats: FP8 E4M3 bytes with UE8M0 scales per 32x32 block, BF16,
// F32.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---- number formats ----------------------------------------------------------------------------------------------

inline float bf16r(float x) {  // round to nearest even bf16, kept in a float
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
inline float bf16_val(ushort h) { return as_type<float>(uint(h) << 16); }
inline ushort bf16_bits(float x) { return ushort(as_type<uint>(bf16r(x)) >> 16); }
inline float e4m3_val(uchar b) {  // E4M3 (bias 7) through fp16 (bias 15): exact, subnormals included
    const ushort h = ushort((uint(b & 0x80u) << 8) | (uint(b & 0x7fu) << 7));
    return float(as_type<half>(h)) * 256.0f;
}
inline float e8m0_val(uchar s) { return as_type<float>(uint(s) << 23); }
inline float pow2_ceil(float t) {  // 2^ceil(log2 t), positive normal t (official fast_round_scale)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return as_type<float>(uint(e + 127) << 23);
}
inline float e4m3_round(float x) {  // RNE onto the E4M3 grid, |x| <= 448
    const float a = fabs(x);
    if (a == 0.0f) return x;
    int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    e = max(e, -6);
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    return copysign(rint(a / step) * step, x);
}
inline float fp4_round(float v) {  // RNE onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, |v| <= 6
    const float a = fabs(v);
    const float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f);
    return copysign(rint(a / step) * step, v);
}
inline uint fkey(float f) {  // unsigned key in the order of the float, -0 == +0
    const uint u = f == 0.0f ? 0u : as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- activation quantization (official act_quant / fp4_act_quant with inplace=True) ------------------------------

// FP8 per 32 with power-of-two scales: dst[i] = bf16(e4m3(x / s) * s), s = 2^ceil(log2(max(amax, 1e-4) / 448)).
// One simdgroup per block of 32 (n a multiple of 32).
kernel void k_act_quant_fp8(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                            constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const bool in = i < n;
    const float v = in ? src[i] : 0.0f;
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    if (in) dst[i] = bf16r(e4m3_round(clamp(v / s, -448.0f, 448.0f)) * s);
}

// quant modes of k_rope_quant
constant int QM_NONE = 0;     // bf16 rounding only
constant int QM_FP8 = 1;      // FP8 E4M3 per 32, UE8M0 scale (act_quant)
constant int QM_FP4_32 = 2;   // FP4 E2M1 per 32, UE8M0 scale (indexer)
constant int QM_FP4_16 = 3;   // FP4 E2M1 per 16, E4M3 scale (compressed KV)

// store modes of k_rope_quant
constant int ST_INPLACE = 0;  // back into x (float)
constant int ST_RING = 1;     // bf16 into cache row (pos % ring)
constant int ST_COMP = 2;     // bf16 into cache row pos / ratio, only when (pos + 1) % ratio == 0

struct RopeQuantArgs {
    uint heads, width, rope;   // rows of `width` per position, RoPE on the last `rope` of each
    uint xstride;              // floats between positions in x
    int pos0;                  // position of row 0
    int pos_shift;             // the RoPE position is pos + pos_shift
    int inverse;               // conjugate rotation
    int qmode, smode;
    uint ring;                 // ST_RING: slots
    int ratio;                 // ST_COMP
    uint cstride;              // ushorts between cache rows
    int norm;                  // RMSNorm the row first (heads == 1; weight at buffer 4)
    float eps;
    int wbf16;                 // the norm weight is bf16 (else f32)
    int write_back;            // store the normed row (before RoPE) back into x
};

// Thread `tid` of a row of `width` (lanes of a simdgroup on 32 consecutive values): RoPE of the tail at position rp
// (adjacent pairs as complex numbers, bf16 as apply_rotary_emb's copy back), then the quantization. Every lane calls it.
inline float rope_quant_val(float val, uint tid, uint width, uint rope, device const float *table, int rp, int inverse, int qmode) {
    const uint base = width - rope;
    const float other = simd_shuffle_xor(val, 1);  // the pair's partner (pairs never straddle a simdgroup)
    if (tid >= base) {
        const uint j = tid - base, p = j >> 1;
        const float c = table[(uint(rp) * (rope / 2) + p) * 2], s0 = table[(uint(rp) * (rope / 2) + p) * 2 + 1];
        const float s = inverse ? -s0 : s0;
        const float re = (j & 1) ? other : val, im = (j & 1) ? val : other;
        val = (j & 1) ? bf16r(re * s + im * c) : bf16r(re * c - im * s);
    } else {
        val = bf16r(val);
    }
    if (qmode == QM_FP8) {
        const float amax = max(simd_max(fabs(val)), 1e-4f);
        const float sc = pow2_ceil(amax * (1.0f / 448.0f));
        val = bf16r(e4m3_round(clamp(val / sc, -448.0f, 448.0f)) * sc);
    } else if (qmode == QM_FP4_32) {
        const float amax = max(simd_max(fabs(val)), 6.0f * exp2(-126.0f));
        const float sc = pow2_ceil(amax * (1.0f / 6.0f));
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    } else if (qmode == QM_FP4_16) {
        float amax = fabs(val);
        for (ushort o = 8; o > 0; o >>= 1) amax = max(amax, simd_shuffle_xor(amax, o));
        amax = max(amax, 6.0f * exp2(-9.0f));
        const float sc = e4m3_round(amax / 6.0f);
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    }
    return val;
}

// RMSNorm of a row held one value per thread (official RMSNorm: fp32, weight * (x * rsqrt(mean(x^2) + eps)), bf16).
inline float row_norm(float val, uint tid, uint width, device const void *w, int wbf16, float eps, threadgroup float *part,
                      uint sg, uint lane) {
    float s = simd_sum(val * val);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint v = 0; v < width / 32; v++) t += part[v];
    const float r = 1.0f / sqrt(t / float(width) + eps);
    const float wi = wbf16 ? bf16_val(((device const ushort *)w)[tid]) : ((device const float *)w)[tid];
    return bf16r(wi * (val * r));
}

// One threadgroup per (head, row) with `width` threads (a multiple of 32): [RMSNorm,] RoPE, quantization, store.
kernel void k_rope_quant(device float *x [[buffer(0)]], device const float *table [[buffer(1)]],
                         device ushort *cache [[buffer(2)]], constant RopeQuantArgs &a [[buffer(3)]],
                         device const void *nw [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const uint h = tg.x, row = tg.y;
    const int pos = a.pos0 + int(row);
    if (a.smode == ST_COMP && ((pos + 1) % a.ratio) != 0) return;
    device float *v = x + row * a.xstride + h * a.width;
    float val = v[tid];
    if (a.norm) {
        val = row_norm(val, tid, a.width, nw, a.wbf16, a.eps, part, sg, lane);
        if (a.write_back) v[tid] = val;
    }
    val = rope_quant_val(val, tid, a.width, a.rope, table, pos + a.pos_shift, a.inverse, a.qmode);
    if (a.smode == ST_INPLACE) {
        v[tid] = val;
    } else if (a.smode == ST_RING) {
        cache[(uint(pos) % a.ring) * a.cstride + h * a.width + tid] = bf16_bits(val);
    } else {
        cache[uint(pos / a.ratio) * a.cstride + h * a.width + tid] = bf16_bits(val);
    }
}

// ---- RMSNorm (official RMSNorm: fp32, weight * (x * rsqrt(mean(x^2) + eps)), then bf16) ---------------------------

struct NormArgs {
    uint dim, xstride, ystride;
    float eps;
    int wbf16;      // weight dtype: 1 bf16, 0 f32
    int pos0, ratio;  // ratio > 0: only rows with (pos0 + row + 1) % ratio == 0
    int fp8;        // also write act_quant(y) (FP8 per 32) to buffer 4 (dim a multiple of the threadgroup size)
};
kernel void k_rms_norm(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const void *w [[buffer(2)]], constant NormArgs &a [[buffer(3)]], device float *yq [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (a.ratio > 0 && ((a.pos0 + int(row) + 1) % a.ratio) != 0) return;
    threadgroup float part[32];
    device const float *xr = x + row * a.xstride;
    float s = 0.0f;
    for (uint i = tid; i < a.dim; i += nt) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = 1.0f / sqrt(part[0] / float(a.dim) + a.eps);
    device float *yr = y + row * a.ystride;
    for (uint i = tid; i < a.dim; i += nt) {
        const float wi = a.wbf16 ? bf16_val(((device const ushort *)w)[i]) : ((device const float *)w)[i];
        const float v = bf16r(wi * (xr[i] * r));
        yr[i] = v;
        if (a.fp8) {  // lanes of a simdgroup hold one block of 32
            const float amax = max(simd_max(fabs(v)), 1e-4f);
            const float s = pow2_ceil(amax * (1.0f / 448.0f));
            yq[row * a.ystride + i] = bf16r(e4m3_round(clamp(v / s, -448.0f, 448.0f)) * s);
        }
    }
}

// ---- compressor ----------------------------------------------------------------------------------------------------

struct CompArgs {
    uint width;      // head_dim
    int pos0, ratio;
    uint ring;       // slots of the per-position state ring
    float eps;
    int wbf16;       // the norm weight is bf16
    uint rope;
};
// The Compressor of row j (official Compressor.forward, decode), one threadgroup of `width` threads per row:
//   ratio 1: lat = norm(wkv x) (bf16 Linear);
//   ratio r > 1: the row's fp32 wkv / wgate outputs into the state ring (slot pos % ring); when the group completes,
//   pooled = bf16(sum_r kv_r * softmax_r(score_r)) over its r positions (this call's rows from kv / sc, earlier ones from
//   the ring), lat = norm(pooled).
// Then, for completed groups: lat (before RoPE, for the index keys) into lat[j], and RoPE at the group's first position,
// FP4 per 16 with E4M3 scales, into the compressed cache row pos / r.
kernel void k_comp_finish(device const float *kv [[buffer(0)]], device const float *sc [[buffer(1)]],
                          device float *skv [[buffer(2)]], device float *ssc [[buffer(3)]], device float *lat [[buffer(4)]],
                          device ushort *comp [[buffer(5)]], device const void *nw [[buffer(6)]],
                          device const float *table [[buffer(7)]], constant CompArgs &a [[buffer(8)]],
                          uint j [[threadgroup_position_in_grid]], uint c [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const int pos = a.pos0 + int(j);
    float x;
    if (a.ratio == 1) {
        x = kv[j * a.width + c];
    } else {
        const uint slot = uint(pos) % a.ring;
        skv[slot * a.width + c] = kv[j * a.width + c];
        ssc[slot * a.width + c] = sc[j * a.width + c];
        if (((pos + 1) % a.ratio) != 0) return;
        float kr[8], sr[8];
        float mx = -INFINITY;
        for (int r = 0; r < a.ratio; r++) {
            const int p = pos - a.ratio + 1 + r;
            if (p >= a.pos0) kr[r] = kv[uint(p - a.pos0) * a.width + c], sr[r] = sc[uint(p - a.pos0) * a.width + c];
            else kr[r] = skv[(uint(p) % a.ring) * a.width + c], sr[r] = ssc[(uint(p) % a.ring) * a.width + c];
            mx = max(mx, sr[r]);
        }
        float sum = 0.0f;
        for (int r = 0; r < a.ratio; r++) sum += exp(sr[r] - mx);
        float acc = 0.0f;
        for (int r = 0; r < a.ratio; r++) acc += kr[r] * (exp(sr[r] - mx) / sum);
        x = bf16r(acc);
    }
    x = row_norm(x, c, a.width, nw, a.wbf16, a.eps, part, sg, lane);
    lat[j * a.width + c] = x;
    x = rope_quant_val(x, c, a.width, a.rope, table, pos + 1 - a.ratio, 0, QM_FP4_16);
    comp[uint(pos / a.ratio) * a.width + c] = bf16_bits(x);
}

// ---- indexer -------------------------------------------------------------------------------------------------------

struct IdxArgs {
    uint heads, dim;     // 32, 128
    int pos0, ratio;     // row j sees (pos0 + j + 1) / ratio keys
    uint sstride;        // floats between rows of the score scratch
    float wscale;        // weights_proj output scale (index_head_dim^-0.5 * n_heads^-0.5)
    uint steps;          // 16-key steps per threadgroup
};
// score[j][t] = bf16(sum_h bf16(relu(bf16(q_h . k_t)) * w_h)), w_h = bf16(bf16(proj_h) * wscale): the official
// einsum in bf16, relu, * weights, sum over heads. The dot products on simdgroup matrices: each simdgroup takes 8 keys
// (staged as floats) against the 32 heads' q (threadgroup memory), S^T [8 keys][32 heads] in four 8x8 tiles over the 128
// dims; then lane h takes head h of each key and the simdgroup sums the heads. 2 simdgroups, 16 keys a step, `steps`
// steps per threadgroup; grid (ceil(max n / (16 steps)), n). heads == 32, dim == 128.
kernel void k_index_score(device const float *q [[buffer(0)]], device const ushort *keys [[buffer(1)]],
                          device const float *w [[buffer(2)]], device float *score [[buffer(3)]],
                          constant IdxArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QS = 132;             // padded strides: rows of 128 floats would share banks
    threadgroup float qs[32 * QS];       // [head][d]
    threadgroup float ks[16 * QS];       // [key][d] of this step
    threadgroup float st[2][8 * 33];     // per simdgroup: [key][head]
    const uint j = tg.y;
    const uint n = uint((a.pos0 + int(j) + 1) / a.ratio);
    const uint k0 = tg.x * 16 * a.steps;
    if (k0 >= n) return;
    device const float *qj = q + j * 32 * 128;
    for (uint i = tid; i < 32 * 128; i += 64) qs[(i / 128) * QS + i % 128] = qj[i];
    const float wh = bf16r(w[j * 32 + lane] * a.wscale);
    for (uint step = 0; step < a.steps; step++) {
        const uint kb = k0 + step * 16;
        if (kb >= n) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 16 * 128 / 4; i += 64) {  // 4 values a thread a turn
            const uint key = kb + (4 * i) / 128, d = (4 * i) % 128;
            float4 v = 0.0f;
            if (key < n) {
                const uint2 raw = *(device const uint2 *)(keys + (size_t)key * 128 + d);
                v = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)), bf16_val(ushort(raw.y & 0xffffu)),
                           bf16_val(ushort(raw.y >> 16)));
            }
            *(threadgroup float4 *)(ks + ((4 * i) / 128) * QS + d) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[4];
        for (uint t = 0; t < 4; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < 128; d += 8) {
            simdgroup_float8x8 ka;
            simdgroup_load(ka, ks + sg * 8 * QS + d, QS);
            for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 qb;
                simdgroup_load(qb, qs + t * 8 * QS + d, QS, ulong2(0, 0), true);  // q^T [d][heads]
                simdgroup_multiply_accumulate(acc[t], ka, qb, acc[t]);
            }
        }
        for (uint t = 0; t < 4; t++) simdgroup_store(acc[t], st[sg] + t * 8, 33);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 8; r++) {
            const uint key = kb + sg * 8 + r;
            const float term = bf16r(max(bf16r(st[sg][r * 33 + lane]), 0.0f) * wh);
            const float sum = simd_sum(term);
            if (lane == 0 && key < n) score[j * a.sstride + key] = bf16r(sum);
        }
    }
}

// k_index_score for 4 rows a threadgroup (rows 4 tg.y ..): each step's 16 keys staged once for the 4 rows, q read as
// 8x8 tiles from device memory. Each score gets k_index_score's operations in the same order (d = 0, 8, .. 120 with the
// same tiles, the same head sum), so the same bits. grid (ceil(max n / (16 steps)), ceil(rows / 4)); `rows` the call's.
kernel void k_index_score4(device const float *q [[buffer(0)]], device const ushort *keys [[buffer(1)]],
                           device const float *w [[buffer(2)]], device float *score [[buffer(3)]],
                           constant IdxArgs &a [[buffer(4)]], constant uint &nrows [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QS = 132;
    threadgroup float ks[16 * QS];    // [key][d] of this step
    threadgroup float st[2][8 * 33];  // per simdgroup: [key][head]
    const uint j0 = tg.y * 4, jn = min(4u, nrows - j0);
    const uint nmax = uint((a.pos0 + int(j0 + jn - 1) + 1) / a.ratio);  // the last row's keys: the most
    const uint k0 = tg.x * 16 * a.steps;
    if (k0 >= nmax) return;
    float wh[4];
    for (uint r = 0; r < 4; r++) wh[r] = r < jn ? bf16r(w[(j0 + r) * 32 + lane] * a.wscale) : 0.0f;
    for (uint step = 0; step < a.steps; step++) {
        const uint kb = k0 + step * 16;
        if (kb >= nmax) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 16 * 128 / 4; i += 64) {
            const uint key = kb + (4 * i) / 128, d = (4 * i) % 128;
            float4 v = 0.0f;
            if (key < nmax) {
                const uint2 raw = *(device const uint2 *)(keys + (size_t)key * 128 + d);
                v = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)), bf16_val(ushort(raw.y & 0xffffu)),
                           bf16_val(ushort(raw.y >> 16)));
            }
            *(threadgroup float4 *)(ks + ((4 * i) / 128) * QS + d) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < jn; r++) {
            const uint j = j0 + r;
            const uint n = uint((a.pos0 + int(j) + 1) / a.ratio);
            if (kb >= n) continue;  // uniform over the threadgroup
            device const float *qj = q + j * 32 * 128;
            simdgroup_float8x8 acc[4];
            for (uint t = 0; t < 4; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0; d < 128; d += 8) {
                simdgroup_float8x8 ka;
                simdgroup_load(ka, ks + sg * 8 * QS + d, QS);
                for (uint t = 0; t < 4; t++) {
                    simdgroup_float8x8 qb;
                    simdgroup_load(qb, qj + t * 8 * 128 + d, 128, ulong2(0, 0), true);  // q^T [d][heads]
                    simdgroup_multiply_accumulate(acc[t], ka, qb, acc[t]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);  // st's last use done
            for (uint t = 0; t < 4; t++) simdgroup_store(acc[t], st[sg] + t * 8, 33);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = 0; e < 8; e++) {
                const uint key = kb + sg * 8 + e;
                const float term = bf16r(max(bf16r(st[sg][e * 33 + lane]), 0.0f) * wh[r]);
                const float sum = simd_sum(term);
                if (lane == 0 && key < n) score[j * a.sstride + key] = bf16r(sum);
            }
        }
    }
}

// ---- top-k (the indexer's picks, the candidate blocks) ------------------------------------------------------------------
// The keys are bf16 values (the scores are rounded to bf16; a block's key is its best score, or +inf for the newest),
// so the top 16 bits of the float's order key decide the order exactly. Four dispatches over all rows j:
//   k_tk_hist    histogram of the 16-bit keys (65,536 bins per row, device atomics, one add per simdgroup for a shared bin)
//   k_tk_select  one threadgroup per row: the bin T of the k-th largest and how many keys equal to T are kept (the
//                lowest indices first), from the top; then it clears the histogram for the next use
//   k_tk_count   per chunk of 1024 elements: keys above T, keys equal to T
//   k_tk_emit    per chunk: the kept elements' ranks in index order -> picks (ascending) or the candidate keep flags
// Rows with no more than k elements keep them all (T = 0 is below every key).

struct TkArgs {
    int pos0, ratio;       // row j has n = (pos0 + j + 1) / ratio scores
    uint sstride;          // floats between score rows
    uint k;                // elements to keep: index_topk (picks) or candidate_topk_blocks (blocks)
    uint pstride;          // ints between pick rows
    int use_mask;          // picks: scores outside the candidate blocks are -inf (when there are more blocks than cand_k)
    uint block;            // candidate block size
    uint kstride;          // bytes between keep rows
    uint cand_k;           // candidate_topk_blocks
    int mode;              // 0 picks from the scores, 1 candidate blocks
    uint cstride;          // chunks per row in the count scratch
};

inline uint tk_scores(constant TkArgs &a, uint j) { return uint((a.pos0 + int(j) + 1) / a.ratio); }
inline uint tk_n(constant TkArgs &a, uint j) {
    const uint n = tk_scores(a, j);
    return a.mode ? (n + a.block - 1) / a.block : n;
}
// A block's key: its best score; the block of the newest position pinned at +inf.
inline uint bkey(device const float *s, uint n, uint block, uint last, uint b) {
    if (b == last) return fkey(INFINITY);
    float m = -INFINITY;
    for (uint i = b * block; i < min(n, (b + 1) * block); i++) m = max(m, s[i]);
    return fkey(m);
}
inline uint tk_key(constant TkArgs &a, device const float *s, device const uchar *kp, uint ns, bool masked, uint i) {
    if (a.mode == 0) return fkey((masked && !kp[i / a.block]) ? -INFINITY : s[i]) >> 16;
    return bkey(s, ns, a.block, (ns - 1) / a.block, i) >> 16;
}
inline bool tk_masked(constant TkArgs &a, uint ns) { return a.mode == 0 && a.use_mask && (ns + a.block - 1) / a.block > a.cand_k; }

// grid (ceil(max n / 4096), rows), 256 threads: 16 elements each
kernel void k_tk_hist(device const float *score [[buffer(0)]], device const uchar *keep [[buffer(1)]],
                      device atomic_uint *hist [[buffer(2)]], constant TkArgs &a [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (n <= a.k || tg.x * 4096 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep + j * a.kstride;
    device atomic_uint *h = hist + j * 65536;
    const bool masked = tk_masked(a, ns);
    for (uint e = 0; e < 16; e++) {
        const uint i = tg.x * 4096 + e * 256 + tid;
        const uint bin = i < n ? tk_key(a, s, kp, ns, masked, i) : 0xffffffffu;
        const uint first = simd_broadcast_first(bin);
        const uint same = simd_sum(bin == first ? 1u : 0u);
        if (lane == 0 && first != 0xffffffffu) atomic_fetch_add_explicit(&h[first], same, memory_order_relaxed);
        if (bin != first && bin != 0xffffffffu) atomic_fetch_add_explicit(&h[bin], 1u, memory_order_relaxed);
    }
}

// grid (rows), 1024 threads: thread t sums bins 65535 - 64 t - 63 .. 65535 - 64 t
kernel void k_tk_select(device uint *hist [[buffer(0)]], device uint *sel [[buffer(1)]], constant TkArgs &a [[buffer(2)]],
                        uint j [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tot[32];
    const uint n = tk_n(a, j);
    if (n <= a.k) {
        if (tid == 0) sel[2 * j] = 0, sel[2 * j + 1] = 0;
        return;
    }
    device uint *h = hist + j * 65536;
    const int top = 65535 - 64 * int(tid);
    uint sum = 0;
    for (int b = top; b > top - 64; b--) sum += h[b];
    const uint px = simd_prefix_exclusive_sum(sum), st = simd_sum(sum);
    if (lane == 0) tot[sg] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = px;
    for (uint v = 0; v < sg; v++) before += tot[v];
    if (before < a.k && before + sum >= a.k) {
        uint c = before;
        for (int b = top; b > top - 64; b--) {
            const uint hb = h[b];
            if (c + hb >= a.k) {
                sel[2 * j] = uint(b), sel[2 * j + 1] = a.k - c;
                break;
            }
            c += hb;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int b = top; b > top - 64; b--) h[b] = 0;
}

// grid (ceil(max n / 1024), rows), 256 threads: 4 consecutive elements each
kernel void k_tk_count(device const float *score [[buffer(0)]], device const uchar *keep [[buffer(1)]],
                       device const uint *sel [[buffer(2)]], device uint *cnt [[buffer(3)]], constant TkArgs &a [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_g[8], tg_e[8];
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (tg.x * 1024 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep + j * a.kstride;
    const bool masked = tk_masked(a, ns);
    const uint T = sel[2 * j];
    uint g = 0, e = 0;
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        if (i >= n) break;
        const uint key = n <= a.k ? 0xffffffffu : tk_key(a, s, kp, ns, masked, i);
        g += key > T ? 1u : 0u, e += key == T ? 1u : 0u;
    }
    g = simd_sum(g), e = simd_sum(e);
    if (lane == 0) tg_g[sg] = g, tg_e[sg] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint G = 0, E = 0;
        for (uint v = 0; v < 8; v++) G += tg_g[v], E += tg_e[v];
        cnt[(j * a.cstride + tg.x) * 2] = G, cnt[(j * a.cstride + tg.x) * 2 + 1] = E;
    }
}

kernel void k_tk_emit(device const float *score [[buffer(0)]], device const uchar *keep_in [[buffer(1)]],
                      device const uint *sel [[buffer(2)]], device const uint *cnt [[buffer(3)]], device int *picks [[buffer(4)]],
                      device uchar *keep_out [[buffer(5)]], constant TkArgs &a [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_g[8], tg_e[8], base[2];
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (tg.x * 1024 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep_in + j * a.kstride;
    const bool masked = tk_masked(a, ns);
    const uint T = sel[2 * j], quota = sel[2 * j + 1];
    if (sg == 0) {  // the kept ones of the earlier chunks
        uint G = 0, E = 0;
        for (uint c = lane; c < tg.x; c += 32) G += cnt[(j * a.cstride + c) * 2], E += cnt[(j * a.cstride + c) * 2 + 1];
        G = simd_sum(G), E = simd_sum(E);
        if (lane == 0) base[0] = G, base[1] = E;
    }
    uint key[4], g = 0, e = 0;
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        key[u] = i >= n ? 0u : (n <= a.k ? 0xffffffffu : tk_key(a, s, kp, ns, masked, i));
        if (i < n) g += key[u] > T ? 1u : 0u, e += key[u] == T ? 1u : 0u;
    }
    const uint pg = simd_prefix_exclusive_sum(g), pe = simd_prefix_exclusive_sum(e);
    const uint sgg = simd_sum(g), sge = simd_sum(e);
    if (lane == 0) tg_g[sg] = sgg, tg_e[sg] = sge;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint G = base[0] + pg, E = base[1] + pe;
    for (uint v = 0; v < sg; v++) G += tg_g[v], E += tg_e[v];
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        if (i >= n) break;
        const bool gt = key[u] > T, eq = key[u] == T;
        const bool kept = gt || (eq && E < quota);
        if (a.mode == 0) {
            if (kept) picks[j * a.pstride + G + min(E, quota)] = int(i);
        } else {
            keep_out[j * a.kstride + i] = kept ? 1 : 0;
        }
        G += gt ? 1u : 0u, E += eq ? 1u : 0u;
    }
}

// ---- sparse attention (official sparse_attn over the window and the picked compressed rows, with the sink) ----------

struct AttnArgs {
    uint heads, d;         // 64, 512
    uint rope;
    int pos0;
    uint window, ring;     // window positions; the window cache's slots (ring >= window + rows)
    int ratio;             // 0: no compressed rows
    uint topk, pstride;    // picks per row (at most), ints between pick rows
    uint lmax;             // window + topk: the score scratch's entries per head
    float scale;           // head_dim^-0.5
};

inline device const ushort *attn_row(constant AttnArgs &a, device const ushort *win, device const ushort *comp,
                                     device const int *pk, int pos, uint nwin, uint t) {
    if (t < nwin) return win + (size_t)(uint(pos - int(nwin) + 1 + int(t)) % a.ring) * a.d;
    return comp + (size_t)pk[t - nwin] * a.d;
}
inline uint attn_count(constant AttnArgs &a, int pos, thread uint &nwin) {
    nwin = min(a.window, uint(pos + 1));
    const uint np = a.ratio ? min(a.topk, uint((pos + 1) / a.ratio)) : 0u;
    return nwin + np;
}

// Raw scores sc[j][h][t] = q[j][h] . kv(t) (the scale is applied by k_attn_soft) on simdgroup matrices: a threadgroup
// stages 8 list entries as floats and each of its 4 simdgroups takes 16 heads: S [16 heads][8 entries] over the 512
// dims, q read as 8x8 tiles from device memory. grid (ceil(count / 8), 1, n), 128 threads.
kernel void k_attn_scores(device const float *q [[buffer(0)]], device const ushort *win [[buffer(1)]],
                          device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                          device float *sc [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KS = 516;  // padded stride (512 floats would put the 8 rows in one bank)
    threadgroup float ks[8 * KS];
    const uint j = tg.z, t0 = tg.x * 8;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    if (t0 >= cnt) return;
    device const int *pk = picks + j * a.pstride;
    for (uint e = 0; e < 8; e++) {
        const uint t = t0 + e;
        for (uint i = tid; i < 512 / 4; i += 128) {
            float4 v = 0.0f;
            if (t < cnt) {
                device const ushort *r = attn_row(a, win, comp, pk, pos, nwin, t);
                const uint2 raw = *(device const uint2 *)(r + 4 * i);
                v = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)), bf16_val(ushort(raw.y & 0xffffu)),
                           bf16_val(ushort(raw.y >> 16)));
            }
            *(threadgroup float4 *)(ks + e * KS + 4 * i) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *qj = q + ((size_t)j * a.heads + sg * 16) * a.d;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = acc0;
    for (uint d = 0; d < 512; d += 8) {
        simdgroup_float8x8 kb, q0, q1;
        simdgroup_load(kb, ks + d, KS, ulong2(0, 0), true);  // kv^T [d][entries]
        simdgroup_load(q0, qj + d, 512);
        simdgroup_load(q1, qj + 8 * 512 + d, 512);
        simdgroup_multiply_accumulate(acc0, q0, kb, acc0);
        simdgroup_multiply_accumulate(acc1, q1, kb, acc1);
    }
    device float *o = sc + ((size_t)j * a.heads + sg * 16) * a.lmax + t0;
    simdgroup_store(acc0, o, a.lmax);
    simdgroup_store(acc1, o + 8 * a.lmax, a.lmax);
}

// k_attn_scores over 64 list entries a threadgroup (q read once per 64 entries, not per 8): the dims in chunks of 64,
// each simdgroup holding its 16 heads' q for the chunk in registers against the 8 entry tiles staged as floats. Each
// score gets the multiply-adds of k_attn_scores in the same order (d = 0, 8, .. 504; the same 8x8 operands), so the same
// bits. Entries past the count get 0 (k_attn_soft clears them). grid (ceil(count / 64), 1, n), 128 threads.
kernel void k_attn_scores64(device const float *q [[buffer(0)]], device const ushort *win [[buffer(1)]],
                            device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                            device float *sc [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KS = 68;     // padded stride
    threadgroup float ks[64 * KS];  // [entry][d of the chunk]
    const uint j = tg.z, t0 = tg.x * 64;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    if (t0 >= cnt) return;
    device const int *pk = picks + j * a.pstride;
    // thread tid stages entry tid / 2, dims (tid % 2) * 32 .. + 31 of each chunk
    const uint me = tid / 2, md = (tid % 2) * 32;
    device const ushort *mr = t0 + me < cnt ? attn_row(a, win, comp, pk, pos, nwin, t0 + me) : nullptr;
    device const float *qj = q + ((size_t)j * a.heads + sg * 16) * a.d;
    simdgroup_float8x8 acc[8][2];
    for (uint e = 0; e < 8; e++) acc[e][0] = acc[e][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d0 = 0; d0 < 512; d0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 32; i += 4) {
            float4 v = 0.0f;
            if (mr) {
                const uint2 raw = *(device const uint2 *)(mr + d0 + md + i);
                v = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)), bf16_val(ushort(raw.y & 0xffffu)),
                           bf16_val(ushort(raw.y >> 16)));
            }
            *(threadgroup float4 *)(ks + me * KS + md + i) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dd = 0; dd < 64; dd += 8) {
            simdgroup_float8x8 q0, q1;
            simdgroup_load(q0, qj + d0 + dd, 512);
            simdgroup_load(q1, qj + 8 * 512 + d0 + dd, 512);
            for (uint e = 0; e < 8; e++) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, ks + e * 8 * KS + dd, KS, ulong2(0, 0), true);  // kv^T [d][entries]
                simdgroup_multiply_accumulate(acc[e][0], q0, kb, acc[e][0]);
                simdgroup_multiply_accumulate(acc[e][1], q1, kb, acc[e][1]);
            }
        }
    }
    device float *o = sc + ((size_t)j * a.heads + sg * 16) * a.lmax + t0;
    for (uint e = 0; e < 8; e++) {
        simdgroup_store(acc[e][0], o + e * 8, a.lmax);
        simdgroup_store(acc[e][1], o + 8 * a.lmax + e * 8, a.lmax);
    }
}

// Softmax with the sink, as official sparse_attn_kernel does it: the list in blocks of 64 (the official list: the 128
// window slots oldest first, unfilled ones -1, then the picks), a running max m_b over the blocks, probabilities rounded
// to bf16 against the running max of their block, fp32 sums. In place over the scores:
//   p_t = bf16(exp(s_t - m_b(t))) e^(m_b(t) - m),  den = sum_t exp(s_t - m_b(t)) e^(m_b(t) - m) + exp(sink - m)
// with m the last running max. One simdgroup per head; grid (heads / 4, n), 128 threads.
kernel void k_attn_soft(device float *sc [[buffer(0)]], device const float *sink [[buffer(1)]], device float *den [[buffer(2)]],
                        constant AttnArgs &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, h = tg.x * 4 + sg;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    const uint off = a.window - nwin;  // list entry t is entry t + off of the official list
    const uint nblk = (off + cnt + 63) / 64;
    device float *sh = sc + ((size_t)j * a.heads + h) * a.lmax;
    for (uint t = lane; t < cnt; t += 32) sh[t] = sh[t] * a.scale;  // acc_s *= scale
    simdgroup_barrier(mem_flags::mem_device);
    float mb[16];
    float m = -1e30f;
    for (uint b = 0; b < nblk; b++) {
        const int t0 = int(b * 64) - int(off);
        float bm = -INFINITY;
        for (int t = t0 + int(lane); t < t0 + 64; t += 32)
            if (t >= 0 && t < int(cnt)) bm = max(bm, sh[t]);
        m = max(m, simd_max(bm));
        mb[b] = m;
    }
    float sum = 0.0f;
    for (uint t = lane; t < cnt; t += 32) {
        const float m_b = mb[(t + off) / 64];
        const float e = exp(sh[t] - m_b), f = exp(m_b - m);
        sum += e * f;
        sh[t] = bf16r(e) * f;
    }
    for (uint t = cnt + lane; t < (cnt + 63) / 64 * 64; t += 32) sh[t] = 0.0f;  // k_attn_pv reads blocks of 64
    sum = simd_sum(sum);
    if (lane == 0) den[j * a.heads + h] = sum + exp(sink[h] - m);
}

// The weighted sum of the rows over chunk c of 64 list entries, on simdgroup matrices: part[j][c][h][i] = sum_t p_t v_t[i]
// for t in the chunk. A threadgroup stages the chunk's rows for 64 dims as floats; each of its 4 simdgroups takes 16
// heads: O [16 heads][64 dims] += P [16][8] V [8][64] per 8 entries, P read from the probabilities (zero past the count).
// grid (d / 64, ceil(count / 64), n), 128 threads.
kernel void k_attn_pv(device const float *sc [[buffer(0)]], device const ushort *win [[buffer(1)]],
                      device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                      device float *part [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint VS = 68;  // padded stride
    threadgroup float vs[64 * VS];  // [entry][dim]
    const uint j = tg.z, c = tg.y, i0 = tg.x * 64, t0 = c * 64;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    if (t0 >= cnt) return;
    device const int *pk = picks + j * a.pstride;
    for (uint i = tid; i < 64 * 16; i += 128) {  // 64 entries x 16 float4
        const uint e = i / 16, d4 = i % 16, t = t0 + e;
        float4 v = 0.0f;
        if (t < cnt) {
            device const ushort *r = attn_row(a, win, comp, pk, pos, nwin, t) + i0 + 4 * d4;
            const uint2 raw = *(device const uint2 *)r;
            v = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)), bf16_val(ushort(raw.y & 0xffffu)),
                       bf16_val(ushort(raw.y >> 16)));
        }
        *(threadgroup float4 *)(vs + e * VS + 4 * d4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[2][8];
    for (uint r = 0; r < 2; r++)
        for (uint k = 0; k < 8; k++) acc[r][k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float *p = sc + ((size_t)j * a.heads + sg * 16) * a.lmax + t0;
    for (uint e = 0; e < 64; e += 8) {
        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, p + e, a.lmax);
        simdgroup_load(p1, p + 8 * a.lmax + e, a.lmax);
        for (uint k = 0; k < 8; k++) {
            simdgroup_float8x8 vb;
            simdgroup_load(vb, vs + e * VS + k * 8, VS);
            simdgroup_multiply_accumulate(acc[0][k], p0, vb, acc[0][k]);
            simdgroup_multiply_accumulate(acc[1][k], p1, vb, acc[1][k]);
        }
    }
    device float *o = part + (((size_t)j * 10 + c) * a.heads + sg * 16) * a.d + i0;
    for (uint k = 0; k < 8; k++) {
        simdgroup_store(acc[0][k], o + k * 8, a.d);
        simdgroup_store(acc[1][k], o + 8 * a.d + k * 8, a.d);
    }
}

// o[j][h] = act_quant(rope^-1(bf16((part_0 + part_1 + ...) / den[j][h]))): the attention's output (the chunks' partial
// sums in chunk order), its RoPE
// removed at the row's position and FP8 per 32 (official: o, apply_rotary_emb(inverse), act_quant before wo_a).
// One threadgroup of d threads per (head, row).
kernel void k_attn_comb(device const float *part [[buffer(0)]], device const float *den [[buffer(1)]],
                        device float *out [[buffer(2)]], constant AttnArgs &a [[buffer(3)]], device const float *table [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, j = tg.y, hd = a.heads * a.d;
    uint nwin;
    const uint chunks = (attn_count(a, a.pos0 + int(j), nwin) + 63) / 64;
    device const float *p = part + (size_t)j * 10 * hd + h * a.d + i;
    float acc = p[0];
    for (uint c = 1; c < chunks; c++) acc += p[c * hd];
    float v = bf16r(acc / den[j * a.heads + h]);
    v = rope_quant_val(v, i, a.d, a.rope, table, a.pos0 + int(j), 1, QM_FP8);
    out[(size_t)j * hd + h * a.d + i] = v;
}
