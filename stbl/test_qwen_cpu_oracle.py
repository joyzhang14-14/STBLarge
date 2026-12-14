"""CPU reference math for the Qwen software kernels specified in issue #8 (NVFP4 routed
experts, MXFP8 dense projections, QSA attention), as pure stdlib Python: no GPU, no torch,
no numpy. These oracles define the exact-arithmetic meaning of the CUDA kernels in
models/qwen4_exp (kernels_nvfp4.cu, kernels_mxfp8.cu, kernels_qsa.cu, nvfp4_quant.cuh);
a future HIP software kernel is checked against this file on hardware (issue #10).

Deliberate differences from the CUDA instructions, all at rounding boundaries only:
accumulation is double precision; rcp.approx/ex2.approx are exact reciprocals/powers;
the sigmoid in SwiGLU is exact. Everything else mirrors the reference: block sizes (16
for NVFP4, 32 for MXFP8), the NVFP4 quantizer's subnormal-scale decode quirk, saturation
at 448 (E4M3) and 6 (E2M1), ties-to-even codes, the MXFP8 zero-row scale byte of 127,
FC2's per-slice BF16 rounding, and the kHf RoPE rounding points. Deliberately NOT
mirrored: the BF16 round after RMSNorm (apply bf16r to rmsnorm's output) and the kHf
attention rounding of logits, probabilities and output (attn1 is the exact-arithmetic
softmax over the selected tokens; the reference's split online softmax rounds at its
tile boundaries).

Usage: python3 stbl/test_qwen_cpu_oracle.py  (exits non-zero on any failure)
"""

import math
import random
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16r(x):
    """Round a Python float to BF16 (round-to-nearest-even), returned as a float."""
    if not math.isfinite(x):
        return x
    try:
        u = struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)
    u2 = u + 0x7FFF + ((u >> 16) & 1)
    return struct.unpack("<f", struct.pack("<I", u2 & 0xFFFF0000))[0]


# ---- E4M3 (bias 7, S.1111.111 = NaN) ----

def e4m3_value(code):
    s = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 0xF, code & 7
    if e == 15 and m == 7:
        return math.nan
    if e == 0:
        return s * m * 2.0 ** -9
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)


def e4m3_encode(x):
    """cvt.rn.satfinite.e4m3: nearest finite code, ties to even, saturating at +-448."""
    if math.isnan(x):
        return 0xFF if math.copysign(1.0, x) < 0 else 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    if math.isinf(x):
        return sign | 0x7E
    a = min(abs(x), 448.0)  # clamp first: at 2^70 every distance below ties in double
    best, bestd = 0, math.inf
    for c in range(0x7F):
        d = abs(a - e4m3_value(c))
        if d < bestd or (d == bestd and best % 2 == 1 and c % 2 == 0):
            best, bestd = c, d
    return sign | best


# ---- E2M1 (FP4, bias 1) ----

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e2m1_value(code4):
    mag = E2M1[code4 & 7]
    return -mag if code4 & 8 else mag


def e2m1_encode(x):
    """cvt.rn.satfinite.e2m1: nearest of the 8 magnitudes, ties to the even code,
    saturating at 6, sign bit kept (a zero result keeps the input's sign)."""
    sign = 8 if math.copysign(1.0, x) < 0 else 0
    if math.isinf(x):
        return sign | 7
    a = min(abs(x), 6.0)  # clamp first, as for E4M3 above
    best, bestd = 0, math.inf
    for c in range(8):
        d = abs(a - E2M1[c])
        if d < bestd or (d == bestd and best % 2 == 1 and c % 2 == 0):
            best, bestd = c, d
    return sign | best


def codes_to_nibbles(codes):
    """Two E2M1 codes per byte, the even element in the low nibble."""
    return bytes(codes[i] | (codes[i + 1] << 4) for i in range(0, len(codes), 2))


def nibbles_to_codes(data):
    codes = []
    for b in data:
        codes.append(b & 0xF)
        codes.append((b >> 4) & 0xF)
    return codes


# ---- NVFP4: block of 16, E4M3 block scale, per-tensor global scale ----

def _e4m3_decode_quantizer(byte):
    """The reference quantizer's decode (nvfp4_quant.cuh): exponent 0 is treated as a
    normal number, ex2(e-7) * (1 + m/8), even for subnormal scale bytes."""
    e, m = (byte >> 3) & 0xF, byte & 7
    return (1.0 + m / 8.0) * 2.0 ** (e - 7)


def nvfp4_quant_block(xs, gs):
    """quantize_block_fp4_fast for one block of 16 (nvfp4_quant.cuh). Returns
    (codes[16] as 4-bit ints, scale_byte). gs is the global scale."""
    assert len(xs) == 16
    amax = max((abs(x) for x in xs), default=0.0)
    s_float = min(gs * (amax / 6.0), 448.0)
    s_byte = e4m3_encode(s_float)
    if s_byte == 0:
        return [0] * 16, 0
    r = gs / _e4m3_decode_quantizer(s_byte & 0x7F)
    return [e2m1_encode(x * r) for x in xs], s_byte


def nvfp4_dequant_block(codes, s_byte):
    """Standard E4M3 decode of the block scale (what the block-scaled MMA applies)."""
    scale = e4m3_value(s_byte & 0x7F)
    return [e2m1_value(c) * scale for c in codes]


def nvfp4_dequant_row(codes, scale_bytes):
    out = []
    for b, sb in enumerate(scale_bytes):
        out += nvfp4_dequant_block(codes[b * 16:(b + 1) * 16], sb)
    return out


# ---- MXFP8: block of 32, UE8M0 scale (byte = exponent + 127, 127 for a zero row) ----

def _pow2_ceil_byte(bits, amax_nonzero):
    """pow2_ceil_ue8m0 as the reference bit trick computes it (kernels_mxfp8.cu):
    from the fp32 bits of amax * fp32(1/448), any mantissa bit rounds the exponent
    up to the next power of two; the byte is the resulting exponent field.
    A positive fp32 subnormal product therefore lands on byte 1, and a product
    that underflows to 0.0 lands on byte 0 (the reference then uses inverse 0)."""
    if bits & 0x7FFFFF:
        bits = (bits + 0x800000) & 0x7F800000
    return (bits >> 23) & 0xFF if amax_nonzero else 127


def mxfp8_quant_block(xs):
    """quantize_mxfp8_rows for one block of 32. Returns (codes[32], scale_byte)."""
    assert len(xs) == 32
    amax = max((abs(x) for x in xs), default=0.0)
    if amax == 0.0:
        return [0] * 32, 127
    # The reference multiplies in fp32 (__fmul_rn by fp32(1/448)); rounding the
    # product to fp32 first matters at amax = 448*2^n, where the double product
    # sits one ulp above the power of two and would take the next byte up.
    prod = f32(amax * f32(1.0 / 448.0))
    bits = struct.unpack("<I", struct.pack("<f", prod))[0]
    byte = _pow2_ceil_byte(bits, True)
    inv = 0.0 if byte == 0 else 2.0 ** (127 - byte)  # reference: byte 0 -> inverse 0
    return [e4m3_encode(x * inv) for x in xs], byte


def mxfp8_dequant_block(codes, byte):
    scale = 2.0 ** (byte - 127)
    return [e4m3_value(c) * scale for c in codes]


def mxfp8_dequant_row(codes, scale_bytes):
    out = []
    for b, sb in enumerate(scale_bytes):
        out += mxfp8_dequant_block(codes[b * 32:(b + 1) * 32], sb)
    return out


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


# ---- NVFP4 experts epilogues (kernels_nvfp4.cu header) ----

def fc2_slice_combine(partials, alpha2):
    """FC2: c_s = bf16(alpha2 * acc_s) per 128-wide intermediate slice, then the c_s
    added in slice order, each add rounded to BF16, from 0. One output element."""
    y = 0.0
    for acc in partials:
        y = bf16r(y + bf16r(alpha2 * acc))
    return y


def swiglu(g, u):
    """SwiGLU as the reference computes it: bf16(g * sigmoid(g) * u)."""
    if g >= 0:
        s = 1.0 / (1.0 + math.exp(-g))
    else:
        e = math.exp(g)
        s = e / (1.0 + e)
    return bf16r(g * s * u)


# ---- QSA (kernels_qsa.cu): RMSNorm, partial RoPE (kHf form), indexer, attention ----

def rmsnorm(x, w):
    """(1 + w) RMSNorm over the head: x * rsqrt(mean(x^2) + 1e-6) * (1 + w), double."""
    n = len(x)
    r = 1.0 / math.sqrt(math.fsum(v * v for v in x) / n + 1e-6)
    return [v * r * (1.0 + wi) for v, wi in zip(x, w)]


def rope_hf(x, cos, sin, rope_dim):
    """Eager BF16 RoPE on the first rope_dim dims (kernels_qsa.cu rope_bf16): each
    product rounded to BF16, the sum rounded to BF16; dims past rope_dim unchanged.
    cos/sin hold rope_dim/2 entries (already BF16-rounded table values)."""
    half = rope_dim // 2
    out = list(x)
    for i in range(rope_dim):
        k = i % half
        c, s = cos[k], sin[k]
        if i < half:
            out[i] = bf16r(bf16r(x[i] * c) + bf16r(-x[i + half] * s))
        else:
            out[i] = bf16r(bf16r(x[i] * c) + bf16r(x[i - half] * s))
    return out


def indexer_scores(q, k, scale):
    """Per-group indexer score: scale * sum over heads of relu(q_h . K_gh).
    q: [H][d], k: [G][H][d]. The reference applies fp32(1/sqrt(d)) once (pass it as scale)."""
    scores = []
    for g in range(len(k)):
        total = 0.0
        for h in range(len(q)):
            total += max(0.0, dot(q[h], k[g][h]))
        scores.append(scale * total)
    return scores


def topk_groups(scores, topk, tail=None):
    """Groups by descending score, ties by ascending group index; the partial tail
    group (the last, possibly incomplete one) is always appended if not chosen."""
    order = sorted(range(len(scores)), key=lambda g: (-scores[g], g))
    chosen = order[:topk]
    if tail is not None and tail not in chosen:
        chosen = chosen + [tail]
    return chosen


def attn1(q, ks, vs, scale):
    """Single-head softmax attention in double over the given (selected) tokens."""
    logits = [scale * dot(q, k) for k in ks]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    denom = math.fsum(exps)
    d = len(vs[0])
    return [math.fsum(exps[t] * vs[t][j] for t in range(len(vs))) / denom for j in range(d)]


# ---- tests ----

FAIL = 0
NCHECK = 0


def check(ok, what):
    global FAIL, NCHECK
    NCHECK += 1
    if not ok:
        FAIL += 1
        print(f"FAIL {what}")


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main():
    rng = random.Random(20261213)

    # E4M3 values and codes.
    check(e4m3_value(0x38) == 1.0, "e4m3 0x38")
    check(e4m3_value(0x7E) == 448.0, "e4m3 0x7e")
    check(e4m3_value(0x01) == 2.0 ** -9, "e4m3 subnormal")
    check(e4m3_value(0x80) == 0.0 and math.copysign(1.0, e4m3_value(0x80)) < 0, "e4m3 -0")
    check(math.isnan(e4m3_value(0x7F)), "e4m3 nan")
    check(e4m3_encode(1.0) == 0x38, "e4m3 enc 1")
    check(e4m3_encode(448.0) == 0x7E, "e4m3 enc 448")
    check(e4m3_encode(1e9) == 0x7E, "e4m3 enc saturate")
    check(e4m3_encode(math.inf) == 0x7E and e4m3_encode(-math.inf) == 0xFE, "e4m3 enc inf saturates")
    check(e4m3_encode(2.0 ** 70) == 0x7E and e4m3_encode(-(2.0 ** 70)) == 0xFE, "e4m3 enc huge finite saturates")
    check(e4m3_encode(-0.0) == 0x80, "e4m3 enc -0")
    check(e4m3_encode(1.0625) == 0x38, "e4m3 tie to even (down)")
    check(e4m3_encode(1.1875) == 0x3A, "e4m3 tie to even (up)")

    # E2M1 values and codes.
    check(e2m1_value(7) == 6.0 and e2m1_value(15) == -6.0, "e2m1 extremes")
    check(e2m1_encode(0.25) == 0, "e2m1 tie to even 0")
    check(e2m1_encode(0.75) == 2, "e2m1 tie to even 2")
    check(e2m1_encode(-0.1) == 8, "e2m1 sign on zero")
    check(e2m1_encode(100.0) == 7 and e2m1_encode(-100.0) == 15, "e2m1 saturate")
    check(e2m1_encode(math.inf) == 7 and e2m1_encode(-math.inf) == 15, "e2m1 enc inf saturates")
    check(e2m1_encode(2.0 ** 70) == 7 and e2m1_encode(-(2.0 ** 70)) == 15, "e2m1 enc huge finite saturates")
    check(bf16r(1e39) == math.inf and bf16r(-1e39) == -math.inf, "bf16r overflow to inf")

    # Nibble packing: golden bytes pin the even-element-in-low-nibble order, and a
    # round trip over random codes keeps the pair consistent.
    check(codes_to_nibbles([1, 2, 8, 15]) == bytes([0x21, 0xF8]), "nibble golden order")
    codes = [rng.randrange(16) for _ in range(64)]
    check(nibbles_to_codes(codes_to_nibbles(codes)) == codes, "nibble round trip")

    # NVFP4 quantization: zero block and zero global scale leave codes 0.
    c, sb = nvfp4_quant_block([0.0] * 16, 1.0)
    check(sb == 0 and c == [0] * 16, "nvfp4 zero block")
    c, sb = nvfp4_quant_block([1.0] * 16, 0.0)
    check(sb == 0 and c == [0] * 16, "nvfp4 gs=0")

    # NVFP4 exact case: gs=1, all 3.0 -> scale byte 0x30 (0.5), codes 7 (6.0), dequant 3.0.
    c, sb = nvfp4_quant_block([3.0] * 16, 1.0)
    check(sb == 0x30 and c == [7] * 16, "nvfp4 exact block codes")
    check(nvfp4_dequant_block(c, sb) == [3.0] * 16, "nvfp4 exact block dequant")

    # NVFP4 subnormal-scale quirk: gs=1, all 0.01. Scale byte 0x01; the quantizer
    # decodes it as ex2(-7)*(1+1/8) (normal treatment), so r ~= 113.8 and codes are 2
    # (1.0); dequant with the standard decode gives 2^-9, far from the input. With a
    # standard decode r would be 512 and the codes would be 7.
    c, sb = nvfp4_quant_block([0.01] * 16, 1.0)
    check(sb == 0x01 and c == [2] * 16, "nvfp4 quirk codes")
    check(nvfp4_dequant_block(c, sb) == [2.0 ** -9] * 16, "nvfp4 quirk dequant")

    # NVFP4 huge block: scale saturates at 448 (byte 0x7e), codes saturate at 7.
    c, sb = nvfp4_quant_block([1e30] * 16, 1.0)
    check(sb == 0x7E and c == [7] * 16, "nvfp4 huge block saturates")

    # NVFP4 random block: signs preserved (or zero), and dequantized values stay
    # within half the widest E2M1 step (times the scale) of gs * x.
    xs = [rng.uniform(-4, 4) for _ in range(16)]
    c, sb = nvfp4_quant_block(xs, 2.0)
    dq = nvfp4_dequant_block(c, sb)
    check(all((d == 0.0 or (d > 0) == (x > 0)) for d, x in zip(dq, xs)), "nvfp4 signs")
    scale_v = e4m3_value(sb)
    check(all(abs(d - 2.0 * x) <= 1.5 * scale_v for d, x in zip(dq, xs)), "nvfp4 magnitudes")

    # NVFP4 GEMV hand case through nibbles: scale 1.0 (0x38), x=[1,2,0..], w=[2,1,0..] -> 4.
    xc = [2, 4] + [0] * 14
    wc = [4, 2] + [0] * 14
    xq = nibbles_to_codes(codes_to_nibbles(xc))
    check(dot(nvfp4_dequant_row(xq, [0x38]), nvfp4_dequant_row(wc, [0x38])) == 4.0, "nvfp4 gemv hand")

    # FC2 slice combine: exact integers stay exact; stepwise BF16 rounding is the rule.
    check(fc2_slice_combine([16.0, 16.0], 1.0) == 32.0, "fc2 exact")
    stepwise = 0.0
    for acc in [0.1, 0.1, 0.1]:
        stepwise = bf16r(stepwise + bf16r(1.0 * acc))
    check(fc2_slice_combine([0.1, 0.1, 0.1], 1.0) == stepwise, "fc2 stepwise bf16")
    check(fc2_slice_combine([0.1, 0.1, 0.1], 1.0) == 0.30078125, "fc2 golden value")

    # SwiGLU.
    check(swiglu(0.0, 5.0) == 0.0, "swiglu zero gate")
    check(swiglu(50.0, 1.0) == 50.0, "swiglu saturated gate")
    check(swiglu(1.0, 2.0) == bf16r(2.0 / (1.0 + math.exp(-1.0))), "swiglu at 1")
    check(-1e-20 < swiglu(-50.0, 1.0) < 0.0, "swiglu closed gate")

    # MXFP8: zero row, exact 256 case, saturation case.
    c, sb = mxfp8_quant_block([0.0] * 32)
    check(sb == 127 and c == [0] * 32, "mxfp8 zero row")
    row = [256.0] + [0.0] * 31
    c, sb = mxfp8_quant_block(row)
    check(sb == 127 and mxfp8_dequant_block(c, sb)[0] == 256.0, "mxfp8 256 exact")
    row = [257.0] + [0.0] * 31
    c, sb = mxfp8_quant_block(row)
    check(max(c) == 0x78, "mxfp8 saturates at 256 code for byte 127")
    # Scale-byte boundary: the fp32 product amax * fp32(1/448) rounds to exactly
    # 1.0 (448) and 2.0 (896), so the bytes are 127 and 128, not one higher.
    c, sb = mxfp8_quant_block([448.0] + [0.0] * 31)
    check(sb == 127 and mxfp8_dequant_block(c, sb)[0] == 448.0, "mxfp8 448 byte boundary")
    c, sb = mxfp8_quant_block([896.0] + [0.0] * 31)
    check(sb == 128 and mxfp8_dequant_block(c, sb)[0] == 896.0, "mxfp8 896 byte boundary")
    # Subnormal scale product: amax 2^-120 makes amax * fp32(1/448) an fp32
    # subnormal; the reference bit trick rounds it up to byte 1, not 0. And an
    # amax so small the product underflows to 0.0 lands on byte 0, codes 0.
    c, sb = mxfp8_quant_block([2.0 ** -120] + [0.0] * 31)
    check(sb == 1, "mxfp8 subnormal product byte 1")
    c, sb = mxfp8_quant_block([2.0 ** -149] + [0.0] * 31)
    check(sb == 0 and c == [0] * 32, "mxfp8 underflowed product byte 0, codes 0")

    # MXFP8 dequantized values are BF16-exact (4-bit significand times a power of two),
    # for every finite code (NaN codes 0x7F/0xFF excluded).
    ok = True
    for code in range(0x100):
        if code in (0x7F, 0xFF):
            continue
        for byte in (100, 127, 140):
            v = mxfp8_dequant_block([code] + [0] * 31, byte)[0]
            if bf16r(v) != v:
                ok = False
    check(ok, "mxfp8 dequant bf16-exact for all finite codes")

    # MXFP8 GEMV: the dequantized dot, recomputed here straight from the codes and
    # scale bytes (not via mxfp8_dequant_block), must match the oracle path; and it
    # must stay within quantization error of the original dot.
    xs = [rng.uniform(-3, 3) for _ in range(32)]
    ws = [rng.uniform(-1, 1) for _ in range(32)]
    xq, xb = mxfp8_quant_block(xs)
    wq, wb = mxfp8_quant_block(ws)
    direct = math.fsum((e4m3_value(a) * 2.0 ** (xb - 127)) * (e4m3_value(b) * 2.0 ** (wb - 127))
                       for a, b in zip(xq, wq))
    via = dot(mxfp8_dequant_block(xq, xb), mxfp8_dequant_block(wq, wb))
    check(close(via, direct), "mxfp8 gemv matches direct dequant")
    check(abs(via - dot(xs, ws)) <= 0.08 * max(1.0, abs(dot(xs, ws))), "mxfp8 gemv near original")

    # RMSNorm.
    out = rmsnorm([3.0, 4.0], [0.0, 0.0])
    r = 1.0 / math.sqrt(12.5 + 1e-6)
    check(close(out[0], 3.0 * r) and close(out[1], 4.0 * r), "rmsnorm 3-4")
    out = rmsnorm([2.0] * 4, [0.0] * 4)
    check(close(out[0], 2.0 / math.sqrt(4.0 + 1e-6)), "rmsnorm constant")
    out = rmsnorm([3.0, 4.0], [1.0, 0.0])
    check(close(out[0], 3.0 * r * 2.0) and close(out[1], 4.0 * r), "rmsnorm (1+w) gain")

    # RoPE (kHf): crafted cos/sin picks out identity, swap and negation.
    out = rope_hf([1.0, 2.0, 3.0, 4.0, 9.0, 9.0], [1.0, 0.0], [0.0, 1.0], 4)
    check(out == [1.0, -4.0, 3.0, 2.0, 9.0, 9.0], "rope_hf crafted")
    # RoPE rounding points bite on non-BF16 inputs: the stepwise BF16 result must
    # differ from the unrounded double rotation, and match a hand-stepped BF16 walk.
    xin = [0.1, 0.2, 0.3, 0.4, 5.0, 6.0]
    out = rope_hf(xin, [0.5, 0.25], [0.25, 0.5], 4)
    plain = [xin[0] * 0.5 - xin[2] * 0.25, xin[1] * 0.25 - xin[3] * 0.5,
             xin[2] * 0.5 + xin[0] * 0.25, xin[3] * 0.25 + xin[1] * 0.5, 5.0, 6.0]
    exp0 = bf16r(bf16r(xin[0] * 0.5) + bf16r(-xin[2] * 0.25))
    exp1 = bf16r(bf16r(xin[1] * 0.25) + bf16r(-xin[3] * 0.5))
    check(out[0] == exp0 and out[1] == exp1, "rope_hf bf16 rounding points")
    check(out[0] != plain[0] or out[1] != plain[1], "rope_hf rounding is not identity here")

    # Indexer scores: relu clamps negatives; topk order and tail append.
    q = [[1.0, 0.0], [0.0, 1.0]]
    k = [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[-1.0, 0.0], [0.0, 5.0]]]
    scale = f32(1.0 / math.sqrt(2.0))
    sc = indexer_scores(q, k, scale)
    check(close(sc[0], scale) and sc[1] == 0.0 and close(sc[2], 5 * scale), "indexer scores")
    check(topk_groups(sc, 2) == [2, 0], "indexer topk")
    check(topk_groups(sc, 2, tail=1) == [2, 0, 1], "indexer tail append")
    check(topk_groups([1.0, 1.0, 0.5], 1) == [0], "indexer tie by ascending index")
    check(topk_groups([5.0, 1.0, 0.0], 1, tail=0) == [0], "indexer tail already chosen")

    # Attention: two tokens, softmax computed independently here.
    out = attn1([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 4.0]], 1.0)
    e = math.exp(1.0)
    check(close(out[0], 2.0 * e / (e + 1.0)) and close(out[1], 4.0 / (e + 1.0)), "attn1 two tokens")

    print(f"test_qwen_cpu_oracle: {NCHECK} checks, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
