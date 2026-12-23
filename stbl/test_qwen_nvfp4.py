"""Qwen3.8-Flash-Next's 4-bit checkpoint kernels on the GPU (models/qwen4_exp/kernels_nvfp4.cu, kernels_mxfp8.cu, kernels_w4a16.cu,
kernels_ngq.cu), no model loaded:
- bitwise, counted: the routed experts' multi-column calls against one-column calls (FC1, FC2, W4A16), the MXFP8 projections' n rows
  against one row (A16, W8A8), W8A8's activation quantization against its definition (mxfp8_rows), the prefill's BF16 scatter, the
  n-gram rows against bf16(fp32(e2m1 * e4m3) * scale2); with --probe / --ref: one expert's output (FC1 -> SwiGLU -> FC2, weight 1, the
  reference's deterministic merge) against the vLLM build's b12x MoE on the reference's random weights (case-*.npz) and on the
  checkpoint's experts (moe-L*.npz), and the MXFP8 projections against b12x blockscaled.mm on the checkpoint's tensors (dense.npz);
- reported, not counted: the SwiGLU against an exact silu, A16 against an fp32 matmul of the decoded weights, W4A16 against an fp32
  matmul, read rates of the expert GEMV for 1 .. 8 columns.
usage: test_qwen_nvfp4.py [--probe DIR] [--ref DIR --ckpt DIR] [--json OUT] [--no-speed]   (the library: STBL_QWNV_LIB, default libstbl.so next to this file;
QWNV_XPIPE=1: each one-expert check against b12x also through the one-launch layer kernel, stbl_qw_xpipe_test, in the official
arithmetic: its differences from b12x reported on their own line)
"""
import argparse
import ctypes
import glob
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.environ.get("STBL_QWNV_LIB") or os.path.join(HERE, "libstbl.so"))
P, I, Z, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
lib.stbl_qw_mxfp8_xq_bytes.restype = Z
dev = "cuda"
SLOT, GATE, UP, GATE_S, UP_S, FC2, DOWN_S, SCAL = 2765056, 0, 819200, 1638400, 1740800, 1843200, 2662400, 2764800
torch.manual_seed(1202)
res = {"counted": {}, "reported": {}}
bad = 0


def p(t):
    return P(t.data_ptr())


def report(name, a, b, exact=True):
    """a, b: tensors compared bit for bit as their 32-, 16- or 8-bit patterns (one pattern per element)."""
    global bad
    torch.cuda.synchronize()
    a, b = a.contiguous().reshape(-1), b.contiguous().reshape(-1)
    view = {4: torch.int32, 2: torch.int16, 1: torch.uint8}[a.element_size()]
    ai, bi = a.view(view), b.view(view)
    d = int((ai != bi).sum())
    zero_only = int(((ai != bi) & (a.float() == 0) & (b.float() == 0)).sum())
    row = {"differ": d, "of": a.numel(), "zero_sign_only": zero_only}
    if d and a.is_floating_point():
        af, bf = a.float(), b.float()
        row["max_rel"] = float(((af - bf).abs() / bf.abs().clamp_min(1e-30)).max())
    (res["counted"] if exact else res["reported"])[name] = row
    if exact:
        bad += d
    print(f"{name}: {d} of {a.numel()} differ{'' if exact else ' (reported, not counted)'}"
          + (f", max rel {row['max_rel']:.3g}" if 'max_rel' in row else ""), flush=True)


def bf(x):
    return x.bfloat16().float()


def ptrs(ts, ctype=P):
    return (ctype * len(ts))(*[P(t.data_ptr()) if t is not None else None for t in ts])


# ---- the expert GEMV: matrices (slots) with their columns
def scalars(in_g, in_d, ws2_g, ws2_d):
    """The companion scalars as experts_nvfp4.cu computes them (IEEE single precision, the vLLM build's order)."""
    f = np.float32
    a1 = f(1.0) / f(in_g)
    a2 = f(1.0) / f(in_d)
    # then the official scalars (kernels_xpipe.cu): input_scale, input_scale * weight_scale_2 for gate, up (the shared in_g, ws2_g here), down
    return np.array([a1, f(ws2_g) / a1, a2, f(ws2_d) / a2, f(in_g), f(in_g) * f(ws2_g), f(in_g), f(in_g) * f(ws2_g), f(in_d),
                     f(in_d) * f(ws2_d)], dtype=np.float32)


def make_slot(gate, up, gate_s, up_s, down, down_s, sc):
    s = np.zeros(SLOT, dtype=np.uint8)
    for at, a in ((GATE, gate), (UP, up), (GATE_S, gate_s), (UP_S, up_s), (FC2, down), (DOWN_S, down_s)):
        b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        s[at:at + b.size] = b
    b = np.asarray(sc, dtype=np.float32).view(np.uint8)
    s[SCAL:SCAL + b.size] = b
    return torch.from_numpy(s).to(dev)


def random_slot(w4a16=False):
    g = lambda *sh: np.random.randint(0, 256, sh, dtype=np.uint8)  # noqa: E731
    sf = lambda *sh: np.random.randint(0x20, 0x40, sh, dtype=np.uint8)  # noqa: E731  positive normal E4M3, 2^-3 .. 1.875
    if w4a16:
        sc = np.array([0, np.random.uniform(1e-3, 1e-2), 0, np.random.uniform(1e-3, 1e-2)], dtype=np.float32)
    else:
        sc = scalars(np.random.uniform(1e-3, 1e-1), np.random.uniform(1e-3, 1e-1), np.random.uniform(1e-4, 1e-2), np.random.uniform(1e-4, 1e-2))
    return make_slot(g(640, 1280), g(640, 1280), sf(640, 160), sf(640, 160), g(2560, 320), sf(2560, 40), sc)


def gemv(fn, slots, cols, xs, fc2):
    """slots: list of slot tensors; cols[j]: column count; xs[j][c]: input [k] tensors. Returns ys[j][c]."""
    rows, k = (2560, 640) if fc2 else (1280, 2560)
    out = []
    for j0 in range(0, len(slots), 16):
        js = range(j0, min(len(slots), j0 + 16))
        w = [P(slots[j].data_ptr() + (FC2 if fc2 else 0)) for j in js]
        ys = [[torch.zeros(rows, device=dev) for _ in range(cols[j])] for j in js]
        xa, ya = [], []
        for jj, j in enumerate(js):
            for c in range(8):
                xa.append(xs[j][min(c, cols[j] - 1)]), ya.append(ys[jj][min(c, cols[j] - 1)])
        fn((P * len(w))(*w), (I * len(w))(*[cols[j] for j in js]), ptrs(xa), ptrs(ya), I(len(w)), I(rows), I(k), None)
        out += ys
    return out


def expert_chain(slot_list, x_by_slot):
    """FC1 -> SwiGLU -> FC2 for each slot's columns (the decode path's three entries); returns [slot][col] y [2560]."""
    cols = [len(v) for v in x_by_slot]
    g = gemv(lib.stbl_qw_nvfp4_gemv, slot_list, cols, x_by_slot, False)
    mids = []
    for j, yj in enumerate(g):
        gu = torch.stack(yj)
        mid = torch.zeros(len(yj), 640, device=dev)
        lib.stbl_qw_nvfp4_act2(p(mid), p(gu), I(len(yj)), I(640), None)
        mids.append([mid[c] for c in range(len(yj))])
    return gemv(lib.stbl_qw_nvfp4_gemv, slot_list, cols, mids, True), g, mids


def section_self():
    # 1. experts: multi-column (16 matrices, 1 .. 8 columns) = one column at a time
    for name, fn, w4 in (("nvfp4", lib.stbl_qw_nvfp4_gemv, False), ("w4a16", lib.stbl_qw_w4a16_gemv, True)):
        slots = [random_slot(w4) for _ in range(16)]
        cols = [1 + j % 8 for j in range(16)]
        for fc2, k in ((False, 2560), (True, 640)):
            xs = [[bf(torch.randn(k, device=dev) * 0.5) for _ in range(cols[j])] for j in range(16)]
            many = gemv(fn, slots, cols, xs, fc2)
            one = [[gemv(fn, [slots[j]], [1], [[xs[j][c]]], fc2)[0][0] for c in range(cols[j])] for j in range(16)]
            report(f"{name} {'FC2' if fc2 else 'FC1'}: 16 matrices x 1..8 columns = one column", torch.stack([y for r in many for y in r]),
                   torch.stack([y for r in one for y in r]))
            if w4 and not fc2:  # W4A16 FC1 against an fp32 matmul of the decoded weights (reported)
                sl = slots[0]
                codes = sl[GATE:GATE + 1280 * 1280].view(1280, 1280)
                q = torch.stack([FP4[(codes & 15).long()], FP4[(codes >> 4).long()]], -1).reshape(1280, 2560)
                wd = q * e4m3(sl[GATE_S:GATE_S + 1280 * 160].view(1280, 160)).repeat_interleave(16, 1)
                alpha = sl[SCAL:SCAL + 16].view(torch.float32)[1]
                report("w4a16 FC1 against fp32 matmul", many[0][0], (wd @ xs[0][0]) * alpha, exact=False)
    # 2. MXFP8: n rows = one row
    for rows, k in ((640, 2560), (2560, 640), (48, 2560), (2560, 6144)):
        w = torch.randint(0, 256, (rows, k), dtype=torch.uint8, device=dev)
        w[(w & 0x7f) == 0x7f] = 0  # no E4M3 NaN
        s = torch.randint(118, 130, (rows, k // 32), dtype=torch.uint8, device=dev)
        for n, form in ((8, "a16"), (40, "w8a8")):
            x = bf(torch.randn(n, k, device=dev))
            y = torch.zeros(n, rows, device=dev)
            mx8(form, y, w, s, x)
            y1 = torch.cat([mx8(form, torch.zeros(1, rows, device=dev), w, s, x[i:i + 1]) for i in range(n)])
            report(f"mxfp8 {form} {rows}x{k}: {n} rows = one row", y, y1)
        if rows == 640:
            n = 40
            xq = torch.zeros(int(lib.stbl_qw_mxfp8_xq_bytes(I(n), I(k))), dtype=torch.uint8, device=dev)
            x = bf(torch.randn(n, k, device=dev) * torch.exp(torch.randn(n, k // 32, 1, device=dev) * 3).repeat_interleave(32, -1).reshape(n, k))
            x[0, :32] = 0
            lib.stbl_qw_mxfp8_w8a8(p(torch.zeros(n, rows, device=dev)), p(w), p(s), p(x), Z(k), I(rows), I(k), I(n), p(xq), None)
            codes, sc = mxfp8_rows_ref(x)
            report("mxfp8 W8A8 activation codes = mxfp8_rows", xq[:n * k].view(n, k), codes)
            report("mxfp8 W8A8 activation scales = mxfp8_rows", xq[n * k:].view(n, k // 32), sc)
            yv = torch.zeros(4, rows, device=dev)
            mx8("a16", yv, w, s, x[:4])
            wd = e4m3(w) * torch.exp2(s.float() - 127).repeat_interleave(32, 1)
            report("mxfp8 A16 against fp32 matmul", yv, bf(x[:4] @ wd.t()), exact=False)
    # 3. scatter, n-gram rows
    q, D = 37, 2560
    src = bf(torch.randn(q, D, device=dev))
    yi = torch.randperm(80, device=dev)[:q].int()
    eo = torch.zeros(80, D, dtype=torch.bfloat16, device=dev)
    lib.stbl_qw_nvfp4_scatter(p(eo), p(src), p(yi), I(q), I(D), None)
    ref = torch.zeros_like(eo)
    ref[yi.long()] = src.bfloat16()
    report("prefill scatter", eo, ref)
    n = 5
    rows = torch.randint(0, 256, (n, 16, 90), dtype=torch.uint8, device=dev)
    rows[..., 80:] = torch.randint(0x18, 0x48, (n, 16, 10), dtype=torch.uint8, device=dev)
    e = torch.zeros(n, 2560, device=dev)
    s2 = 0.0123
    lib.stbl_qw_ngram_nvfp4(p(e), p(rows), Fl(s2), I(n), None)
    report("n-gram rows = bf16(fp32(e2m1 * e4m3) * scale2)", e, ngram_ref(rows, s2))
    # 4. SwiGLU against exact silu (reported)
    gu = torch.randn(64, 1280, device=dev) * 3
    mid = torch.zeros(64, 640, device=dev)
    lib.stbl_qw_nvfp4_act2(p(mid), p(gu), I(64), I(640), None)
    g, u = gu[:, :640], gu[:, 640:]
    report("SwiGLU against bf16(silu(g) * u)", mid, bf(g * torch.sigmoid(g) * u), exact=False)


FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)


def e4m3(b):
    return b.view(torch.float8_e4m3fn).float()


def ngram_ref(rows, s2):
    codes = rows[..., :80]
    q = torch.stack([FP4[(codes & 15).long()], FP4[(codes >> 4).long()]], -1).reshape(*codes.shape[:-1], 160)
    s = e4m3(rows[..., 80:].contiguous()).repeat_interleave(16, -1)
    return bf((q * s) * torch.tensor(s2, dtype=torch.float32)).reshape(rows.shape[0], 2560)


def mxfp8_rows_ref(x):
    """mxfp8_rows (b12x _lib/quant/mxfp8_rows.py): scale = pow2_ceil(amax * fp32(1/448)) by bits, 127 for amax 0;
    codes = e4m3_rn(x * 2^(127 - byte))."""
    n, k = x.shape
    xb = x.view(n, k // 32, 32)
    t = xb.abs().amax(-1) * torch.tensor(1 / 448, dtype=torch.float32)
    bits = t.view(torch.int32)
    up = (bits & 0x7FFFFF) != 0
    bits = torch.where(up, (bits + 0x800000) & 0x7F800000, bits)
    byte = ((bits >> 23) & 0xFF)
    byte = torch.where(xb.abs().amax(-1) == 0, torch.full_like(byte, 127), byte)
    inv = torch.exp2((127 - byte).float())
    codes = (xb * inv[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(n, k)
    return codes, byte.to(torch.uint8)


def mx8(form, y, w, s, x):
    rows, k = w.shape
    n = x.shape[0]
    if form == "a16":
        ws = torch.zeros(4 * n * rows, device=dev)
        lib.stbl_qw_mxfp8_a16(p(y), p(w), p(s), p(x), Z(x.stride(0)), I(rows), I(k), I(n), p(ws), I(0), None)
    else:
        xq = torch.zeros(int(lib.stbl_qw_mxfp8_xq_bytes(I(n), I(k))), dtype=torch.uint8, device=dev)
        lib.stbl_qw_mxfp8_w8a8(p(y), p(w), p(s), p(x), Z(x.stride(0)), I(rows), I(k), I(n), p(xq), None)
    torch.cuda.synchronize()
    return y


# ---- the checkpoint (safetensors read directly: header, then the tensor's bytes)
class Ckpt:
    def __init__(self, d):
        self.d = d
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        self.hdr = {}

    def raw(self, name):
        shard = os.path.join(self.d, self.where[name])
        if shard not in self.hdr:
            with open(shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[shard] = (8 + n, json.loads(f.read(n)))
        base, h = self.hdr[shard]
        t = h[name]
        a, b = t["data_offsets"]
        return np.fromfile(shard, dtype=np.uint8, count=b - a, offset=base + a), t["shape"]

    def f32(self, name):
        return np.frombuffer(self.raw(name)[0].tobytes(), dtype=np.float32)[0]

    def expert_slot(self, il, e):
        b = f"model.language_model.layers.{il}.mlp.experts.{e}."
        r = lambda m, t: self.raw(b + m + "." + t)[0]  # noqa: E731
        sc = scalars(max(self.f32(b + "gate_proj.input_scale"), self.f32(b + "up_proj.input_scale")), self.f32(b + "down_proj.input_scale"),
                     self.f32(b + "gate_proj.weight_scale_2"), self.f32(b + "down_proj.weight_scale_2"))
        return make_slot(r("gate_proj", "weight"), r("up_proj", "weight"), r("gate_proj", "weight_scale"), r("up_proj", "weight_scale"),
                         r("down_proj", "weight"), r("down_proj", "weight_scale"), sc)


def bits16(a):
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).to(dev)


def from_bits(a):
    return bits16(a).view(torch.bfloat16).float()


def one_expert_check(name, x, ids, det, slot_of):
    """Rows i: expert ids[i, 0] with weight 1 (the others 0): our FC1 -> SwiGLU -> FC2 against det (BF16 bits)."""
    e0 = ids[:, 0]
    experts = sorted(set(int(e) for e in e0))
    slots = [slot_of(e) for e in experts]
    xs = [[x[i] for i in range(len(e0)) if e0[i] == e] for e in experts]
    order = [i for e in experts for i in range(len(e0)) if e0[i] == e]
    ys = []  # at most 8 columns a call
    for j, e in enumerate(experts):
        for c0 in range(0, len(xs[j]), 8):
            ys += expert_chain([slots[j]], [xs[j][c0:c0 + 8]])[0][0]
    got = torch.stack(ys).bfloat16()
    want = from_bits(det)[order].bfloat16()
    report(name, got, want)
    if os.environ.get("QWNV_XPIPE") == "1":  # the same experts through the one-launch layer kernel (kernels_xpipe.cu)
        report(name + " (one launch)", torch.stack(xpipe_chain(slots, xs)).bfloat16(), want)


class QwXMat(ctypes.Structure):
    _fields_ = [("w", P), ("nc", I), ("x", P * 8), ("y", P * 8)]


def xpipe_chain(slots, xs):
    """FC1 -> SwiGLU -> FC2 of each slot's columns by stbl_qw_xpipe_test (every 8 columns a matrix, at most 96 pairs a launch); returns
    the FC2 outputs [2560] in slot then column order."""
    recs = [(j, xs[j][c0:c0 + 8]) for j in range(len(slots)) for c0 in range(0, len(xs[j]), 8)]
    out, i = [], 0
    while i < len(recs):
        grp, n = [], 0
        while i < len(recs) and n + len(recs[i][1]) <= 96:
            grp.append(recs[i])
            n += len(recs[i][1])
            i += 1
        f1, f2, ys = (QwXMat * len(grp))(), (QwXMat * len(grp))(), []
        for k, (j, cols) in enumerate(grp):
            f1[k].w, f2[k].w = slots[j].data_ptr(), slots[j].data_ptr() + FC2
            f1[k].nc = f2[k].nc = len(cols)
            for c, x in enumerate(cols):
                g, y = torch.zeros(1280, device=dev), torch.zeros(2560, device=dev)
                f1[k].x[c], f1[k].y[c], f2[k].x[c], f2[k].y[c] = x.data_ptr(), g.data_ptr(), g.data_ptr(), y.data_ptr()
                ys.append((g, y))
        if lib.stbl_qw_xpipe_test(f1, I(len(grp)), f2, I(len(grp)), I(0), I(0), I(-1), I(0), None) == 0:
            raise RuntimeError("stbl_qw_xpipe_test declined")
        out += [y for _, y in ys]
    torch.cuda.synchronize()
    return out


def section_ref(probe, ref, ck):
    for f in sorted(glob.glob(os.path.join(probe or "/nonexistent", "case-*.npz"))):  # the random-weight probe (one expert per token)
        z = np.load(f)
        def slot_of(e, z=z):
            i = int(np.nonzero(z["experts"] == e)[0][0])
            sc = scalars(z["input_scale_13"][i], z["input_scale_2"][i], z["ws2_13"][i], z["ws2_2"][i])
            return make_slot(z["w13"][i, :640], z["w13"][i, 640:], z["w13_scale"][i, :640], z["w13_scale"][i, 640:], z["w2"][i], z["w2_scale"][i], sc)
        one_expert_check(f"b12x MoE, random weights, {os.path.basename(f)}", from_bits(z["x"]), z["topk_ids"], z["det"], slot_of)
    if ck is None or not ref:
        return
    for f in sorted(glob.glob(os.path.join(ref, "moe-L*.npz"))):
        z = np.load(f)
        il = int(os.path.basename(f)[5:7])
        cache = {}
        slot_of = lambda e: cache.setdefault(e, ck.expert_slot(il, e))  # noqa: E731
        for m in sorted(int(k[2:]) for k in z.files if k.startswith("x_")):
            one_expert_check(f"b12x MoE, layer {il}, M {m}", from_bits(z[f"x_{m}"]), z[f"ids_{m}"], z[f"det_{m}"], slot_of)
    dz = os.path.join(ref, "dense.npz")
    if os.path.exists(dz):
        z = np.load(dz)
        for key in sorted(k for k in z.files if k.endswith("__x")):
            tname, m = key[:-3].rsplit("__m", 1)
            w, shape = ck.raw(tname + ".weight")
            s, _ = ck.raw(tname + ".weight_scale")
            rows, k = shape
            wt = torch.from_numpy(w.reshape(rows, k)).to(dev)
            st = torch.from_numpy(s.reshape(rows, k // 32)).to(dev)
            x = from_bits(z[key])
            y = mx8("a16" if int(m) <= 8 else "w8a8", torch.zeros(x.shape[0], rows, device=dev), wt, st, x)
            report(f"b12x blockscaled.mm {tname} M {m}", y.bfloat16(), from_bits(z[key[:-3] + "__y"]).bfloat16())
            if os.environ.get("QWNV_XPIPE") == "1" and int(m) <= 8:  # the same projection with its weights streamed (kernels_mxpipe.cu)
                y2 = torch.full((x.shape[0], rows), float("nan"), device=dev)
                if lib.stbl_qw_mxfp8_a16_pipe((P * 1)(P(wt.data_ptr())), (P * 1)(P(st.data_ptr())), (P * 1)(P(y2.data_ptr())), (I * 1)(rows), I(1),
                                              p(x), Z(x.stride(0)), I(k), I(x.shape[0]), I(0), None, I(0), I(2), None) == 0:
                    raise RuntimeError("stbl_qw_mxfp8_a16_pipe declined")
                torch.cuda.synchronize()
                report(f"b12x blockscaled.mm {tname} M {m} (one launch)", y2.bfloat16(), from_bits(z[key[:-3] + "__y"]).bfloat16())


def section_speed():
    """Read rate of the expert GEMV (FC1 then FC2 of 10 experts), 1 .. 8 columns; reported."""
    slots = [random_slot() for _ in range(10)]
    rows = {}
    for nc in range(1, 9):
        xs1 = [[bf(torch.randn(2560, device=dev)) for _ in range(nc)] for _ in range(10)]
        xs2 = [[bf(torch.randn(640, device=dev)) for _ in range(nc)] for _ in range(10)]
        for _ in range(3):
            gemv(lib.stbl_qw_nvfp4_gemv, slots, [nc] * 10, xs1, False), gemv(lib.stbl_qw_nvfp4_gemv, slots, [nc] * 10, xs2, True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            gemv(lib.stbl_qw_nvfp4_gemv, slots, [nc] * 10, xs1, False), gemv(lib.stbl_qw_nvfp4_gemv, slots, [nc] * 10, xs2, True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        rows[nc] = {"us": round(dt * 1e6, 1), "GB_s": round(10 * 2764800 / dt / 1e9, 1)}
        print(f"read rate, {nc} columns: {rows[nc]['us']} us for 10 experts, {rows[nc]['GB_s']} GB/s (host launch included)", flush=True)
    res["reported"]["read_rate"] = rows


def section_hip_gate():
    # HIP load gate (issue #8): stbl_open of a Qwen4Exp directory stops by name on a HIP build, before
    # any weight file is read (make_recipe reads only config.json, then the gate fires). The probe runs
    # everywhere (a temp config.json only, plus the load's setenv defaults); it counts only under
    # STBL_TEST_HIP=1, which the Strix Halo validation run sets. On a CUDA build the same call fails
    # later (no weight files in the temp dir).
    import tempfile
    global bad
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]}, f)
        err = ctypes.create_string_buffer(4096)
        lib.stbl_open.restype = P
        h = lib.stbl_open(os.fsencode(d), 4096, 0, err, 4096)
        msg = err.value.decode(errors="replace")
        gated = not h and "not available in the HIP build" in msg
        if h:
            lib.stbl_close.argtypes = [P]
            lib.stbl_close(h)
    if os.environ.get("STBL_TEST_HIP") == "1":
        if not gated:
            bad += 1
        res["counted"]["hip_load_gate"] = {"differ": 0 if gated else 1, "of": 1}
        print(f"hip load gate: {'ok' if gated else 'FAIL'}: {msg[:140]}", flush=True)
    else:
        res["reported"]["hip_load_gate"] = {"gated": gated, "err": msg[:160]}
        print(f"hip load gate probe: gated={gated} (set STBL_TEST_HIP=1 on a HIP build to count it)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe")  # the random-weight probe's case-*.npz directory
    ap.add_argument("--ref")    # the checkpoint references' directory (moe-L*.npz, dense.npz)
    ap.add_argument("--ckpt")
    ap.add_argument("--json")
    ap.add_argument("--no-speed", action="store_true")
    a = ap.parse_args()
    np.random.seed(1202)
    section_hip_gate()
    section_self()
    if a.probe or a.ref:
        section_ref(a.probe, a.ref, Ckpt(a.ckpt) if a.ckpt else None)
    if not a.no_speed:
        section_speed()
    res["bad"] = bad
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(f"total counted differences: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
