"""Tests of the Mac reference harness (ref/mac/).

Run: ref/mac/.venv/bin/python -m pytest tests/mac/ref -q
The checkpoint tests skip when ~/models/DeepSeek-V4.1-Flash-1214 (or STBL_OFFICIAL) lacks the shards they need.
"""
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MAC = os.path.join(ROOT, "ref", "mac")
sys.path[:0] = [MAC, os.path.join(ROOT, "ref")]

import ckpt as C  # noqa: E402
import kernel as K  # noqa: E402  (ref/kernel.py, the stand-ins for the official tilelang kernels)

CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1214"))


# --- the safetensors reader ---------------------------------------------------------------------------------------

def write_st(path, tensors, truncate=0):
    header, blobs, off = {}, [], 0
    for name, (dtype, arr) in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    data = struct.pack("<Q", len(h)) + h + b"".join(blobs)
    open(path, "wb").write(data[:len(data) - truncate])


def test_shard_complete_and_reads(tmp_path):
    a = np.arange(48, dtype=np.float32).reshape(6, 8)
    b = np.arange(-64, 64, dtype=np.int8).reshape(16, 8)
    write_st(tmp_path / "model-00001-of-00002.safetensors", {"a": ("F32", a), "b": ("I8", b)})
    write_st(tmp_path / "model-00002-of-00002.safetensors", {"c": ("F32", a)}, truncate=5)
    json.dump({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00001-of-00002.safetensors",
                              "c": "model-00002-of-00002.safetensors"}},
              open(tmp_path / "model.safetensors.index.json", "w"))
    assert C.shard_complete(str(tmp_path / "model-00001-of-00002.safetensors"))
    assert not C.shard_complete(str(tmp_path / "model-00002-of-00002.safetensors"))
    ck = C.Checkpoint(str(tmp_path))
    assert ck.missing_files == ["model-00002-of-00002.safetensors"]
    assert ck.has("a") and not ck.has("c")
    with pytest.raises(FileNotFoundError, match="00002"):
        ck.require(["a", "c"])
    assert np.array_equal(ck.view("a").numpy(), a)
    assert np.array_equal(ck.read("b").numpy(), b)
    idx = np.array([5, 0, 3, 3])
    assert np.array_equal(ck.rows("b", idx).numpy(), b[idx])
    assert np.array_equal(ck.rows("a", idx).numpy(), a[idx])


# --- the formats: every code of E4M3, E8M0 and E2M1 decodes to the value of its definition --------------------------

def e4m3(code):
    s, e, m = code >> 7, (code >> 3) & 15, code & 7
    if e == 15 and m == 7:
        return float("nan")
    v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -v if s else v


def test_e4m3_all_codes():
    got = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    want = np.array([e4m3(c) for c in range(256)], np.float32)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.array_equal(got[~np.isnan(got)], want[~np.isnan(want)])


def test_e8m0_all_codes():
    got = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e8m0fnu).float().numpy()
    assert np.isnan(got[255])
    assert np.array_equal(got[:255], np.array([2.0 ** (c - 127) for c in range(255)], np.float32))


def test_fp4_table():
    # E2M1: s, e (2 bits, bias 1), m (1 bit); e == 0 is subnormal (m * 0.5)
    want = []
    for c in range(16):
        s, e, m = c >> 3, (c >> 1) & 3, c & 1
        v = m * 0.5 if e == 0 else (1 + m / 2) * 2.0 ** (e - 1)
        want.append(-v if s else v)
    assert K.FP4_TABLE.tolist() == want


# --- the kernel stand-ins against a direct FP64 computation from the stored values ------------------------------------

def rand_fp8_weight(n, k, g):
    w = torch.randn(n, k, generator=g).clamp(-6, 6).to(torch.float8_e4m3fn)
    s = (2.0 ** torch.randint(-12, -4, (n // 32, k // 32), generator=g).float()).to(torch.float8_e8m0fnu)
    return w, s


def test_act_quant_ue8m0():
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(5, 256, generator=g) * 3).to(torch.bfloat16)
    y, s = K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    xf = x.float().view(5, 8, 32)
    amax = xf.abs().amax(-1).clamp_min(1e-4)
    want_s = 2.0 ** torch.ceil(torch.log2(amax / 448.0))
    assert torch.equal(s.float(), want_s)
    assert torch.equal(y.float(), (xf / want_s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float().view(5, 256))
    z = x.clone()
    K.act_quant(z, 32, "ue8m0", torch.float8_e8m0fnu, True)
    assert torch.equal(z, (y.float().view(5, 8, 32) * want_s[..., None]).view(5, 256).to(torch.bfloat16))


def test_fp4_round_ties_to_even():
    v = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -5.0, 6.0, 0.1, 2.9])
    assert K._round_fp4(v).tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -4.0, 6.0, 0.0, 3.0]


def test_fp8_gemm_exact_products():
    g = torch.Generator().manual_seed(2)
    n, k, m = 96, 160, 3
    w, ws = rand_fp8_weight(n, k, g)
    x = torch.randn(m, k, generator=g).to(torch.bfloat16)
    a, a_s = K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    c = K.fp8_gemm(a, a_s, w, ws, torch.float8_e8m0fnu, 32)
    A = a.double().view(m, -1, 32) * a_s.double().view(m, -1, 1)
    W = w.double().view(n // 32, 32, k // 32, 32) * ws.double().view(n // 32, 1, k // 32, 1)
    want = (A.view(m, k) @ W.view(n, k).t())
    # bf16 output: one rounding of an FP32 sum of exact products
    assert torch.allclose(c.double(), want, rtol=2 ** -8, atol=1e-6)


def test_fp4_gemm_exact_products():
    g = torch.Generator().manual_seed(3)
    n, k, m = 64, 128, 2
    codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.int32).to(torch.uint8)
    ws = (2.0 ** torch.randint(-8, -2, (n, k // 32), generator=g).float()).to(torch.float8_e8m0fnu)
    x = torch.randn(m, k, generator=g).to(torch.bfloat16)
    a, a_s = K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    c = K.fp4_gemm(a, a_s, codes.view(torch.float4_e2m1fn_x2), ws, torch.float8_e8m0fnu, 32)
    tab = K.FP4_TABLE.double()
    vals = torch.stack([tab[(codes & 15).long()], tab[(codes >> 4).long()]], -1).view(n, k)  # low nibble first
    W = (vals.view(n, -1, 32) * ws.double().view(n, -1, 1)).view(n, k)
    A = (a.double().view(m, -1, 32) * a_s.double().view(m, -1, 1)).view(m, k)
    assert torch.allclose(c.double(), A @ W.t(), rtol=2 ** -8, atol=1e-6)


def test_sparse_attn_matches_dense_softmax():
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, 3, 4, 64, generator=g).to(torch.bfloat16)
    kv = torch.randn(1, 10, 64, generator=g).to(torch.bfloat16)
    sink = torch.randn(4, generator=g)
    idx = torch.tensor([[[0, 1, 2, -1], [3, 4, -1, -1], [5, 6, 7, 9]]], dtype=torch.int32)
    o = K.sparse_attn(q, kv, sink, idx, 0.125).double()
    for t in range(3):
        sel = [i for i in idx[0, t].tolist() if i >= 0]
        kk = kv[0, sel].double()
        s = (q[0, t].double() @ kk.t()) * 0.125
        p = torch.exp(s - s.amax(-1, keepdim=True))
        den = p.sum(-1) + torch.exp(sink.double() - s.amax(-1))
        want = (p @ kk) / den[:, None]
        assert torch.allclose(o[0, t], want, rtol=2e-2, atol=2e-2)  # P in bf16, output in bf16


# --- the official model on real weights (skips until the shards are there) ------------------------------------------

def have_shards(*names):
    return all(os.path.isfile(os.path.join(CKPT, n)) and C.shard_complete(os.path.join(CKPT, n)) for n in names)


@pytest.mark.skipif(not have_shards("model-00002-of-00048.safetensors", "model-00003-of-00048.safetensors",
                                    "model-00043-of-00048.safetensors"), reason="layer 0 / head shards not complete")
def test_one_layer_batched_vs_stepwise(tmp_path):
    py = sys.executable
    common = ["--ids", "0,100,2000,30000,400,5000,60000,700", "--tokens", "3", "--n-layers", "1", "--streams",
              "--no-eos-stop"]
    for d, extra in (("b", ["--golden"]), ("s", ["--stepwise"])):
        subprocess.run([py, os.path.join(MAC, "run_ref_mac.py"), str(tmp_path / d), *common, *extra], check=True,
                       capture_output=True)
    A, B = np.load(tmp_path / "b" / "run.npz"), np.load(tmp_path / "s" / "run.npz")
    assert A["prompt_logits"].shape == (8, 129280) and A["routes"].shape == (8 + 2, 1, 6)
    assert np.allclose(A["logits"][0], A["prompt_logits"][-1], atol=1e-3)
    # chunking changes only the summation order and the bf16 roundings in between: small, not zero
    assert np.abs(A["prompt_logits"] - B["prompt_logits"]).max() < 0.5
    g = np.load(tmp_path / "b" / "call000-prefill.npz")
    for key in ("embed.out", "L00.block.x_in", "L00.attn.x_in", "L00.attn.out", "L00.gate.logits", "L00.gate.indices",
                "L00.ffn.out", "L00.block.x_out", "final.logits"):
        assert key in g.files, key
    # the router's choice follows from the recorded logits: top 6 of sqrtsoftplus(logits) + bias
    w = g["L00.gate.weights"]
    assert np.allclose(w.sum(-1), 1.5, atol=1e-3)
