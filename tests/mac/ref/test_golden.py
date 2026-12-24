"""The golden files mean what docs/mac/ref.md says: each check recomputes one recorded boundary from the others
(and the checkpoint), the way another module's test would use them.

Run: ref/mac/.venv/bin/python -m pytest tests/mac/ref -q   (skips when ~/mk-ref/dsv41-1214 has no golden data)
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(ROOT, "ref", "mac")]
import ckpt as C  # noqa: E402

GOLD = os.path.expanduser(os.environ.get("GOLDEN_DIR", "~/mk-ref/dsv41-1214"))
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1214"))
PROMPT = "en-story"
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(GOLD, PROMPT, "call000-prefill.npz")),
                                reason="no golden data")


@pytest.fixture(scope="module")
def g():
    return np.load(os.path.join(GOLD, PROMPT, "call000-prefill.npz"))


@pytest.fixture(scope="module")
def run():
    return np.load(os.path.join(GOLD, PROMPT, "run.npz"))


@pytest.fixture(scope="module")
def ck():
    return C.Checkpoint(CKPT)


def bf16(x):
    return torch.from_numpy(np.asarray(x, np.float32)).to(torch.bfloat16).float().numpy()


def test_embedding_is_the_rows(g, run, ck):
    rows = ck.rows("embed.weight", run["prompt_ids"]).float().numpy()
    assert np.array_equal(g["embed.out"], rows)
    assert np.array_equal(g["L00.block.x_in"], np.repeat(rows[:, None], 4, 1))


def test_streams_chain(g, run):
    assert np.array_equal(g["L00.block.x_out"], g["L01.engram.x_in"])
    assert np.array_equal(g["L01.engram.out"], g["L01.block.x_in"])
    assert np.array_equal(g["L00.block.pre_mix_out"], g["L01.block.pre_mix_in"])
    n = len(run["prompt_ids"])
    for L in (0, 1, 2, 8, 14, 20, 24, 37, 38, 39):
        assert np.array_equal(run["streams"][:n, L], g[f"L{L:02d}.block.x_out"]), L
    assert np.array_equal(run["routes"][:n, 20], g["L20.gate.indices"])


def test_router_from_logits(g, ck):
    for L in (0, 14, 39):
        logits = torch.from_numpy(g[f"L{L:02d}.gate.logits"]).double()
        bias = ck.view(f"layers.{L}.ffn.gate.bias").double()
        scores = torch.nn.functional.softplus(logits).sqrt()
        idx = (scores + bias).topk(6, -1).indices
        assert torch.equal(idx.sort(-1).values, torch.from_numpy(g[f"L{L:02d}.gate.indices"]).sort(-1).values)
        w = scores.gather(1, torch.from_numpy(g[f"L{L:02d}.gate.indices"]))
        w = w / w.sum(-1, keepdim=True) * 1.5
        assert np.allclose(w.numpy(), g[f"L{L:02d}.gate.weights"], rtol=1e-5)


def test_hc_pre_and_norm(g, ck):
    # attention input = RMSNorm(sum_c pre_mix[c] * stream[c]) * attn_norm.weight, BF16 between the two steps
    for L in (2, 20):
        x, pre = g[f"L{L:02d}.block.x_in"].astype(np.float64), g[f"L{L:02d}.block.pre_mix_in"].astype(np.float64)
        y = bf16((pre[..., None] * x).sum(1)).astype(np.float64)
        w = ck.view(f"layers.{L}.attn_norm.weight").float().numpy()
        want = w * y / np.sqrt((y ** 2).mean(-1, keepdims=True) + 1e-20)
        got = g[f"L{L:02d}.attn.x_in"]
        assert np.abs(got - want).max() <= 2 ** -7 * np.abs(want).max()


def test_moe_is_shared_plus_routed(g):
    for L in (0, 39):
        p = f"L{L:02d}"
        y = g[f"{p}.shared.out"].astype(np.float64)
        idx = g[f"{p}.gate.indices"]
        for e in np.unique(idx):
            rows = np.where((idx == e).any(-1))[0]
            y[rows] += g[f"{p}.expert.{e:03d}.out"]
        assert np.abs(bf16(y) - g[f"{p}.ffn.out"]).max() <= 2 ** -7 * np.abs(y).max()


def test_last_position_logits(g, run):
    assert np.allclose(g["final.logits"][-1], run["logits"][0], atol=1e-3)
    assert int(run["logits"][0].argmax()) == int(run["ids"][0])


@pytest.mark.skipif(not os.path.isfile(os.path.join(GOLD, "routes", "c-hashtable", "run.npz")), reason="no route trace")
def test_route_trace():
    r = np.load(os.path.join(GOLD, "routes", "c-hashtable", "run.npz"))
    n = len(r["prompt_ids"]) + len(r["ids"]) - 1  # every fed position
    assert r["routes"].shape == (n, 40, 6) and r["route_weights"].shape == (n, 40, 6)
    assert r["routes"].min() >= 0 and r["routes"].max() < 384
    assert all(len(set(row)) == 6 for row in r["routes"].reshape(-1, 6)[:1000])
    assert np.allclose(r["route_weights"].sum(-1), 1.5, atol=1e-3)
    assert r["mtp_routes"].max() < 128
