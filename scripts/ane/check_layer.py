"""One layer's ANE models against FP32 references on synthetic activations: error and time per call.

USE_OS_COREAI=1 ~/venvs/coreai/bin/python scripts/ane/check_layer.py --layer 2 [--dir ~/models-ane/dsv41/S512-fp16]
Two references: FP32 with the same weights and FP16-free activations ("fp32"), and the official arithmetic: activations
FP8-quantized per 32 (act_quant, UE8M0 scales), outputs rounded to BF16 ("exact"). The ANE's error against "fp32" is its
own rounding; "exact" vs "fp32" is how far the official arithmetic itself is from FP32.
"""
import argparse, asyncio, os, sys, time
import numpy as np, torch
sys.argv_saved = sys.argv
ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=2)
ap.add_argument("--dir", default=os.path.expanduser("~/models-ane/dsv41/S512-fp16"))
ap.add_argument("--rows", type=int, default=512)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()
sys.argv = [sys.argv[0], "--layers", str(a.layer)]
import importlib.util
spec = importlib.util.spec_from_file_location("cv", os.path.join(os.path.dirname(__file__), "convert_dsv41.py"))
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
from coreai.runtime import AIModel, NDArray, ComputeUnitKind
from coreai.runtime._specialization_options import SpecializationOptions as SO

def act_quant(x):  # official act_quant(x, 32, ue8m0): per 32 values, scale 2^ceil(log2(amax/448))
    s = x.shape
    xb = x.reshape(-1, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    sc = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (xb / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
    return q.reshape(s)
bf = lambda t: t.to(torch.bfloat16).float()

def refs(kind, L, x):
    W = cv.deq
    if kind == "attn_in":
        wqa, wkv, wqb = W(f"layers.{L}.attn.wq_a"), W(f"layers.{L}.attn.wkv"), W(f"layers.{L}.attn.wq_b")
        qn = cv.get(f"layers.{L}.attn.q_norm.weight").float()
        def f(x, ex):
            xi = act_quant(x) if ex else x
            qa, kv = xi @ wqa.T, xi @ wkv.T
            if ex: qa, kv = bf(qa), bf(kv)
            qr = qa * torch.rsqrt((qa * qa).mean(-1, keepdim=True) + 1e-20) * qn
            q = (act_quant(qr) if ex else qr) @ wqb.T
            return [qa, kv, bf(q) if ex else q]
    elif kind == "attn_out":
        wa, wb = W(f"layers.{L}.attn.wo_a"), W(f"layers.{L}.attn.wo_b")
        def f(o, ex):
            S = o.shape[0]; og = o.view(S, 8, 4096)
            low = torch.cat([og[:, g] @ wa[g * 1024:(g + 1) * 1024].T for g in range(8)], -1)
            if ex: low = act_quant(bf(low))
            y = low @ wb.T
            return [bf(y) if ex else y]
    else:
        w1, w3, w2 = (W(f"layers.{L}.ffn.shared_experts.{n}") for n in ("w1", "w3", "w2"))
        def f(x, ex):
            xi = act_quant(x) if ex else x
            g, u = xi @ w1.T, xi @ w3.T
            if ex: g, u = bf(g), bf(u)
            g = g.clamp(max=10); mid = g * torch.sigmoid(g) * u.clamp(-10, 10)
            if ex: mid = act_quant(bf(mid))
            y = mid @ w2.T
            return [bf(y) if ex else y]
    return f(x, False), f(x, True)

async def main():
    torch.manual_seed(0)
    L = a.layer
    for kind, (cls, kin, inn, outn) in cv.KINDS.items():
        x = torch.randn(a.rows, kin)
        if kind == "attn_out":  # o: attention outputs (averages of normalized latents), FP8-quantized
            x = act_quant(x * 0.5)
        else:
            x = bf(x)
        x = x * float(os.environ.get("XSCALE", "1"))
        path = os.path.join(a.dir, f"L{L}_{kind}.aimodel")
        t = time.time()
        m = await AIModel.load(path, SO.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
        fn = m.load_function("main")
        tl = time.time() - t
        xin = NDArray(x.half().numpy())
        out = await fn({inn[0]: xin})
        ts = []
        for _ in range(a.iters):
            s = time.perf_counter(); await fn({inn[0]: xin}); ts.append(time.perf_counter() - s)
        ts.sort()
        r32, rex = refs(kind, L, x)
        line = f"L{L} {kind:8s} load {tl:4.1f}s call {ts[len(ts)//2]*1e3:6.2f} ms |"
        for i, n in enumerate(outn):
            y = torch.from_numpy(out[n].numpy().astype(np.float32)).reshape(r32[i].shape)
            sc = r32[i].abs().mean()
            e_ane = ((y - r32[i]).abs().mean() / sc).item()
            e_ex = ((rex[i] - r32[i]).abs().mean() / sc).item()
            e_ae = ((y - rex[i]).abs().mean() / sc).item()
            if not torch.isfinite(y).all(): line += f" {n}: NONFINITE {(~torch.isfinite(y)).sum().item()} |"; continue
            line += f" {n}: ane-fp32 {e_ane:.1e} exact-fp32 {e_ex:.1e} ane-exact {e_ae:.1e} max|y| {r32[i].abs().max().item():.1f} |"
        print(line, flush=True)

asyncio.run(main())

async def dbg():
    L = a.layer
    x = bf(torch.randn(a.rows, 5120))
    m = await AIModel.load(os.path.join(a.dir, f"L{L}_attn_in.aimodel"), SO.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    fn = m.load_function("main")
    out = await fn({"x": NDArray(x.half().numpy())})
    print({k: out[k].numpy().shape for k in ["qa", "kv", "q"]})
    qa = torch.from_numpy(out["qa"].numpy().astype(np.float32))
    mod = cv.AttnIn(L).float()
    with torch.no_grad():
        q_from_qa = mod.wq_b(( (qa/16) * torch.rsqrt(((qa/16)**2).mean(-1, keepdim=True)) * mod.qn)) * 2.0**-cv.WSHIFT
        qa32, kv32, q32 = mod(x)
    q = torch.from_numpy(out["q"].numpy().astype(np.float32))
    print("q vs torch(qa from ANE):", ((q - q_from_qa).abs().mean() / q_from_qa.abs().mean()).item(), " torch fp32 module q vs that:", ((q32 - q_from_qa).abs().mean()/q_from_qa.abs().mean()).item())
    print(q[0, :8], q_from_qa[0, :8])
if os.environ.get("DBG"): asyncio.run(dbg())
