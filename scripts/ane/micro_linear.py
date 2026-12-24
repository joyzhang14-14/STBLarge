"""Microbenchmark: one or a chain of FP16 linear layers on the ANE via Core AI.

USE_OS_COREAI=1 ~/venvs/coreai/bin/python scripts/ane/micro_linear.py --M 256 --K 5120 --N 1280 [--unit ane|gpu|cpu] [--layers L]
"""
import argparse, asyncio, os, time, sys
from pathlib import Path
import numpy as np, torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=256)
ap.add_argument("--K", type=int, default=5120)
ap.add_argument("--N", type=int, default=1280)
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--unit", default="ane")
ap.add_argument("--dtype", default="fp16")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--out", default=os.path.expanduser("~/models-ane/micro"))
a = ap.parse_args()

dt = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]

class Chain(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.ls = torch.nn.ModuleList()
        for i in range(a.layers):
            k = a.K if i % 2 == 0 else a.N
            n = a.N if i % 2 == 0 else a.K
            l = torch.nn.Linear(k, n, bias=False)
            torch.nn.init.normal_(l.weight, std=k ** -0.5)
            s.ls.append(l)
    def forward(s, x):
        for l in s.ls:
            x = l(x)
        return x

torch.manual_seed(0)
m = Chain().eval().to(dt)
x = torch.randn(a.M, a.K, dtype=dt)
t0 = time.time()
ep = torch.export.export(m, args=(x,))
ep = ep.run_decompositions(get_decomp_table())
prog = TorchConverter().add_exported_program(ep).to_coreai()
Path(a.out).mkdir(parents=True, exist_ok=True)
path = Path(a.out) / f"lin_{a.dtype}_M{a.M}_K{a.K}_N{a.N}_L{a.layers}.aimodel"
prog.save_asset(path)
t1 = time.time()
unit = {"ane": ComputeUnitKind.neural_engine(), "gpu": ComputeUnitKind.gpu(), "cpu": ComputeUnitKind.cpu()}[a.unit]
from coreai.runtime._specialization_options import SpecializationOptions as SO
opts = SO.from_preferred_compute_unit_kind(unit) if hasattr(SO, "from_preferred_compute_unit_kind") else None

async def main():
    t2 = time.time()
    model = await AIModel.load(path, opts)
    t3 = time.time()
    fn = model.load_function(model.function_names[0])
    t4 = time.time()
    print(f"convert+save {t1-t0:.2f}s load/specialize {t3-t2:.2f}s load_function {t4-t3:.2f}s functions {model.function_names}")
    xin = NDArray(x.float().numpy().astype(np.float16) if a.dtype == "fp16" else x.float().numpy())
    name = fn.desc.input_names[0] if hasattr(fn.desc, "input_names") else None
    print("desc:", fn.desc)
    inputs = {name: xin}
    out = await fn(inputs)
    y = list(out.values())[0].numpy().astype(np.float32)
    ref = m.float()(x.float()).detach().numpy() if False else None
    with torch.no_grad():
        refm = Chain(); refm.load_state_dict({k: v.float() for k, v in m.state_dict().items()})
        ref = refm(x.float()).numpy()
    err = np.abs(y - ref).max() / (np.abs(ref).max() + 1e-9)
    ts = []
    for _ in range(a.iters):
        s = time.perf_counter(); await fn(inputs); ts.append(time.perf_counter() - s)
    ts.sort()
    flops = 2 * a.M * sum((a.K * a.N) for _ in range(a.layers))
    med = ts[len(ts) // 2]
    print(f"unit {a.unit} M {a.M} K {a.K} N {a.N} L {a.layers}: median {med*1e3:.3f} ms min {ts[0]*1e3:.3f} ms  {flops/med/1e12:.2f} TFLOPS  rel maxerr {err:.2e}")

asyncio.run(main())
