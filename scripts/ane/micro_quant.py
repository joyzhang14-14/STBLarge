"""Linear chain on the ANE with compressed weights (Core AI blockwise_shift_scale): speed, memory, error.

USE_OS_COREAI=1 ~/venvs/coreai/bin/python scripts/ane/micro_quant.py --wdtype fp8|int8|fp16 --M 2048 --layers 8
"""
import argparse, asyncio, os, time, resource, subprocess
from pathlib import Path
import numpy as np, torch
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import AIModel, NDArray, ComputeUnitKind
from coreai.runtime._specialization_options import SpecializationOptions as SO
from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
from coreai_opt.coreai_utils.common import CompressionGranularity, DType, QScheme

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=2048)
ap.add_argument("--K", type=int, default=5120)
ap.add_argument("--N", type=int, default=1280)
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--wdtype", default="fp8")
ap.add_argument("--unit", default="ane")
ap.add_argument("--iters", type=int, default=10)
a = ap.parse_args()

class Chain(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.ls = torch.nn.ModuleList()
        for i in range(a.layers):
            k, n = (a.K, a.N) if i % 2 == 0 else (a.N, a.K)
            l = torch.nn.Linear(k, n, bias=False); torch.nn.init.normal_(l.weight, std=k ** -0.5); s.ls.append(l)
    def forward(s, x):
        for l in s.ls: x = l(x)
        return x

torch.manual_seed(0)
m = Chain().eval().half()
x = torch.randn(a.M, a.K, dtype=torch.float16)
ep = torch.export.export(m, args=(x,)).run_decompositions(get_decomp_table())
prog = TorchConverter().add_exported_program(ep).to_coreai()
if a.wdtype == "fp8":
    prog = quantize_weights(prog, DType.FP8_E4M3FN, granularity=CompressionGranularity.PER_BLOCK, block_size=32, scale_dtype=DType.FP8_E8M0FNU)
elif a.wdtype == "fp8c":
    prog = quantize_weights(prog, DType.FP8_E4M3FN, granularity=CompressionGranularity.PER_CHANNEL)
elif a.wdtype == "int8":
    prog = quantize_weights(prog, DType.INT8, granularity=CompressionGranularity.PER_CHANNEL)
elif a.wdtype == "int8b":
    prog = quantize_weights(prog, DType.INT8, granularity=CompressionGranularity.PER_BLOCK, block_size=32)
elif a.wdtype == "fp4":
    prog = quantize_weights(prog, DType.FP4_E2M1FN, granularity=CompressionGranularity.PER_BLOCK, block_size=32)
out = Path(os.path.expanduser("~/models-ane/micro")); out.mkdir(parents=True, exist_ok=True)
path = out / f"q_{a.wdtype}_M{a.M}_K{a.K}_N{a.N}_L{a.layers}.aimodel"
prog.save_asset(path)
sz = int(subprocess.check_output(["du", "-sk", str(path)]).split()[0]) * 1024
unit = {"ane": ComputeUnitKind.neural_engine(), "gpu": ComputeUnitKind.gpu(), "cpu": ComputeUnitKind.cpu()}[a.unit]

def rss():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024

async def main():
    r0 = rss(); t = time.time()
    model = await AIModel.load(path, SO.from_preferred_compute_unit_kind(unit))
    fn = model.load_function("main")
    tl = time.time() - t
    xin = NDArray(x.numpy())
    o = await fn({"x": xin}); y = list(o.values())[0].numpy().astype(np.float32)
    r1 = rss()
    with torch.no_grad():
        ref = m.float()(x.float()).numpy()
    err = np.abs(y - ref).max() / np.abs(ref).max()
    ts = []
    for _ in range(a.iters):
        s = time.perf_counter(); await fn({"x": xin}); ts.append(time.perf_counter() - s)
    ts.sort(); med = ts[len(ts) // 2]
    flops = 2 * a.M * a.K * a.N * a.layers
    wb = a.K * a.N * a.layers
    print(f"{a.unit} w={a.wdtype} M {a.M} K {a.K} N {a.N} L {a.layers}: {med*1e3:.2f} ms {flops/med/1e12:.2f} TFLOPS | asset {sz/wb:.2f} B/weight, "
          f"rss +{(r1-r0)/wb:.2f} B/weight, load {tl:.1f}s | rel err vs fp32 of the fp16 weights {err:.2e}")

asyncio.run(main())
