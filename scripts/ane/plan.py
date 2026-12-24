"""Where each op of one converted program runs (Core AI compute plan) and its per-op time on the ANE.

USE_OS_COREAI=1 ~/venvs/coreai/bin/python scripts/ane/plan.py --layer 2 --kind attn_out [--rows 512]
"""
import argparse, asyncio, io, os, sys
import torch, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=2)
ap.add_argument("--kind", default="attn_out")
ap.add_argument("--rows", type=int, default=512)
ap.add_argument("--bench", action="store_true")
a = ap.parse_args()
sys.argv = [sys.argv[0], "--layers", str(a.layer), "--rows", str(a.rows)]
import importlib.util
spec = importlib.util.spec_from_file_location("cv", os.path.join(os.path.dirname(__file__), "convert_dsv41.py"))
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
from coreai_torch import TorchConverter, get_decomp_table
from coreai.runtime import SpecializationOptions, ComputeUnitKind
from coreai_torch.debugging.compute_plan import ComputePlan

async def main():
    cls, kin, inn, outn = cv.KINDS[a.kind]
    m = cls(a.layer).eval()
    x = torch.randn(a.rows, kin, dtype=torch.float16)
    ep = torch.export.export(m, args=(x,)).run_decompositions(get_decomp_table())
    prog = TorchConverter().add_exported_program(ep).to_coreai()
    so = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    plan = await ComputePlan.from_program(prog, so)
    out = io.StringIO()
    plan.write_summary(prog, out)
    print(out.getvalue()[:6000])
    if a.bench:
        from coreai_torch.debugging.benchmarker import benchmark_coreai_program
        r = await benchmark_coreai_program(prog, {"x" if a.kind != "attn_out" else "o": x.numpy()}, num_runs=3, specialization_options=so)
        o2 = io.StringIO(); r.write_summary(o2); print(o2.getvalue()[:6000])
asyncio.run(main())
