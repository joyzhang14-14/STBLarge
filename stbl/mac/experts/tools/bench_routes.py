"""Runs one scripts/bench_suite.py sample on the Mac engine (bench_suite's own decode loop), with the expert store's
route log on: STBL_MAC_ROUTE_LOG=OUT/NAME.routes. bench_suite's machine_state reads Linux /proc files; here it is
replaced by one that returns the same fields as None (the ref module owns bench_suite's darwin port).

  python bench_routes.py OUT NAME [--bench DIR] [--tokens N] [--lib stbl/libstbl.dylib]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(APP, "scripts"))
import bench_suite  # noqa: E402

bench_suite.machine_state = lambda: {"uptime_h": None, "bench_runs_since_boot": None, "free_lt16_gib": None,
                                     "free16_gib": None, "free32_gib": None}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("name")
ap.add_argument("--bench", default=os.path.expanduser("~/mk-ref/bench/deepseek"))
ap.add_argument("--tokens", type=int, default=0)
ap.add_argument("--lib", default=os.path.join(APP, "stbl", "libstbl.dylib"))
ap.add_argument("--no-log", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if not a.no_log:
    os.environ.setdefault("STBL_MAC_ROUTE_LOG", os.path.join(a.out, a.name + ".routes"))
bench_suite.run(a.out, a.name, a.bench, a.lib, a.tokens)
