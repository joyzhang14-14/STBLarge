"""Time of one forward with every expert cached (no reads): the GPU and host cost of a step, by row count.

    python tests/mac/engine/step_time.py [--rows 1,2,4,8] [--reps 20] [--lib stbl/libstbl.dylib]

Opens the model (the default memory cap, or STBL_MEM_CAP_GIB), prefills a short prompt, then for each row count runs
the same forward `reps` times at the same position (stbl_rollback to 0 between them), so that after the first every
routed expert is in the cache. Prints the median wall time per forward and the engine's own counters. Needs the
one-engine-run lock (`mkdir /tmp/dsv41-engine.lock`).
"""
import argparse
import ctypes
import os
import statistics
import time

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.normpath(os.path.join(here, "..", "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="1,2,4,8")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--lib", default=os.path.join(repo, "stbl", "libstbl.dylib"))
ap.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
a = ap.parse_args()

os.environ.setdefault("STBL_DSPARK", "0")
lib = ctypes.CDLL(a.lib)
lib.stbl_open.restype = ctypes.c_void_p
lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.stbl_timing.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
lib.stbl_error.restype = ctypes.c_char_p
lib.stbl_error.argtypes = [ctypes.c_void_p]
err = ctypes.create_string_buffer(512)
t0 = time.time()
m = lib.stbl_open(a.model.encode(), 4096, 0, err, 512)
if not m:
    raise SystemExit("open: " + err.value.decode())
print(f"open {time.time() - t0:.1f} s")
prompt = [0, 128803, 19923, 14, 995, 477, 440, 33, 128804, 128822]
if lib.stbl_prefill(m, (ctypes.c_int * len(prompt))(*prompt), len(prompt), None) < 0:
    raise SystemExit("prefill: " + lib.stbl_error(m).decode())
toks = [1700, 3010, 512, 77, 9201, 334, 18, 4410, 2222, 901, 60, 75, 11, 444, 5000, 123]
for n in [int(x) for x in a.rows.split(",")]:
    arr = (ctypes.c_int * n)(*toks[:n])
    nx = (ctypes.c_int * n)()
    times = []
    t_before = (ctypes.c_double * 9)()
    lib.stbl_timing(m, t_before, 9)
    for r in range(a.reps + 2):
        t = time.perf_counter()
        if lib.stbl_step_n(m, arr, n, None, nx) < 0:
            raise SystemExit("step: " + lib.stbl_error(m).decode())
        dt = time.perf_counter() - t
        lib.stbl_rollback(m, 0)
        if r >= 2:  # the first two read what was missing
            times.append(dt)
    t_after = (ctypes.c_double * 9)()
    lib.stbl_timing(m, t_after, 9)
    k = a.reps + 2
    hw = (t_after[3] - t_before[3]) / k * 1e3
    print(f"rows {n:2d}: forward {statistics.median(times) * 1e3:7.2f} ms median (min {min(times) * 1e3:.2f}); "
          f"host waits for the GPU {hw:.2f} ms/forward on average")
