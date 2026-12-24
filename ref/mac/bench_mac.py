"""scripts/bench_suite.py on macOS, unchanged in what it measures.

bench_suite.py drives the engine through its C interface (ctypes, the library given by --lib), one process per sample
(a cold expert cache), greedy with DSpark drafts: the same as on the DGX Spark. Two things in it are Linux-only, and
this wrapper replaces just those before calling its main():
- the default --lib is stbl/libstbl.so; here it is stbl/libstbl.dylib (the engine module's build);
- machine_state() reads /proc/uptime, /proc/sys/kernel/random/boot_id, /dev/shm and /proc/buddyinfo; here the same
  fields come from sysctl kern.boottime, a run counter under $TMPDIR keyed by the boot time, and vm_stat (free pages;
  macOS has no buddy allocator, so free16_gib / free32_gib are left at 0).

usage: exactly bench_suite.py's (fetch / build / run / summary), e.g.
  ref/mac/.venv/bin/python ref/mac/bench_mac.py run out-mac c-hashtable --bench ~/mk-ref/bench/deepseek
"""
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(APP, "scripts"))

import bench_suite  # noqa: E402


def machine_state():
    out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True).stdout
    m = re.search(r"sec = (\d+)", out)
    boot = int(m.group(1)) if m else 0
    up = time.time() - boot if boot else 0.0
    runs = None
    try:
        path = os.path.join(tempfile.gettempdir(), f"stblarge-bench-runs-{boot}")
        with open(path, "a") as f:
            f.write(f"{time.time():.0f} {os.getpid()}\n")
        runs = sum(1 for _ in open(path))
    except OSError:
        pass
    free = 0.0
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+) bytes", vm).group(1))
        free = int(re.search(r"Pages free:\s+(\d+)", vm).group(1)) * page / 2**30
    except (AttributeError, ValueError, OSError):
        pass
    return {"uptime_h": round(up / 3600, 2), "bench_runs_since_boot": runs, "free_lt16_gib": round(free, 2),
            "free16_gib": 0.0, "free32_gib": 0.0}


def main():
    if sys.platform == "darwin":
        bench_suite.machine_state = machine_state
    if not any(x == "--lib" or x.startswith("--lib=") for x in sys.argv[1:]):
        sys.argv[1:1] = ["--lib", os.path.join(APP, "stbl", "libstbl.dylib")]
    bench_suite.main()


if __name__ == "__main__":
    main()
