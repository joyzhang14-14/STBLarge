"""Energy of a bench_suite run: macmon (IOReport, no sudo) sampled beside it, integrated over the prefill and decode windows.

  python scripts/ane/energy.py OUT.json -- <bench_suite command...>
The command's output lines are time-stamped as they arrive (run it with python -u). Windows: prefill from the "loaded in"
line to the engine's "prefill N positions in" line (STBL_MAC_PREFILL_VERBOSE=1) or the turn line; decode from there to
the turn line ("suite: turn 0 prefill ... decode ..."). Idle power is sampled for --idle seconds first and reported, so
energy above idle can be computed. Writes OUT.json with the samples' sums and prints a summary.
"""
import json, os, re, subprocess, sys, threading, time

def main():
    i = sys.argv.index("--")
    out, cmd = sys.argv[1], sys.argv[i + 1:]
    idle_s = float(os.environ.get("ENERGY_IDLE_S", "8"))
    mm = subprocess.Popen(["/opt/homebrew/bin/macmon", "pipe", "-i", "200"], stdout=subprocess.PIPE, text=True, bufsize=1)
    samples = []
    def reader():
        for ln in mm.stdout:
            try:
                d = json.loads(ln)
            except Exception:
                continue
            samples.append((time.time(), d["cpu_power"], d["gpu_power"], d["ane_power"], d["ram_power"], d.get("sys_power") or 0.0))
    th = threading.Thread(target=reader, daemon=True); th.start()
    time.sleep(idle_s)
    t_idle_end = time.time()
    marks = {}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    log = []
    for ln in p.stdout:
        t = time.time()
        log.append((t, ln.rstrip("\n")))
        sys.stdout.write(ln); sys.stdout.flush()
        if " loaded in " in ln and "load" not in marks: marks["load"] = t
        if re.match(r"stbl: prefill \d+ positions in", ln) and "prefill_end" not in marks: marks["prefill_end"] = t
        if ln.startswith("suite: turn 0 ") and "turn_end" not in marks: marks["turn_end"] = t
    p.wait()
    time.sleep(0.5)
    mm.terminate()
    marks.setdefault("prefill_end", marks.get("turn_end"))
    def integ(t0, t1):
        S = [s for s in samples if t0 <= s[0] <= t1]
        if len(S) < 2: return None
        dt = (t1 - t0) / len(S)  # the samples are evenly spaced at 200 ms
        keys = ["cpu", "gpu", "ane", "ram", "sys"]
        avg = {k: sum(s[j + 1] for s in S) / len(S) for j, k in enumerate(keys)}
        avg["chip"] = avg["cpu"] + avg["gpu"] + avg["ane"] + avg["ram"]
        return {"seconds": t1 - t0, "avg_w": avg, "joules": {k: v * (t1 - t0) for k, v in avg.items()}}
    idle = integ(t_idle_end - idle_s + 1, t_idle_end)
    res = {"cmd": cmd, "marks": marks, "idle": idle}
    if "load" in marks and marks.get("prefill_end"):
        res["prefill"] = integ(marks["load"], marks["prefill_end"])
    # tokens from the log
    for t, ln in log:
        m = re.search(r"suite: turn 0 prefill (\d+) tokens ([\d.]+)s .*?decode (\d+) tokens ([\d.]+)s", ln)
        if m:
            res["prefill_tokens"], res["prefill_s"], res["decode_tokens"], res["decode_s"] = int(m[1]), float(m[2]), int(m[3]), float(m[4])
    # decode: its last decode_s seconds before the turn line (the suite's own timing; no engine line marks its start)
    if marks.get("turn_end") and res.get("decode_s", 0) > 1:
        res["decode"] = integ(marks["turn_end"] - res["decode_s"], marks["turn_end"])
    json.dump(res, open(out, "w"), indent=1)
    def show(name, w, ntok):
        if not w: return
        a = w["avg_w"]; j = w["joules"]
        print(f"energy {name}: {w['seconds']:.1f} s, avg W cpu {a['cpu']:.1f} gpu {a['gpu']:.1f} ane {a['ane']:.2f} ram {a['ram']:.1f} chip {a['chip']:.1f} sys {a['sys']:.1f}"
              + (f" | chip J/token {j['chip'] / ntok:.4f} (above idle {(j['chip'] - idle['avg_w']['chip'] * w['seconds']) / ntok:.4f})" if ntok else ""))
    show("idle", idle, 0)
    show("prefill", res.get("prefill"), res.get("prefill_tokens"))
    show("decode", res.get("decode"), res.get("decode_tokens"))

if __name__ == "__main__":
    main()
