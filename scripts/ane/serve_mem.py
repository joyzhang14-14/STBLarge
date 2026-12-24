"""stblarge serve's memory and speed with the ANE prefill: one long prompt (lbv2-66f39aa7, 15.8K tokens) streamed, then a
short chat; prints each turn's prefill and decode rates (the response's "stbl"), the server's memory lines, and the
server's physical footprint (footprint(1)) after each turn, and chip power (macmon, as energy.py) over each turn's
prefill and decode windows (the response's own seconds, counted back from the end of the turn).

  python scripts/ane/serve_mem.py LOG [--tokens 256] [--port 18556] [-- extra serve.py args]
The environment passes through (STBL_MAC_ANE=1 etc.); the cap is serve's default (90 GiB).
"""
import argparse, json, os, re, signal, subprocess, sys, threading, time, urllib.request, http.client

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--port", type=int, default=18556)
ap.add_argument("--lib", default="stbl/libstbl.dylib")
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.path.expanduser("~/src/external/STBLarge-MacBook/.venv/bin/python")


def user_text(name):
    t = json.load(open(os.path.join(ROOT, "bench/inputs", name + ".json")))["turns"][0]["text"]
    return t.split("<｜User｜>", 1)[1].split("<｜Assistant｜>", 1)[0]


def wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    m = re.search(r"Pages wired down:\s+(\d+)", out)
    return f"{int(m[1]) * 16384 / 2**30:.1f} GiB" if m else "?"


def footprint(pid):
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMG]B)", out)
        return f"{m[1]} {m[2]}" if m else out.strip().splitlines()[-1:]
    except Exception as e:
        return str(e)


def chat(content, n):
    body = json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "stream": True}).encode()
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=1200)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    st, text = None, []
    for ln in r:
        ln = ln.decode().strip()
        if not ln.startswith("data:") or ln == "data: [DONE]": continue
        d = json.loads(ln[5:])
        if "stbl" in d: st = d["stbl"]
        for ch in d.get("choices", []):
            text.append((ch.get("delta") or {}).get("content") or "")
    return st, "".join(text), time.time() - t0


samples = []
mm = subprocess.Popen(["/opt/homebrew/bin/macmon", "pipe", "-i", "200"], stdout=subprocess.PIPE, text=True, bufsize=1)


def reader():
    for ln in mm.stdout:
        try:
            d = json.loads(ln)
            samples.append((time.time(), d["cpu_power"] + d["gpu_power"] + d["ane_power"] + d["ram_power"]))
        except Exception:
            pass


threading.Thread(target=reader, daemon=True).start()


def joules(t0, t1):
    S = [w for t, w in samples if t0 <= t <= t1]
    return sum(S) / len(S) * (t1 - t0) if len(S) >= 2 else float("nan")


env = dict(os.environ, STBL_MAC_EXPERTS_DIR=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214.mac-experts"))
f = open(a.log, "w")
p = subprocess.Popen([PY, "-u", os.path.join(ROOT, "stbl/serve.py"), "--lib", a.lib, "--port", str(a.port), "--no-warm",
                      "--state-dir", a.log + ".state"] + extra, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
t0 = time.time()
while True:
    try:
        if urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).status == 200: break
    except Exception:
        pass
    if p.poll() is not None or time.time() - t0 > 900: raise SystemExit("server did not come up: see " + a.log)
    time.sleep(2)
print(f"up in {time.time() - t0:.1f} s; footprint {footprint(p.pid)}; system wired {wired()}", flush=True)
try:
    for name, content in (("long", user_text("lbv2-66f39aa7")), ("short", "Write a short story about a lighthouse keeper.")):
        st, text, dt = chat(content, a.tokens)
        t_end = time.time()
        keys = ("prompt_tokens", "prefill_tokens", "prefill_s", "gen_tokens", "decode_s", "decode_tok_s", "misses_per_token")
        pf = st["prefill_tokens"] / st["prefill_s"] if st and st.get("prefill_s") else 0
        ds = st.get("decode_s") or 0
        jd = joules(t_end - ds, t_end) / max(st.get("gen_tokens") or 1, 1)
        jp = joules(t_end - ds - st["prefill_s"], t_end - ds) / max(st["prefill_tokens"], 1) if st.get("prefill_s") else float("nan")
        print(f"{name}: {dt:.1f} s; " + ", ".join(f"{k} {st.get(k)}" for k in keys) + f"; prefill {pf:.1f} tok/s; chip J/token "
              f"prefill {jp:.3f} decode {jd:.3f}; footprint "
              f"{footprint(p.pid)}; system wired {wired()}; text {text[:80]!r}", flush=True)
        time.sleep(5)
        print(f"  5 s later: system wired {wired()}", flush=True)
finally:
    p.send_signal(signal.SIGINT)
    try: p.wait(120)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    f.close()
    mm.terminate()
    for ln in open(a.log):
        if re.search(r"memory:|ane: helper|stbl: prefill \d+ positions", ln): print("  " + ln.rstrip()[:220])
