"""stblarge serve with the ANE prefill: requests in a row, a cancel mid-prefill, a restart, and the snapshot namespaces.

  python scripts/ane/serve_check.py STATE_DIR [--lib stbl/libstbl.dylib] [--port 18555]
Starts serve.py with STBL_MAC_ANE=1 (90 GiB cap), sends: the 15.8K prompt; it again (a prefix hit); the 22K prompt streamed
and dropped after 8 s (mid-prefill); a short chat; the 15.8K prompt with another question (a prefix hit, then the ANE prefill
from a later position); the 22K prompt in full. Then restarts it (a new process: the SSD snapshots found again) and starts a
default-path server on the same state dir: it must not find the ANE server's snapshots. Prints each reply's start and the
server's log lines about prefixes and cancels.
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request, http.client

ap = argparse.ArgumentParser()
ap.add_argument("state")
ap.add_argument("--lib", default="stbl/libstbl.dylib")
ap.add_argument("--port", type=int, default=18555)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = os.path.expanduser("~/src/external/STBLarge-MacBook/.venv/bin/python")


def user_text(name):
    t = json.load(open(os.path.join(ROOT, "bench/inputs", name + ".json")))["turns"][0]["text"]
    return t.split("<｜User｜>", 1)[1].split("<｜Assistant｜>", 1)[0]


A, B = user_text("lbv2-66f39aa7"), user_text("lbv2-66fcf2f2")
# the document as a system message (a prefix snapshot is made of it and kept in --state-dir), the question as the user's
DOC, Q = A.split("</text>", 1)
DOC += "</text>"
A2Q = "In one sentence: what does Procafecol sell?"


def start(env_extra, log):
    env = dict(os.environ, STBL_MAC_EXPERTS_DIR=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214.mac-experts"),
               STBL_MAC_PREFILL_VERBOSE="1", **env_extra)
    for k in ("STBL_MAC_ANE",):
        if k not in env_extra: env.pop(k, None)
    f = open(log, "w")
    p = subprocess.Popen([PY, "-u", os.path.join(ROOT, "stbl/serve.py"), "--lib", a.lib, "--port", str(a.port), "--mem-cap", "90",
                          "--state-dir", a.state], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    t0 = time.time()
    while time.time() - t0 < 900:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).status == 200:
                print(f"  up in {time.time() - t0:.1f} s")
                return p
        except Exception:
            pass
        if p.poll() is not None: raise SystemExit("server exited: see " + log)
        time.sleep(2)
    raise SystemExit("no health in 900 s")


def chat(content, max_tokens=40, stream_drop_s=None, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": 0,
                       "stream": stream_drop_s is not None}).encode()
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    if stream_drop_s is not None:
        r = c.getresponse()
        time.sleep(stream_drop_s)
        try: r.fp.raw._sock.shutdown(2)
        except Exception: pass
        r.close(); c.close()
        return f"(dropped after {stream_drop_s} s, status {r.status})", time.time() - t0
    r = c.getresponse()
    d = json.loads(r.read())
    if r.status != 200: return f"HTTP {r.status}: {d}", time.time() - t0
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "")[:0] + (m.get("content") or ""), time.time() - t0


def stop(p):
    p.send_signal(signal.SIGINT)
    try: p.wait(120)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


def grep(log, since=0):
    lines = open(log).read().splitlines()[since:]
    keep = [l for l in lines if re.search(r"prefix|cancel|prefill \d+ positions|error|Error|ane:|memory:| fresh| resumed|client left", l) and "Code=54" not in l]
    return keep, since + len(lines)


def step(name, log, pos, *args, **kw):
    text, s = chat(*args, **kw)
    print(f"== {name}: {s:.1f} s: {text[:160]!r}")
    keep, pos = grep(log, pos)
    for l in keep: print("   | " + l[:220])
    return pos


log1 = os.path.join(a.state, "serve-ane-1.log")
print("start ANE server (1)")
p = start({"STBL_MAC_ANE": "1"}, log1)
pos = grep(log1)[1]
for l in grep(log1)[0]: print("   | " + l[:220])
pos = step("A (15.8K, document as system)", log1, pos, Q, system=DOC)
pos = step("A again", log1, pos, Q, system=DOC)
pos = step("B dropped mid-prefill", log1, pos, B, stream_drop_s=8)
time.sleep(5)
pos = step("short chat", log1, pos, "What is 17 * 23? Answer with the number only.", max_tokens=200)
pos = step("A2 (same document, new question)", log1, pos, A2Q, system=DOC)
pos = step("B in full", log1, pos, B)
stop(p)
log2 = os.path.join(a.state, "serve-ane-2.log")
print("restart ANE server (2)")
p = start({"STBL_MAC_ANE": "1"}, log2)
pos = grep(log2)[1]
pos = step("A2 after restart", log2, pos, A2Q, system=DOC)
stop(p)
log3 = os.path.join(a.state, "serve-default.log")
print("default-path server on the same state dir (3)")
p = start({}, log3)
pos = grep(log3)[1]
pos = step("A2 on the default path", log3, pos, A2Q, system=DOC)
stop(p)
