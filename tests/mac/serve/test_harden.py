"""Regressions of the server hardening (tests/mac/serve/stress.py found them on the Mac engine), on stbl/test_serve.py's
stand-in library (no GPU, no weights) and serve.py's real HTTP handler. Seconds; no engine lock needed.

usage: test_harden.py [CHECKPOINT_DIR]   (default ~/models/DeepSeek-V4.1-Flash-1214: its config.json and chat format)
Each check prints PASS / FAIL; exit status 0 only when all pass.
"""
import json
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "stbl"))
FAILS = []


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def raw(port, data, timeout=30, read=True):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall(data)
    out = b""
    if read:
        while True:
            try:
                d = s.recv(65536)
            except (ConnectionResetError, socket.timeout):
                break
            if not d:
                break
            out += d
    s.close()
    return out


def post_bytes(body, headers=None):
    h = {"Host": "x", "Content-Type": "application/json", "Content-Length": str(len(body)), **(headers or {})}
    return b"POST /v1/chat/completions HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()).encode() + b"\r\n" + body


def status(reply):
    return int(reply.split(b" ", 2)[1]) if reply.startswith(b"HTTP/") else None


def cancellable(lib):
    """lib (a FakeLib) with the Mac engine's stbl_cancel: its prefill takes 10 ms per 64 tokens and, cancelled, stops with
    -1 after feeding part of the prompt (the sequence half written, as the engine leaves it)."""
    lib.flag, lib.cancels = 0, 0
    real = lib.stbl_prefill

    def prefill(m, arr, n, logits):
        if n < 256:
            return real(m, arr, n, logits)
        for k in range(0, n, 64):
            if lib.flag:
                lib.cancels += 1
                lib.seq += [arr[j] for j in range(k)]  # what the cut pass wrote
                return lib._fail("cancelled")
            time.sleep(0.01)
        return real(m, arr, n, logits)

    def cancel(m, on):
        lib.flag = on
    lib.stbl_prefill, lib.stbl_cancel = prefill, cancel


def check_prefill_cancel(ckpt, test_serve, serve):
    """A client gone during a long prefill (no --prefill-chunk-s): the prefill stops within a pass (here 64 tokens), the
    conversation goes back to its checkpoint, the engine is started over, and the next request gives the ids a fresh engine
    gives (was: the prefill ran to its end, the engine held meanwhile)."""
    eng = test_serve.make_engine(ckpt, ctx=16384)
    cancellable(eng.fake)
    eng.lib.__dict__.pop("stbl_prefill", None)  # (LibProxy keeps the function it handed out)
    eng.cancel_fn = test_serve._Fn(eng.fake.stbl_cancel)  # as Engine finds it on the Mac library
    h = test_serve.Http(eng)
    port = int(h.url.rsplit(":", 1)[1])
    m1 = [{"role": "user", "content": "first question"}]
    long_q = "x " * 1500 + "summarize"
    c, r1 = h.post("/v1/chat/completions", {"messages": m1, "max_tokens": 8, "conversation_id": "pc"})
    m2 = m1 + [r1["choices"][0]["message"], {"role": "user", "content": long_q}]
    lines = []
    keep_log = serve.log
    serve.log = lambda msg: lines.append(msg)
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(post_bytes(json.dumps({"messages": m2, "max_tokens": 8, "conversation_id": "pc", "stream": True}).encode()))
    time.sleep(0.15)
    t0 = time.time()
    s.close()
    while not any("during the prefill" in x for x in lines) and time.time() - t0 < 5:
        time.sleep(0.01)
    dt = time.time() - t0
    serve.log = keep_log
    full = 0.01 * 1500 / 64
    say("prefill_cancel.stopped", eng.fake.cancels == 1 and dt < full, f"stopped {dt:.2f}s after the client left (the whole prefill {full:.2f}s); "
        f"{[x for x in lines if 'prefill' in x][:1]}")
    sess = eng.store.get("pc")
    say("prefill_cancel.session", eng.cur is None and sess is not None and not sess.pending and list(sess.hist) == list(sess.ckpt_ids)
        and eng.fake.flag == 0, f"cur {eng.cur}, hist = checkpoint {sess is not None and list(sess.hist) == list(sess.ckpt_ids)}, flag {eng.fake.flag}")
    c, r2 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 8, "conversation_id": "pc", "stbl_ids": True})
    ref = test_serve.make_engine(ckpt, ctx=16384)
    ref.chat({"messages": m1, "max_tokens": 8}, "r", None)
    want = ref.chat({"messages": m2, "max_tokens": 8}, "r", None)[0]
    say("prefill_cancel.next", c == 200 and r2["stbl"]["ids"] == want, f"{c} {r2.get('stbl', {}).get('how')}: ids equal a fresh engine's "
        f"{c == 200 and r2['stbl']['ids'] == want}")
    c, r3 = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": long_q}], "max_tokens": 8, "stbl_ids": True})
    want3 = test_serve.make_engine(ckpt, ctx=16384).chat({"messages": [{"role": "user", "content": long_q}], "max_tokens": 8}, "r", None)[0]
    say("prefill_cancel.fresh_after", c == 200 and r3["stbl"]["ids"] == want3, f"{c}")
    h.close()


def main():
    ckpt = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models/DeepSeek-V4.1-Flash-1214")
    os.environ["STBL_OFFICIAL"] = ckpt
    import serve
    import test_serve
    serve.log = lambda msg: None
    eng = test_serve.make_engine(ckpt, ctx=16384)
    h = test_serve.Http(eng)
    port = int(h.url.rsplit(":", 1)[1])
    U = [{"role": "user", "content": "hello"}]

    # a body that is JSON but not an object: was an AttributeError in do_POST, the connection closed with no reply
    for body in (b"[1, 2]", b'"x"', b"null", b"3"):
        r = raw(port, post_bytes(body))
        say(f"body_not_object {body!r}", status(r) == 400 and b"JSON object" in r, r[:60])
    # Content-Length: negative made rfile.read(-1) wait for the client to close (a thread held); a huge one allocated it
    r = raw(port, post_bytes(b"{}", {"Content-Length": "-1"}), timeout=10)
    say("content_length_negative", status(r) == 400, r[:60])
    r = raw(port, post_bytes(b"{}", {"Content-Length": "abc"}), timeout=10)
    say("content_length_not_number", status(r) == 400, r[:60])
    r = raw(port, post_bytes(b"{}", {"Content-Length": str(10 ** 12)}), timeout=10)
    say("content_length_huge", status(r) == 413, r[:60])
    # a lone surrogate escape: was a 500 from the tokenizer
    r = raw(port, post_bytes(b'{"messages": [{"role": "user", "content": "a\\ud800b"}], "max_tokens": 3}'))
    say("lone_surrogate", status(r) == 400 and b"surrogate" in r, r[:60])
    # tools not a list of objects: was a 500 (AttributeError)
    c, js = h.post("/v1/chat/completions", {"messages": U, "max_tokens": 3, "tools": "x"})
    say("tools_not_list", c == 400, str(js)[:100])
    # /metrics and /v1/stbl/stats on macOS: rss() read /proc/self/status (Linux only) and both failed on every call
    say("rss", serve.rss() > 0, f"{serve.rss() / 2 ** 20:.0f} MiB")
    import urllib.request
    with urllib.request.urlopen(h.url + "/metrics", timeout=10) as resp:
        text = resp.read().decode()
    say("metrics", resp.status == 200 and "stblarge_resident_memory_bytes" in text, f"{resp.status}")

    # connections that send nothing, or a body cut short: closed after Handler.timeout (was: a thread each, for good)
    keep = serve.Handler.timeout
    say("timeout_default", keep is not None and keep > 0, f"Handler.timeout {keep} (--socket-timeout-s)")
    serve.Handler.timeout = 1.0
    n0 = threading.active_count()
    socks = [socket.create_connection(("127.0.0.1", port)) for _ in range(10)]
    for s in socks[5:]:
        s.sendall(post_bytes(b'{"messages": [')[:-3].replace(b"Content-Length: 14", b"Content-Length: 900"))
    time.sleep(0.5)
    n1 = threading.active_count()
    time.sleep(2.5)
    n2 = threading.active_count()
    closed = 0
    for s in socks:
        s.settimeout(1)
        try:
            closed += s.recv(100) == b""
        except OSError:
            closed += 1
        s.close()
    say("idle_closed", n1 >= n0 + 10 and n2 <= n0 + 1 and closed == 10, f"threads {n0} -> {n1} with 10 idle -> {n2} after the timeout; "
        f"{closed} of 10 closed by the server")

    # a stream nobody reads (its buffers full): the write times out, the turn stops ("client left") and the engine is free
    # again (was: the engine held until the client closed)
    s = socket.create_connection(("127.0.0.1", port))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
    t0 = time.time()
    s.sendall(post_bytes(json.dumps({"messages": U, "max_tokens": 16000, "min_tokens": 15000, "stream": True}).encode()))
    s.settimeout(30)
    s.recv(1)  # the stream has started: it holds the engine before the next request comes (else that one may go first)
    lines = []
    keep_log = serve.log
    serve.log = lambda msg: lines.append(msg)
    c, js = h.post("/v1/chat/completions", {"messages": U, "max_tokens": 3})
    dt = time.time() - t0
    serve.log = keep_log
    stopped = [x for x in lines if "client left" in x]
    say("stalled_stream", c == 200 and stopped and dt < 60, f"the next request {c} after {dt:.1f}s; {stopped[:1]}")
    s.close()
    serve.Handler.timeout = keep

    # a second SIGINT / SIGTERM (Engine.cut): the request in progress ends at its next forward, its stream ended properly
    def cut_soon():
        time.sleep(0.3)
        eng.cut = True
    keep_step = eng.fake.stbl_step_n
    eng.fake.stbl_step_n = lambda *a: (time.sleep(0.01), keep_step(*a))[1]
    eng.lib.__dict__.pop("stbl_step_n", None)
    threading.Thread(target=cut_soon).start()
    t0 = time.time()
    c, evs, text = h.stream({"messages": U, "max_tokens": 3000})
    dt = time.time() - t0
    eng.cut = False
    fin = [e for e in evs if isinstance(e, dict) and e.get("choices") and e["choices"][0].get("finish_reason")]
    say("cut", c == 200 and dt < 5 and evs and evs[-1] == "[DONE]" and fin and fin[-1]["stbl"]["stopped"] == "client left",
        f"{c}, {dt:.1f}s, {len(evs)} events, stopped {fin and fin[-1]['stbl']['stopped']}")
    c, js = h.post("/v1/chat/completions", {"messages": U, "max_tokens": 3})
    say("after_cut", c == 200, str(c))
    h.close()

    # a library whose stbl_logit_at cannot (the Mac engine: -2 at any count): the lenient knob takes the full logits (was:
    # light() chose the screened path and every request with draft_accept_ratio < 1 got a 500)
    keep_la = test_serve.FakeLib.stbl_logit_at
    test_serve.FakeLib.stbl_logit_at = lambda self, *a: -2
    try:
        e2 = test_serve.make_engine(ckpt)
        r = test_serve.run(lambda: e2.chat({"messages": U, "max_tokens": 20, "draft_accept_ratio": 0.5}, "la", None))
        say("logit_at_cannot", e2.logit_at is None and isinstance(r, tuple) and r[1].get("draft_accept_ratio") == 0.5,
            f"logit_at {e2.logit_at}, {r if isinstance(r, str) else r[1].get('lenient_tokens')}")
    finally:
        test_serve.FakeLib.stbl_logit_at = keep_la
    e3 = test_serve.make_engine(ckpt)  # a library that can (-1 at count 0: not screened yet): the screened path stays
    say("logit_at_can", e3.logit_at is not None and e3.light(type("C", (), {"r": 0.5, "s": None, "k": None, "cons": None, "proc": None})()),
        f"logit_at {e3.logit_at}")
    check_prefill_cancel(ckpt, test_serve, serve)
    print(f"test_harden: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
