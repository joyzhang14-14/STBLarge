"""stbl/kv_shared.py (the shared Kvrocks tier of prefix snapshots) against a stand-in RESP server, and serve.Engine's use of it on
stbl/test_serve.py's stand-in library (no GPU, no weights, no network). Seconds; no engine lock needed.

usage: test_kv_shared.py [QWEN_CHECKPOINT_DIR]   (default stbl/testdata/Qwen3.8-Flash-Next: config and chat template only)
Each check prints PASS / FAIL; exit status 0 only when all pass.
"""
import argparse
import contextlib
import json
import os
import socket
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STBL = os.path.abspath(os.path.join(HERE, "..", "..", "..", "stbl"))
sys.path.insert(0, STBL)
import kv_shared  # noqa: E402

FAILS = []


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


class FakeResp:
    """A RESP2 server in a thread: AUTH, PING, GET, SET [EX n], EXISTS. delay: seconds before each reply; data: key -> bytes;
    ttl: key -> the EX given; auths: the passwords given."""

    def __init__(self, password="pw", delay=0.0):
        self.password, self.delay = password, delay
        self.data, self.ttl, self.auths, self.cmds = {}, {}, [], []
        self.ls = socket.socket()
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(16)
        self.port = self.ls.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def addr(self):
        return f"127.0.0.1:{self.port}"

    def _accept(self):
        while True:
            try:
                c, _ = self.ls.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        f = c.makefile("rb")
        try:
            while True:
                line = f.readline()
                if not line:
                    return
                n = int(line[1:])
                args = []
                for _ in range(n):
                    k = int(f.readline()[1:])
                    args.append(f.read(k + 2)[:-2])
                self.cmds.append(args[0].upper())
                if self.delay:
                    time.sleep(self.delay)
                c.sendall(self._do(args))
        except (OSError, ValueError):
            return
        finally:
            c.close()

    def _do(self, a):
        cmd = a[0].upper()
        if cmd == b"AUTH":
            self.auths.append(a[1].decode())
            return b"+OK\r\n" if a[1].decode() == self.password else b"-WRONGPASS\r\n"
        if cmd == b"PING":
            return b"+PONG\r\n"
        if cmd == b"GET":
            v = self.data.get(a[1].decode())
            return b"$-1\r\n" if v is None else b"$%d\r\n%s\r\n" % (len(v), v)
        if cmd == b"SET":
            k = a[1].decode()
            self.data[k] = bytes(a[2])
            if len(a) >= 5 and a[3].upper() == b"EX":
                self.ttl[k] = int(a[4])
            return b"+OK\r\n"
        if cmd == b"EXISTS":
            return b":%d\r\n" % int(a[1].decode() in self.data)
        return b"-ERR unknown\r\n"

    def close(self):
        self.ls.close()


def dead_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def pass_file(pw="pw"):
    fd, p = tempfile.mkstemp(prefix="kvpass-")
    os.write(fd, (pw + "\n").encode())
    os.close(fd)
    return p


def check_unit():
    logs = []
    srv, pf = FakeResp(), pass_file()
    keep = kv_shared.PART
    kv_shared.PART = 1000  # parts of 1000 bytes
    try:
        kv = kv_shared.Shared(srv.addr(), "ns-test", pf, deadline=2.0, log=logs.append)
        say("ping", kv.ping() == "ok", kv.ping())
        h = kv_shared.prefix_hash(b"tokens")
        data = os.urandom(3500)
        kv.push(h, bytearray(data), 7)
        kv.flush(5)
        keys = sorted(srv.data)
        say("keys", len(keys) == 5 and all(k.startswith("stbl-mac@ns-test@prefix@") and k.split("@")[3] == h for k in keys),
            f"{len(keys)} keys, field 3 the hash: {[k.split('@')[4] for k in keys]}")
        say("ttl", all(srv.ttl.get(k) == 7 * 86400 for k in keys), f"{set(srv.ttl.values())}")
        meta = json.loads(srv.data[f"stbl-mac@ns-test@prefix@{h}@meta"])
        say("meta", meta["parts"] == 4 and meta["bytes"] == 3500 and meta["tokens"] == 7, str(meta))
        got = kv.get(h)
        say("get", got is not None and bytes(got) == data, f"{len(got or b'')} bytes, hits {kv.c['kv_shared_hits']}")
        say("miss", kv.get("0" * 32) is None and kv.c["kv_shared_misses"] == 1, f"misses {kv.c['kv_shared_misses']}")
        kv.push(h, bytearray(data), 7)  # already there: skipped
        kv.flush(5)
        say("push_skipped", kv.c["kv_shared_push_skipped"] == 1 and kv.c["kv_shared_pushed"] == 1, str(kv.c["kv_shared_push_skipped"]))
        # a changed part: refused by the sha256
        k1 = f"stbl-mac@ns-test@prefix@{h}@p1"
        srv.data[k1] = bytes([srv.data[k1][0] ^ 1]) + srv.data[k1][1:]
        say("bad_sha", kv.get(h) is None and kv.c["kv_shared_bad_sha"] == 1, f"bad {kv.c['kv_shared_bad_sha']}")
        # a part gone (trimmed) while the meta is there: a miss
        del srv.data[k1]
        say("part_gone", kv.get(h) is None, f"misses {kv.c['kv_shared_misses']}")
        say("password_not_logged", all("pw" not in l for l in logs) and srv.auths and set(srv.auths) == {"pw"},
            f"{len(srv.auths)} AUTHs, {len(logs)} log lines")
        say("only_own_keys", all(k.startswith("stbl-mac@") for k in srv.data) and b"FLUSHALL" not in srv.cmds
            and b"DEL" not in srv.cmds and b"SCAN" not in srv.cmds, str(sorted(set(srv.cmds))))
    finally:
        kv_shared.PART = keep
    # wrong password: a failed connect, the tier down, nothing raised
    logs = []
    kv = kv_shared.Shared(srv.addr(), "ns-test", pass_file("nope"), deadline=1.0, log=logs.append)
    t = time.monotonic()
    r = kv.get(h)
    say("wrong_password", r is None and kv.c["kv_shared_errors"] == 1 and time.monotonic() - t < 1.0 and len(logs) == 1,
        f"{logs[:1]}")
    # down: a dead port, lookups return at once, logged once
    logs = []
    kv = kv_shared.Shared(f"127.0.0.1:{dead_port()}", "ns-test", pf, deadline=2.0, log=logs.append)
    t = time.monotonic()
    a = [kv.get(h) for _ in range(20)]
    dt = time.monotonic() - t
    say("down_no_stall", all(x is None for x in a) and dt < 0.5, f"20 lookups in {dt * 1e3:.1f} ms")
    say("down_logged_once", len([l for l in logs if "not usable" in l]) == 1, f"{len(logs)} lines")
    t = time.monotonic()
    ok = kv.push(h, bytearray(100), 1)
    say("down_push_no_block", ok and time.monotonic() - t < 0.05, f"{(time.monotonic() - t) * 1e3:.2f} ms")
    # back: after the backoff, a lookup reconnects and logs it
    srv2 = FakeResp()
    kv.port, kv.down_until = srv2.port, 0.0
    r = kv.get(h)
    say("back_logged", r is None and any("back" in l for l in logs), str(logs[-1:]))
    # slow: a lookup past its deadline gives up within it
    slow = FakeResp(delay=3.0)
    kv = kv_shared.Shared(slow.addr(), "ns-test", pf, deadline=1.0, log=lambda m: None)
    t = time.monotonic()
    r = kv.get(h)
    dt = time.monotonic() - t
    say("slow_deadline", r is None and dt < 1.3 and kv.c["kv_shared_timeouts"] == 1, f"{dt:.2f}s, timeouts {kv.c['kv_shared_timeouts']}")
    # queue full: a stuck push thread, further pushes dropped without waiting
    logs = []
    kv = kv_shared.Shared(slow.addr(), "ns-test", pf, deadline=1.0, queue_items=2, log=logs.append)
    t = time.monotonic()
    res = [kv.push(kv_shared.prefix_hash(bytes([i])), bytearray(10), 1) for i in range(6)]
    dt = time.monotonic() - t
    say("queue_full", res.count(False) >= 3 and dt < 0.05 and kv.c["kv_shared_push_dropped"] == res.count(False),
        f"accepted {res.count(True)}, dropped {res.count(False)} in {dt * 1e3:.2f} ms; {len([l for l in logs if 'full' in l])} log line")
    # namespace: no '@', switches that are paths left out, build and weights in it
    a = kv_shared.namespace("deepseek/v41flash-1214-ou", "b1", {"STBL_DSPARK": "1", "STBL_MAC_EXPERTS_DIR": "/x"}, "w1")
    b = kv_shared.namespace("deepseek/v41flash-1214-ou", "b1", {"STBL_DSPARK": "1", "STBL_MAC_EXPERTS_DIR": "/y"}, "w1")
    c = kv_shared.namespace("deepseek/v41flash-1214-ou", "b1", {"STBL_DSPARK": "1"}, "w2")
    d = kv_shared.namespace("deepseek/v41flash-1214-ou", "b2", {"STBL_DSPARK": "1"}, "w1")
    say("namespace", "@" not in a and a == b and len({a, c, d}) == 3, f"{a} {c} {d}")


def check_engine(ckpt):
    """Engine A prefills a system prompt and pushes it; engine B (its own empty state dir) finds it in the shared tier and answers
    as an engine without any snapshot does; with the tier down, B prefills (as before)."""
    os.environ["STBL_OFFICIAL"] = ckpt
    sys.path.insert(0, STBL)
    import test_serve as ts
    srv, pf = FakeResp(), pass_file()
    req = {"messages": [ts.SYS, {"role": "user", "content": "another question"}], "max_tokens": 6}
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        a = ts.make_engine(ckpt)
        a.kv = kv_shared.Shared(srv.addr(), "ns-eng", pf, log=lambda m: None)
        ra = ts.run(lambda: ts.chat(a, {"messages": [ts.SYS, {"role": "user", "content": "hi"}], "max_tokens": 6}))
        a.kv.flush(5)
        b = ts.make_engine(ckpt)
        b.kv = kv_shared.Shared(srv.addr(), "ns-eng", pf, log=lambda m: None)
        rb = ts.run(lambda: ts.chat(b, req))
        plain = ts.make_engine(ckpt, prefix_min=10 ** 6)
        rp = ts.run(lambda: ts.chat(plain, req))
        c = ts.make_engine(ckpt)
        c.kv = kv_shared.Shared(f"127.0.0.1:{dead_port()}", "ns-eng", pf, log=lambda m: None)
        t = time.monotonic()
        rc = ts.run(lambda: ts.chat(c, req))
        dt = time.monotonic() - t
        m = b.metrics() if hasattr(b, "metrics") else ""
    ok_a = isinstance(ra, tuple) and ra[1]["how"] == "fresh, prefix new" and a.kv.c["kv_shared_pushed"] == 1
    say("engine.push", ok_a, f"{ra[1]['how'] if isinstance(ra, tuple) else ra}, pushed {a.kv.c['kv_shared_pushed']}")
    ok_b = isinstance(rb, tuple) and rb[1]["how"] == "fresh, prefix shared" and b.kv.c["kv_shared_hits"] == 1
    say("engine.shared_hit", ok_b, f"{rb[1]['how'] if isinstance(rb, tuple) else rb}, hits {b.kv.c['kv_shared_hits']}")
    say("engine.same_output", ok_b and isinstance(rp, tuple) and rb[0] == rp[0],
        f"fed {rb[1]['prefill_tokens'] if ok_b else '?'} of {rp[1]['prefill_tokens'] if isinstance(rp, tuple) else '?'}")
    say("engine.down_prefills", isinstance(rc, tuple) and rc[1]["how"] == "fresh, prefix new" and rc[0] == rp[0] and dt < 2,
        f"{rc[1]['how'] if isinstance(rc, tuple) else rc} in {dt:.2f}s")
    st = b.stats()
    say("engine.stats", st.get("kv_shared_hits") == 1, f"kv_shared_hits {st.get('kv_shared_hits')}")
    # /metrics rows (serve.Handler.metrics reads Handler.eng)
    import serve
    h = serve.Handler.__new__(serve.Handler)
    h.eng = b
    txt = serve.Handler.metrics(h)
    say("engine.metrics", "stblarge_kv_shared_hits_total" in txt and "stblarge_kv_shared_pushed_total" in txt,
        [l for l in txt.splitlines() if l.startswith("stblarge_kv_shared_hits")][:1])
    # open_kv from the flags: the namespace from the served name, the build and the weights sample, a start-up line
    keep = serve.NAMES
    serve.NAMES = ["deepseek/v41flash-1214-ou"]
    lines = []
    keep_log = serve.log
    serve.log = lines.append
    try:
        kv = b.open_kv(argparse.Namespace(kv_shared=srv.addr(), kv_namespace=None, kv_shared_pass_file=pf, kv_shared_deadline_s=1.0,
                                          lib=os.path.join(STBL, "libstbl.dylib")))
    finally:
        serve.NAMES, serve.log = keep, keep_log
    say("engine.open_kv", kv is not None and kv.ns.startswith("deepseek_v41flash-1214-ou-") and any("namespace" in l for l in lines),
        f"{kv.ns if kv else None}; {lines[-1][:90] if lines else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.join(STBL, "testdata", "Qwen3.8-Flash-Next"))
    a = ap.parse_args()
    check_unit()
    if os.path.isfile(os.path.join(a.ckpt, "chat_template.jinja")):
        check_engine(a.ckpt)
    else:
        print(f"test_kv_shared: engine checks skipped: no chat_template.jinja in {a.ckpt}")
    print(f"test_kv_shared: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
