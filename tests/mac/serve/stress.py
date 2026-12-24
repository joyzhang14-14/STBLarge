"""Stress and edge-case checks of a running `stblarge serve` (serve.py on the Mac engine): misbehaving clients, malformed
requests, resource growth. Talks to the server over raw sockets (so that it can cut a connection at any byte) and reads the
server process's resources with ps / lsof / footprint.

usage: stress.py [--url URL] --pid PID CASE [--n N] [--ref FILE]

Cases (each prints one line per finding, then a summary; exit status 1 when a check failed):
  ref       the fixed prompts (greedy), their token ids written to --ref
  check     the fixed prompts again, compared with --ref (with drafting off they must be identical)
  stream    N streams cut at a random point of the decode (close, or a reset)
  prefill   N long prompts (several thousand tokens), the client gone during the prefill
  kill9     N client processes kill -9'd mid-request; half-open connections (nothing sent, a partial body, a reader that
            stops reading)
  churn     N rapid connect / disconnect loops and several clients at once (some leaving while queued)
  bad       malformed and edge-case requests
  side      /health, /metrics, /v1/models while a long request runs
  res       the server's resources now
Start the server with STBL_DSPARK=0 for `ref` / `check` (drafting off: greedy output bit for bit the same).
"""

import argparse
import json
import os
import random
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

HOST, PORT, PID = "127.0.0.1", 8123, None
FAILS = []


def say(ok, name, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


# ---- resources of the server process
def resources(pid):
    """{rss_mb, footprint_mb, fds, threads}"""
    out = {}
    try:
        out["rss_mb"] = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip()) / 1024
    except Exception:  # noqa: BLE001
        out["rss_mb"] = None
    try:
        t = subprocess.check_output(["footprint", str(pid)], stderr=subprocess.DEVNULL, timeout=120).decode()
        m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", t)
        mult = {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]
        out["footprint_mb"] = round(float(m.group(1)) * mult, 1)
        g = re.search(r"([\d.]+)\s*(KB|MB|GB)\s+[\d.]+\s*\S+\s+[\d.]+\s*\S+\s+\d+\s+IOAccelerator", t)
        if g:
            out["ioaccel_mb"] = round(float(g.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[g.group(2)], 1)
    except Exception:  # noqa: BLE001
        out["footprint_mb"] = None
    try:
        out["fds"] = len(subprocess.check_output(["lsof", "-p", str(pid)], stderr=subprocess.DEVNULL).decode().splitlines()) - 1
    except Exception:  # noqa: BLE001
        out["fds"] = None
    try:
        out["threads"] = len(subprocess.check_output(["ps", "-M", str(pid)]).decode().splitlines()) - 1
    except Exception:  # noqa: BLE001
        out["threads"] = None
    return out


# ---- HTTP over raw sockets
def connect(timeout=600):
    s = socket.create_connection((HOST, PORT), timeout=timeout)
    return s


def request_bytes(method, path, body=None, headers=None, raw_body=None):
    data = raw_body if raw_body is not None else (json.dumps(body).encode() if body is not None else b"")
    h = {"Host": f"{HOST}:{PORT}", "Content-Type": "application/json", "Content-Length": str(len(data))}
    h.update(headers or {})
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n"
    return head.encode() + data


def read_all(s):
    buf = b""
    while True:
        try:
            d = s.recv(65536)
        except (ConnectionResetError, socket.timeout):
            break
        if not d:
            break
        buf += d
    return buf


def dechunk(body):
    out, i = b"", 0
    while i < len(body):
        j = body.find(b"\r\n", i)
        if j < 0:
            break
        try:
            n = int(body[i:j].split(b";")[0], 16)
        except ValueError:
            break
        if n == 0:
            break
        out += body[j + 2:j + 2 + n]
        i = j + 2 + n + 2
    return out


def http(method, path, body=None, headers=None, raw_body=None, timeout=900):
    """(status, headers text, body bytes (de-chunked)); status None when the server closed without an answer."""
    s = connect(timeout)
    try:
        s.sendall(request_bytes(method, path, body, headers, raw_body))
        raw = read_all(s)
    finally:
        s.close()
    if not raw:
        return None, "", b""
    head, _, rest = raw.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    htext = head.decode("latin-1")
    if "transfer-encoding: chunked" in htext.lower():
        rest = dechunk(rest)
    return status, htext, rest


def post(path, body, **kw):
    st, _, b = http("POST", path, body, **kw)
    try:
        return st, json.loads(b) if b else None
    except ValueError:
        return st, b


def sse_events(body):
    evs = []
    for block in body.split(b"\n\n"):
        for line in block.split(b"\n"):
            if line.startswith(b"data: "):
                d = line[6:]
                evs.append(d if d == b"[DONE]" else json.loads(d))
    return evs


def up():
    try:
        st, _, b = http("GET", "/health", timeout=30)
        return st == 200
    except OSError:
        return False


def idle_check(tag):
    """The engine's state between requests (/v1/stbl/stats engine_idle, the Mac engine's stbl_mac_idle): nothing pinned or
    leased in the expert store, at most the last forward's Engram ticket, no draft round open, the sequence whole."""
    st, _, b = http("GET", "/v1/stbl/stats", timeout=600)
    if st != 200:
        say(False, f"idle[{tag}]", f"/v1/stbl/stats {st} {b[:200]!r}")
        return None
    js = json.loads(b)
    e = js.get("engine_idle")
    ok = e is not None and e["pinned"] == 0 and e["leases"] == 0 and e["engram_tickets"] <= 1 and not e["round_open"] and not e["seq_bad"]
    say(ok, f"idle[{tag}]", f"{e}; sessions {js.get('sessions')}, stored {js.get('stored_mib')} MiB, free slots {js.get('free_cache_slots')}")
    return js


# ---- the fixed prompts (greedy): their ids on a fresh server are the reference
FIXED = [
    {"messages": [{"role": "user", "content": "Write a limerick about a cat who learns to code."}], "max_tokens": 80},
    {"messages": [{"role": "system", "content": "You are a terse assistant. Answer in one paragraph."},
                  {"role": "user", "content": "Explain how a hash table handles collisions."}], "max_tokens": 120},
    {"messages": [{"role": "user", "content": "Count from 1 to 40, separated by commas."}], "max_tokens": 150},
]


def run_fixed(tag):
    """The fixed prompts' ids, each asked twice: without a conversation id (it may resume a kept session at its checkpoint)
    and with a new one (a fresh sequence, from a prefix snapshot when one fits)."""
    res = []
    for i, req in enumerate(FIXED):
        for how in ("anon", "named"):
            r = dict(req, stbl_ids=True)
            if how == "named":
                r["conversation_id"] = f"fixed-{tag}-{i}-{random.getrandbits(40):x}"
            st, js = post("/v1/chat/completions", r)
            if st != 200:
                say(False, f"fixed.{i}.{how}", f"status {st} {str(js)[:200]}")
                res.append(None)
                continue
            res.append({"ids": js["stbl"]["ids"], "how": js["stbl"]["how"], "text": js["choices"][0]["message"]["content"]})
    return res


def check_fixed(ref_file, tag="check"):
    ref = json.load(open(ref_file))
    got = run_fixed(tag)
    ok = True
    for k, (a, b) in enumerate(zip(ref, got)):
        same = a is not None and b is not None and a["ids"] == b["ids"]
        ok &= same
        if not same:
            say(False, f"fixed.{k}", f"ids differ: ref {a and a['ids'][:12]}... ({a and a['how']}) got {b and b['ids'][:12]}... ({b and b['how']})")
    say(ok, f"fixed[{tag}]", f"{len(got)} answers, identical to the fresh server's: {ok} (hows {[g and g['how'] for g in got]})")
    return ok


# ---- cases
def long_text(n_words, seed):
    rng = random.Random(seed)
    words = ("alpha beta gamma delta epsilon river stone cloud signal vector matrix garden window orbit lantern copper "
             "harbor meadow thunder violet quartz ember falcon prism canyon velvet saddle comet").split()
    return " ".join(rng.choice(words) for _ in range(n_words))


def stream_req(max_tokens=400, content=None, extra=None):
    body = {"messages": [{"role": "user", "content": content or "Tell me a long story about a lighthouse keeper."}],
            "max_tokens": max_tokens, "stream": True, **(extra or {})}
    return request_bytes("POST", "/v1/chat/completions", body)


def rst_close(s):
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close() sends a reset
    s.close()


def case_stream(n):
    """Streams cut after a random number of events (1 .. 60), by close or by reset."""
    for i in range(n):
        s = connect(300)
        s.sendall(stream_req(max_tokens=2000, content=f"Tell me a long story about a lighthouse keeper, number {i % 7}."))
        want, got, buf, t0 = random.randint(1, 60), 0, b"", time.time()
        while got < want:
            d = s.recv(4096)
            if not d:
                break
            buf += d
            got = buf.count(b"data: ")
        how = random.choice(["close", "rst", "shut_wr"])
        try:
            if how == "rst":
                rst_close(s)
            elif how == "shut_wr":
                s.shutdown(socket.SHUT_RDWR)
        except OSError:  # the server ended the stream first
            pass
        s.close()
        if i % 10 == 0:
            print(f"  stream {i}: cut after {got} events ({how}), {time.time() - t0:.1f}s", flush=True)
    say(up(), "stream.up", f"{n} cut streams")


def case_prefill(n, words=3000):
    """Long prompts (each different, about `words` * 1.3 tokens), the client gone a random 1 .. 8 s into the prefill."""
    for i in range(n):
        s = connect(300)
        body = {"messages": [{"role": "user", "content": long_text(words, 1000 + i + random.getrandbits(20)) + "\nSummarize the above."}],
                "max_tokens": 50, "stream": random.random() < 0.7 or i == n - 1}
        s.sendall(request_bytes("POST", "/v1/chat/completions", body))
        time.sleep(random.uniform(1, 8))
        (rst_close if random.random() < 0.5 else socket.socket.close)(s)
        print(f"  prefill {i}: left (stream {body['stream']})", flush=True)
    # the engine must be free again soon: a short request answered
    t0 = time.time()
    st, js = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8})
    say(st == 200, "prefill.next", f"status {st} after {time.time() - t0:.1f}s")
    # the last prompt (its prefill cut) again: going on from what the cut turn left (anonymous: a kept session or its
    # checkpoint) gives the same ids as a fresh sequence (a new conversation id)
    req = {"messages": body["messages"], "max_tokens": 30, "stbl_ids": True}
    st1, a = post("/v1/chat/completions", req)
    st2, b = post("/v1/chat/completions", {**req, "conversation_id": f"fresh-{random.getrandbits(40):x}"})
    same = st1 == st2 == 200 and a["stbl"]["ids"] == b["stbl"]["ids"]
    say(same, "prefill.resume_same", f"{a['stbl']['how'] if st1 == 200 else st1} vs {b['stbl']['how'] if st2 == 200 else st2}: ids equal {same}")


CLIENT = r"""
import socket, sys, json
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
body = json.dumps({"messages": [{"role": "user", "content": sys.argv[2]}], "max_tokens": 1500, "stream": sys.argv[3] == "1"}).encode()
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
while s.recv(65536):
    pass
"""


def case_kill9(n):
    for i in range(n):
        p = subprocess.Popen([sys.executable, "-c", CLIENT, str(PORT), f"Write an essay about bridges, part {i % 5}.",
                              "1" if i % 3 else "0"])
        time.sleep(random.uniform(0.3, 6))
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        if i % 5 == 0:
            print(f"  kill9 {i}", flush=True)
    say(up(), "kill9.up", f"{n} clients killed")
    # half-open: connected, nothing sent; headers but a partial body; a stream whose reader stops reading
    idle = [connect(5) for _ in range(20)]
    partial = []
    for _ in range(10):
        s = connect(5)
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 5000\r\n\r\n'
                  b'{"messages": [')
        partial.append(s)
    # a reader that never reads, a long answer (the server's socket buffers fill)
    stalled = connect(5)
    stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    stalled.sendall(stream_req(max_tokens=6000, content="Write the numbers from 1 to 3000 in words, one per line."))
    time.sleep(5)
    t0 = time.time()
    st, js = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8}, timeout=900)
    say(st == 200, "halfopen.next", f"a request beside 20 idle, 10 partial and 1 stalled connections: status {st} in {time.time() - t0:.1f}s")
    for s in idle + partial + [stalled]:
        s.close()


def case_churn(n):
    t0 = time.time()
    for i in range(n):
        s = connect(5)
        r = random.random()
        if r < 0.3:
            s.close()  # nothing sent
        elif r < 0.6:
            s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            s.close()  # before the answer
        elif r < 0.8:
            s.sendall(stream_req(max_tokens=50)[:random.randint(1, 120)])
            rst_close(s)  # part of a request
        else:
            s.sendall(stream_req(max_tokens=50))
            rst_close(s)  # a whole request, gone at once
    say(up(), "churn.loops", f"{n} connect / disconnect loops in {time.time() - t0:.1f}s")
    # several clients at once: 6 short requests, 3 of them leaving while queued
    results = {}

    def client(k):
        if k % 2:
            s = connect(30)
            s.sendall(stream_req(max_tokens=60, content=f"Name three fruits ({k})."))
            time.sleep(random.uniform(0.5, 3))
            s.close()
            results[k] = "left"
        else:
            st, js = post("/v1/chat/completions", {"messages": [{"role": "user", "content": f"Name three colours ({k})."}], "max_tokens": 30})
            results[k] = st
    for rnd in range(max(1, n // 50)):
        th = [threading.Thread(target=client, args=(k,)) for k in range(6)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok = all(v == 200 for k, v in results.items() if k % 2 == 0)
        say(ok, f"churn.concurrent[{rnd}]", str(results))


def bad_requests():
    """(name, method, path, raw body or obj, extra headers, check(status, body) -> bool)"""
    big_ctx = long_text(90000, 7)  # more than --ctx tokens
    tool = {"type": "function", "function": {"name": "get_weather", "description": "the weather in a city",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    U = [{"role": "user", "content": "Say hello."}]
    code = lambda want: (lambda st, b: st == want)  # noqa: E731
    return [
        ("bad_json", "POST", "/v1/chat/completions", b"{not json", {}, code(400)),
        ("json_array", "POST", "/v1/chat/completions", b"[1, 2]", {}, code(400)),
        ("json_string", "POST", "/v1/chat/completions", b'"hello"', {}, code(400)),
        ("json_null", "POST", "/v1/chat/completions", b"null", {}, code(400)),
        ("empty_body", "POST", "/v1/chat/completions", b"", {}, code(400)),
        ("no_messages", "POST", "/v1/chat/completions", {"max_tokens": 5}, {}, code(400)),
        ("messages_not_list", "POST", "/v1/chat/completions", {"messages": "hi"}, {}, code(400)),
        ("messages_empty", "POST", "/v1/chat/completions", {"messages": [], "max_tokens": 5}, {}, lambda st, b: st in (200, 400)),
        ("message_not_obj", "POST", "/v1/chat/completions", {"messages": ["hi"], "max_tokens": 5}, {}, code(400)),
        ("message_no_role", "POST", "/v1/chat/completions", {"messages": [{"content": "hi"}], "max_tokens": 5}, {}, code(400)),
        ("content_empty", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": ""}], "max_tokens": 5}, {}, code(200)),
        ("content_null", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": None}], "max_tokens": 5}, {}, lambda st, b: st in (200, 400)),
        ("content_number", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": 5}], "max_tokens": 5}, {}, lambda st, b: st in (200, 400)),
        ("max_tokens_0", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 0}, {}, code(400)),
        ("max_tokens_neg", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": -5}, {}, code(400)),
        ("max_tokens_str", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": "10"}, {}, code(400)),
        ("max_tokens_1", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 1, "stbl_ids": True}, {},
         lambda st, b: st == 200 and len(b["stbl"]["ids"]) == 1),
        ("max_tokens_1_stream", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 1, "stream": True}, {},
         lambda st, b: st == 200 and b.endswith(b"data: [DONE]\n\n")),
        ("max_tokens_huge", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 10 ** 9}, {}, code(400)),
        ("max_tokens_huge_stream", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 10 ** 9, "stream": True}, {}, code(400)),
        ("prompt_over_ctx", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": big_ctx}], "max_tokens": 5}, {}, code(400)),
        ("prompt_over_ctx_stream", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": big_ctx}], "max_tokens": 5, "stream": True}, {}, code(400)),
        ("non_utf8", "POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "\xff\xfe bad"}], "max_tokens": 5}', {}, code(400)),
        ("lone_surrogate", "POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "a\\ud800b"}], "max_tokens": 5}', {},
         lambda st, b: st in (200, 400)),
        ("nul_char", "POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "a\\u0000b"}], "max_tokens": 5}', {},
         lambda st, b: st in (200, 400)),
        ("content_length_bad", "POST", "/v1/chat/completions", b"{}", {"Content-Length": "abc"}, code(400)),
        ("content_length_neg", "POST", "/v1/chat/completions", b"{}", {"Content-Length": "-1"}, code(400)),
        ("content_length_huge", "POST", "/v1/chat/completions", b"{}", {"Content-Length": str(10 ** 12)}, lambda st, b: st in (400, 413)),
        ("unknown_path", "POST", "/v1/nothing", {}, {}, code(404)),
        ("get_unknown", "GET", "/nothing", None, {}, code(404)),
        ("temperature_bad", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "temperature": "hot"}, {}, code(400)),
        ("temperature_neg", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "temperature": -1}, {}, code(400)),
        ("top_p_bad", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "temperature": 1, "top_p": 7}, {}, lambda st, b: st in (200, 400)),
        ("stop_list", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
                                                       "max_tokens": 100, "stop": ["7"]}, {},
         lambda st, b: st == 200 and "7" not in b["choices"][0]["message"]["content"] and b["choices"][0]["finish_reason"] == "stop"),
        ("stop_stream", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
                                                         "max_tokens": 100, "stop": "7", "stream": True}, {},
         lambda st, b: st == 200 and b"[DONE]" in b),
        ("stop_bad_type", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "stop": 7}, {}, code(400)),
        ("stop_empty_str", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "stop": [""]}, {}, lambda st, b: st in (200, 400)),
        ("n_0", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "n": 0}, {}, lambda st, b: st in (200, 400)),
        ("n_2", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 5, "n": 2, "temperature": 0.8, "seed": 3}, {}, code(200)),
        ("tools", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
                                                   "tools": [tool], "max_tokens": 120}, {},
         lambda st, b: st == 200 and (b["choices"][0]["message"].get("tool_calls") or [{}])[0].get("function", {}).get("name") == "get_weather"),
        ("tools_stream", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
                                                          "tools": [tool], "max_tokens": 120, "stream": True}, {},
         lambda st, b: st == 200 and b"get_weather" in b and b"[DONE]" in b),
        ("tools_bad", "POST", "/v1/chat/completions", {"messages": U, "tools": [{"type": "function"}], "max_tokens": 5}, {}, code(400)),
        ("tools_not_list", "POST", "/v1/chat/completions", {"messages": U, "tools": "x", "max_tokens": 5}, {}, code(400)),
        ("tool_choice_forced", "POST", "/v1/chat/completions", {"messages": U, "tools": [tool], "max_tokens": 60,
                                                                "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, {},
         lambda st, b: st == 200 and b["choices"][0]["message"].get("tool_calls")),
        ("tool_result_orphan", "POST", "/v1/chat/completions", {"messages": U + [{"role": "tool", "tool_call_id": "x", "content": "1"}],
                                                                "max_tokens": 5}, {}, lambda st, b: st in (200, 400)),
        ("ratio", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 20, "draft_accept_ratio": 0.5}, {}, code(200)),
        ("logprobs", "POST", "/v1/chat/completions", {"messages": U, "max_tokens": 8, "logprobs": True, "top_logprobs": 3}, {}, code(200)),
        ("response_format", "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Give a JSON object with key a."}],
                                                             "max_tokens": 40, "response_format": {"type": "json_object"}}, {}, code(200)),
        ("completions_ok", "POST", "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 5}, {}, code(200)),
        ("completions_list", "POST", "/v1/completions", {"prompt": ["a", "b"], "max_tokens": 5}, {}, code(400)),
        ("anthropic_ok", "POST", "/v1/messages", {"model": "x", "max_tokens": 10, "messages": U}, {}, code(200)),
        ("anthropic_stream", "POST", "/v1/messages", {"model": "x", "max_tokens": 10, "messages": U, "stream": True}, {},
         lambda st, b: st == 200 and b"message_stop" in b),
        ("anthropic_no_max", "POST", "/v1/messages", {"model": "x", "messages": U}, {}, lambda st, b: st in (200, 400)),
        ("anthropic_bad_content", "POST", "/v1/messages", {"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": [{"type": "nope"}]}]}, {},
         lambda st, b: st in (200, 400)),
        ("count_tokens_bad", "POST", "/v1/messages/count_tokens", {"messages": "x"}, {}, code(400)),
        ("count_tokens_odd", "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": 5}]}, {}, lambda st, b: st in (200, 400)),
        ("tokenize_bad", "POST", "/tokenize", {"content": 5}, {}, code(400)),
        ("detokenize_bad", "POST", "/detokenize", {"tokens": ["a"]}, {}, code(400)),
        ("detokenize_range", "POST", "/detokenize", {"tokens": [10 ** 12]}, {}, lambda st, b: st in (200, 400)),
        ("stbl_turn_bad_ids", "POST", "/v1/stbl/turn", {"ids": [10 ** 9], "max_tokens": 3}, {}, lambda st, b: st in (400, 500)),
        ("stbl_turn_no_ids", "POST", "/v1/stbl/turn", {"max_tokens": 3}, {}, lambda st, b: st in (400, 500)),
        ("responses_ok", "POST", "/v1/responses", {"input": "Say hi.", "max_output_tokens": 8}, {}, code(200)),
        ("responses_bad", "POST", "/v1/responses", {"input": 5}, {}, code(400)),
    ]


def case_bad(n=1):
    for rep in range(n):
        for name, method, path, body, hdrs, ok in bad_requests():
            raw = body if isinstance(body, bytes) else None
            obj = None if isinstance(body, bytes) else body
            t0 = time.time()
            try:
                st, ht, b = http(method, path, obj, headers=hdrs, raw_body=raw, timeout=600)
            except OSError as e:
                st, ht, b = None, "", repr(e).encode()
            try:
                js = json.loads(b) if b and b[:1] in (b"{", b"[") else b
            except ValueError:
                js = b
            try:
                good = bool(ok(st, js))
            except Exception as e:  # noqa: BLE001
                good = False
                js = f"{js!r:.200} ({e!r})"
            if rep == 0 or not good:
                say(good, f"bad.{name}", f"{st} in {time.time() - t0:.1f}s {str(js)[:160]!r}")
            if not up():
                say(False, f"bad.{name}.up", "server down")
                return
    # temperature with a seed: the same seed twice gives the same text, another seed another text (very likely)
    req = {"messages": [{"role": "user", "content": "Invent a name for a new colour."}], "max_tokens": 30, "temperature": 1.0, "seed": 1234}
    a, b2, c = (post("/v1/chat/completions", r)[1] for r in (req, req, {**req, "seed": 99}))
    ta, tb, tc = (x["choices"][0]["message"]["content"] for x in (a, b2, c))
    say(ta == tb, "seed.same", f"{ta!r} / {tb!r} / other seed {tc!r}")


def case_side(n):
    """A long request; meanwhile /health, /metrics, /v1/models n times each: their status and latency."""
    s = connect(600)
    s.sendall(stream_req(max_tokens=600, content="Write a detailed history of the printing press."))
    s.recv(100)
    lat = {"/health": [], "/metrics": [], "/v1/models": []}
    bad = []
    for _ in range(n):
        for p in lat:
            t0 = time.time()
            st, _, b = http("GET", p, timeout=30)
            lat[p].append(time.time() - t0)
            if st != 200:
                bad.append((p, st))
    s.close()
    say(not bad, "side.status", f"bad {bad[:5]}; max latency " + ", ".join(f"{p} {max(v) * 1e3:.0f} ms" for p, v in lat.items()))
    say(all(max(v) < 2 for v in lat.values()), "side.latency", "under 2 s each")


def case_cancel(n, every=10):
    """n long prompts (2,500 to 12,000 words: about 3K to 16K tokens), the client gone 1 .. 6 s into the prefill (stream or not,
    close or reset); then a one-token request, timed from the client's leaving (the engine must be free within about a second
    plus that request's own time). Resources every `every`. Then a conversation whose long second turn is cut: sent again
    whole it gives the ids of a fresh sequence."""
    lat, rows = [], []
    for i in range(n):
        words = random.randint(2500, 12000)
        s = connect(300)
        body = {"messages": [{"role": "user", "content": long_text(words, random.getrandbits(32)) + "\nSummarize the above."}],
                "max_tokens": 50, "stream": random.random() < 0.6}
        s.sendall(request_bytes("POST", "/v1/chat/completions", body))
        time.sleep(random.uniform(1, 6))
        t0 = time.time()
        (rst_close if random.random() < 0.5 else socket.socket.close)(s)
        st, js = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 1})
        lat.append(time.time() - t0)
        if st != 200:
            say(False, f"cancel.{i}.next", f"{st} {str(js)[:200]}")
        print(f"  cancel {i}: {words} words, next answered {lat[-1]:.2f}s after the client left", flush=True)
        if PID and (i + 1) % every == 0:
            r = resources(PID)
            rows.append(r)
            print(f"  cycle {i + 1}: {json.dumps(r)}", flush=True)
    lat.sort()
    say(lat[-1] < 4, "cancel.latency", f"next request after the client left: median {lat[len(lat) // 2]:.2f}s, max {lat[-1]:.2f}s")
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        print("  growth from cycle", every, "to", n, {k: (round(b[k] - a[k], 1) if a.get(k) is not None and b.get(k) is not None else None) for k in a})
    # conversations: a short turn, then a long one cut in its prefill (early, or late: most of its caches written), then
    # the long one again whole. Each goes on from its checkpoint, so both give the same ids, whatever the cut left (the
    # layer-wise prefill from a checkpoint and from position 0 differ in near-ties already at f6a1f4a: not compared)
    m1 = [{"role": "user", "content": "Name a colour."}]
    got = {}
    for cut in (1.5, 12.0):
        cid = f"cc-{random.getrandbits(40):x}"
        st, r1 = post("/v1/chat/completions", {"messages": m1, "max_tokens": 10, "conversation_id": cid})
        m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                   {"role": "user", "content": long_text(4000, 77) + "\nNow summarize this."}]
        s = connect(300)
        s.sendall(request_bytes("POST", "/v1/chat/completions", {"messages": m2, "max_tokens": 20, "conversation_id": cid, "stream": True}))
        time.sleep(cut)
        s.close()
        st2, a = post("/v1/chat/completions", {"messages": m2, "max_tokens": 20, "conversation_id": cid, "stbl_ids": True})
        got[cut] = (st2, a["stbl"]["how"] if st2 == 200 else a, a["stbl"]["ids"] if st2 == 200 else None)
    (s1, h1, i1), (s2, h2, i2) = got[1.5], got[12.0]
    say(i1 is not None and i1 == i2, "cancel.resume_same", f"cut early: {h1}, cut late: {h2}: ids equal {i1 == i2}; {i1}")


def case_mix(n, every=25):
    """n cycles, each one misbehaving client picked at random (a stream cut, a killed client, a malformed request, a burst of
    connections, a request left while queued); the server's resources every `every` cycles."""
    bad = [b for b in bad_requests() if b[0] not in ("prompt_over_ctx", "prompt_over_ctx_stream", "tools", "tools_stream")]
    rows = []
    for i in range(n):
        k = random.choice(["stream", "kill9", "bad", "churn", "queue"])
        if k == "stream":
            s = connect(300)
            s.sendall(stream_req(max_tokens=500, content=f"Tell me about rivers, part {i % 9}."))
            got, want = 0, random.randint(1, 30)
            while got < want:
                d = s.recv(4096)
                if not d:
                    break
                got += d.count(b"data: ")
            (rst_close if random.random() < 0.5 else socket.socket.close)(s)
        elif k == "kill9":
            p = subprocess.Popen([sys.executable, "-c", CLIENT, str(PORT), f"Describe a city, part {i % 5}.", str(i % 2)])
            time.sleep(random.uniform(0.3, 3))
            os.kill(p.pid, signal.SIGKILL)
            p.wait()
        elif k == "bad":
            name, method, path, body, hdrs, ok = random.choice(bad)
            http(method, path, None if isinstance(body, bytes) else body, headers=hdrs, raw_body=body if isinstance(body, bytes) else None)
        elif k == "churn":
            for _ in range(20):
                s = connect(5)
                if random.random() < 0.5:
                    s.sendall(stream_req(max_tokens=20)[:random.randint(1, 200)])
                rst_close(s)
        else:
            a = connect(60)
            a.sendall(stream_req(max_tokens=40, content="List four animals."))
            b = connect(60)
            b.sendall(stream_req(max_tokens=40, content="List four plants."))
            time.sleep(random.uniform(0.2, 1.5))
            b.close()  # left while queued (or at once)
            read_all(a)
            a.close()
        if PID and (i + 1) % every == 0:
            r = resources(PID)
            rows.append(r)
            print(f"  cycle {i + 1}: {json.dumps(r)}", flush=True)
    say(up(), "mix.up", f"{n} cycles")
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        print("  growth from cycle", every, "to", n, {k: (round(b[k] - a[k], 1) if a.get(k) is not None and b.get(k) is not None else None) for k in a})


def main():
    global HOST, PORT, PID
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ref")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    u = urlsplit(a.url)
    HOST, PORT, PID = u.hostname, u.port, a.pid
    random.seed(a.seed or time.time())
    r0 = resources(a.pid) if a.pid else None
    if r0:
        print("resources before:", json.dumps(r0), flush=True)
    t0 = time.time()
    if a.case == "ref":
        res = run_fixed("ref")
        json.dump(res, open(a.ref, "w"))
        print(json.dumps([(r and r["how"], r and len(r["ids"])) for r in res]))
    elif a.case == "check":
        check_fixed(a.ref)
    elif a.case == "res":
        idle_check("res")
    else:
        {"stream": case_stream, "prefill": case_prefill, "kill9": case_kill9, "churn": case_churn, "bad": case_bad,
         "side": case_side, "mix": case_mix, "cancel": case_cancel}[a.case](a.n)
        if a.ref:
            check_fixed(a.ref, a.case)
        idle_check(a.case)
    if a.pid:
        r1 = resources(a.pid)
        print("resources after: ", json.dumps(r1), f"({time.time() - t0:.0f}s)", flush=True)
    print(f"{a.case}: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
