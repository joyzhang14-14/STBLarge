"""STBLarge persistent server: the model and its expert cache stay loaded across requests.

usage: serve.py [--reserve GIB] [--port 8008] [--ctx 65536] [--headroom GIB] [--cache-max-gib GIB]
                [--session-budget-gib 2] [--state-dir DIR] [--no-warm] [--lib SO] [--model DIR]
                [--host 127.0.0.1] [--served-model-name NAME] [--api-key KEY]

OpenAI-compatible POST /v1/chat/completions (stream or not; messages, tools, max_tokens), greedy only, one request at a
time (the others wait). Prompts use the model's chat format (model_registry.py, by config.json's model_type; DeepSeek-V4.1: the
checkpoint's own encoding/encode_messages, chat mode; "thinking_mode": "thinking" in the body for thinking mode) and tool
calls are parsed from its completions (DeepSeek-V4.1: the DSML format); a top-level `tools` list goes on
the system message (an empty one is added when there is none), as bench_suite.py builds its tool prompts.

Sessions: a request's "conversation_id" (or the X-Conversation-Id header; the response carries the id it used) keeps that
conversation's engine state. When the next request repeats the previous request's messages, then one assistant message,
then new messages, only the new part is fed: the text that the encoding puts after that assistant message, with the model's
own last tokens in the context (as bench_suite.py's multi-turn replay; the assistant text sent back is not re-read). Any other
request starts over. Idle sessions are saved to host memory (stbl_state_save) and the least recently used are dropped past
--session-budget-gib. Prefix reuse: a new conversation whose first message is a system message (with its tools) restores a
saved state of exactly that prefix (made the first time it is seen, kept across restarts in --state-dir), so only the rest is
prefilled; the state after a prefix is bit for bit the same as when prefilling the whole prompt, so is the output.

--reserve GIB (run.py): memory left to other programs beyond the engine's own headroom; by default 15 GiB left free in all
(--mode agent: 11 GiB less 4 KiB per position of ctx, 10.75 at ctx 65536); --reserve 0 gives the expert cache all it can
(--mode turbo). --headroom replaces the engine's own headroom (--reserve adds to it); --cache-max-gib bounds the cache.
On exit (SIGTERM / SIGINT) the server writes the expert cache manifest (the cached experts, most used first) to --state-dir;
on start it reads them back into free cache slots between requests.

POST /v1/completions: a raw text prompt (no chat encoding), a new sequence each request, stream or not.
POST /v1/messages (Anthropic Messages API: system, messages with text / tool_use / tool_result blocks, tools, thinking,
stream) and /v1/messages/count_tokens go through the same chat path. Decoding is always greedy: temperature / top_p are
accepted and not used; n must be 1. Streams carry usage only with "stream_options": {"include_usage": true}, in a last
chunk with no choices (OpenAI's rule).

Also: GET /health, GET /v1/models, GET /metrics (Prometheus text), POST /tokenize and /detokenize (llama.cpp's "content"
or vLLM's "prompt" / "messages"), GET /v1/stbl/stats; POST /v1/stbl/turn {"conversation_id", "ids", "max_tokens", "new"}
feeds token ids as a turn (for tests: the same turn loop as bench_suite.py), POST /v1/stbl/drop {"conversation_id"}.
The port opens before the model loads: until then every endpoint answers 503 "Loading model" (as llama-server), and
"listening on" is logged once it is ready. --api-key KEY: every endpoint but /health wants "Authorization: Bearer KEY"
(or "x-api-key: KEY", as Anthropic clients send). Binds 127.0.0.1 unless --host says otherwise.
"""

import argparse
import ctypes
import errno
import hashlib
import json
import os
import signal
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_registry  # noqa: E402
from run import CKPT, Tok, VerifyCost, apply_reserve, drafts_to_verify, reserve_arg, use_model  # noqa: E402

GiB = 1 << 30
MODEL = os.path.basename(CKPT.rstrip("/"))


class Session:
    def __init__(self, sid):
        self.sid, self.msgs, self.tools, self.think = sid, None, None, "chat"
        self.pending, self.state, self.turns = [], None, 0


class Engine:
    def __init__(self, a):
        self.E, self.tok = model_registry.Format(CKPT), Tok(CKPT)  # the model's chat format
        self.eos, self.eos_ids = self.tok.eos_token_id, self.tok.eos_ids  # closes a cut turn; any of them ends a generation
        os.environ.setdefault("STBL_DSPARK", "1")
        self.lib_md5 = hashlib.md5(open(a.lib, "rb").read()).hexdigest()
        lib = self.lib = ctypes.CDLL(a.lib)
        V, I, P, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER, ctypes.c_uint64
        sig = {"stbl_open": ([ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), "stbl_vocab": ([V], I),
               "stbl_error": ([V], ctypes.c_char_p), "stbl_stats": ([V, P(U64), P(U64)], None),
               "stbl_step_n": ([V, V, I, V, V], I), "stbl_rollback": ([V, I], I), "stbl_draft": ([V, I, V, V], I),
               "stbl_draft_lazy": ([V], I), "stbl_draft_auto": ([V, I, V, V, ctypes.c_double, ctypes.c_double, ctypes.c_double], I),
               "stbl_head_screen_mode": ([V], I), "stbl_prefill": ([V, V, I, V], I), "stbl_reset": ([V], None),
               "stbl_close": ([V], None), "stbl_state_size": ([V], ctypes.c_size_t),
               "stbl_state_save": ([V, V, ctypes.c_size_t], ctypes.c_int64), "stbl_state_load": ([V, V, ctypes.c_size_t], I),
               "stbl_pos": ([V], I), "stbl_cache_keys": ([V, V, I], I), "stbl_cache_warm": ([V, V, I], I),
               "stbl_cache_free_slots": ([V], I)}
        for name, (args, res) in sig.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, res
        self.ctx, self.state_dir = a.ctx, a.state_dir
        self.budget, self.max_prefixes, self.prefix_min = int(a.session_budget_gib * GiB), a.max_prefixes, a.prefix_min
        err = ctypes.create_string_buffer(512)
        os.environ.setdefault("STBL_STATE_DIR", a.state_dir)  # the engine's calib.json goes beside the saved sessions
        t0 = time.time()
        self.m = lib.stbl_open(CKPT.encode(), a.ctx, 0, err, 512)
        if not self.m:
            sys.exit(f"stbl: {err.value.decode()}")
        self.load_s = time.time() - t0
        self.vocab = lib.stbl_vocab(self.m)
        self.lazy = bool(lib.stbl_draft_lazy(self.m))
        self.screen = lib.stbl_head_screen_mode(self.m) == 1
        self.logits = np.empty(self.vocab, np.float32)
        self.cur = None                 # the Session whose sequence is in the engine
        self.sessions = OrderedDict()   # id -> Session, least recently used first
        self.prefixes = OrderedDict()   # key -> saved state of a system prompt prefix
        self.lock = threading.Lock()
        self.waiting = 0                # requests waiting for the lock (the cache warm-up yields to them)
        self.counters = {"requests": 0, "resumed": 0, "fresh": 0, "prefix_hits": 0, "prefix_new": 0, "dropped": 0,
                         "state_save_s": 0.0, "state_load_s": 0.0, "saves": 0, "loads": 0, "warmed": 0,
                         "prompt_tokens": 0, "gen_tokens": 0, "prefill_s": 0.0, "decode_s": 0.0}
        self.hits_misses, self.last_tok_s = self.misses(), 0.0  # as of the last turn, read by /metrics without the lock
        self.load_prefixes()
        log(f"loaded in {self.load_s:.0f}s, ctx {a.ctx}, lib md5 {self.lib_md5[:8]}, {len(self.prefixes)} prefix snapshots from disk")

    # ---- engine calls
    def check(self, r):
        if r < 0:
            raise RuntimeError(f"stbl: {self.lib.stbl_error(self.m).decode()}")
        return r

    def pos(self):
        return self.lib.stbl_pos(self.m)

    def save_state(self):
        t0 = time.time()
        n = self.lib.stbl_state_size(self.m)
        buf = np.empty(n, np.uint8)
        self.check(self.lib.stbl_state_save(self.m, buf.ctypes.data, n))
        self.counters["state_save_s"] += time.time() - t0
        self.counters["saves"] += 1
        return buf

    def load_state(self, buf):
        t0 = time.time()
        self.check(self.lib.stbl_state_load(self.m, buf.ctypes.data, buf.nbytes))
        self.counters["state_load_s"] += time.time() - t0
        self.counters["loads"] += 1

    def prefill(self, ids):
        arr = (ctypes.c_int * len(ids))(*ids)
        return self.check(self.lib.stbl_prefill(self.m, arr, len(ids), None if self.screen else self.logits.ctypes.data))

    def step_n(self, toks):
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = None if self.screen else np.empty((len(toks), self.vocab), np.float32)
        self.check(self.lib.stbl_step_n(self.m, arr, len(toks), None if buf is None else buf.ctypes.data, nx))
        return list(nx)

    def misses(self):
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        self.lib.stbl_stats(self.m, ctypes.byref(h), ctypes.byref(mi))
        return h.value, mi.value

    # ---- sessions
    def stored_bytes(self):
        return sum(s.state.nbytes for s in self.sessions.values() if s.state is not None) + sum(p.nbytes for p in self.prefixes.values())

    def trim(self):
        while len(self.prefixes) > self.max_prefixes:
            self.prefixes.popitem(last=False)
        while self.stored_bytes() > self.budget:
            old = next((s for s in self.sessions.values() if s is not self.cur), None)
            if old is not None:
                del self.sessions[old.sid]
                self.counters["dropped"] += 1
            elif self.prefixes:
                self.prefixes.popitem(last=False)
            else:
                break

    def switch_to(self, sess):
        """Makes sess's sequence the engine's (saving the current one first); a session without saved state starts empty."""
        if self.cur is sess:
            return
        if self.cur is not None and self.sessions.get(self.cur.sid) is self.cur:
            self.cur.state = self.save_state()
        self.cur = None
        if sess.state is not None:
            self.load_state(sess.state)
            sess.state = None
        else:
            self.lib.stbl_reset(self.m)
        self.cur = sess
        self.trim()

    def session(self, sid, fresh):
        """The session to use for sid (a new one with fresh), most recently used."""
        if fresh or sid not in self.sessions:
            old = self.sessions.pop(sid, None)
            if old is self.cur:
                self.cur = None
            self.sessions[sid] = Session(sid)
        self.sessions.move_to_end(sid)
        return self.sessions[sid]

    def start(self, sess, ids, prefix):
        """sess (new) becomes the engine's, at a saved prefix state when ids start with the prefix; returns the ids to feed."""
        self.switch_to(sess)
        if not prefix or len(prefix) < self.prefix_min or len(ids) <= len(prefix) or ids[:len(prefix)] != prefix:
            return ids, None
        key = hashlib.sha256(np.asarray(prefix, np.int64).tobytes() + self.lib_md5.encode()).hexdigest()[:32]
        if key in self.prefixes:
            self.prefixes.move_to_end(key)
            try:
                self.load_state(self.prefixes[key])
                self.counters["prefix_hits"] += 1
                return ids[len(prefix):], "hit"
            except RuntimeError as e:  # a state the engine refuses (another format): dropped, prefilled again
                log(f"prefix snapshot {key} dropped: {e}")
                del self.prefixes[key]
                self.lib.stbl_reset(self.m)
        self.prefill(prefix)
        self.prefixes[key] = self.save_state()
        self.counters["prefix_new"] += 1
        self.trim()
        return ids[len(prefix):], "new"

    # ---- one turn: prefill pending + ids, then decode as bench_suite.py run (greedy, DSpark drafts, conf auto)
    def turn(self, sess, ids, cap, emit=None):
        feed = sess.pending + ids
        if self.pos() + len(feed) + cap + 8 > self.ctx:
            raise ValueError(f"context full: {self.pos()} + {len(feed)} + {cap} > ctx {self.ctx}")
        t0 = time.time()
        out = [self.prefill(feed)]
        pre_s = time.time() - t0
        sess.pending = []  # fed; if the decode fails the session is dropped by the caller
        h0, m0 = self.misses()
        passes, cost, draft_avg = 0, VerifyCost(), 0.022
        if emit:
            emit(out)
        t0 = time.time()
        while len(out) < cap and out[-1] not in self.eos_ids:
            d, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()  # 8: the most a round gives (STBL_DRAFT_EXT)
            t1 = time.time()
            if self.lazy:
                n_d = self.check(self.lib.stbl_draft_auto(self.m, out[-1], d, conf, *cost.fit(), draft_avg))
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            else:
                nb = self.check(self.lib.stbl_draft(self.m, out[-1], d, conf))  # the drafter's block
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
                n_d = drafts_to_verify(list(conf)[:nb], cost, draft_avg)
            g = self.step_n([out[-1]] + list(d)[:n_d])
            cost.add(n_d + 1, time.time() - t2)
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            keep = min(next((q + 1 for q in range(k + 1) if g[q] in self.eos_ids), k + 1), cap - len(out))
            self.check(self.lib.stbl_rollback(self.m, keep))
            passes += 1
            out += g[:keep]
            if emit:
                emit(out)
        dec_s = time.time() - t0
        h1, m1 = self.misses()
        c = self.counters  # for /metrics
        c["prompt_tokens"] += len(feed)
        c["gen_tokens"] += len(out)
        c["prefill_s"] += pre_s
        c["decode_s"] += dec_s
        self.hits_misses, self.last_tok_s = (h1, m1), (len(out) - 1) / dec_s if dec_s > 0 else 0.0
        sess.pending = [out[-1]] + ([] if out[-1] in self.eos_ids else [self.eos])  # as bench_suite.py: a cut turn ends with EOS
        sess.turns += 1
        return out, {"prefill_tokens": len(feed), "prefill_s": round(pre_s, 3), "gen_tokens": len(out), "decode_s": round(dec_s, 3),
                     "decode_tok_s": round((len(out) - 1) / dec_s, 3) if dec_s > 0 else None, "passes": passes,
                     "misses_per_token": round((m1 - m0) / max(len(out) - 1, 1), 2), "eos": out[-1] in self.eos_ids,
                     "pos": self.pos() + len(sess.pending)}

    # ---- chat
    def enc(self, msgs, think):
        return self.E.encode(msgs, think)

    @staticmethod
    def with_tools(msgs, tools):
        if not tools:
            return msgs, 0
        if msgs and msgs[0].get("role") == "system":
            return [{**msgs[0], "tools": tools}] + msgs[1:], 0
        return [{"role": "system", "content": "", "tools": tools}] + msgs, 1

    def chat(self, req, sid, emit):
        msgs, tools = req["messages"], req.get("tools") or None
        think = req.get("thinking_mode") or "chat"
        cap = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
        M, off = self.with_tools(msgs, tools)
        old = self.sessions.get(sid)
        k = len(old.msgs) if old and old.msgs is not None else -1
        ids, how = None, None
        if (k > 0 and old.think == think and old.tools == tools and old.pending and len(msgs) > k + 1
                and msgs[:k] == old.msgs and msgs[k].get("role") == "assistant"):
            full, head = self.enc(M, think), self.enc(M[:k + 1 + off], think)
            if full.startswith(head):
                sess = self.session(sid, False)
                self.switch_to(sess)
                ids, how = self.tok.encode(full[len(head):], add_special_tokens=False), "resumed"
        if ids is None:
            sess = self.session(sid, True)
            full = self.tok.encode(self.enc(M, think))
            prefix = self.tok.encode(self.enc(M[:1], think)) if M and M[0].get("role") == "system" else None
            ids, pre = self.start(sess, full, prefix)
            how = "fresh" + (f", prefix {pre}" if pre else "")
        self.counters["resumed" if how == "resumed" else "fresh"] += 1
        out, st = self.turn(sess, ids, cap, emit)
        sess.msgs, sess.tools, sess.think = [dict(m) for m in msgs], tools, think
        st["how"] = how
        return out, st

    def parse(self, out, think):
        text = self.tok.decode(out)
        eos = self.E.eos_token
        try:
            msg = self.E.parse(text if out[-1] in self.eos_ids else text + eos, think)
        except Exception:  # noqa: BLE001  (not the model's format: the raw text)
            msg = {"role": "assistant", "content": text[:-len(eos)] if text.endswith(eos) else text, "reasoning_content": "", "tool_calls": []}
        for i, c in enumerate(msg.get("tool_calls") or []):
            c["id"], c["index"] = f"call_{uuid.uuid4().hex[:24]}", i
            if not isinstance(c["function"].get("arguments"), str):
                c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
        return msg

    # ---- cache manifest, prefix snapshots on disk
    def manifest_path(self):
        return os.path.join(self.state_dir, "cache-manifest.json")

    def save_manifest(self):
        n = self.lib.stbl_cache_keys(self.m, None, 0)
        keys = (ctypes.c_uint64 * n)()
        n = self.lib.stbl_cache_keys(self.m, keys, n)
        write_json(self.manifest_path(), {"model": MODEL, "time": time.time(), "keys": list(keys[:n])})
        return n

    def save_prefixes(self):
        d = os.path.join(self.state_dir, "prefixes", self.lib_md5[:12])  # a state belongs to its engine build
        os.makedirs(d, exist_ok=True)
        for key, buf in self.prefixes.items():
            p = os.path.join(d, f"{key}.bin")
            if not os.path.exists(p):
                buf.tofile(p + ".part")
                os.replace(p + ".part", p)

    def load_prefixes(self):
        d = os.path.join(self.state_dir, "prefixes", self.lib_md5[:12])
        if not os.path.isdir(d):
            return
        for f in sorted(os.listdir(d), key=lambda f: os.path.getmtime(os.path.join(d, f))):
            if f.endswith(".bin") and len(self.prefixes) < self.max_prefixes:
                buf = np.fromfile(os.path.join(d, f), np.uint8)
                try:  # longer than ctx, or another state format: the load refuses, the prefix is prefilled again when seen
                    self.load_state(buf)
                    self.prefixes[f[:-4]] = buf
                except RuntimeError as e:
                    log(f"prefix snapshot {f} not used: {e}")
        self.lib.stbl_reset(self.m)

    def warm(self, stop):
        """Reads the manifest's experts into free cache slots, 32 at a time, yielding to requests."""
        try:
            keys = json.load(open(self.manifest_path()))["keys"]
        except (OSError, ValueError, KeyError):
            return
        t0, done, i = time.time(), 0, 0
        while i < len(keys) and not stop.is_set():
            if self.waiting:
                time.sleep(0.05)
                continue
            with self.lock:
                if self.lib.stbl_cache_free_slots(self.m) <= 0:
                    break
                chunk = keys[i:i + 32]
                n = self.lib.stbl_cache_warm(self.m, (ctypes.c_uint64 * len(chunk))(*chunk), len(chunk))
            if n < 0:
                log(f"warm: {self.lib.stbl_error(self.m).decode()}")
                break
            done, i = done + n, i + 32
        self.counters["warmed"] = done
        log(f"warm: read {done} experts of the manifest's {len(keys)} in {time.time() - t0:.1f}s")

    def stats(self):
        h, mi = self.misses()
        return {"model": MODEL, "ctx": self.ctx, "load_s": round(self.load_s, 1), "pos": self.pos(), "current": self.cur.sid if self.cur else None,
                "sessions": len(self.sessions), "prefixes": len(self.prefixes), "stored_mib": round(self.stored_bytes() / 2**20, 1),
                "budget_mib": round(self.budget / 2**20), "expert_hits": h, "expert_misses": mi,
                "free_cache_slots": self.lib.stbl_cache_free_slots(self.m), "rss_gib": round(rss() / GiB, 2),
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in self.counters.items()}}


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".part", path)


ERROR_TYPES = {401: "authentication_error", 503: "unavailable_error"}
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error", 503: "overloaded_error"}


def error(code, msg):
    """An OpenAI-style error body."""
    return {"error": {"message": msg, "type": ERROR_TYPES.get(code, "invalid_request_error" if code < 500 else "server_error"),
                      "code": code}}


def anthropic_error(code, msg):
    return {"type": "error", "error": {"type": ANTHROPIC_ERROR_TYPES.get(code, "api_error"), "message": msg}}


def from_anthropic(req):
    """An Anthropic Messages request as the chat path takes it: (OpenAI-style messages, tools or None). User content blocks
    (text, tool_result) go to the encoding as they are; assistant text / thinking / tool_use blocks become content,
    reasoning_content and tool_calls."""
    def text(c):
        return c if isinstance(c, str) else "".join(b.get("text", "") for b in c or [] if b.get("type") == "text")
    msgs = [{"role": "system", "content": text(req["system"])}] if req.get("system") else []
    for m in req["messages"]:
        c = m.get("content")
        if m.get("role") != "assistant" or isinstance(c, str):
            msgs.append({"role": m.get("role"), "content": c})
            continue
        a = {"role": "assistant", "content": text(c)}
        r = "".join(b.get("thinking", "") for b in c if b.get("type") == "thinking")
        if r:
            a["reasoning_content"] = r
        calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
                 for b in c if b.get("type") == "tool_use"]
        if calls:
            a["tool_calls"] = calls
        msgs.append(a)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}}
             for t in req.get("tools") or [] if "input_schema" in t]
    return msgs, tools or None


def log(msg):
    print(f"serve: {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


class Streamer:
    """Content (and reasoning) deltas of a growing completion, holding back what may still turn into the tool calls block
    (DeepSeek-V4.1: DSML), a special token or an unfinished character."""

    def __init__(self, eng, think):
        self.eng, self.think, self.sent = eng, think, {"reasoning_content": 0, "content": 0}
        E = eng.E
        self.stops = [*E.tool_stops, E.eos_token]

    @staticmethod
    def hold(text, stops):
        cut = min([text.find(s) for s in stops if s in text] or [len(text)])
        text = text[:cut]
        for s in stops:
            for n in range(min(len(s) - 1, len(text)), 0, -1):
                if text.endswith(s[:n]):
                    return text[:-n]
        return text.rstrip("�")

    def deltas(self, out):
        text = self.eng.tok.decode(out)
        parts = {"content": text}
        if self.think == "thinking":
            end = self.eng.E.thinking_end
            r, sep, c = text.partition(end)
            parts = {"reasoning_content": self.hold(r, [end]) if not sep else r, "content": c if sep else ""}
        res = []
        for k, v in parts.items():
            v = self.hold(v, self.stops)
            if len(v) > self.sent[k]:
                res.append((k, v[self.sent[k]:]))
                self.sent[k] = len(v)
        return res


class Handler(BaseHTTPRequestHandler):
    eng: Engine = None  # None while the model loads
    api_key = None

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, obj, ctype="application/json"):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, msg):
        """An error reply in the format of the endpoint's API (Anthropic for /v1/messages, OpenAI otherwise)."""
        anthropic = self.path.split("?")[0].startswith("/v1/messages")
        return self.reply(code, anthropic_error(code, msg) if anthropic else error(code, msg))

    def gate(self):
        """The API key, then the model: False (after the error reply) when the request cannot go on."""
        key = self.api_key
        if key and self.headers.get("Authorization") != f"Bearer {key}" and self.headers.get("x-api-key") != key:
            self.fail(401, "invalid or missing API key")
            return False
        if self.eng is None:
            self.fail(503, "Loading model")
            return False
        return True

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self.fail(503, "Loading model") if self.eng is None else self.reply(200, {"status": "ok", "ok": True})
        if not self.gate():
            return
        if path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "created": int(self.eng.t_start),
                                                                    "owned_by": "stblarge", "max_model_len": self.eng.ctx}]})
        if path == "/metrics":
            return self.reply(200, self.metrics(), "text/plain; version=0.0.4")
        if path == "/v1/stbl/stats":
            with self.eng.lock:
                return self.reply(200, self.eng.stats())
        self.fail(404, "not found")

    def metrics(self):
        """Prometheus text format, from counters kept by the turns (no engine call, so no waiting for the lock)."""
        e, c = self.eng, self.eng.counters
        rows = [("requests_total", "counter", "POST requests taken", c["requests"]),
                ("prompt_tokens_total", "counter", "prompt tokens prefilled (after session and prefix reuse)", c["prompt_tokens"]),
                ("generation_tokens_total", "counter", "tokens generated", c["gen_tokens"]),
                ("prefill_seconds_total", "counter", "seconds spent prefilling", round(c["prefill_s"], 3)),
                ("decode_seconds_total", "counter", "seconds spent decoding", round(c["decode_s"], 3)),
                ("last_decode_tokens_per_second", "gauge", "decode speed of the last request", round(e.last_tok_s, 3)),
                ("expert_cache_hits_total", "counter", "routed experts found in the expert cache", e.hits_misses[0]),
                ("expert_cache_misses_total", "counter", "routed experts read from the SSD", e.hits_misses[1]),
                ("prefix_hits_total", "counter", "new conversations that restored a saved system prompt prefix", c["prefix_hits"]),
                ("sessions_resumed_total", "counter", "requests that continued a saved conversation", c["resumed"]),
                ("requests_waiting", "gauge", "requests waiting for the engine", e.waiting),
                ("sessions", "gauge", "conversations kept in host memory", len(e.sessions)),
                ("load_seconds", "gauge", "model load time", round(e.load_s, 1)),
                ("resident_memory_bytes", "gauge", "resident memory of the server", rss())]
        return "".join(f"# HELP stblarge_{n} {h}\n# TYPE stblarge_{n} {t}\nstblarge_{n}{{model=\"{MODEL}\"}} {v}\n"
                       for n, t, h, v in rows)

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self.fail(400, "bad JSON")
        if not self.gate():
            return
        eng, path = self.eng, self.path.split("?")[0]
        sid = str(req.get("conversation_id") or self.headers.get("X-Conversation-Id") or f"conv-{uuid.uuid4().hex[:16]}")
        if path in ("/tokenize", "/detokenize", "/v1/messages/count_tokens"):
            with eng.lock:  # the tokenizer is not shared across threads
                return self.tokenize(req, path)
        if path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/stbl/turn", "/v1/stbl/drop"):
            return self.fail(404, "not found")
        if path in ("/v1/chat/completions", "/v1/messages") and not isinstance(req.get("messages"), list):
            return self.fail(400, "messages required")
        if path == "/v1/completions" and not isinstance(req.get("prompt"), str):
            return self.fail(400, "prompt (one string) required")
        if int(req.get("n") or 1) != 1:
            return self.fail(400, "n must be 1: decoding is greedy, so every choice would be the same")
        stream = bool(req.get("stream")) and path in ("/v1/chat/completions", "/v1/completions", "/v1/messages")
        eng.waiting += 1
        with eng.lock:
            eng.waiting -= 1
            eng.counters["requests"] += 1
            try:
                if path == "/v1/stbl/drop":
                    s = eng.sessions.pop(sid, None)
                    if s is eng.cur:
                        eng.cur = None
                    return self.reply(200, {"dropped": s is not None})
                if path == "/v1/stbl/turn":
                    sess = eng.session(sid, bool(req.get("new")))
                    eng.switch_to(sess)
                    out, st = eng.turn(sess, [int(x) for x in req["ids"]], int(req.get("max_tokens") or 512))
                    log(f"{sid} turn {sess.turns}: {json.dumps(st)}")
                    return self.reply(200, {"conversation_id": sid, "ids": out, "stats": st})
                if path == "/v1/completions":
                    return self.completion(req, sid, stream)
                if path == "/v1/messages":
                    return self.messages(req, sid, stream)
                return self.chat(req, sid, stream)
            except Exception as e:  # noqa: BLE001
                s = eng.sessions.pop(sid, None)  # its engine state may be half way: start it over next time
                if s is eng.cur:
                    eng.cur = None
                log(f"{sid} error: {e!r}")
                code = 400 if isinstance(e, ValueError) else 500
                try:
                    if stream and self.headers_sent:
                        if path == "/v1/messages":
                            self.event("error", anthropic_error(500, str(e)))
                        else:
                            self.wfile.write(f"data: {json.dumps(error(500, str(e)))}\n\n".encode())
                    else:
                        self.fail(code, str(e))
                except OSError:
                    pass

    def tokenize(self, req, path):
        """/tokenize: llama.cpp's {"content", "add_special" (default false)} or vLLM's {"prompt", "add_special_tokens"
        (default true)} or {"messages", "tools"} (encoded as the chat path does); /detokenize: {"tokens"};
        /v1/messages/count_tokens: an Anthropic request -> {"input_tokens"}."""
        e, tok = self.eng, self.eng.tok
        if path == "/detokenize":
            if not isinstance(req.get("tokens"), list):
                return self.fail(400, "tokens (a list of token ids) required")
            text = tok.decode([int(t) for t in req["tokens"]])
            return self.reply(200, {"content": text, "prompt": text})
        if path == "/v1/messages/count_tokens" or isinstance(req.get("messages"), list):
            msgs, tools = from_anthropic(req) if path == "/v1/messages/count_tokens" else (req["messages"], req.get("tools") or None)
            think = "thinking" if (req.get("thinking") or {}).get("type") == "enabled" else req.get("thinking_mode") or "chat"
            ids = tok.encode(e.enc(e.with_tools(msgs, tools)[0], think))
            if path == "/v1/messages/count_tokens":
                return self.reply(200, {"input_tokens": len(ids)})
        else:
            text = req.get("content", req.get("prompt"))
            if not isinstance(text, str):
                return self.fail(400, "content (or prompt, or messages) required")
            special = req.get("add_special", req.get("add_special_tokens", "content" not in req))
            ids = tok.encode(text, add_special_tokens=bool(special))
        return self.reply(200, {"tokens": ids, "count": len(ids), "max_model_len": e.ctx})

    headers_sent = False

    def start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.headers_sent, self.dead = True, False

    def sse(self, obj):
        if self.dead:
            return
        try:
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()
        except OSError:  # the client left: the turn still finishes so the session stays consistent
            self.dead = True

    def event(self, name, obj):
        """An Anthropic stream event."""
        if self.dead:
            return
        try:
            self.wfile.write(f"event: {name}\ndata: ".encode() + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()
        except OSError:
            self.dead = True

    def done(self, base, usage, req):
        """End of an OpenAI stream: the usage chunk when asked for, then [DONE]."""
        if (req.get("stream_options") or {}).get("include_usage"):
            self.sse({**base, "choices": [], "usage": usage})
        if not self.dead:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    def chat(self, req, sid, stream):
        eng, think = self.eng, req.get("thinking_mode") or "chat"
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL, "conversation_id": sid}
        emit = None
        if stream:
            self.start_stream()
            self.sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            sm = Streamer(eng, think)

            def emit(out):
                for k, v in sm.deltas(out):
                    self.sse({**base, "choices": [{"index": 0, "delta": {k: v}, "finish_reason": None}]})
        out, st = eng.chat(req, sid, emit)
        msg = eng.parse(out, think)
        finish = "tool_calls" if msg.get("tool_calls") else ("stop" if st["eos"] else "length")
        usage = {"prompt_tokens": st["prefill_tokens"], "completion_tokens": len(out), "total_tokens": st["prefill_tokens"] + len(out)}
        log(f"{sid} {st['how']}: {json.dumps(st)}")
        extra = {"stbl": {**st, **({"ids": out} if req.get("stbl_ids") else {})}}
        if not stream:
            m = {"role": "assistant", "content": msg.get("content") or (None if msg.get("tool_calls") else "")}
            if msg.get("reasoning_content"):
                m["reasoning_content"] = msg["reasoning_content"]
            if msg.get("tool_calls"):
                m["tool_calls"] = msg["tool_calls"]
            return self.reply(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL, "conversation_id": sid,
                                    "choices": [{"index": 0, "message": m, "finish_reason": finish}], "usage": usage, **extra})
        for k, v in sm.deltas(out + ([] if out[-1] in eng.eos_ids else [eng.eos])):  # what was held back, now final
            self.sse({**base, "choices": [{"index": 0, "delta": {k: v}, "finish_reason": None}]})
        if msg.get("tool_calls"):
            self.sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": msg["tool_calls"]}, "finish_reason": None}]})
        self.sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], **extra})
        self.done(base, usage, req)

    def completion(self, req, sid, stream):
        """POST /v1/completions: the prompt text as is, in a new sequence, greedy like chat."""
        eng = self.eng
        cid, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        base = {"id": cid, "object": "text_completion", "created": created, "model": MODEL}
        sent, emit = [0], None

        def text(out):
            return eng.tok.decode(out[:-1] if out and out[-1] in eng.eos_ids else out)
        if stream:
            self.start_stream()

            def emit(out, final=False):
                t = text(out) if final else text(out).rstrip("�")  # an unfinished character waits
                if len(t) > sent[0]:
                    self.sse({**base, "choices": [{"index": 0, "text": t[sent[0]:], "logprobs": None, "finish_reason": None}]})
                    sent[0] = len(t)
        sess = eng.session(sid, True)
        ids, _ = eng.start(sess, eng.tok.encode(req["prompt"]), None)
        out, st = eng.turn(sess, ids, int(req.get("max_tokens") or 4096), emit)
        finish = "stop" if st["eos"] else "length"
        usage = {"prompt_tokens": st["prefill_tokens"], "completion_tokens": len(out), "total_tokens": st["prefill_tokens"] + len(out)}
        log(f"{sid} completion: {json.dumps(st)}")
        if not stream:
            return self.reply(200, {**base, "choices": [{"index": 0, "text": text(out), "logprobs": None, "finish_reason": finish}],
                                    "usage": usage, "stbl": st})
        emit(out, final=True)
        self.sse({**base, "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish}], "stbl": st})
        self.done(base, usage, req)

    def messages(self, req, sid, stream):
        """POST /v1/messages (Anthropic Messages API) on the chat path; tool calls come back as tool_use blocks."""
        eng = self.eng
        think = "thinking" if (req.get("thinking") or {}).get("type") == "enabled" else "chat"
        msgs, tools = from_anthropic(req)
        mid = f"msg_{uuid.uuid4().hex[:24]}"
        head = {"id": mid, "type": "message", "role": "assistant", "model": MODEL}
        emit, cur = None, [None, -1]  # the open content block: type, index
        kinds = {"reasoning_content": ("thinking", "thinking_delta", "thinking"), "content": ("text", "text_delta", "text")}

        def close():
            if cur[0] is not None:
                self.event("content_block_stop", {"type": "content_block_stop", "index": cur[1]})
                cur[0] = None
        if stream:
            self.start_stream()
            self.event("message_start", {"type": "message_start", "message": {**head, "content": [], "stop_reason": None,
                                                                             "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
            sm = Streamer(eng, think)

            def emit(out):
                for k, v in sm.deltas(out):
                    block, delta, field = kinds[k]
                    if cur[0] != block:
                        close()
                        cur[0], cur[1] = block, cur[1] + 1
                        self.event("content_block_start", {"type": "content_block_start", "index": cur[1],
                                                           "content_block": {"type": block, field: ""}})
                    self.event("content_block_delta", {"type": "content_block_delta", "index": cur[1], "delta": {"type": delta, field: v}})
        out, st = eng.chat({"messages": msgs, "tools": tools, "max_tokens": req.get("max_tokens"), "thinking_mode": think}, sid, emit)
        msg = eng.parse(out, think)
        log(f"{sid} messages {st['how']}: {json.dumps(st)}")
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except ValueError:
                args = {"arguments": c["function"]["arguments"]}
            calls.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
        stop = "tool_use" if calls else ("end_turn" if st["eos"] else "max_tokens")
        usage = {"input_tokens": st["prefill_tokens"], "output_tokens": len(out)}
        if not stream:
            content = ([{"type": "thinking", "thinking": msg["reasoning_content"], "signature": ""}] if msg.get("reasoning_content") else []) + \
                      ([{"type": "text", "text": msg["content"]}] if msg.get("content") else []) + calls
            return self.reply(200, {**head, "content": content, "stop_reason": stop, "stop_sequence": None, "usage": usage, "stbl": st})
        emit(out + ([] if out[-1] in eng.eos_ids else [eng.eos]))  # what was held back, now final
        close()
        for c in calls:
            cur[1] += 1
            self.event("content_block_start", {"type": "content_block_start", "index": cur[1],
                                               "content_block": {"type": "tool_use", "id": c["id"], "name": c["name"], "input": {}}})
            self.event("content_block_delta", {"type": "content_block_delta", "index": cur[1],
                                               "delta": {"type": "input_json_delta", "partial_json": json.dumps(c["input"], ensure_ascii=False)}})
            self.event("content_block_stop", {"type": "content_block_stop", "index": cur[1]})
        self.event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage, "stbl": st})
        self.event("message_stop", {"type": "message_stop"})


def main():
    global CKPT, MODEL
    ap = argparse.ArgumentParser()
    mem = ap.add_mutually_exclusive_group()
    mem.add_argument("--reserve", type=reserve_arg, metavar="GIB", help="GiB of memory left to other programs beyond the engine's "
                     "own headroom (default: --mode agent's, 15 GiB free in all)")
    mem.add_argument("--mode", choices=["turbo", "agent"], help="older form of --reserve: turbo = 0, agent = 11 less 4 KiB per position of ctx")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: all interfaces)")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--headroom", type=float,
                    help="GiB of memory left free when sizing the expert cache, in place of the engine's own headroom (--reserve adds to it)")
    ap.add_argument("--cache-max-gib", type=float, help="upper bound of the expert cache")
    ap.add_argument("--session-budget-gib", type=float, default=2.0, help="host memory for saved sessions and prefix snapshots")
    ap.add_argument("--max-prefixes", type=int, default=8)
    ap.add_argument("--prefix-min", type=int, default=64, help="shortest system prompt prefix (tokens) worth a snapshot")
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.cache/stblarge"))
    ap.add_argument("--no-warm", action="store_true", help="do not read the expert cache manifest back at start")
    ap.add_argument("--lib", default=os.path.join(HERE, "libstbl.so"))
    ap.add_argument("--model", default=CKPT, help=f"official checkpoint directory (default: STBL_OFFICIAL or {CKPT})")
    ap.add_argument("--served-model-name", help="model id in /v1/models and responses (default: the directory name)")
    ap.add_argument("--api-key", help="require this key (Authorization: Bearer KEY, or x-api-key) on every endpoint but /health")
    a = ap.parse_args()
    CKPT = use_model(a.model)
    MODEL = a.served_model_name or os.path.basename(CKPT.rstrip("/"))
    if a.headroom is not None:
        os.environ["STBL_CACHE_HEADROOM_GIB"] = str(a.headroom)
    if a.cache_max_gib is not None:
        os.environ["STBL_CACHE_MAX_GIB"] = str(a.cache_max_gib)
    reserve = apply_reserve(a.reserve, a.mode, a.ctx, "agent")
    os.environ.setdefault("STBL_CACHE_RESERVE_GIB", str(a.session_budget_gib))  # the saved sessions live in host memory
    Handler.api_key = a.api_key
    try:  # before the load: a port in use costs no memory
        httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"stblarge serve: cannot listen on {a.host}:{a.port}: " + (
            "the port is in use (by another server, perhaps another stblarge serve); pick another with --port N"
            if e.errno == errno.EADDRINUSE else (e.strerror or str(e))))
    httpd.daemon_threads = True
    stop = threading.Event()

    def on_signal(signum, frame):
        if not stop.is_set():
            stop.set()
            threading.Thread(target=httpd.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def load():  # requests get 503 until Handler.eng is set
        try:
            eng = Engine(a)
        except BaseException as e:  # noqa: BLE001  (stbl_open failing exits with its reason)
            log(f"load failed: {e}")
            os._exit(1)
        eng.t_start = time.time()
        Handler.eng = eng
        if not a.no_warm:
            threading.Thread(target=eng.warm, args=(stop,), daemon=True).start()
        log(f"listening on {a.host}:{a.port}, reserve {reserve:.17g} GiB")
    threading.Thread(target=load, daemon=True).start()
    log(f"port {a.host}:{a.port} open, loading the model (503 until it is ready)")
    httpd.serve_forever()
    eng = Handler.eng
    if eng is None:
        log("exit before the model was loaded")
        os._exit(0)
    with eng.lock:  # the request in progress finishes first
        n = eng.save_manifest()
        eng.save_prefixes()
        log(f"exit: cache manifest {n} experts, {len(eng.prefixes)} prefix snapshots in {a.state_dir}")
        eng.lib.stbl_close(eng.m)
        os._exit(0)  # still holding the lock: no waiting request reaches the closed engine


if __name__ == "__main__":
    main()
