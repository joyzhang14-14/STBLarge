"""A shared tier for saved engine states (prefix snapshots) in Kvrocks / Redis, behind the local SSD.

serve.py keeps prefix snapshots in host memory and on the local disk (--state-dir). With --kv-shared HOST:PORT it also pushes each
new snapshot to a Kvrocks (or any RESP server) that other servers of the same model and engine build can reach, and on a local
miss it looks there before it prefills. vLLM's LMCache blocks in the same Kvrocks are another KV layout: they are not read, and
only keys under "stbl-mac@" are ever written or read here.

Keys (namespace: --kv-namespace, see namespace()):
    stbl-mac@<namespace>@prefix@<hash>@meta     JSON {"sha256", "bytes", "parts", "tokens"}; written last, so it marks a whole state
    stbl-mac@<namespace>@prefix@<hash>@p<i>     the state's bytes, in parts of at most PART bytes
<hash> is the sha256 of the prefix's token ids. Field 3 of key.split("@") is that hash, so a size-bounded trim of the store (one that deletes
whole groups of keys by that field when the store is over its size limit) removes a state's parts and meta together. Every key
is written with an expiry of TTL seconds (7 days, as the trim gives keys without one).

The tier never holds a request up for long: a lookup (meta and parts) has `deadline` seconds in all, after which the prefix is
prefilled as without it; while the server cannot be reached, lookups return at once and a reconnect is tried with backoff (1 s
doubling to 60 s), with one log line when it goes down and one when it is back. Pushes go through a bounded queue to a background
thread; when the queue is full the push is dropped (logged once per 60 s), never waited for.
"""
import hashlib
import json
import os
import queue
import socket
import threading
import time

PREFIX = "stbl-mac"
PART = 64 << 20               # bytes per value
TTL = 7 * 86400               # seconds
DEFAULT_PASS = os.path.expanduser("~/.config/lmcache-shared/kvrocks.pass")
CHUNK = 8 << 20               # socket reads, deadline checked between them


class Timeout(Exception):
    pass


class Resp:
    """A minimal RESP2 client over one socket. Every call has a deadline (time.monotonic() seconds)."""

    def __init__(self, host, port, password, deadline):
        self.s = socket.create_connection((host, port), timeout=max(0.05, deadline - time.monotonic()))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = bytearray()
        if password:
            r = self.call([b"AUTH", password.encode()], deadline)
            if r != "OK":
                raise RuntimeError(f"AUTH: {r}")

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass

    def _recv(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise Timeout()
        self.s.settimeout(left)
        try:
            d = self.s.recv(CHUNK)
        except socket.timeout:
            raise Timeout() from None
        if not d:
            raise ConnectionError("closed by the server")
        self.buf += d

    def _line(self, deadline):
        while True:
            i = self.buf.find(b"\r\n")
            if i >= 0:
                line = bytes(self.buf[:i])
                del self.buf[:i + 2]
                return line
            self._recv(deadline)

    def _bulk(self, n, deadline):
        out = bytearray(n + 2)
        mv, got = memoryview(out), min(len(self.buf), n + 2)
        mv[:got] = self.buf[:got]
        del self.buf[:got]
        while got < n + 2:
            left = deadline - time.monotonic()
            if left <= 0:
                raise Timeout()
            self.s.settimeout(left)
            try:
                k = self.s.recv_into(mv[got:], min(CHUNK, n + 2 - got))
            except socket.timeout:
                raise Timeout() from None
            if not k:
                raise ConnectionError("closed by the server")
            got += k
        mv.release()
        del out[n:]
        return out

    def _read(self, deadline):
        line = self._line(deadline)
        t, rest = line[:1], line[1:]
        if t == b"+":
            return rest.decode()
        if t == b"-":
            raise RuntimeError(rest.decode())
        if t == b":":
            return int(rest)
        if t == b"$":
            n = int(rest)
            return None if n < 0 else self._bulk(n, deadline)
        if t == b"*":
            n = int(rest)
            return None if n < 0 else [self._read(deadline) for _ in range(n)]
        raise RuntimeError(f"bad reply {line[:40]!r}")

    @staticmethod
    def _enc(args):
        out = [b"*%d\r\n" % len(args)]
        for a in args:
            a = a if isinstance(a, (bytes, bytearray, memoryview)) else str(a).encode()
            out += [b"$%d\r\n" % memoryview(a).nbytes, a, b"\r\n"]
        return out

    def pipeline(self, cmds, deadline):
        self.s.settimeout(max(0.05, deadline - time.monotonic()))
        try:
            for c in cmds:
                for piece in self._enc(c):
                    self.s.sendall(piece)
        except socket.timeout:
            raise Timeout() from None
        return [self._read(deadline) for _ in cmds]

    def call(self, args, deadline):
        return self.pipeline([args], deadline)[0]


def weights_sample(ckpt):
    """A digest of the checkpoint's content that does not depend on where it is or when it was written: each .json file whole, each
    .safetensors header, and the first 256 bytes of every tensor but the routed experts' (about 30,000 small reads for
    DeepSeek-V4.1-Flash: a second or two). An edit that changes a fair share of a tensor's bytes changes it: the Uncensored-OU edit
    of DeepSeek-V4.1-Flash-1214 changes 27-32% of the bytes of each of its 62 tensors, so its checkpoint and the base one, whose
    headers are the same, get different digests. serve.py's own fingerprint (sizes and times when no Hugging Face hash) does not
    travel between Macs."""
    h = hashlib.sha256()
    for f in sorted(os.listdir(ckpt)):
        p = os.path.join(ckpt, f)
        if f.endswith(".json"):
            h.update(f.encode() + b"\0" + open(p, "rb").read())
        elif f.endswith(".safetensors"):
            with open(p, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                raw = fh.read(n)
                h.update(f.encode() + b"\0" + raw)
                for name, t in sorted(json.loads(raw).items()):
                    if name == "__metadata__" or ".ffn.experts." in name:
                        continue
                    a, b = t["data_offsets"]
                    fh.seek(8 + n + a)
                    h.update(fh.read(min(256, b - a)))
    return h.hexdigest()


def build_id(lib):
    """What the engine library was built from, the same on any Mac and in any directory: a hash of the Mac engine's sources
    (<lib's dir>/mac but its build/ directories: .mm .cpp .h .metal and make files) and the compiler's version. The library's own md5 does not do: the
    build embeds its source paths. A library older than one of those sources (not rebuilt since an edit) gets its own md5
    instead, so it never shares states with the builds of the edited sources."""
    import subprocess
    lib = os.path.abspath(lib)
    src, h, newest = os.path.join(os.path.dirname(lib), "mac"), hashlib.sha256(), 0.0
    if not os.path.isdir(src):
        return hashlib.md5(open(lib, "rb").read()).hexdigest()
    paths = []
    for d, dirs, files in os.walk(src):
        dirs[:] = [x for x in dirs if x != "build"]  # (test binaries and their objects)
        paths += [os.path.join(d, f) for f in files if f.endswith((".mm", ".cpp", ".h", ".metal", ".mk")) or f == "Makefile"]
    for p in sorted(paths, key=lambda p: os.path.relpath(p, src)):
        newest = max(newest, os.path.getmtime(p))
        h.update(os.path.relpath(p, src).encode() + b"\0" + open(p, "rb").read())
    if newest > os.path.getmtime(lib):
        return hashlib.md5(open(lib, "rb").read()).hexdigest()
    try:
        h.update(subprocess.run(["clang++", "--version"], capture_output=True, timeout=10).stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return h.hexdigest()


# Engine switches that change where the experts are read from or what is logged, not a state's bytes: left out of the namespace
# (a path differs between Macs).
NOT_SHARED = ("STBL_MAC_EXPERTS_DIR", "STBL_MAC_EXPERTS_PACK", "STBL_MAC_EXPERTS_VERIFY", "STBL_MAC_GUESS_LOG", "STBL_MAC_GUESS_STATS",
              "STBL_KV_SHARED")


def namespace(name, build, switches, wsample):
    """<name>-<12 hex>: the served model's name (made safe: no '@') and a hash of the engine build, the engine switches a state
    depends on and the weights sample: a state is only found by a server that could load it and would compute the same one."""
    safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in name)[:64]
    tag = hashlib.sha256(json.dumps([build, {k: v for k, v in switches.items() if k not in NOT_SHARED}, wsample], sort_keys=True).encode()).hexdigest()[:12]
    return f"{safe}-{tag}"


def prefix_hash(ids_bytes):
    return hashlib.sha256(ids_bytes).hexdigest()[:32]


class Shared:
    """The shared tier. get() for the request path (bounded by deadline), push() to queue a state (never blocks)."""

    def __init__(self, addr, ns, password_file=DEFAULT_PASS, deadline=3.0, queue_items=4, queue_bytes=4 << 30, log=print):
        host, _, port = addr.rpartition(":")
        self.host, self.port, self.ns, self.deadline, self.log = host or "127.0.0.1", int(port), ns, deadline, log
        try:
            self.password = open(password_file).read().strip() if password_file else ""
        except OSError as e:
            self.password = ""
            log(f"kv-shared: no password ({password_file}: {e.strerror}); connecting without AUTH")
        self.lock = threading.Lock()          # the request path's connection
        self.conn = None
        self.down_until, self.backoff, self.down_logged = 0.0, 1.0, False
        self.q, self.qmax, self.qbytes, self.qbytes_max = queue.Queue(), queue_items, 0, queue_bytes
        self.qlock, self.drop_logged = threading.Lock(), 0.0
        self.c = {"kv_shared_hits": 0, "kv_shared_misses": 0, "kv_shared_errors": 0, "kv_shared_timeouts": 0,
                  "kv_shared_bad_sha": 0, "kv_shared_pushed": 0, "kv_shared_push_skipped": 0, "kv_shared_push_dropped": 0,
                  "kv_shared_push_errors": 0, "kv_shared_fetch_bytes": 0, "kv_shared_fetch_s": 0.0, "kv_shared_push_bytes": 0}
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, name="kv-shared push", daemon=True)
        self.worker.start()

    def key(self, h, part):
        return f"{PREFIX}@{self.ns}@prefix@{h}@{part}"

    # ---- connection state (outages logged once)
    def _down(self, why):
        why = str(why) or type(why).__name__
        now = time.monotonic()
        self.down_until = now + self.backoff
        self.backoff = min(60.0, self.backoff * 2)
        if not self.down_logged:
            self.log(f"kv-shared: {self.host}:{self.port} not usable ({why}); local SSD only, retrying with backoff")
            self.down_logged = True

    def _up(self):
        if self.down_logged:
            self.log(f"kv-shared: {self.host}:{self.port} back")
        self.down_logged, self.backoff = False, 1.0

    def _connect(self, deadline):
        return Resp(self.host, self.port, self.password, deadline)

    # ---- request path
    def get(self, h):
        """The state saved under hash h (a numpy uint8 array is made by the caller from the bytearray), or None: not there, the
        server down or slow (deadline), or bytes that do not match the meta's sha256."""
        if time.monotonic() < self.down_until:
            self.c["kv_shared_misses"] += 1
            return None
        t0 = time.monotonic()
        deadline = t0 + self.deadline
        with self.lock:
            try:
                if self.conn is None:
                    self.conn = self._connect(deadline)
                meta = self.conn.call([b"GET", self.key(h, "meta")], deadline)
                if meta is None:
                    self.c["kv_shared_misses"] += 1
                    self._up()
                    return None
                meta = json.loads(bytes(meta))
                parts = self.conn.pipeline([[b"GET", self.key(h, f"p{i}")] for i in range(meta["parts"])], deadline)
                self._up()
            except Timeout:
                self.c["kv_shared_timeouts"] += 1
                self.log(f"kv-shared: lookup of {h} past its {self.deadline:.1f}s deadline; prefilled instead")
                self._drop_conn()
                return None
            except Exception as e:  # noqa: BLE001 (any failure of the tier: prefilled as without it)
                self.c["kv_shared_errors"] += 1
                self._drop_conn()
                self._down(e)
                return None
        if any(p is None for p in parts):  # expired or trimmed between the meta and the parts
            self.c["kv_shared_misses"] += 1
            return None
        data = parts[0] if len(parts) == 1 else b"".join(parts)
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            self.c["kv_shared_bad_sha"] += 1
            self.log(f"kv-shared: state {h} does not match its sha256; prefilled instead")
            return None
        self.c["kv_shared_hits"] += 1
        self.c["kv_shared_fetch_bytes"] += len(data)
        self.c["kv_shared_fetch_s"] += time.monotonic() - t0
        return data

    def _drop_conn(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    # ---- pushes
    def push(self, h, buf, tokens):
        """Queues buf (kept as is: the caller must not change it) for the background thread; False when dropped (queue full)."""
        n = memoryview(buf).nbytes
        with self.qlock:
            if self.q.qsize() >= self.qmax or self.qbytes + n > self.qbytes_max:
                self.c["kv_shared_push_dropped"] += 1
                if time.monotonic() - self.drop_logged > 60:
                    self.log(f"kv-shared: push queue full ({self.q.qsize()} states); state {h} not pushed")
                    self.drop_logged = time.monotonic()
                return False
            self.qbytes += n
            self.q.put((h, buf, tokens, n))
        return True

    def _run(self):
        conn = None
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            h, buf, tokens, n = item
            try:
                if time.monotonic() < self.down_until:
                    self.c["kv_shared_push_errors"] += 1
                    continue
                deadline = time.monotonic() + 30 + n / 50e6  # (at least 50 MB/s)
                if conn is None:
                    conn = self._connect(deadline)
                if conn.call([b"EXISTS", self.key(h, "meta")], deadline):
                    self.c["kv_shared_push_skipped"] += 1
                    continue
                mv = memoryview(buf).cast("B")
                parts = [mv[i:i + PART] for i in range(0, n, PART)] or [mv[:0]]
                for i, p in enumerate(parts):
                    r = conn.call([b"SET", self.key(h, f"p{i}"), p, b"EX", str(TTL).encode()], deadline)
                    if r != "OK":
                        raise RuntimeError(f"SET: {r}")
                meta = json.dumps({"sha256": hashlib.sha256(mv).hexdigest(), "bytes": n, "parts": len(parts), "tokens": tokens})
                if conn.call([b"SET", self.key(h, "meta"), meta.encode(), b"EX", str(TTL).encode()], deadline) != "OK":
                    raise RuntimeError("SET meta")
                self.c["kv_shared_pushed"] += 1
                self.c["kv_shared_push_bytes"] += n
                self._up()
            except Exception as e:  # noqa: BLE001
                self.c["kv_shared_push_errors"] += 1
                if conn is not None:
                    conn.close()
                conn = None
                self._down(e)
            finally:
                with self.qlock:
                    self.qbytes -= n
                self.q.task_done()

    def flush(self, timeout):
        """Waits (at most timeout seconds) for the queued pushes; True when none is left."""
        t = time.monotonic() + timeout
        while time.monotonic() < t:
            if self.q.unfinished_tasks == 0:
                return True
            time.sleep(0.05)
        return self.q.unfinished_tasks == 0

    def ping(self):
        """'ok' or why not (the start-up line)."""
        try:
            c = self._connect(time.monotonic() + self.deadline)
            r = c.call([b"PING"], time.monotonic() + self.deadline)
            c.close()
            self._up()
            return "ok" if r == "PONG" else str(r)
        except (OSError, RuntimeError, Timeout) as e:
            self._down(e)
            return str(e) or type(e).__name__
