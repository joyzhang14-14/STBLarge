"""The layer-wise prefill against the forwards of 8 and against the golden run, through the C interface.

    python tests/mac/prefill/prefill_check.py run   --sample chat [--steps 8] OUT.npz    (one process: one mode)
    python tests/mac/prefill/prefill_check.py run   --tokens 1024 OUT.npz                (random prompt: speed)
    python tests/mac/prefill/prefill_check.py compare A.npz B.npz [--sample chat]

`run` opens the engine (STBL_MAC_PREFILL=0 in the environment: forwards of 8; otherwise the layer-wise pass), calls
stbl_prefill on the prompt, and records the last position's logits, the prefill time and tok/s, then feeds --steps tokens
(the golden ones with --sample: teacher forcing) one by one and records their logits. `compare` prints the max |d logit|
between two runs and against the golden logits, and whether the argmaxes agree."""

import argparse
import ctypes
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def run(a):
    os.environ.setdefault("STBL_DSPARK", "0")
    lib = ctypes.CDLL(a.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_vocab.argtypes = [V]
    lib.stbl_prefill.argtypes = [V, V, I, V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_pos.argtypes = [V]
    lib.stbl_close.argtypes = [V]
    lib.stbl_reset.argtypes = [V]
    if a.sample:
        z = np.load(os.path.join(a.golden, a.sample, "run.npz"))
        prompt, ids = z["prompt_ids"].tolist(), z["ids"].tolist()
    else:
        rng = np.random.default_rng(a.seed)
        prompt, ids = rng.integers(1000, 100000, a.tokens).tolist(), []
    err = ctypes.create_string_buffer(1024)
    t0 = time.time()
    m = lib.stbl_open(a.model.encode(), a.ctx, 0, err, 1024)
    if not m:
        sys.exit(f"open: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)
    for w in range(a.warm):  # an earlier prompt of the same length (the expert cache as a session would have it)
        rng = np.random.default_rng(1000 + w)
        wp = rng.integers(1000, 100000, len(prompt)).tolist()
        lg = np.empty(vocab, np.float32)
        lib.stbl_prefill(m, (ctypes.c_int * len(wp))(*wp), len(wp), lg.ctypes.data)
        lib.stbl_reset(m)
    lg = np.empty(vocab, np.float32)
    t = time.time()
    tok = lib.stbl_prefill(m, (ctypes.c_int * len(prompt))(*prompt), len(prompt), lg.ctypes.data)
    dt = time.time() - t
    if tok < 0:
        sys.exit(f"prefill: {lib.stbl_error(m).decode()}")
    print(f"prefill {len(prompt)} tokens in {dt:.2f} s: {len(prompt) / dt:.1f} tok/s; greedy {tok}; pos {lib.stbl_pos(m)}", flush=True)
    steps = []
    feed = ids if ids else [tok]
    for s in range(min(a.steps, len(feed))):
        buf = np.empty((1, vocab), np.float32)
        nx = (ctypes.c_int * 1)()
        x = feed[s] if ids else (tok if s == 0 else int(nx_prev))
        if lib.stbl_step_n(m, (ctypes.c_int * 1)(x), 1, buf.ctypes.data, nx) < 0:
            sys.exit(f"step: {lib.stbl_error(m).decode()}")
        nx_prev = nx[0]
        steps.append(buf[0])
    lib.stbl_close(m)
    np.savez(a.out, last=lg, steps=np.array(steps), tok=tok, seconds=dt, n=len(prompt))


def compare(a):
    A, B = np.load(a.a), np.load(a.b)
    d = np.abs(A["last"] - B["last"])
    print(f"last prompt position: argmax {int(np.argmax(A['last']))} vs {int(np.argmax(B['last']))}, max |d| {d.max():.4f}, "
          f"spread {A['last'].max() - A['last'].min():.2f}")
    for i, (x, y) in enumerate(zip(A["steps"], B["steps"])):
        print(f"step {i}: argmax {int(np.argmax(x))} vs {int(np.argmax(y))}, max |d| {np.abs(x - y).max():.4f}")
    if a.sample:
        z = np.load(os.path.join(a.golden, a.sample, "run.npz"))
        g = z["prompt_logits"][-1]
        for name, R in (("A", A), ("B", B)):
            print(f"{name} vs golden, last prompt position: max |d| {np.abs(R['last'] - g).max():.4f}, argmax "
                  f"{int(np.argmax(R['last']))} vs golden {int(np.argmax(g))}")
            gl = z["logits"]
            for s, x in enumerate(R["steps"][:len(gl) - 1]):
                print(f"  {name} step {s + 1}: max |d| {np.abs(x - gl[s + 1]).max():.4f}, argmax {int(np.argmax(x))} vs golden "
                      f"{int(np.argmax(gl[s + 1]))}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--sample")
    r.add_argument("--tokens", type=int, default=1024)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--steps", type=int, default=8)
    r.add_argument("--warm", type=int, default=0)
    r.add_argument("--ctx", type=int, default=20480)
    r.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
    r.add_argument("--golden", default=os.path.expanduser("~/mk-ref/dsv41-1214"))
    r.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--sample")
    c.add_argument("--golden", default=os.path.expanduser("~/mk-ref/dsv41-1214"))
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
