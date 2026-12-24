"""The Mac engine against the official implementation's golden run (the ref module's ~/mk-ref/dsv41-1214/<sample>/run.npz):
the prompt fed in forwards of 8 positions, then the golden generated tokens fed one by one (teacher forcing, so that one
differing pick does not change every later position), every position's logits compared with the golden ones.

    python tests/mac/engine/golden.py [--sample chat] [--steps 16] [--ctx 4096] [--model DIR]

Memory: the expert cache is held small (STBL_CACHE_MAX_GIB, default 4 here) and the drafter off, so the process stays
near the resident weights (about 12 GB). Prints per position: the golden token, the engine's argmax, the max |diff| of the
logits, that over the golden row's spread (max - min), and the golden top-1 / top-2 margin; then the first position
whose argmax differs."""

import argparse
import ctypes
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="chat")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=8, help="prompt positions per forward (1 .. 8)")
    ap.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--golden", default=os.path.expanduser("~/mk-ref/dsv41-1214"))
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    a = ap.parse_args()
    os.environ.setdefault("STBL_CACHE_MAX_GIB", "4")
    os.environ.setdefault("STBL_DSPARK", "0")
    z = np.load(os.path.join(a.golden, a.sample, "run.npz"))
    prompt, ids, glog, plog = z["prompt_ids"].tolist(), z["ids"].tolist(), z["logits"], z["prompt_logits"]
    steps = min(a.steps, len(ids))

    lib = ctypes.CDLL(a.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_vocab.argtypes = [V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_close.argtypes = [V]
    err = ctypes.create_string_buffer(1024)
    t0 = time.time()
    m = lib.stbl_open(a.model.encode(), a.ctx, 0, err, 1024)
    if not m:
        sys.exit(f"open: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)

    rows = []  # (label, golden token, golden row, engine row)

    def step_n(toks):
        buf = np.empty((len(toks), vocab), np.float32)
        nx = (ctypes.c_int * len(toks))()
        t = time.time()
        if lib.stbl_step_n(m, (ctypes.c_int * len(toks))(*toks), len(toks), buf.ctypes.data, nx) < 0:
            sys.exit(f"step_n: {lib.stbl_error(m).decode()}")
        return buf, list(nx), time.time() - t

    for p in range(0, len(prompt), a.chunk):
        chunk = prompt[p:p + a.chunk]
        buf, nx, dt = step_n(chunk)
        print(f"prompt {p}..{p + len(chunk) - 1}: {dt * 1e3:.0f} ms", flush=True)
        for j in range(len(chunk)):
            q = p + j
            want = prompt[q + 1] if q + 1 < len(prompt) else ids[0]
            rows.append((f"prompt {q}", want, plog[q], buf[j]))
    for s in range(1, steps):  # golden logits[s] picked ids[s], after feeding ids[s - 1]
        buf, nx, dt = step_n([ids[s - 1]])
        rows.append((f"step {s} ({dt * 1e3:.0f} ms)", ids[s], glog[s], buf[0]))
    lib.stbl_close(m)

    first = None
    print(f"{'position':>20} {'golden':>7} {'engine':>7} {'max|d|':>8} {'/spread':>8} {'margin':>7}")
    for label, want, g, e in rows:
        d = np.abs(g - e)
        top2 = np.sort(g)[-2:]
        am = int(np.argmax(e))
        print(f"{label:>20} {int(np.argmax(g)):>7} {am:>7} {d.max():8.4f} {d.max() / (g.max() - g.min()):8.5f} "
              f"{top2[1] - top2[0]:7.3f}{'' if am == int(np.argmax(g)) else '  <- differs'}")
        if first is None and am != int(np.argmax(g)):
            first = label
    print("first differing argmax:", first or "none")
    md = np.array([np.abs(g - e).max() for _, _, g, e in rows])
    print(f"max |dlogit| per position: median {np.median(md):.2f}, 90th percentile {np.percentile(md, 90):.2f}, max {md.max():.2f} "
          "(the official implementation against itself, docs/mac/ref.md: 1.74 / 3.16 / 4.50)")
    gen = [(l, w, g, e) for l, w, g, e in rows[len(prompt) - 1:]]
    bad = [l for l, w, g, e in gen if int(np.argmax(e)) != int(np.argmax(g))]
    print(f"generated positions: {len(gen) - len(bad)} of {len(gen)} pick the golden token" + (f" (differ: {', '.join(bad)})" if bad else ""))


if __name__ == "__main__":
    main()
