"""What the Mac's stbl_prefill guarantees about bits, measured (docs/mac/engine.md, "Prefill and bits"). Drafter off, greedy.

    STBL_MEM_CAP_GIB=90 python tests/mac/engine/prefill_bits.py [--lib stbl/libstbl.dylib] [--sample c-hashtable] [--n 4500]

Checks, each by the last position's logits (bit for bit) and the greedy tokens of 16 decode steps after:
  same       one prompt prefilled twice (from stbl_reset): equal                                   (guaranteed)
  saved      a prefix prefilled, stbl_state_save, reset, stbl_state_load, the rest prefilled; against the same split without
             the save: equal                                                                          (guaranteed)
  split      a prefix then the rest, against the whole prompt in one call                          (not guaranteed: reported)
  exact      the prompt pass against stbl_step_n in chunks of 8                                     (not guaranteed: reported)
  short      a prompt under the pass's minimum (forwards of 8 in fast mode) against stbl_step_n chunks (reported)
and the cost of the alternative: the prompt pass's rate against stbl_step_n in chunks of 8 (tok/s).
Exit status 0 when the guaranteed ones hold."""

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
FAILS = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    ap.add_argument("--sample", default="c-hashtable")
    ap.add_argument("--n", type=int, default=4500, help="prompt tokens (the sample's ids repeated as needed)")
    ap.add_argument("--rate-tokens", type=int, default=512, help="tokens timed through stbl_step_n chunks of 8")
    args = ap.parse_args()
    os.environ.setdefault("STBL_DSPARK", "0")
    os.environ.setdefault("STBL_MEM_CAP_GIB", "90")
    from stbl import model_registry

    lib = ctypes.CDLL(args.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_prefill.argtypes = [V, V, I, V]
    lib.stbl_reset.argtypes = lib.stbl_close.argtypes = [V]
    lib.stbl_vocab.argtypes = [V]
    lib.stbl_state_size.restype, lib.stbl_state_size.argtypes = ctypes.c_size_t, [V]
    lib.stbl_state_save.restype, lib.stbl_state_save.argtypes = ctypes.c_int64, [V, V, ctypes.c_size_t]
    lib.stbl_state_load.argtypes = [V, V, ctypes.c_size_t]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(model_registry.default_dir().encode(), args.n + 64, 0, err, 512)
    if not m:
        sys.exit(f"stbl_open: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    path = os.path.join(ROOT, "bench", "inputs", args.sample + ".json")
    if os.path.exists(path):
        base = json.load(open(path))["turns"][0]["ids"]
    else:  # (bench/ is not in git) a fixed stand-in prompt
        print(f"prefill_bits: no {path}: a synthetic prompt", flush=True)
        base = [(i * 7919 + 13) % 120000 + 100 for i in range(997)]
    ids = (base * (args.n // len(base) + 1))[:args.n]

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    def prefill(part):
        lg = np.zeros(vocab, np.float32)
        r = check(lib.stbl_prefill(m, (I * len(part))(*part), len(part), lg.ctypes.data))
        return r, lg

    def chunks(part):  # stbl_step_n in chunks of 8: the decode path's bits
        lg = np.zeros((8, vocab), np.float32)
        nx = (I * 8)()
        for p in range(0, len(part), 8):
            k = min(8, len(part) - p)
            check(lib.stbl_step_n(m, (I * k)(*part[p:p + k]), k, lg.ctypes.data, nx))
        return nx[k - 1], lg[k - 1].copy()

    def decode(tok, n=16):
        out = [tok]
        nx = (I * 1)()
        for _ in range(n):
            check(lib.stbl_step_n(m, (I * 1)(out[-1]), 1, None, nx))
            out.append(nx[0])
        return out

    def seq(*parts, fn=prefill, save_at=None):
        lib.stbl_reset(m)
        for i, part in enumerate(parts):
            if save_at is not None and i == save_at:
                buf = ctypes.create_string_buffer(lib.stbl_state_size(m))
                ln = lib.stbl_state_save(m, buf, len(buf))
                lib.stbl_reset(m)
                check(lib.stbl_state_load(m, buf, ln))
            tok, lg = fn(part)
        return lg, decode(tok)

    def compare(name, a, b, must):
        same = a[0].tobytes() == b[0].tobytes()
        d = float(np.max(np.abs(a[0].astype(np.float64) - b[0].astype(np.float64))))
        k = next((i for i, (x, y) in enumerate(zip(a[1], b[1])) if x != y), None)
        ok = same and a[1] == b[1]
        tag = "ok  " if ok else ("FAIL" if must else "diff")
        print(f"{tag} {name}: logits {'bit for bit' if same else f'differ (max {d:.3g})'}; greedy tokens "
              f"{'equal' if k is None else f'differ from step {k}'} ({a[1][:6]}... / {b[1][:6]}...)", flush=True)
        if must and not ok:
            FAILS.append(name)

    n = len(ids)
    whole = seq(ids)
    compare("same", whole, seq(ids), True)
    for a in (1000, 4096, 4100):
        if a < n:
            split = seq(ids[:a], ids[a:])
            compare(f"saved@{a}", split, seq(ids[:a], ids[a:], save_at=1), True)
            compare(f"split@{a}", split, whole, False)
    compare("exact", whole, seq(ids, fn=chunks), False)
    short = ids[:40]
    compare("short", seq(short), seq(short, fn=chunks), False)

    # the rates: the prompt pass on the whole prompt, stbl_step_n chunks of 8 on its first rate-tokens
    lib.stbl_reset(m)
    t = time.time()
    prefill(ids)
    pf = n / (time.time() - t)
    lib.stbl_reset(m)
    t = time.time()
    chunks(ids[:args.rate_tokens])
    ex = args.rate_tokens / (time.time() - t)
    print(f"rate: the prompt pass {pf:.0f} tok/s on {n} tokens; stbl_step_n in chunks of 8 {ex:.1f} tok/s on {args.rate_tokens} "
          f"({pf / ex:.1f} times slower)")
    lib.stbl_close(m)
    print(f"prefill_bits: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
