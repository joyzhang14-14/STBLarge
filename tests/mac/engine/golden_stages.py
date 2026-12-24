"""Stage by stage against the official implementation: the engine's forward of a golden prompt's first positions with
STBL_MAC_DUMP (engine/step.mm forward_dump) against the ref module's call000-prefill.npz of that sample (the same
positions: the prefill is causal). Prints, in the forward's order, each recorded stage's relative error
(max |engine - golden| / max |golden|) over the positions, and the routing's agreement.

    python tests/mac/engine/golden_stages.py [--sample chat] [--n 8]"""

import argparse
import ctypes
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="chat")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=8, help="positions per forward")
    ap.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--golden", default=os.path.expanduser("~/mk-ref/dsv41-1214"))
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    ap.add_argument("--dir", default=None, help="keep the dumps here")
    a = ap.parse_args()
    d = a.dir or tempfile.mkdtemp(prefix="stbl-dump-")
    os.makedirs(d, exist_ok=True)
    os.environ["STBL_MAC_DUMP"] = d
    os.environ.setdefault("STBL_CACHE_MAX_GIB", "4")
    os.environ.setdefault("STBL_DSPARK", "0")
    g = np.load(os.path.join(a.golden, a.sample, "call000-prefill.npz"))
    prompt = np.load(os.path.join(a.golden, a.sample, "run.npz"))["prompt_ids"].tolist()
    n = min(a.n, 8, len(prompt))

    lib = ctypes.CDLL(a.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_close.argtypes = [V]
    err = ctypes.create_string_buffer(1024)
    m = lib.stbl_open(a.model.encode(), 4096, 0, err, 1024)
    if not m:
        sys.exit(err.value.decode())
    for p in range(0, n, a.chunk):
        c = min(a.chunk, n - p)
        nx = (ctypes.c_int * c)()
        if lib.stbl_step_n(m, (ctypes.c_int * c)(*prompt[p:p + c]), c, None, nx) < 0:
            sys.exit(lib.stbl_error(m).decode())
    lib.stbl_close(m)

    def eng(key, shape, ints=False):  # rows 0 .. n - 1 from the forwards' files (each forward's rows from its first position)
        rows = []
        for p in range(0, n, a.chunk):
            f = os.path.join(d, f"{p}.{key}.{'i32' if ints else 'f32'}")
            if not os.path.exists(f):
                return None
            rows.append(np.fromfile(f, np.int32 if ints else np.float32).reshape((-1,) + tuple(shape[1:]))[:min(a.chunk, n - p)])
        out = np.concatenate(rows)
        return np.concatenate([out, np.zeros((8 - len(out),) + out.shape[1:], out.dtype)]) if len(out) < 8 else out

    D = 5120
    order = ["embed.out"]
    for il in range(40):
        for k in ["engram.x_in", "engram.out", "block.x_in", "attn.x_in", "attn.out", "attn.stream_out", "ffn.x_in",
                  "gate.indices", "gate.weights", "shared.out", "block.x_out"]:
            order.append(f"L{il:02d}.{k}")
    order += ["final.norm_out", "final.logits"]
    for key in order:
        if key not in g.files:
            continue
        gv = g[key][:n]
        if key.endswith("gate.indices") or key.endswith("gate.weights"):
            ev = eng(key, (8, 8), ints=key.endswith("indices"))
            if ev is None:
                continue
            ev = ev[:n, :6]
            if key.endswith("indices"):
                same = [sorted(ev[j].tolist()) == sorted(gv[j].tolist()) for j in range(n)]
                print(f"{key:28s} same sets {sum(same)}/{n}" + ("" if all(same) else f"  engine {ev[~np.array(same)][0].tolist()} golden {gv[~np.array(same)][0].tolist()}"))
            else:
                print(f"{key:28s} (rank order) rel {np.abs(np.sort(ev, 1) - np.sort(gv, 1)).max() / np.abs(gv).max():.2e}")
            continue
        if key == "embed.out":
            ev = eng(key, (8, 4, D))
            ev = None if ev is None else ev[:n, 0]
        elif key == "final.logits":
            ev = eng(key, (8, -1))
            ev = None if ev is None else ev[:n]
        else:
            ev = eng(key, (8,) + gv.shape[1:])
            ev = None if ev is None else ev[:n]
        if ev is None:
            continue
        rel = [np.linalg.norm(ev[j] - gv[j]) / max(np.linalg.norm(gv[j]), 1e-30) for j in range(n)]
        print(f"{key:28s} rel L2 by position " + " ".join(f"{r:.0e}" for r in rel))
    print("dumps in", d)


if __name__ == "__main__":
    main()
