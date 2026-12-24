"""Row-count independence of the forward: a position's values must not depend on how many rows its forward has.

    STBL_MEM_CAP_GIB=90 python tests/mac/engine/rowcount.py [--lib stbl/libstbl.dylib] [--sample c-hashtable]
                                                            [--keep DIR] [--splits 1x8,8,2x4,3+5,...]

It prefills a sample's prompt but its last 8 tokens, then feeds those 8 tokens in forwards of the sizes of each split
(1x8 is eight 1-row forwards: the drafter-off decode), with STBL_MAC_DUMP on (engine/step.mm: every stage of every
layer written out). Each position's stages are then compared bit for bit with the 1x8 split's. It prints, per split and
position, the first stage that differs and the largest difference there, and per stage the splits that differ.
Exit status 0 when every split equals 1x8 at every stage (the final logits included)."""

import argparse
import ctypes
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)


def parse_split(s):
    out = []
    for part in s.split("+"):
        if "x" in part:
            a, b = part.split("x")
            out += [int(a)] * int(b)
        else:
            out.append(int(part))
    return out


ORDER = ["embed.out", "engram.x_in", "engram.out", "block.x_in", "attn.x_in", "attn.out", "attn.stream_out", "ffn.x_in",
         "gate.indices", "gate.weights", "shared.out", "routed", "block.x_out"]


def stage_rank(key):
    m = re.match(r"L(\d+)\.(.*)", key)
    if m:
        return (1 + int(m.group(1)), ORDER.index(m.group(2)) if m.group(2) in ORDER else 99)
    if key == "embed.out":
        return (0, 0)
    return (1000, 0 if key == "final.norm_out" else 1)


def load_rows(d):
    """{(position, key): bytes of that position's row} from one split's dump directory."""
    files = {}
    for f in os.listdir(d):
        m = re.match(r"(\d+)\.(.*)\.(f32|i32)$", f)
        if m:
            files.setdefault(int(m.group(1)), []).append((m.group(2), m.group(3), f))
    pos0s = sorted(files)
    rows = {}
    for i, p0 in enumerate(pos0s):
        for key, ty, f in files[p0]:
            a = np.fromfile(os.path.join(d, f), np.int32 if ty == "i32" else np.float32)
            rows[(p0, key)] = a
    return pos0s, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    ap.add_argument("--sample", default="c-hashtable")
    ap.add_argument("--splits", default="1x8,8,2x4,4x2,3+5,5+3,6+2,7+1,1+7,2+3+3")
    ap.add_argument("--keep", default=None, help="keep the dumps in this directory")
    ap.add_argument("--quiet-stages", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="compare the dumps already in --keep, without running")
    args = ap.parse_args()
    from stbl import model_registry

    ckpt = model_registry.default_dir()
    spec = json.load(open(os.path.join(ROOT, "bench", "inputs", args.sample + ".json")))
    ids = spec["turns"][0]["ids"]
    pre, tail = ids[:-8], ids[-8:]
    splits = [parse_split(s) for s in args.splits.split(",")]
    for s in splits:
        assert sum(s) == 8 and all(1 <= x <= 8 for x in s), s
    base = args.keep or tempfile.mkdtemp(prefix="rowcount.")
    if args.reuse:
        dirs = [os.path.join(base, "split_" + "_".join(map(str, s))) for s in splits]
        compare(splits, dirs, [[0] * 8 for _ in splits], args)
        return
    os.environ.setdefault("STBL_DSPARK", "0")
    os.environ.setdefault("STBL_MEM_CAP_GIB", "90")
    lib = ctypes.CDLL(args.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_prefill.argtypes = [V, V, I, V]
    lib.stbl_reset.argtypes = [V]
    lib.stbl_close.argtypes = [V]
    lib.stbl_pos.argtypes = [V]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(ckpt.encode(), 512, 0, err, 512)
    if not m:
        sys.exit(f"stbl_open: {err.value.decode()}")

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    dirs, nexts = [], []
    for s in splits:
        lib.stbl_reset(m)
        check(lib.stbl_prefill(m, (I * len(pre))(*pre), len(pre), None))
        d = os.path.join(base, "split_" + "_".join(map(str, s)))
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        os.environ["STBL_MAC_DUMP"] = d
        at, nx_all = 0, []
        for n in s:
            nx = (I * n)()
            check(lib.stbl_step_n(m, (I * n)(*tail[at:at + n]), n, None, nx))
            nx_all += list(nx)
            at += n
        os.environ["STBL_MAC_DUMP"] = ""
        dirs.append(d)
        nexts.append(nx_all)
        print(f"split {'+'.join(map(str, s))}: greedy next {nx_all}", flush=True)
    lib.stbl_close(m)
    ok = compare(splits, dirs, nexts, args)
    if not args.keep:
        shutil.rmtree(base, ignore_errors=True)
    sys.exit(0 if ok else 1)


def compare(splits, dirs, nexts, args):
    # compare every split with the first (1x8)
    ref_pos0, ref = load_rows(dirs[0])
    p_first = ref_pos0[0]
    ok = True
    per_stage = {}
    for s, d, nx in zip(splits[1:], dirs[1:], nexts[1:]):
        pos0s, rows = load_rows(d)
        label = "+".join(map(str, s))
        firsts = []
        for p in range(p_first, p_first + 8):
            # this split's forward holding p, and p's row in it
            f0 = max(q for q in pos0s if q <= p)
            n = s[pos0s.index(f0)]
            r = p - f0
            first = None
            for key in sorted(ref.keys(), key=lambda k: stage_rank(k[1])):
                if key[0] != p:
                    continue
                k = key[1]
                a = ref[key]
                b = rows.get((f0, k))
                if b is None:
                    continue
                if k.endswith("gate.indices") or k.endswith("gate.weights"):
                    kt = a.size // 8  # [kMaxPos][kMaxTopk]: row 0 of the 1-row forward against row r here
                    ar, br = a[:kt], b[r * kt:(r + 1) * kt]
                else:
                    per = a.size  # one row in the reference (1-row forwards)
                    ar, br = a, b[r * per:(r + 1) * per]
                if ar.tobytes() != br.tobytes():
                    per_stage.setdefault(k, set()).add(label)
                    if first is None:
                        diff = np.abs(ar.astype(np.float64) - br.astype(np.float64))
                        first = (k, float(diff.max()), int((ar != br).sum()), n, r)
            firsts.append(first)
            if first:
                ok = False
        desc = ", ".join(f"p{p_first + i}: " + ("same" if f is None else f"{f[0]} (row {f[4]} of {f[3]}; {f[2]} values, max {f[1]:.3g})")
                         for i, f in enumerate(firsts))
        print(f"split {label}: {desc}")
    if not args.quiet_stages:
        for k in sorted(per_stage, key=lambda k: stage_rank(k)):
            print(f"  {k}: differs in {sorted(per_stage[k])}")
    same_tokens = all(nx == nexts[0] for nx in nexts)
    print(f"greedy tokens equal across splits: {same_tokens}")
    print("ROWCOUNT " + ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    main()
