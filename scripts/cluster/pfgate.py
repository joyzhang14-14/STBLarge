#!/usr/bin/env python3
"""Prefill gate: the last position's logits after prefilling a benchmark sample's first turn, saved and compared.

  pfgate.py run SAMPLE OUT.npy [--lib SO] [--model DIR] [--ctx N]     prefill with the current environment, save logits [vocab]
  pfgate.py cmp A.npy B.npy                                           how two runs differ

`cmp` prints: bitwise equal or not; the largest logit difference; the difference at A's top token; whether the top token
agrees; KL(A || B). For exact against fast prefill the yardstick is the report's Appendix A (the official implementation
against itself under another chunking: largest difference median 2.2 / 90th percentile 3.8, KL median 8e-6 / 90th
percentile 0.06, top token differing at 3.6% of positions).
"""
import ctypes, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(a):
    sample, out = a[0], a[1]
    opt = {"--lib": None, "--model": None, "--ctx": "262144"}
    for i in range(2, len(a), 2):
        opt[a[i]] = a[i + 1]
    repo = os.environ.get("STBL_REPO", os.path.dirname(os.path.dirname(HERE)))
    lib_path = opt["--lib"] or os.path.join(repo, "stbl", "libstbl.so")
    model = opt["--model"] or os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/"
                                                 "1bae0e1088993b9b82de08f59de5be5a34e42170")
    d = json.load(open(os.path.join(repo, "bench", "inputs", sample + ".json")))
    t = d["turns"][0]
    ids = t.get("ids") or t.get("tokens") or t.get("input") or next(v for v in t.values() if isinstance(v, list))
    os.environ.setdefault("STBL_DSPARK", "1")
    os.environ.setdefault("STBL_HEAD_SCREEN", "1")
    os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "8")
    import resource
    s, h = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if s != h:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (h, h))
    lib = ctypes.CDLL(lib_path)
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(1024)
    m = lib.stbl_open(model.encode(), int(opt["--ctx"]), 0, err, 1024)
    if not m:
        sys.exit("pfgate: " + err.value.decode())
    logits = np.zeros(lib.stbl_vocab(m), np.float32)
    arr = (ctypes.c_int * len(ids))(*ids)
    t0 = time.time()
    tok = lib.stbl_prefill(m, arr, len(ids), logits.ctypes.data)
    dt = time.time() - t0
    if tok < 0:
        sys.exit("pfgate: prefill failed: " + lib.stbl_error(m).decode())
    np.save(out, logits)
    print(f"pfgate: {sample}: {len(ids)} tokens in {dt:.2f} s ({len(ids) / dt:.1f} tok/s); next token {tok}; top logit {logits.max():.4f}", flush=True)
    lib.stbl_close(m)
    os._exit(0)


def cmp(a):
    x, y = np.load(a[0]).astype(np.float64), np.load(a[1]).astype(np.float64)
    same = np.array_equal(np.load(a[0]).view(np.uint32), np.load(a[1]).view(np.uint32))
    tx, ty = int(x.argmax()), int(y.argmax())
    px = np.exp(x - x.max()); px /= px.sum()
    ly = y - y.max() - np.log(np.exp(y - y.max()).sum())
    lx = x - x.max() - np.log(np.exp(x - x.max()).sum())
    kl = float((px * (lx - ly)).sum())
    print(f"bitwise equal: {'yes' if same else 'no'} | largest logit difference {np.abs(x - y).max():.4f} | at A's top token {abs(x[tx] - y[tx]):.4f} | "
          f"top token {'agrees' if tx == ty else f'differs ({tx} / {ty}; lead of A {x[tx] - x[ty]:.3f}, of B {y[ty] - y[tx]:.3f})'} | KL {kl:.3e}")


if __name__ == "__main__":
    {"run": run, "cmp": cmp}[sys.argv[1]](sys.argv[2:])
