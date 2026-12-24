"""Failed reads: a forward or prompt pass whose expert read or Engram row read fails (stbl_mac_fault) fails with -1, gives
back its expert pins and its Engram slot at once (stbl_mac_idle right after the failure), after stbl_reset the same
sequence (run at once, while the failed forward's other reads land) gives the same tokens twice, and every cached expert
still matches the checkpoint (stbl_mac_verify_experts: a failed forward's drain once wrote into the expert pool). Takes the model (the engine lock on a shared machine).

    STBL_MEM_CAP_GIB=90 python tests/mac/engine/faults.py [--lib stbl/libstbl.dylib]

Exit status 0 when every case passes."""

import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

IDLE = ["pinned", "reading", "leases", "engram_tickets", "round_open", "seq_bad", "pos"]
FAILS = []


def say(ok, name, msg):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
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
    lib.stbl_mac_idle.argtypes = [V, ctypes.POINTER(ctypes.c_int64), I]
    lib.stbl_mac_fault.argtypes = [V, I, I]
    lib.stbl_mac_verify_experts.argtypes = [V, ctypes.POINTER(ctypes.c_uint64), I]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(model_registry.default_dir().encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"stbl_open: {err.value.decode()}")

    def verify():  # every cached expert against its CRC (-1: no CRCs)
        b = (ctypes.c_uint64 * 64)()
        n = lib.stbl_mac_verify_experts(m, b, 64)
        return n, [(x >> 32, x & 0xFFFFFFFF) for x in b[:max(0, min(n, 64))]]

    def idle():
        out = (ctypes.c_int64 * 7)()
        lib.stbl_mac_idle(m, out, 7)
        return dict(zip(IDLE, out))

    def clean(d, bad):  # between forwards: no pins, no lease, at most one Engram ticket; seq_bad as expected
        return d["pinned"] == 0 and d["reading"] == 0 and d["leases"] == 0 and d["engram_tickets"] <= 1 and d["seq_bad"] == bad

    # each case its own tokens (its Engram rows not in the row cache yet); the forwards' cases first, while the expert cache
    # is cold (a prompt pass reads every expert of each layer ahead)
    def tokens(seed, n):
        return [(i * 7919 + seed * 104729 + 13) % 120000 + 100 for i in range(n)]

    def run(ids, steps=12):
        """the greedy tokens after ids, then each decode step's; None and the error on a failure (and where)"""
        lib.stbl_reset(m)
        r = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
        if r < 0:
            return None, "prefill: " + lib.stbl_error(m).decode()
        out = [r]
        for _ in range(steps):
            nx = (I * 1)()
            if lib.stbl_step_n(m, (I * 1)(out[-1]), 1, None, nx) < 0:
                return None, "step: " + lib.stbl_error(m).decode()
            out.append(nx[0])
        return out, None

    cases = [("expert read in forwards of 8", 0, 1, tokens(1, 40), 0), ("Engram read in forwards of 8", 1, 1, tokens(2, 40), 0),
                ("expert read in a decode step", 0, 1, tokens(3, 40), 1), ("Engram read in a decode step", 1, 1, tokens(4, 40), 1),
                ("expert read in the prompt pass", 0, 3, tokens(5, 300), 0), ("Engram read in the prompt pass", 1, 5, tokens(6, 300), 0)]
    for name, kind, nth, ids, at_step in cases:
        lib.stbl_reset(m)
        if at_step:  # the prompt first, then the fault in the first decode step that reads
            r = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
            lib.stbl_mac_fault(m, kind, nth)
            tok, failed = r, None
            for _ in range(64):
                nx = (I * 1)()
                if lib.stbl_step_n(m, (I * 1)(tok), 1, None, nx) < 0:
                    failed = lib.stbl_error(m).decode()
                    break
                tok = nx[0]
        else:
            lib.stbl_mac_fault(m, kind, nth)
            r = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
            failed = lib.stbl_error(m).decode() if r < 0 else None
        lib.stbl_mac_fault(m, kind, 0)
        d = idle()  # (its other reads, now unpinned, may still be landing: "reading"; they end on their own)
        say(failed is not None and clean(dict(d, reading=0), 1), f"{name}.failed", f"{failed!r}; right after: {d}")
        got, e = run(ids)  # at once, while those reads land
        ref, e2 = run(ids)
        d = idle()
        say(got is not None and got == ref and clean(d, 0), f"{name}.after", f"reset, the same sequence: {got} (again {ref}; {e or e2}); {d}")
        nbad, bad = verify()
        say(nbad == 0, f"{name}.cache_intact", f"cached experts against the checkpoint's CRC32C: {nbad} differ {bad[:8]}")
    lib.stbl_close(m)
    print(f"faults: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
