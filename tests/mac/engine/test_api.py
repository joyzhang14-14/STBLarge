"""The Mac engine's C interface (stbl/libstbl.dylib) through ctypes, as run.py / serve.py / bench_suite.py call it.

    python tests/mac/engine/test_api.py      (make -C stbl/mac/engine test)

Each test runs in a child process (the environment the library reads at stbl_open differs between them). The checkpoint is
a temporary directory with tests/mac/engine/data/config.json and one tiny shard: no weights are read while modules are
stubs. With every module in
(make -C stbl/mac modules: no stubs) the stub-only expectations are skipped."""

import ctypes
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LIB = os.path.join(ROOT, "stbl", "libstbl.dylib")
DATA = os.path.join(HERE, "data")
STBL_H = os.path.join(ROOT, "stbl", "stbl.h")


def stubs():
    """The modules this build has as stubs (make -C stbl/mac modules)."""
    out = subprocess.run(["make", "-s", "-C", os.path.join(ROOT, "stbl", "mac"), "modules"], capture_output=True, text=True).stdout
    m = re.search(r"stubs:\s*(.*)", out)
    return [] if not m or m.group(1).strip() == "none" else m.group(1).split()


CHILD = r"""
import ctypes, json, os, sys
lib = ctypes.CDLL(sys.argv[1])
V, I = ctypes.c_void_p, ctypes.c_int
lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
for f in ("stbl_vocab", "stbl_dim", "stbl_pos", "stbl_head_screen_mode", "stbl_draft_lazy", "stbl_cache_free_slots"):
    getattr(lib, f).argtypes = [V]
lib.stbl_step.argtypes = [V, I, V]
lib.stbl_step_n.argtypes = [V, V, I, V, V]
lib.stbl_prefill.argtypes = [V, V, I, V]
lib.stbl_rollback.argtypes = [V, I]
lib.stbl_reset.argtypes = [V]
lib.stbl_close.argtypes = [V]
lib.stbl_state_size.restype, lib.stbl_state_size.argtypes = ctypes.c_size_t, [V]
lib.stbl_state_save.restype, lib.stbl_state_save.argtypes = ctypes.c_int64, [V, V, ctypes.c_size_t]
lib.stbl_state_load.argtypes = [V, V, ctypes.c_size_t]
lib.stbl_sample_gpu.argtypes = [V, I, V, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_double, I, V, V, V, V, V]
lib.stbl_conc_open.restype, lib.stbl_conc_open.argtypes = V, [V, I, I]
lib.stbl_draft.argtypes = [V, I, V, V]
lib.stbl_stats.argtypes = [V, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
out = {}
err = ctypes.create_string_buffer(512)
m = lib.stbl_open(sys.argv[2].encode(), int(sys.argv[3]), 0, err, 512)
out["open"] = bool(m)
out["open_err"] = err.value.decode()
if m:
    out["vocab"], out["dim"], out["pos"] = lib.stbl_vocab(m), lib.stbl_dim(m), lib.stbl_pos(m)
    out["screen"], out["lazy"] = lib.stbl_head_screen_mode(m), lib.stbl_draft_lazy(m)
    out["step"] = lib.stbl_step(m, 0, None)
    out["step_err"] = lib.stbl_error(m).decode()
    out["step_again"] = lib.stbl_step(m, 0, None)
    out["step_again_err"] = lib.stbl_error(m).decode()
    lib.stbl_reset(m)
    toks = (ctypes.c_int * 3)(0, 1, 2)
    nx = (ctypes.c_int * 3)()
    out["step_n_bad"] = lib.stbl_step_n(m, toks, 9, None, nx)
    out["step_n_bad_err"] = lib.stbl_error(m).decode()
    out["step_n_range"] = lib.stbl_step_n(m, (ctypes.c_int * 1)(10 ** 7), 1, None, nx)
    out["step_n_range_err"] = lib.stbl_error(m).decode()
    out["prefill"] = lib.stbl_prefill(m, toks, 3, None)
    out["prefill_err"] = lib.stbl_error(m).decode()
    lib.stbl_reset(m)
    out["rollback_bad"] = lib.stbl_rollback(m, 5)
    out["sample_cap"] = lib.stbl_sample_gpu(m, 0, None, 0, 0, 1.0, 0, None, None, None, None, None)
    out["conc"] = lib.stbl_conc_open(m, 2, 0) is not None
    d, c = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
    out["draft"] = lib.stbl_draft(m, 0, d, c)
    out["draft_err"] = lib.stbl_error(m).decode()
    h, mi = ctypes.c_uint64(7), ctypes.c_uint64(7)
    lib.stbl_stats(m, ctypes.byref(h), ctypes.byref(mi))
    out["stats"] = [h.value, mi.value]
    n = lib.stbl_state_size(m)
    buf = (ctypes.c_uint8 * n)()
    out["state_size"] = n
    out["state_save"] = lib.stbl_state_save(m, buf, n)
    out["state_load"] = lib.stbl_state_load(m, buf, n)
    buf[0] = ord("X")
    out["state_load_bad"] = lib.stbl_state_load(m, buf, n)
    out["state_load_bad_err"] = lib.stbl_error(m).decode()
    out["state_small"] = lib.stbl_state_save(m, buf, 8)
    lib.stbl_close(m)
print(json.dumps(out))
"""


def tiny_shard(d):
    """One safetensors shard with one small tensor: what core's reader needs to open a directory (no weights are read
    while the modules are stubs)."""
    import json
    import struct
    head = json.dumps({"stbl_test.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    head += b" " * (-len(head) % 8)
    with open(os.path.join(d, "model-00001-of-00001.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + struct.pack("<2f", 1.0, 2.0))


CKPT = tempfile.mkdtemp(prefix="stbl-mac-api-")
import shutil  # noqa: E402
shutil.copy(os.path.join(DATA, "config.json"), CKPT)
tiny_shard(CKPT)


def child(env_extra, ctx=4096, ckpt=CKPT):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", CHILD, LIB, ckpt, str(ctx)], capture_output=True, text=True, env=env, timeout=60)
    if r.returncode:
        raise AssertionError(f"child failed ({r.returncode}): {r.stderr}")
    import json
    return json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


class Symbols(unittest.TestCase):
    def test_every_stbl_h_function_is_exported(self):
        with open(STBL_H) as f:
            names = set(re.findall(r"\b(stbl_[a-z0-9_]+)\s*\(", f.read()))
        lib = ctypes.CDLL(LIB)
        missing = sorted(n for n in names if not hasattr(lib, n))
        self.assertEqual(missing, [], "stbl.h functions the dylib does not export")
        self.assertGreaterEqual(len(names), 69)


class Open(unittest.TestCase):
    STUBS = stubs()

    def test_open_refuses_with_stubs(self):
        if not self.STUBS:
            self.skipTest("every module is in")
        out, _ = child({})
        self.assertFalse(out["open"])
        self.assertIn("not implemented yet", out["open_err"])
        for s in self.STUBS:
            self.assertIn(s, out["open_err"])

    def test_open_bad_dirs(self):
        out, _ = child({"STBL_MAC_STUBS": "1"}, ckpt="/nonexistent/stbl-ckpt")
        self.assertFalse(out["open"])
        self.assertIn("cannot be read", out["open_err"])
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                f.write('{"model_type": "qwen4_moe"}')
            out, _ = child({"STBL_MAC_STUBS": "1"}, ckpt=d)
            self.assertFalse(out["open"])
            self.assertIn("deepseek_v41", out["open_err"])
        out, _ = child({"STBL_MAC_STUBS": "1"}, ctx=4)
        self.assertFalse(out["open"])
        self.assertIn("ctx", out["open_err"])

    def test_stub_open_reaches_the_engine(self):
        if not self.STUBS:
            self.skipTest("every module is in")
        out, err = child({"STBL_MAC_STUBS": "1", "STBL_DSPARK": "1"})
        self.assertTrue(out["open"], out["open_err"])
        self.assertIn("expert cache", err)  # the memory line (STBL_MEM_CAP_GIB)
        self.assertEqual((out["vocab"], out["dim"], out["pos"]), (129280, 5120, 0))
        self.assertEqual(out["screen"], 0)
        # a forward fails at the first stub it needs, says which, and leaves the sequence marked
        self.assertEqual(out["step"], -1)
        self.assertIn("not implemented yet", out["step_err"])
        self.assertEqual(out["step_again"], -1)
        self.assertIn("half written", out["step_again_err"])
        self.assertEqual(out["step_n_bad"], -1)
        self.assertIn("bad position count", out["step_n_bad_err"])
        self.assertEqual(out["step_n_range"], -1)
        self.assertIn("token out of range", out["step_n_range_err"])
        self.assertEqual(out["prefill"], -1)
        self.assertIn("not implemented yet", out["prefill_err"])
        self.assertEqual(out["rollback_bad"], -1)
        self.assertEqual(out["sample_cap"], -2)  # serve.py: sampling on the host
        self.assertFalse(out["conc"])
        self.assertEqual(out["draft"], -1)  # position 0: nothing to draft from
        self.assertIn("two positions", out["draft_err"])
        self.assertEqual(out["stats"], [0, 0])
        # the state's frame round-trips; a foreign one is refused; a short buffer is
        self.assertGreater(out["state_size"], 0)
        self.assertEqual(out["state_save"], out["state_size"])
        self.assertEqual(out["state_load"], 0)
        self.assertEqual(out["state_load_bad"], -1)
        self.assertIn("STBLMAC1", out["state_load_bad_err"])
        self.assertEqual(out["state_small"], -1)

    def test_mem_cap_sizes_the_cache(self):
        if not self.STUBS:
            self.skipTest("every module is in")
        _, err = child({"STBL_MAC_STUBS": "1", "STBL_MEM_CAP_GIB": "50"})
        self.assertRegex(err, r"cap 50\.0 GiB")


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        shutil.rmtree(CKPT, ignore_errors=True)
