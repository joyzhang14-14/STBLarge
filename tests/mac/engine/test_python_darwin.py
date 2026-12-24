"""The Python front end on macOS (stbl/run.py, cli.py, serve.py, doctor.py): the library's name, the messages that say how to
build it, the chat encoding unchanged, and `stblarge run` reaching the Mac engine.

    python tests/mac/engine/test_python_darwin.py      (make -C stbl/mac/engine test)

The tokenizer files (tokenizer.json, tokenizer_config.json) and encoding/ come from the checkpoint directory,
~/models/DeepSeek-V4.1-Flash-1214, or STBL_TEST_TOKENIZER_DIR when they are not there yet (a download in progress); the tests
that need them are skipped without them."""

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
STBL = os.path.join(ROOT, "stbl")
sys.path.insert(0, STBL)
CKPT = os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214")
LIB = os.path.join(STBL, "libstbl.dylib")  # the Metal row's library


def tokenizer_dir():
    for d in (os.environ.get("STBL_TEST_TOKENIZER_DIR"), CKPT):
        if d and os.path.isfile(os.path.join(d, "tokenizer.json")) and os.path.isfile(os.path.join(d, "tokenizer_config.json")):
            return d
    return None


def fake_ckpt(tmp):
    """A checkpoint directory without weights: config.json, the tokenizer, encoding/ (what the front end reads before the
    engine opens). None without the tokenizer files."""
    tok = tokenizer_dir()
    enc = os.path.join(CKPT, "encoding")
    if not tok or not os.path.isfile(os.path.join(enc, "encoding.py")):
        return None
    shutil.copy(os.path.join(HERE, "data", "config.json"), tmp)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if os.path.isfile(os.path.join(tok, f)):
            shutil.copy(os.path.join(tok, f), tmp)
    shutil.copytree(enc, os.path.join(tmp, "encoding"))
    import test_api
    test_api.tiny_shard(tmp)  # core's reader opens the directory
    return tmp


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class Darwin(unittest.TestCase):
    def test_library_name(self):
        import backends
        import run
        self.assertTrue(run.MAC)
        row = next(b for b in backends.BACKENDS if b["name"] == "metal")  # stbl/backends.py's Metal row
        self.assertEqual((row["system"], row["lib"], row["models"]), ("Darwin", "libstbl.dylib", ["deepseek_v41"]))
        if os.path.isfile(LIB):  # built: the one run and serve pick on a Mac
            self.assertEqual(backends.pick(where=STBL, system="Darwin", probe=lambda b: (True, "test")).lib, LIB)

    def test_check_lib_says_how_to_build(self):
        import run
        with self.assertRaises(SystemExit) as cm:
            run.check_lib(os.path.join(tempfile.gettempdir(), "no-such-dir", "libstbl.dylib"))
        self.assertIn("make -C", str(cm.exception))
        self.assertIn(os.path.join("no-such-dir", "mac"), str(cm.exception))
        self.assertNotIn("CUDA", str(cm.exception))

    def test_mem_cap_option(self):
        import run
        old = os.environ.pop("STBL_MEM_CAP_GIB", None)
        try:
            run.apply_mem_cap(None)
            self.assertNotIn("STBL_MEM_CAP_GIB", os.environ)
            run.apply_mem_cap(64.5)
            self.assertEqual(float(os.environ["STBL_MEM_CAP_GIB"]), 64.5)
            import argparse
            with self.assertRaises(argparse.ArgumentTypeError):
                run.mem_cap_arg("0")
        finally:
            os.environ.pop("STBL_MEM_CAP_GIB", None)
            if old is not None:
                os.environ["STBL_MEM_CAP_GIB"] = old

    def test_doctor_checks_the_mac(self):
        import doctor
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = doctor.main([])
        self.assertIn(code, (0, 1, 2))
        self.assertIn("Metal", buf.getvalue())
        self.assertIn("engine library", buf.getvalue())

    def test_chat_encoding_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = fake_ckpt(tmp)
            if not ck:
                self.skipTest("no tokenizer files (STBL_TEST_TOKENIZER_DIR)")
            import model_registry
            import run
            fmt, tok = model_registry.Format(ck), run.Tok(ck)
            ids = fmt.encode_ids([{"role": "user", "content": "Hello, who are you?"}], "chat", tok)
            # <｜begin▁of▁sentence｜><｜User｜>Hello, who are you?<｜Assistant｜></think>
            self.assertEqual(ids, [0, 128803, 19923, 14, 995, 477, 440, 33, 128804, 128822])
            self.assertEqual(tok.eos_token_id, 1)

    def _run(self, env_extra):
        with tempfile.TemporaryDirectory() as tmp:
            ck = fake_ckpt(tmp)
            if not ck:
                self.skipTest("no tokenizer files (STBL_TEST_TOKENIZER_DIR)")
            env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
            env.update(env_extra, HF_HUB_OFFLINE="1", STBL_CACHE_RESERVE_GIB="0")
            with tempfile.TemporaryDirectory() as state:
                r = subprocess.run([sys.executable, os.path.join(STBL, "cli.py"), "run", ck, "-p", "Hello", "-n", "4", "--ctx", "4096",
                                    "--state-dir", state, "--log"], capture_output=True, text=True, env=env, timeout=120, stdin=subprocess.DEVNULL)
            return r.returncode, r.stdout + r.stderr

    def test_stblarge_run_reaches_the_engine(self):
        import test_api
        if not os.path.isfile(LIB):
            self.skipTest("the library is not built (make -C stbl/mac)")
        code, out = self._run({})
        self.assertNotEqual(code, 0)
        self.assertNotIn("Traceback", out)
        if test_api.stubs():  # stbl_open names the stubs; with STBL_MAC_STUBS=1 the first forward the first stub it needs
            self.assertIn("not implemented yet", out)
            code, out = self._run({"STBL_MAC_STUBS": "1"})
            self.assertNotEqual(code, 0)
            self.assertIn("not implemented yet", out)
            self.assertNotIn("Traceback", out)
        else:  # every module in: the weightless directory fails at the first module's load, naming the tensor
            self.assertIn("not in the checkpoint", out)

    @unittest.skipUnless(os.environ.get("STBL_TEST_REAL") == "1", "STBL_TEST_REAL=1: the real checkpoint (about 16 GB of memory)")
    def test_stblarge_run_answers(self):
        """stblarge run MODEL -p Hello: tokens from the real checkpoint (no drafter, a 6 GiB expert cache)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
        env.update(HF_HUB_OFFLINE="1", STBL_DSPARK="0", STBL_CACHE_MAX_GIB="6")
        with tempfile.TemporaryDirectory() as state:
            r = subprocess.run([sys.executable, os.path.join(STBL, "cli.py"), "run", CKPT, "-p", "Hello", "-n", "16", "--verbose",
                                "--log", "--state-dir", state], capture_output=True, text=True, env=env, timeout=600,
                               stdin=subprocess.DEVNULL)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        self.assertRegex(out, r"stblarge: \d+ tokens", out)
        self.assertIn("help", out.lower())  # "Hello! How can I help you today?"


if __name__ == "__main__":
    unittest.main(verbosity=2)
