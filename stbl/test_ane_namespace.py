"""The Mac ANE prefill's switches and the prefix snapshots' identity (no model, no engine; runs anywhere).

usage: python stbl/test_ane_namespace.py
A snapshot made with STBL_MAC_ANE=1 (activations in FP16 on the Neural Engine: other bits) must never be found by a server on
the default path, nor the other way round, in the local SSD layout (session_files.fingerprint) or in the shared tier's namespace
(kv_shared.namespace). The ANE switches that change a state (_DIR, _ROWS, _WOB) make other snapshots too; the bridge
library's path and the measuring switches do not.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_shared  # noqa: E402
import session_files  # noqa: E402

FAILS = []


def say(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
    if not ok:
        FAILS.append(name)


def main():
    ckpt = tempfile.mkdtemp(prefix="stbl-test-ane-ns-")
    for f, body in (("config.json", "{}"), ("model-00001.safetensors", "x")):
        open(os.path.join(ckpt, f), "w").write(body)
    base = {"HOME": "/h", "STBL_MEM_CAP_GIB": "90", "STBL_MAC_EXPERTS_DIR": "/a/experts"}

    def ids(extra):
        env = dict(base, **extra)
        fp, detail = session_files.fingerprint(ckpt, env)
        return fp, kv_shared.namespace("deepseek-v4.1-flash", "build1", detail["switches"], "w1")

    d_fp, d_ns = ids({})
    a_fp, a_ns = ids({"STBL_MAC_ANE": "1"})
    say("ane.local_differs", a_fp != d_fp)
    say("ane.shared_differs", a_ns != d_ns, f"{a_ns} vs {d_ns}")
    for k, v in (("STBL_MAC_ANE_ROWS", "1024"), ("STBL_MAC_ANE_WOB", "gpu"), ("STBL_MAC_ANE_DIR", "/m/S512-int8")):
        fp, ns = ids({"STBL_MAC_ANE": "1", k: v})
        say(f"ane.{k}_differs", fp != a_fp and ns != a_ns)
    for k, v in (("STBL_MAC_ANE_LIB", "/elsewhere/libstbl_ane.dylib"), ("STBL_MAC_ANE_HELPER", "0"), ("STBL_MAC_ANE_HELPER_BIN", "/x/h"), ("STBL_MAC_PREFILL_DUMP", "/tmp/x.bin"), ("STBL_MAC_PREFILL_DUMP_STRIDE", "8")):
        fp, ns = ids({"STBL_MAC_ANE": "1", k: v})
        say(f"ane.{k}_same", fp == a_fp and ns == a_ns)
    # the experts' directory differs between Macs: the shared namespace is the same, the local fingerprint is not (as before)
    _, ns2 = ids({"STBL_MAC_ANE": "1", "STBL_MAC_EXPERTS_DIR": "/b/experts"})
    say("ane.experts_dir_shared_same", ns2 == a_ns)
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
