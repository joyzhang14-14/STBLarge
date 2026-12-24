"""serve.py's HTTP server on stbl/test_serve.py's stand-in library (FakeLib: no GPU, no weights), the real chat format of the
checkpoint: stress.py's client-side cases run against it in seconds, without the engine lock.

usage: fake_server.py [CHECKPOINT_DIR] [--port 8124] [--ctx 4096] [--step-s 0.01]
--step-s: each forward of the stand-in sleeps this long (a decode that takes time, so that clients can leave mid-stream).
"""
import argparse
import os
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STBL = os.path.join(HERE, "..", "..", "..", "stbl")
sys.path.insert(0, STBL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--step-s", type=float, default=0.01)
    a = ap.parse_args()
    os.environ["STBL_OFFICIAL"] = a.ckpt
    import test_serve
    import serve
    eng = test_serve.make_engine(a.ckpt, ctx=a.ctx)
    lib = eng.fake
    for name in ("stbl_step_n", "stbl_prefill"):
        f = getattr(lib, name)

        def slow(*x, _f=f):
            time.sleep(a.step_s)
            return _f(*x)
        setattr(lib, name, slow)
        eng.lib.__dict__.pop(name, None)  # LibProxy caches the bound function: look it up again
    serve.Handler.eng = eng
    httpd = serve.ThreadingHTTPServer(("127.0.0.1", a.port), serve.Handler)
    serve.listen_queue(httpd)
    httpd.daemon_threads = True

    def stop(*_):
        threading.Thread(target=serve.stop_serving, args=(httpd,), daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"fake server on 127.0.0.1:{a.port}, pid {os.getpid()}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
