#!/usr/bin/env python3
"""An STBLarge expert worker (cluster support): opens the model, fills its expert cache with its share of every layer's
routed experts, then serves a head until the head leaves.

usage: worker.py MODEL_DIR LIB BIND_ADDR PORT [PER_LAYER]
WORKER_NET="ADDR:PORT[,ADDR:PORT...]": fill the cache from expertd on another machine, over RDMA, in place of this
machine's drive (WORKER_NET_THREADS connections, default 32).
PER_LAYER: experts of each layer to hold (default: as many as the cache has room for, less a small margin).
Without WORKER_KEYS the share is by id: expert e of a layer when (e * 173) % experts < PER_LAYER.
WORKER_KEYS=FILE: a JSON list of expert keys (layer << 32 | expert), most used first (scripts/cluster/split.py).
"""
import ctypes
import json
import os
import sys
import time

path, lib_path, addr, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if addr in ("", "0.0.0.0", "::", "[::]", "*"):  # refused before the load (stbl_cluster_serve refuses it too): the port has no authentication
    sys.exit(f"worker: give the address of the link to the head, not {addr or 'none'}: the worker's port has no authentication")
os.environ.setdefault("STBL_DSPARK", "0")              # no draft head on a worker
os.environ.setdefault("STBL_CACHE_HEADROOM_GIB", "20")   # memory left to the system on a worker
cfg = json.load(open(os.path.join(path, "config.json")))["text_config"]
layers, experts = cfg["num_hidden_layers"], cfg["n_routed_experts"]

lib = ctypes.CDLL(lib_path)
lib.stbl_open.restype = ctypes.c_void_p
lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
lib.stbl_cache_free_slots.argtypes = [ctypes.c_void_p]
lib.stbl_cache_warm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
lib.stbl_cluster_serve.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
lib.stbl_error.restype = ctypes.c_char_p
lib.stbl_error.argtypes = [ctypes.c_void_p]
err = ctypes.create_string_buffer(1024)
t0 = time.time()
m = lib.stbl_open(path.encode(), int(os.environ.get("WORKER_CTX", "262144")), 0, err, 1024)  # the head's context: a split prefill mirrors its state
if not m:
    sys.exit("worker: load failed: " + err.value.decode())
slots = lib.stbl_cache_free_slots(m)
spare = 64 + int(os.environ.get("WORKER_PF_SLOTS", "260"))  # slots left free: a split prefill's buffers borrow them
per = int(sys.argv[5]) if len(sys.argv) > 5 else min(experts, (slots - spare) // layers)
if os.environ.get("WORKER_KEYS"):  # an explicit share (scripts/cluster/split.py), most used first: as many as the cache has room for
    keys = json.load(open(os.environ["WORKER_KEYS"]))[:slots - spare]
    print(f"worker: loaded in {time.time() - t0:.0f} s; {slots} cache slots; taking {len(keys)} experts from {os.environ['WORKER_KEYS']}", flush=True)
else:
    print(f"worker: loaded in {time.time() - t0:.0f} s; {slots} cache slots; taking {per} of {experts} experts a layer", flush=True)
    keys = [(il << 32) | e for il in range(layers) for e in range(experts) if (e * 173) % experts < per]
net = os.environ.get("WORKER_NET", "")
t0 = time.time()
if net:
    lib.stbl_cluster_netload.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    arr = (ctypes.c_uint64 * len(keys))(*keys)
    st = (ctypes.c_double * 3)()
    got = lib.stbl_cluster_netload(m, net.encode(), arr, len(keys), int(os.environ.get("WORKER_NET_THREADS", "32")), st)
    if got != len(keys):
        sys.exit(f"worker: loading over the network stopped at {max(got, 0)} of {len(keys)}: {lib.stbl_error(m).decode() if got < 0 else 'cache full'}")
    print(f"worker: {got} experts over the network in {st[1]:.1f} s: {st[0] / 2**30:.1f} GiB, {st[0] / 2**30 / st[1]:.2f} GiB/s, "
          f"{int(st[2])} pieces", flush=True)
else:
    got = 0
    for at in range(0, len(keys), 256):
        part = keys[at:at + 256]
        arr = (ctypes.c_uint64 * len(part))(*part)
        k = lib.stbl_cache_warm(m, arr, len(part))
        if k != len(part):
            sys.exit(f"worker: warming the cache stopped at {got + max(k, 0)} of {len(keys)}: {lib.stbl_error(m).decode() if k < 0 else 'cache full'}")
        got += k
    dt = time.time() - t0
    print(f"worker: {got} experts from this machine's drive in {dt:.1f} s: {got * 17.9 / 1024 / dt:.2f} GiB/s", flush=True)  # (GiB/s at DeepSeek-V4.1-Flash's 17.9 MiB an expert)
if os.environ.get("WORKER_LOAD_ONLY"):  # a load measurement: stop here
    sys.stdout.flush()
    os._exit(0)
if lib.stbl_cluster_serve(m, addr.encode(), port) != 0:
    sys.exit("worker: " + lib.stbl_error(m).decode())
