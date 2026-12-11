#!/usr/bin/env python3
"""From recorded expert usage (STBL_USAGE_FILE files) to a two-machine split.

usage: split.py OUT_DIR USAGE.bin [USAGE.bin ...] [--worker N] [--head N] [--share F]

Writes OUT_DIR/worker_keys.json (the experts the worker holds, most used first) and OUT_DIR/head_warm.json (the head's
own experts, most used first: its cache is warmed with as many as fit).

The experts are ranked by use. Going down the ranking, an expert goes to the worker while the worker's share of the uses
so far is under --share (default 0.45) and it has room (--worker slots, default 5300); the others stay with the head,
whose cache (--head slots, default 5390) then holds the most used of them. Worker slots left over take the next experts
down the ranking, so both memories together hold the top of the ranking.
"""
import json, struct, sys, os

LAYERS, EXPERTS = 40, 384
args = sys.argv[1:]
opt = {"--worker": 5300, "--head": 5390, "--share": 0.45}
files = []
i = 0
while i < len(args):
    if args[i] in opt:
        opt[args[i]] = float(args[i + 1]); i += 2
    else:
        files.append(args[i]); i += 1
out, files = files[0], files[1:]
W, H, F = int(opt["--worker"]), int(opt["--head"]), opt["--share"]
n = LAYERS * EXPERTS
use = [0] * n
for f in files:
    b = open(f, "rb").read()
    assert len(b) == 8 * n, f
    for k, v in enumerate(struct.unpack(f"<{n}Q", b)):
        use[k] += v
rank = sorted(range(n), key=lambda k: (-use[k], k))
total = sum(use)
worker, head, wm, am = [], [], 0, 0
for k in rank:
    am += use[k]
    if len(worker) < W and use[k] > 0 and wm + use[k] <= F * am:
        worker.append(k); wm += use[k]
    else:
        head.append(k)
# room left on the worker: the next experts down the ranking that the head's cache would not hold
spill = head[H:H + (W - len(worker))]
sp = set(spill)
worker += spill
head = [k for k in head if k not in sp]
wm = sum(use[k] for k in worker)
hm = sum(use[k] for k in head[:H])
key = lambda k: ((k // EXPERTS) << 32) | (k % EXPERTS)
os.makedirs(out, exist_ok=True)
json.dump([key(k) for k in worker], open(os.path.join(out, "worker_keys.json"), "w"))
json.dump([key(k) for k in head], open(os.path.join(out, "head_warm.json"), "w"))
print(f"usage: {total} expert uses in {len(files)} file(s); {sum(1 for v in use if v)} of {n} experts used")
print(f"worker: {len(worker)} experts carrying {100 * wm / total:.1f}% of the uses")
print(f"head:   its cache of {H} can hold experts carrying {100 * hm / total:.1f}% of the uses; "
      f"{100 * (total - wm - hm) / total:.2f}% of the uses fall on experts in neither memory")
