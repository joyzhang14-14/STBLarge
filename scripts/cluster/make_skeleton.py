#!/usr/bin/env python3
"""A worker's skeleton of a DeepSeek-V4.1-Flash checkpoint: every file at its full size, but the routed experts' weights
and the Engram embedding tables left as holes (a worker gets its experts over the network and never reads the tables).

usage: make_skeleton.py SRC_DIR DST_DIR
"""
import json, os, re, shutil, struct, sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
HOLE = re.compile(r"^(layers\.\d+\.ffn\.experts\.\d+\.w\d+\.(weight|scale)|layers\.\d+\.engram\.embed\.weight)$")
kept = holes = 0
for name in sorted(os.listdir(src)):
    a, b = os.path.join(src, name), os.path.join(dst, name)
    if os.path.isdir(a):
        shutil.copytree(a, b, dirs_exist_ok=True)
        continue
    if not name.endswith(".safetensors"):
        shutil.copy2(a, b)
        continue
    size = os.path.getsize(a)
    with open(a, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        skip = sorted((base + v["data_offsets"][0], base + v["data_offsets"][1]) for k, v in hdr.items() if HOLE.match(k))
        keep, at = [], 0
        for s, e in skip:
            if s > at:
                keep.append((at, s))
            at = max(at, e)
        if at < size:
            keep.append((at, size))
        with open(b, "wb") as g:
            g.truncate(size)
            for s, e in keep:
                f.seek(s), g.seek(s)
                left = e - s
                while left:
                    buf = f.read(min(left, 8 << 20))
                    g.write(buf)
                    left -= len(buf)
                kept += e - s
        holes += sum(e - s for s, e in skip)
print(f"skeleton: {kept / 1e9:.1f} GB kept, {holes / 1e9:.1f} GB left as holes")
