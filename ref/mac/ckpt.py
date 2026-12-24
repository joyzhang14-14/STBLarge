"""The official safetensors checkpoint, read in place: headers parsed once, tensors memory-mapped or pread.

Nothing here converts a value: a tensor comes back with the checkpoint's own dtype and bytes (I8 for the packed FP4
experts, F8_E4M3 / F8_E8M0 for the FP8 weights and their scales, BF16, F32). The model code decides what to do with
them, as the official convert.py would.

A shard is used only when it is complete: its header's last data offset + header length + 8 == file size.
"""

import json
import os
import struct

import numpy as np
import torch

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn,
          "F8_E8M0": torch.float8_e8m0fnu, "I8": torch.int8, "I64": torch.int64, "I32": torch.int32}
ITEM = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "I64": 8, "I32": 4}

# Files the download may not have yet; a copy fetched next to the golden data serves until it does.
META_FALLBACK = os.path.expanduser(os.environ.get("STBL_REF_META", "~/mk-ref/dsv41-1214/hf-meta"))


def meta_dir(root, name):
    """The directory holding `name` (tokenizer.json, model.safetensors.index.json): the checkpoint, else the fallback."""
    for d in (root, META_FALLBACK):
        if os.path.isfile(os.path.join(d, name)):
            return d
    raise FileNotFoundError(f"{name} is neither in {root} nor in {META_FALLBACK}")


def read_header(path):
    """(header dict, data start) of one safetensors file."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def shard_complete(path):
    """True when the file holds every byte its header promises (and no more)."""
    try:
        header, start = read_header(path)
    except (OSError, ValueError, struct.error):
        return False
    last = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    return start + last == os.path.getsize(path)


class Checkpoint:
    """name -> (path, dtype, shape, absolute byte offset, byte size) for every tensor of the complete shards."""

    def __init__(self, root):
        self.root = root
        index = json.load(open(os.path.join(meta_dir(root, "model.safetensors.index.json"),
                                            "model.safetensors.index.json")))
        self.weight_map = index["weight_map"]
        self.info, self.maps, self.missing_files = {}, {}, []
        for f in sorted(set(self.weight_map.values())):
            path = os.path.join(root, f)
            if not os.path.isfile(path) or not shard_complete(path):
                self.missing_files.append(f)
                continue
            header, start = read_header(path)
            for name, v in header.items():
                if name != "__metadata__":
                    a, b = v["data_offsets"]
                    self.info[name] = (path, v["dtype"], v["shape"], start + a, b - a)

    def has(self, name):
        return name in self.info

    def require(self, names):
        """Raise with the shards to wait for when any of `names` is not in a complete shard."""
        lack = sorted({self.weight_map.get(n, "?") for n in names if n not in self.info})
        if lack:
            raise FileNotFoundError(f"tensors needed from incomplete or missing shards: {', '.join(lack)}")

    def _map(self, path):
        m = self.maps.get(path)
        if m is None:
            m = self.maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return m

    def view(self, name):
        """Zero-copy tensor over the mapped file (read-only pages: never write to it)."""
        path, dtype, shape, off, size = self.info[name]
        raw = self._map(path)[off:off + size]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the array is read-only; the tensor is never written
            t = torch.from_numpy(raw)
        return t.view(DTYPES[dtype]).view(shape)

    def read(self, name):
        """A private copy, read with pread (no mapping kept)."""
        path, dtype, shape, off, size = self.info[name]
        buf = bytearray(size)
        fd = os.open(path, os.O_RDONLY)
        try:
            got, mv = 0, memoryview(buf)
            while got < size:
                n = os.preadv(fd, [mv[got:]], off + got)
                if n <= 0:
                    raise OSError(f"short read of {name}")
                got += n
        finally:
            os.close(fd)
        return torch.frombuffer(buf, dtype=torch.uint8).view(DTYPES[dtype]).view(shape)

    def rows(self, name, idx):
        """Rows `idx` (int64 numpy array) of a 2-D tensor, reading only those rows."""
        path, dtype, shape, off, _ = self.info[name]
        row = shape[1] * ITEM[dtype]
        table = self._map(path)[off:off + shape[0] * row].reshape(shape[0], row)
        return torch.from_numpy(np.ascontiguousarray(table[idx])).view(DTYPES[dtype])
