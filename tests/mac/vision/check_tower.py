"""The Mac vision tower (stbl/mac/vision) against a NumPy reference of models/deepseek_v41/vision_cuda.cu's arithmetic.

    check_tower.py prep CKPT OUT IMG...   vision_pre.py's patches and token types of each image into OUT (CPU)
    check_tower.py ref CKPT OUT           the NumPy reference span of each prepared image (CPU, minutes per image)
    check_tower.py gpu CKPT OUT [REPS]    build/vision_encode on each (GPU, about 1.5 GiB: the engine lock first)
    check_tower.py cmp OUT                the errors of the GPU spans against the reference

The reference follows vision_cuda.cu step by step: BF16 weights and activations held as FP32 values, FP32 products, the
same BF16 roundings (each biased product rounded once after its FP32 bias add; the residual adds; RMSNorm; RoPE's outputs;
SwiGLU's silu and product; the attention's bf16(p) . V over the FP32 softmax sum, as FlashAttention-2), exact erf GELU.
"""

import base64
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "stbl", "models", "deepseek_v41"))


def bf16(a):
    """Round FP32 to BF16 (nearest even), returned as FP32."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


def bits_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def get(self, name):
        f = self.wm[name]
        if f not in self.hdr:
            with open(os.path.join(self.d, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr[f] = (json.loads(fh.read(n)), 8 + n)
        h, base = self.hdr[f]
        t = h[name]
        a, b = t["data_offsets"]
        with open(os.path.join(self.d, f), "rb") as fh:
            fh.seek(base + a)
            raw = fh.read(b - a)
        if t["dtype"] == "BF16":
            return bits_to_f32(np.frombuffer(raw, np.uint16)).reshape(t["shape"])
        if t["dtype"] == "F32":
            return np.frombuffer(raw, np.float32).reshape(t["shape"]).copy()
        raise ValueError(t["dtype"])


def rmsnorm(x, w, eps=1e-6):
    inv = (1.0 / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float32) + np.float32(eps))).astype(np.float32)
    return bf16((x * inv) * w)


def reference(ck, cfg, patches, n_h, n_w, types):
    vc = cfg["vision_config"]
    L, D, H, I, r = vc["num_hidden_layers"], vc["hidden_size"], vc["num_attention_heads"], vc["intermediate_size"], vc["downsample_ratio"]
    theta, hd = float(vc["rope_theta"]), D // vc["num_attention_heads"]
    N = n_h * n_w
    x = bf16(bf16(patches) @ ck.get("vision.patch_embed.proj.weight").T + ck.get("vision.patch_embed.proj.bias"))
    rope, half = hd // 2, hd // 4
    inv = np.array([1.0 / np.float32(theta) ** np.float32(2.0 * k / rope) for k in range(half)], np.float32)
    tok = np.arange(N)
    ang = np.concatenate([(tok // n_w)[:, None] * inv[None, :], (tok % n_w)[:, None] * inv[None, :]], 1).astype(np.float32)
    cs, sn = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    sl2 = np.float32(np.float32(1.0 / math.sqrt(hd)) * np.float64(1.4426950408889634074))
    for l in range(L):
        p = f"vision.blocks.{l}."
        xn = rmsnorm(x, ck.get(p + "norm1.weight"))
        qkv = bf16(xn @ ck.get(p + "attn.wqkv.weight").T + ck.get(p + "attn.wqkv.bias"))
        q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(N, H, hd) for i in range(3))

        def rot(t):
            a, b = t[..., :rope], t[..., rope:]
            return bf16(np.concatenate([a * cs - b * sn, b * cs + a * sn], -1))

        q, k = rot(q), rot(k)
        o = np.empty((N, H, hd), np.float32)
        for h in range(H):
            s = q[:, h, :] @ k[:, h, :].T
            m = s.max(1, keepdims=True)
            pr = np.exp2(s * sl2 - m * sl2).astype(np.float32)
            lsum = pr.sum(1, keepdims=True, dtype=np.float32)
            o[:, h, :] = bf16((bf16(pr) @ v[:, h, :]) * (np.float32(1.0) / lsum))
        y = o.reshape(N, D) @ ck.get(p + "attn.wo.weight").T
        x = bf16(x + bf16(y + ck.get(p + "attn.wo.bias")))
        xn = rmsnorm(x, ck.get(p + "norm2.weight"))
        gu = bf16(xn @ ck.get(p + "mlp.w1.weight").T)
        g, u = gu[:, :I], gu[:, I:]
        mid = bf16(bf16(g / (np.float32(1.0) + np.exp(-g))) * u)
        x = bf16(x + bf16(mid @ ck.get(p + "mlp.w2.weight").T))
        print(f"  block {l + 1}/{L}", end="\r", file=sys.stderr, flush=True)
    xn = rmsnorm(x, ck.get("vision.norm.weight"))
    gh, gw = -(-n_h // r), -(-n_w // r)
    g = np.zeros((gh * r, gw * r, D), np.float32)
    g[:n_h, :n_w] = xn.reshape(n_h, n_w, D)
    unf = g.reshape(gh, r, gw, r, D).transpose(0, 2, 4, 1, 3).reshape(gh * gw, D * r * r)  # column d * r * r + dr * r + dc
    a = bf16(unf @ ck.get("aligner.w1.weight").T + ck.get("aligner.w1.bias"))
    erf = np.frompyfunc(math.erf, 1, 1)
    a = bf16(0.5 * a * (1.0 + erf(a.astype(np.float64) * 0.7071067811865475244).astype(np.float32)))
    al = bf16(a @ ck.get("aligner.w2.weight").T + ck.get("aligner.w2.bias"))
    out = np.empty((len(types), al.shape[1]), np.float32)
    k = 0
    for i, t in enumerate(types):
        if t == 1:
            out[i] = al[k]
            k += 1
        else:
            out[i] = ck.get({0: "image_start", 2: "image_newline", 3: "image_end"}[int(t)])
    return out


def items(out):
    return sorted(json.load(open(os.path.join(out, "images.json"))).items())


def main():
    cmd = sys.argv[1]
    if cmd == "prep":
        import vision_pre as VP
        ckpt, out = sys.argv[2], sys.argv[3]
        os.makedirs(out, exist_ok=True)
        cfg = VP.VisionConfig.from_ckpt(ckpt)
        meta = {}
        for path in sys.argv[4:]:
            name = os.path.splitext(os.path.basename(path))[0]
            ext = os.path.splitext(path)[1].lower().lstrip(".").replace("jpg", "jpeg")
            url = f"data:image/{ext};base64," + base64.b64encode(open(path, "rb").read()).decode()
            prep = VP.patches(VP.load(url), cfg)
            prep.patches.astype(np.float32).tofile(os.path.join(out, name + ".f32"))
            prep.types.astype(np.int32).tofile(os.path.join(out, name + ".i32"))
            meta[name] = [int(prep.n_vit_h), int(prep.n_vit_w), int(len(prep.types))]
            print(name, meta[name])
        json.dump(meta, open(os.path.join(out, "images.json"), "w"))
    elif cmd == "ref":
        ckpt, out = sys.argv[2], sys.argv[3]
        ck, cfg = Ckpt(ckpt), json.load(open(os.path.join(ckpt, "config.json")))
        for name, (nh, nw, ns) in items(out):
            pt = np.fromfile(os.path.join(out, name + ".f32"), np.float32).reshape(nh * nw, -1)
            ty = np.fromfile(os.path.join(out, name + ".i32"), np.int32)
            ref = reference(ck, cfg, pt, nh, nw, ty)
            ref.tofile(os.path.join(out, name + ".ref.f32"))
            print(name, "reference done", ref.shape)
    elif cmd == "gpu":
        ckpt, out = sys.argv[2], sys.argv[3]
        reps = sys.argv[4] if len(sys.argv) > 4 else "3"
        exe = os.path.join(HERE, "build", "vision_encode")
        for name, (nh, nw, ns) in items(out):
            p = lambda s: os.path.join(out, name + s)
            subprocess.run([exe, ckpt, p(".f32"), str(nh), str(nw), p(".i32"), p(".gpu.bf16"), reps], check=True)
    elif cmd == "cmp":
        out = sys.argv[2]
        for name, (nh, nw, ns) in items(out):
            ref = np.fromfile(os.path.join(out, name + ".ref.f32"), np.float32).reshape(ns, -1)
            gpu = bits_to_f32(np.fromfile(os.path.join(out, name + ".gpu.bf16"), np.uint16)).reshape(ns, -1)
            d = np.abs(gpu - ref)
            cos = (gpu * ref).sum(1) / (np.linalg.norm(gpu, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
            rel = np.linalg.norm(gpu - ref, axis=1) / (np.linalg.norm(ref, axis=1) + 1e-30)
            same = float((gpu == ref).mean())
            print(f"{name}: {nh}x{nw} patches, {ns} tokens: max|d|/max|ref| {d.max() / np.abs(ref).max():.2e}, "
                  f"mean|d|/mean|ref| {d.mean() / np.abs(ref).mean():.2e}, row L2 rel err max {rel.max():.2e} mean {rel.mean():.2e}, "
                  f"row cosine min {cos.min():.6f}, identical values {same:.1%}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
