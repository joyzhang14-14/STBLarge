"""The official DeepSeek-V4.1-Flash-1214 implementation on this Mac's CPU, with the checkpoint left on the SSD.

The official inference/model.py (shipped in the checkpoint) runs unmodified. Its tilelang kernels are replaced by
ref/kernel.py, upstream's pure-PyTorch stand-ins (FP32 compute, the same scale rounding, the same casts; GEMMs
dequantize the exact FP8/FP4 values and accumulate in FP32). Weights are used as the official convert.py would at
world size 1: wo_a dequantized to BF16, everything else in the checkpoint's own dtype (BF16 -> FP32 where the model
declares an FP32 parameter). Nothing is requantized.

Memory (the reference may use about 40 GB resident; the checkpoint is 510 GB):
- dense weights are zero-copy views of the memory-mapped shards (file pages, evictable), except the few the model
  converts (wo_a, the FP32 head, the compressors' FP32 projections): about 6 GB of private copies;
- routed experts (FP4) are read with pread on first use and kept in an LRU of STBL_REF_EXPERTS experts (default 256,
  about 4.5 GB);
- Engram table rows are read from the files on lookup.

usage: run_ref_mac.py OUT_DIR (--prompt TEXT [--system TEXT] | --ids 1,2,3) [--tokens N] [--ctx N] [--stepwise]
                      [--dspark] [--golden] [--layers-detail 0,1,2,...] [--calls 0,1,2] [--streams] [--n-layers N]
Writes OUT_DIR/run.npz (prompt_ids, ids, logits [steps, vocab] fp32 of each generated token: the format
scripts/compare.py reads; prompt_logits [prompt, vocab]; routes [positions, layers, 6]; route_weights; drafts) and,
with --golden, OUT_DIR/callNNN-KIND.npz with the activations at module boundaries (see docs/mac/ref.md).
"""

import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.dirname(HERE)
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1214"))
# ref/ first: its kernel.py (pure PyTorch) shadows the official tilelang kernel.py
sys.path[:0] = [HERE, REF, os.path.join(CKPT, "inference"), os.path.join(CKPT, "encoding")]

import model as M  # noqa: E402  (the official inference/model.py)
import kernel as K  # noqa: E402  (ref/kernel.py)
from ckpt import Checkpoint, meta_dir  # noqa: E402

assert os.path.dirname(os.path.abspath(K.__file__)) == REF, K.__file__
assert os.path.dirname(os.path.abspath(M.__file__)) == os.path.join(CKPT, "inference"), M.__file__


def to_np(t):
    if t is None:
        return None
    t = t.detach()
    if t.is_floating_point():
        return t.float().cpu().numpy().copy()
    return t.cpu().numpy().copy()


class Recorder:
    """Activations at module boundaries for selected layers and calls (a call = one model.forward or forward_spec),
    and the routes of every call."""

    def __init__(self, layers=(), calls=None, streams=False):
        self.layers, self.calls, self.streams = set(layers), calls, streams
        self.call, self.kind, self.detail, self.data, self.cur = -1, "", False, {}, None
        self.route_calls, self.stream_calls = [], []  # per main call: [s, n_layers, k] and [s, n_layers, hc, dim]
        self.mtp_route_calls = []

    def begin(self, kind):
        self.call += 1
        self.kind, self.data, self.cur = kind, {}, None
        self.detail = self.calls is None or self.call in self.calls
        self._routes, self._streams = {}, {}

    def put(self, key, value):
        if self.detail:
            self.data[key] = value if isinstance(value, np.ndarray) else to_np(value)

    def end(self, out_dir):
        if self.kind == "spec":
            if self._routes:
                self.mtp_route_calls.append([self._routes[k] for k in sorted(self._routes)])
        else:
            if self._routes:
                ids = sorted(self._routes)
                self.route_calls.append((np.stack([self._routes[i][0] for i in ids], 1),
                                         np.stack([self._routes[i][1] for i in ids], 1)))
            if self.streams and self._streams:
                ids = sorted(self._streams)
                self.stream_calls.append(np.stack([self._streams[i] for i in ids], 1))
        if self.detail and self.data and out_dir:
            np.savez(os.path.join(out_dir, f"call{self.call:03d}-{self.kind}.npz"), **self.data)
        self.data = {}

    # --- hooks -----------------------------------------------------------------------------------------------
    def install(self, model):
        rec = self

        def block_hooks(block, prefix, layer_id, is_mtp):
            def pre(mod, args):
                rec.cur = prefix if rec.detail and (layer_id in rec.layers or is_mtp) else None
                mod._rec_n_mix = mod._rec_n_post = 0
                if rec.cur:
                    rec.put(f"{prefix}.block.x_in", args[0][0])
                    rec.put(f"{prefix}.block.pre_mix_in", args[2][0])

            def post(mod, args, out):
                if rec.cur:
                    rec.put(f"{prefix}.block.x_out", out[0][0])
                    rec.put(f"{prefix}.block.pre_mix_out", out[1][0])
                if rec.streams and not is_mtp:
                    rec._streams[layer_id] = to_np(out[0][0])
                rec.cur = None

            block.register_forward_pre_hook(pre)
            block.register_forward_hook(post)
            mixes, hc_post = block.hc_mixes, block.hc_post

            def hc_mixes(*a, **k):
                pre_, post_, comb = mixes(*a, **k)
                name = ("hc_attn", "hc_ffn")[min(block._rec_n_mix, 1)]
                block._rec_n_mix += 1
                if rec.cur:
                    rec.put(f"{prefix}.{name}.pre", pre_[0])
                    rec.put(f"{prefix}.{name}.post", post_[0])
                    rec.put(f"{prefix}.{name}.comb", comb[0])
                return pre_, post_, comb

            def hc_post_w(x, residual, post_, comb):
                y = hc_post(x, residual, post_, comb)
                if rec.cur and block._rec_n_post == 0:
                    rec.put(f"{prefix}.attn.stream_out", y[0])
                block._rec_n_post += 1
                return y

            block.hc_mixes, block.hc_post = hc_mixes, hc_post_w

            def attn_pre(mod, args):
                if rec.cur:
                    rec.put(f"{prefix}.attn.x_in", args[0][0])
                    if is_mtp and len(args) > 2:
                        rec.put(f"{prefix}.attn.main_x", args[2][0])

            def attn_post(mod, args, out):
                if rec.cur and out is not None:
                    rec.put(f"{prefix}.attn.out", out[0])

            block.attn.register_forward_pre_hook(attn_pre)
            block.attn.register_forward_hook(attn_post)
            def compressor_post(mod, args, out):
                if rec.cur and out is not None:
                    rec.put(f"{prefix}.attn.compressor_out", out[0])  # before RoPE (applied in place afterwards)

            def indexer_post(mod, args, out):
                if rec.cur:
                    rec.put(f"{prefix}.attn.index_topk", out[0])

            if block.attn.compressor is not None:
                block.attn.compressor.register_forward_hook(compressor_post)
            if block.attn.indexer is not None:
                block.attn.indexer.register_forward_hook(indexer_post)

            def ffn_pre(mod, args):
                if rec.cur:
                    rec.put(f"{prefix}.ffn.x_in", args[0][0])

            def ffn_post(mod, args, out):
                if rec.cur:
                    rec.put(f"{prefix}.ffn.out", out[0])

            block.ffn.register_forward_pre_hook(ffn_pre)
            block.ffn.register_forward_hook(ffn_post)
            gate = block.ffn.gate

            def gate_post(mod, args, out):
                weights, indices = out
                if is_mtp:
                    rec._routes[layer_id] = to_np(indices).astype(np.int16)
                else:
                    rec._routes[layer_id] = (to_np(indices).astype(np.int16), to_np(weights))
                if rec.cur:
                    x = args[0]
                    rec.put(f"{prefix}.gate.logits", F.linear(x.float(), mod.weight.float()))
                    rec.put(f"{prefix}.gate.weights", weights)
                    rec.put(f"{prefix}.gate.indices", indices)

            gate.register_forward_hook(gate_post)
            def shared_post(mod, args, out):
                if rec.cur:
                    rec.put(f"{prefix}.shared.out", out.view(-1, out.size(-1)))

            block.ffn.shared_experts.register_forward_hook(shared_post)
            for i, e in enumerate(block.ffn.experts):
                if e is not None:
                    e.rec, e.rec_key = rec, f"{prefix}.expert.{i:03d}"
            if block.engram is not None:
                eng = block.engram

                def eng_pre(mod, args):
                    eng._rec = rec.detail and layer_id in rec.layers
                    if eng._rec:
                        rec.put(f"{prefix}.engram.x_in", args[0][0])
                        rec.put(f"{prefix}.engram.hash_ids", args[1][0])

                def eng_post(mod, args, out):
                    if eng._rec:
                        rec.put(f"{prefix}.engram.out", out[0])

                def emb_post(mod, args, out):
                    if eng._rec:
                        rec.put(f"{prefix}.engram.emb", out[0])

                eng.register_forward_pre_hook(eng_pre)
                eng.register_forward_hook(eng_post)
                eng.embed.register_forward_hook(emb_post)

        for i, layer in enumerate(model.layers):
            block_hooks(layer, f"L{i:02d}", i, False)
        for j, layer in enumerate(model.mtp):
            block_hooks(layer, f"MTP{j}", j, True)

        def embed_post(mod, args, out):
            if rec.detail:
                rec.put("dspark.embed.out" if rec.kind == "spec" else "embed.out", out[0])

        model.embed.register_forward_hook(embed_post)

        def norm_pre(mod, args):
            rec.put("final.norm_in", args[0][0])

        def norm_post(mod, args, out):
            logits = F.linear(out.float(), model.head.weight)[0]
            rec.put("final.norm_out", out[0])
            rec.put("final.logits", logits)
            rec.last_all_logits = to_np(logits)

        model.norm.register_forward_pre_hook(norm_pre)
        model.norm.register_forward_hook(norm_post)

        real_sparse_attn = M.sparse_attn

        def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
            o = real_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
            if rec.cur:
                p = rec.cur
                rec.put(f"{p}.attn.q", q[0])
                rec.put(f"{p}.attn.kv", kv[0])
                rec.put(f"{p}.attn.topk_idxs", topk_idxs[0])
                rec.put(f"{p}.attn.o", o[0])  # before the inverse RoPE, which runs in place after this returns
            return o

        M.sparse_attn = sparse_attn


class LazyExpert(torch.nn.Module):
    """Stands in for one routed official Expert: the real one is built on first call from pread copies of its
    weights (FP4 packed as I8 in the file, E8M0 scales) and kept in an LRU."""

    cache = collections.OrderedDict()
    capacity = int(os.environ.get("STBL_REF_EXPERTS", "256"))
    ckpt = None
    loads = 0

    def __init__(self, dim, inter_dim, dtype, swiglu_limit):
        super().__init__()
        self.prefix, self.args, self.rec, self.rec_key = None, (dim, inter_dim, dtype, swiglu_limit), None, None

    def forward(self, x, weights=None):
        cache = LazyExpert.cache
        e = cache.get(self.prefix)
        if e is None:
            dim, inter, dtype, limit = self.args
            e = M.Expert(dim, inter, dtype=dtype, swiglu_limit=limit)
            for w in ("w1", "w2", "w3"):
                lin = getattr(e, w)
                lin.weight.data = self.ckpt.read(f"{self.prefix}.{w}.weight").view(torch.float4_e2m1fn_x2)
                lin.scale.data = self.ckpt.read(f"{self.prefix}.{w}.scale")
            cache[self.prefix] = e
            LazyExpert.loads += 1
            if len(cache) > self.capacity:
                cache.popitem(last=False)
        else:
            cache.move_to_end(self.prefix)
        y = e(x, weights)
        if self.rec is not None and self.rec.cur and self.rec_key.startswith(self.rec.cur + "."):
            self.rec.put(f"{self.rec_key}.x", x)
            self.rec.put(f"{self.rec_key}.w", weights)
            self.rec.put(f"{self.rec_key}.out", y)
        return y


class LazyEngramEmbedding(torch.nn.Module):
    """The official ParallelEngramEmbedding at world size 1 with the FP8 table left in the file: the same
    dequantization (rows x E8M0 block scales, in FP32, then BF16)."""

    ckpt = None

    def __init__(self):
        super().__init__()
        self.prefix = None

    def forward(self, indices):
        idx = indices.reshape(-1).cpu().numpy().astype(np.int64)
        values = self.ckpt.rows(f"{self.prefix}.weight", idx)
        scales = self.ckpt.rows(f"{self.prefix}.scale", idx)
        values = values.float().unflatten(-1, (-1, M.fp8_block_size)) * scales.float().unsqueeze(-1)
        return values.flatten(-2).to(torch.bfloat16).view(*indices.shape, -1)


def build(args, tokenizer, ckpt):
    """The official Transformer with routed experts and Engram tables left lazy."""
    real_expert, real_engram = M.Expert, M.ParallelEngramEmbedding
    LazyExpert.ckpt = LazyEngramEmbedding.ckpt = ckpt

    def expert(dim, inter_dim, dtype=None, swiglu_limit=0.0):
        if dtype == torch.float4_e2m1fn_x2:
            return LazyExpert(dim, inter_dim, dtype, swiglu_limit)
        return real_expert(dim, inter_dim, dtype=dtype, swiglu_limit=swiglu_limit)

    M.Expert = expert
    M.ParallelEngramEmbedding = lambda num_embeddings, dim: LazyEngramEmbedding()
    try:
        model = M.Transformer(args, tokenizer)
    finally:
        M.Expert, M.ParallelEngramEmbedding = real_expert, real_engram
    for name, mod in model.named_modules():
        if isinstance(mod, (LazyExpert, LazyEngramEmbedding)):
            mod.prefix = name
    return model


def load_dense(model, ckpt):
    """Every dense parameter from the checkpoint by the official convert.py's rules at world size 1."""
    names = [n for n, _ in model.named_parameters()]
    ckpt.require([n for n in names if not n.endswith("wo_a.weight")] +
                 [n.replace("weight", "scale") for n in names if n.endswith("wo_a.weight")])
    copied = 0
    for name, p in model.named_parameters():
        if name.endswith("wo_a.weight"):  # convert.py: FP8 x 32x32 E8M0 -> BF16
            w = ckpt.view(name).float()
            s = ckpt.view(name.replace("weight", "scale")).float()
            bo, bi = w.size(0) // s.size(0), w.size(1) // s.size(1)
            w = (w.unflatten(0, (-1, bo)).unflatten(-1, (-1, bi)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1)
            p.data = w.to(torch.bfloat16)
            copied += p.numel() * p.element_size()
            continue
        src = ckpt.view(name)
        if ckpt.info[name][1] == "I8":
            src = src.view(p.dtype)
        assert tuple(src.shape) == tuple(p.shape), (name, src.shape, p.shape)
        if src.dtype == p.dtype:
            p.data = src  # zero-copy view of the mapped file
        else:
            p.data = src.to(p.dtype)  # BF16 -> FP32 where the model declares FP32 (exact)
            copied += p.numel() * p.element_size()
    return len(names), copied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--prompt")
    ap.add_argument("--system", default="")
    ap.add_argument("--ids")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--thinking-mode", default="chat", choices=["chat", "thinking"])
    ap.add_argument("--stepwise", action="store_true", help="prefill one token at a time")
    ap.add_argument("--dspark", action="store_true", help="also run the official DSpark draft head after every step")
    ap.add_argument("--golden", action="store_true", help="save module-boundary activations (callNNN-KIND.npz)")
    ap.add_argument("--layers-detail", default="0,1,2,8,14,20,24,37,38,39")
    ap.add_argument("--calls", default="0,1,2", help="calls to record in detail ('all' for every call)")
    ap.add_argument("--streams", action="store_true", help="save every layer's output stream of every position")
    ap.add_argument("--n-layers", type=int, default=0, help="build only the first N layers (tests; logits meaningless)")
    ap.add_argument("--no-eos-stop", action="store_true", help="keep generating past the end token")
    a = ap.parse_args()

    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(int(os.environ.get("STBL_REF_THREADS", "8")))
    torch.manual_seed(0)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(meta_dir(CKPT, "tokenizer.json"))
    with open(os.path.join(CKPT, "inference", "config.json")) as f:
        cfg = json.load(f)
    cfg.update(max_batch_size=1, max_seq_len=a.ctx, temperature=0, vision_n_layers=0)
    if not a.dspark:
        cfg.update(dspark_block_size=0)
    if a.n_layers:
        assert not a.dspark, "--n-layers builds a truncated backbone; DSpark needs layers 37-39"
        cfg.update(n_layers=a.n_layers)
    args = M.ModelArgs(**{k: v for k, v in cfg.items() if k in M.ModelArgs.__dataclass_fields__})

    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        from encoding import encode_messages
        messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
        ids = tokenizer.encode(encode_messages(messages, thinking_mode=a.thinking_mode))
    assert len(ids) + a.tokens + 8 <= a.ctx, "raise --ctx"

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ckpt = Checkpoint(CKPT)
    model = build(args, tokenizer, ckpt)
    n, copied = load_dense(model, ckpt)
    print(f"ref: {n} dense tensors in {time.time() - t0:.0f}s ({copied / 2**30:.1f} GiB copied, the rest mapped), "
          f"prompt {len(ids)} tokens, {torch.get_num_threads()} threads", flush=True)

    calls = None if a.calls == "all" else {int(x) for x in a.calls.split(",") if x}
    rec = Recorder([int(x) for x in a.layers_detail.split(",") if x] if a.golden else [],
                   calls if a.golden else set(), a.streams)
    rec.install(model)
    golden_dir = a.out if a.golden else None

    def forward(tokens, pos):
        rec.begin("prefill" if tokens.size(1) > 1 else ("prompt" if pos < len(ids) - 1 else "step"))
        out = model.forward(tokens, pos)
        rec.end(golden_dir)
        return out

    tokens = torch.tensor([ids], dtype=torch.long)
    out_ids, logits_all, prompt_logits, drafts, step_s = [], [], [], [], []
    pos, cur = 0, tokens
    if a.stepwise:
        for t in ids[:-1]:
            t1 = time.time()
            forward(torch.tensor([[t]], dtype=torch.long), pos)
            prompt_logits.append(rec.last_all_logits[-1])
            pos += 1
            print(f"ref: prompt position {pos - 1} {time.time() - t1:.1f}s", flush=True)
        cur = tokens[:, -1:]
    eos = tokenizer.eos_token_id
    for step in range(a.tokens):
        t1 = time.time()
        next_id, logits, main_hidden = forward(cur, pos)
        if step == 0:
            prompt_logits.extend(rec.last_all_logits[-cur.size(1):])
        if a.dspark:  # at the prompt only seeds the draft head's window; afterwards drafts the next tokens
            rec.begin("spec")
            rec.put("dspark.main_hidden", main_hidden[0])
            rec.put("dspark.input_id", next_id)
            spec = model.forward_spec(next_id, main_hidden, pos)
            if spec is not None:
                d_ids, d_logits, d_conf = spec
                drafts.append(d_ids[0, 1:].tolist())
                rec.put("dspark.output_ids", d_ids[0])
                rec.put("dspark.logits", d_logits[0])
                rec.put("dspark.confidence", d_conf[0])
            rec.end(golden_dir)
        pos += cur.size(1)
        tok = int(next_id[0])
        out_ids.append(tok)
        logits_all.append(logits[0].float().numpy().copy())
        cur = torch.tensor([[tok]], dtype=torch.long)
        step_s.append(time.time() - t1)
        print(f"ref: step {step} token {tok} {tokenizer.decode([tok])!r} {step_s[-1]:.1f}s "
              f"experts loaded {LazyExpert.loads}", flush=True)
        if tok == eos and not a.no_eos_stop:
            break

    res = {"prompt_ids": np.array(ids, np.int64), "ids": np.array(out_ids, np.int64),
           "logits": np.stack(logits_all).astype(np.float32),
           "prompt_logits": np.stack(prompt_logits).astype(np.float32), "step_s": np.array(step_s)}
    if rec.route_calls:
        res["routes"] = np.concatenate([r[0] for r in rec.route_calls])
        res["route_weights"] = np.concatenate([r[1] for r in rec.route_calls])
    if drafts:
        res["drafts"] = np.array(drafts, np.int64)
    if rec.mtp_route_calls:
        res["mtp_routes"] = np.stack([np.stack(c) for c in rec.mtp_route_calls])
    if rec.stream_calls:
        res["streams"] = np.concatenate(rec.stream_calls)
    np.savez(os.path.join(a.out, "run.npz"), **res)
    json.dump({"prompt_ids": ids, "ids": out_ids, "text": tokenizer.decode(out_ids), "prompt": a.prompt,
               "system": a.system, "stepwise": a.stepwise, "ctx": a.ctx, "dspark": a.dspark, "drafts": drafts,
               "n_layers": args.n_layers, "checkpoint": CKPT, "torch": torch.__version__,
               "threads": torch.get_num_threads(), "seconds": time.time() - t0},
              open(os.path.join(a.out, "run.json"), "w"), ensure_ascii=False, indent=1)
    if drafts:  # drafts[s] follows out_ids[s + 1]; accepted = matching prefix with the greedy tokens
        acc = []
        for s, d in enumerate(drafts):
            k = 0
            while k < len(d) and s + 2 + k <= len(out_ids) - 1 and d[k] == out_ids[s + 2 + k]:
                k += 1
            if s + 2 + len(d) <= len(out_ids) - 1:
                acc.append(k)
        if acc:
            print(f"ref: dspark accepted per step mean {sum(acc) / len(acc):.2f} of {len(drafts[0])}, "
                  f"histogram {[acc.count(i) for i in range(len(drafts[0]) + 1)]}", flush=True)
    print("ref: text", repr(tokenizer.decode(out_ids)), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
