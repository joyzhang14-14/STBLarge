"""Write ~/mk-ref/dsv41-1214/README.md: what every golden file holds, key by key, with shapes.

usage: golden_readme.py [DIR]
"""
import glob
import json
import os
import re
import sys

import numpy as np

KEYS = [  # (pattern, meaning); P = L00..L39 (backbone layer) or MTP0..MTP2 (DSpark stage); s = positions of the call
    (r"embed\.out", "token embedding rows [s, 5120] (BF16 values)"),
    (r"P\.block\.x_in", "the mHC residual stream entering the block [s, 4, 5120] (after Engram on layers 1 and 14)"),
    (r"P\.block\.pre_mix_in", "the pre-mix that collapses the 4 copies for this block's attention [s, 4] (the previous "
                              "block's FFN made it; one-hot [1,0,0,0] for layer 0)"),
    (r"P\.hc_attn\.(pre|post|comb)", "mHC coefficients computed from block.x_in by hc_attn_fn/scale/base + Sinkhorn: "
                                     "pre [s,4] (used by the FFN of this block), post [s,4], comb [s,4,4]"),
    (r"P\.attn\.x_in", "attention input: attn_norm(sum_c pre_mix_in[c] * x_in[c]) [s, 5120]"),
    (r"P\.attn\.q", "queries after wq_a -> q_norm -> wq_b and RoPE on the last 64 dims [s, 64, 512]"),
    (r"P\.attn\.kv", "the KV rows sparse attention reads [n, 512]: the window (prefill: this chunk's rows; decode: the "
                     "128-slot ring) then the compressed KV (FP4-quantized latents after RoPE)"),
    (r"P\.attn\.topk_idxs", "per query, the kv rows attended [s, k] (-1 = none): window slots, then compressed rows "
                            "offset by the window length"),
    (r"P\.attn\.o", "sparse attention output before the inverse RoPE [s, 64, 512]"),
    (r"P\.attn\.out", "attention output after the inverse RoPE, FP8 act-quant, grouped wo_a and wo_b [s, 5120]"),
    (r"P\.attn\.compressor_out", "the compressor's latent (kv source layers 2/8/14/20), before RoPE and FP4 [g, 512]"),
    (r"P\.attn\.index_topk", "the indexer's chosen compressed positions per query [s, k] (-1 = none), offset by the "
                             "window length (index source layers)"),
    (r"P\.attn\.main_x", "DSpark: main_norm(main_proj(main_hidden)), the target-model context [s_main, 5120]"),
    (r"P\.attn\.stream_out", "the stream after the attention's hc_post [s, 4, 5120]"),
    (r"P\.hc_ffn\.(pre|post|comb)", "the FFN sublayer's mHC coefficients (pre is the next block's pre_mix)"),
    (r"P\.ffn\.x_in", "MoE input: ffn_norm(sum_c hc_attn.pre[c] * attn.stream_out[c]) [s, 5120]"),
    (r"P\.gate\.logits", "router logits x @ gate.weight^T in FP32 [s, 384] (DSpark: [s, 128])"),
    (r"P\.gate\.weights", "routing weights [s, 6]: sqrt(softplus(logits)) of the chosen, normalized, x 1.5"),
    (r"P\.gate\.indices", "chosen experts [s, 6]: top-6 of sqrt(softplus(logits)) + gate.bias (DSpark: top 3)"),
    (r"P\.expert\.NNN\.x", "input rows of routed expert NNN [r, 5120]: the positions where gate.indices == NNN, in "
                           "ascending position order"),
    (r"P\.expert\.NNN\.w", "their routing weights [r, 1]"),
    (r"P\.expert\.NNN\.out", "w2((silu(min(w1 x, 10)) * clamp(w3 x, -10, 10)) * w) [r, 5120]; the MoE sums these in "
                             "FP32"),
    (r"P\.shared\.out", "shared expert output [s, 5120]"),
    (r"P\.ffn\.out", "MoE output: FP32 sum of routed outputs + shared, then BF16 [s, 5120]"),
    (r"P\.block\.x_out", "the stream leaving the block [s, 4, 5120]"),
    (r"P\.block\.pre_mix_out", "hc_ffn.pre, the next block's pre_mix [s, 4]"),
    (r"P\.engram\.x_in", "Engram input stream [s, 4, 5120] (layers 1, 14)"),
    (r"P\.engram\.hash_ids", "n-gram hash row ids into the layer's table [s, 24] (3 n-gram sizes x 8 heads)"),
    (r"P\.engram\.emb", "the table rows looked up, dequantized (FP8 x E8M0 per 32) to BF16 [s, 24, 256]"),
    (r"P\.engram\.out", "Engram output stream [s, 4, 5120]"),
    (r"final\.norm_in", "the last block's stream collapsed with its pre_mix [s, 5120]"),
    (r"final\.norm_out", "final RMSNorm [s, 5120]"),
    (r"final\.logits", "head logits of every position, FP32 [s, 129280]"),
    (r"dspark\.main_hidden", "mean over the 4 copies of the streams entering layers 37, 38, 39 (their block.x_in), "
                             "concatenated [s_main, 15360]"),
    (r"dspark\.input_id", "the token the draft block starts from (the target's latest greedy token)"),
    (r"dspark\.embed\.out", "embeddings of the draft block [5, 5120]: input_id then 4 noise tokens (128799)"),
    (r"dspark\.output_ids", "input_id then the 5 greedy draft tokens"),
    (r"dspark\.logits", "draft logits after the Markov-head bias [5, 129280]"),
    (r"dspark\.confidence", "the confidence head's outputs [5]"),
]
RUN = {
    "prompt_ids": "prompt token ids", "ids": "generated greedy token ids",
    "logits": "[steps, 129280] fp32: the model's own logits that picked ids[i] (scripts/compare.py format)",
    "prompt_logits": "[prompt, 129280] fp32: logits at every prompt position (row p predicts token p+1)",
    "step_s": "seconds per generation step on this Mac",
    "routes": "[positions, 40, 6] int16: experts chosen at every fed position and layer (prompt, then generated)",
    "route_weights": "[positions, 40, 6] fp32: their routing weights",
    "streams": "[positions, 40, 4, 5120] fp32: every layer's output stream at every fed position",
    "drafts": "[steps-1, 5]: DSpark drafts; drafts[s] proposes ids[s+2 .. s+6]",
    "mtp_routes": "[steps-1, 3, 5, 3] int16: DSpark stage routes (128 experts, top 3)",
}


def describe(key):
    k = re.sub(r"^(L\d\d|MTP\d)\.", "P.", key)
    k = re.sub(r"\.expert\.\d{3}\.", ".expert.NNN.", k)
    for pat, text in KEYS:
        if re.fullmatch(pat, k):
            return text
    return ""


def main():
    root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/mk-ref/dsv41-1214")
    out = ["# Golden data: DeepSeek-V4.1-Flash-1214, the official implementation on the Mac CPU",
           "",
           "Made by `ref/mac/make_golden.sh` (branch `mac-dsv41`, see `docs/mac/ref.md` there for how, and for the",
           "tolerances). The official `inference/model.py` of revision 1589ebaa with `ref/kernel.py`'s PyTorch kernels,",
           "on the CPU, greedy. All floating arrays are float32 holding the model's own values (BF16 activations are",
           "exact in float32). Shapes drop the batch dimension. A *call* is one `model.forward` (`prefill`: the whole",
           "prompt at once; `step`: one generated token; `prompt`: one prompt token in --stepwise runs) or one DSpark",
           "`forward_spec` (`spec`). Calls are numbered in order.",
           "",
           "Prompts (system \"You are a helpful assistant\", chat mode, the first prefill of the bench_suite samples of",
           "the same names): `en-story`, `chat`, `c-hashtable`.",
           "",
           "## Keys of the callNNN-KIND.npz files",
           "",
           "`P` is `L00`..`L39` (backbone layers recorded: 0, 1, 2, 8, 14, 20, 24, 37, 38, 39) or `MTP0`..`MTP2`",
           "(DSpark stages). In the first spec call (the seed) the stages only fill their KV windows: `MTP*.attn.x_in`",
           "and `.out` are then the unchanged stream.",
           "",
           "| key | meaning |", "|---|---|"]
    out += [f"| `{p.replace(chr(92), '')}` | {t} |" for p, t in KEYS]
    out += ["", "## Keys of run.npz", "", "| key | meaning |", "|---|---|"]
    out += [f"| `{k}` | {v} |" for k, v in RUN.items()]
    out += ["", "## Files", ""]
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        rel = os.path.relpath(path, root)
        if os.path.isdir(path) or rel.startswith("hf-meta/.cache") or rel == "README.md":
            continue
        size = os.path.getsize(path)
        line = f"- `{rel}` ({size / 2**20:.1f} MiB)"
        if path.endswith(".npz"):
            d = np.load(path)
            keys = [k for k in d.files if ".expert." not in k]
            n_exp = len({k.rsplit(".", 1)[0] for k in d.files if ".expert." in k})
            line += ": " + ", ".join(f"`{k}` {list(d[k].shape)}" for k in keys)
            if n_exp:
                line += f"; and {n_exp} routed expert calls (`P.expert.NNN.x/w/out`)"
        elif path.endswith("run.json"):
            j = json.load(open(path))
            line += f": the run's settings and text {j.get('text', '')!r}"
        elif path.endswith(".log"):
            line += ": the run's console output"
        elif "selfcompare" in rel:
            line += ": batched against stepwise (selfcompare.py, scripts/compare.py)"
        elif rel.startswith("hf-meta/"):
            line += ": fetched from the model repo at revision 1589ebaa before the download had it"
        out.append(line)
    open(os.path.join(root, "README.md"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
