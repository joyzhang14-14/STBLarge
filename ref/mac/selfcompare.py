"""Compare two runs of run_ref_mac.py on the same prompt (typically batched prefill against --stepwise).

usage: selfcompare.py A_DIR B_DIR [--json OUT]
       selfcompare.py --pool X.json Y.json ... [--json OUT]   (pool the positions of several comparisons)
Prints, over every position both runs computed with the same input (all prompt positions, then generated positions up
to and including the first differing token):
- logits: max |dlogit|, max |dlogit| relative to the position's logit range, KL(A || B), top-1 agreement, A's margin;
- with --streams in both runs: per layer, the max |d| and the relative RMS difference of the residual stream
  (hc x dim) at each position, the worst over positions.
These are the official implementation's own differences when only the chunking of its computation changes: the
tolerance a reimplementation has to meet (docs/mac/ref.md).
"""
import argparse
import json
import os

import numpy as np


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def logit_stats(la, lb):
    la, lb = la.astype(np.float64), lb.astype(np.float64)
    pa, pb = log_softmax(la), log_softmax(lb)
    kl = (np.exp(pa) * (pa - pb)).sum(-1)
    d = np.abs(la - lb).max(-1)
    rng = la.max(-1) - la.min(-1)
    top = np.sort(la, -1)[:, -2:]
    ta = la.argmax(-1)
    at_top = np.abs(la[np.arange(len(la)), ta] - lb[np.arange(len(lb)), ta])
    return {"max_abs": d, "max_rel_range": d / rng, "at_top": at_top, "kl": kl, "top1_same": ta == lb.argmax(-1),
            "margin": top[:, 1] - top[:, 0]}


def table(per_pos):
    """The statistics of the technical report's Table A.1 over pooled positions."""
    d, t, kl, same = (np.asarray(per_pos[k], np.float64) for k in ("max_abs", "at_top", "kl", "top1_same"))
    q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    return {"positions": int(len(d)),
            "largest_logit_diff": {"median": q(d, 50), "p90": q(d, 90), "max": float(d.max())},
            "logit_diff_at_ref_top": {"median": q(t, 50), "p90": q(t, 90), "max": float(t.max())},
            "kl": {"median": q(kl, 50), "p90": q(kl, 90), "max": float(kl.max())},
            "top1_differs": {"count": int((1 - same).sum()), "fraction": float(1 - same.mean())}}


def print_table(t):
    print(f"pooled over {t['positions']} positions (technical report Table A.1 statistics):")
    for k in ("largest_logit_diff", "logit_diff_at_ref_top", "kl"):
        v = t[k]
        print(f"  {k:<22} median {v['median']:.4g}  p90 {v['p90']:.4g}  max {v['max']:.4g}")
    print(f"  top-1 differs          {t['top1_differs']['count']} ({100 * t['top1_differs']['fraction']:.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="run dir (or, with --pool, selfcompare JSON files)")
    ap.add_argument("b", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--pool", action="store_true", help="pool the per-position statistics of JSON files")
    a = ap.parse_args()
    if a.pool:
        per = {k: [] for k in ("max_abs", "at_top", "kl", "top1_same")}
        for f in [a.a, *a.b]:
            pp = json.load(open(f))["per_position"]
            for k in per:
                per[k] += pp[k]
        t = table(per)
        print_table(t)
        if a.json:
            json.dump(t, open(a.json, "w"), indent=1)
        return
    a.b = a.b[0]
    A, B = np.load(os.path.join(a.a, "run.npz")), np.load(os.path.join(a.b, "run.npz"))
    assert A["prompt_ids"].tolist() == B["prompt_ids"].tolist(), "prompts differ"
    n_prompt = len(A["prompt_ids"])
    ia, ib = A["ids"].tolist(), B["ids"].tolist()
    n = min(len(ia), len(ib))
    div = next((i for i in range(n) if ia[i] != ib[i]), None)
    n_gen = n if div is None else div + 1  # the position that picks token `div` still had the same input
    # prompt_logits[p] predicts token p + 1; logits[0] == prompt_logits[-1] (the last prompt position)
    la = np.concatenate([A["prompt_logits"], A["logits"][1:n_gen]])
    lb = np.concatenate([B["prompt_logits"], B["logits"][1:n_gen]])
    s = logit_stats(la, lb)
    out = {"prompt_positions": n_prompt, "generated_compared": n_gen, "first_token_difference": div,
           "logits": {k: {"max": float(np.max(v)), "mean": float(np.mean(v))} for k, v in s.items()
                      if k not in ("top1_same", "margin")},
           "top1_agreement": f"{int(s['top1_same'].sum())}/{len(s['top1_same'])}",
           "per_position": {k: s[k].astype(float).tolist() for k in ("max_abs", "at_top", "kl", "top1_same", "margin")}}
    out["table"] = table(out["per_position"])
    print(f"positions compared: {n_prompt} prompt + {n_gen - 1} generated; "
          f"first generated token difference: {div if div is not None else 'none'} of {n}")
    for p in range(len(la)):
        tag = f"prompt {p}" if p < n_prompt else f"gen {p - n_prompt + 1}"
        print(f"  {tag:>10}: max|dlogit| {s['max_abs'][p]:.4f} ({s['max_rel_range'][p]:.2e} of range)  "
              f"at top {s['at_top'][p]:.4f}  "
              f"KL {s['kl'][p]:.2e}  top1 {'same' if s['top1_same'][p] else 'DIFF'}  margin {s['margin'][p]:.3f}")
    print(f"worst: max|dlogit| {s['max_abs'].max():.4f}, mean {s['max_abs'].mean():.4f}; "
          f"KL max {s['kl'].max():.2e} mean {s['kl'].mean():.2e}; top-1 {out['top1_agreement']}")
    print_table(out["table"])
    if "streams" in A.files and "streams" in B.files:
        m = min(len(A["streams"]), len(B["streams"]), n_prompt + n_gen - 1)
        sa, sb = A["streams"][:m].astype(np.float64), B["streams"][:m].astype(np.float64)
        d = sa - sb  # [positions, layers, hc, dim]
        max_abs = np.abs(d).max((2, 3))
        rel = np.sqrt((d ** 2).mean((2, 3)) / (sa ** 2).mean((2, 3)))
        out["streams"] = {"positions": m, "per_layer_max_abs": max_abs.max(0).tolist(),
                          "per_layer_rel_rms_max": rel.max(0).tolist(), "per_layer_rel_rms_mean": rel.mean(0).tolist()}
        print("layer  max|d| stream  rel RMS (worst position)  rel RMS (mean)")
        for L in range(sa.shape[1]):
            print(f"  {L:>3}  {max_abs[:, L].max():12.4f}  {rel[:, L].max():.2e}  {rel[:, L].mean():.2e}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
