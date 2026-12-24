"""Position-by-position comparison of two prefill logit dumps (STBL_MAC_PREFILL_DUMP).

  python scripts/ane/compare_logits.py REF.bin OTHER.bin [vocab]
Reports top-1 agreement, how often each one's top-1 is in the other's top-5, the logit differences (max |d| and mean |d|
over the vocabulary, median and max over positions), and the KL divergence KL(ref || other) of the softmax.
"""
import sys
import numpy as np

def load(path, V):
    raw = np.fromfile(path, dtype=np.uint8)
    rec = 4 + 2 * V
    n = len(raw) // rec
    raw = raw[: n * rec].reshape(n, rec)
    pos = raw[:, :4].copy().view(np.int32).ravel()
    lg = raw[:, 4:].copy().view(np.float16).astype(np.float32)
    return pos, lg

def main():
    V = int(sys.argv[3]) if len(sys.argv) > 3 else 129280
    pa, a = load(sys.argv[1], V)
    pb, b = load(sys.argv[2], V)
    common = np.intersect1d(pa, pb)
    ia = {p: i for i, p in enumerate(pa)}; ib = {p: i for i, p in enumerate(pb)}
    a = a[[ia[p] for p in common]]; b = b[[ib[p] for p in common]]
    ta, tb = a.argmax(1), b.argmax(1)
    top5a = np.argsort(-a, 1)[:, :5]; top5b = np.argsort(-b, 1)[:, :5]
    agree = (ta == tb).mean()
    in5 = np.mean([tb[i] in top5a[i] for i in range(len(ta))])
    d = np.abs(a - b)
    maxd, meand = d.max(1), d.mean(1)
    la = a - a.max(1, keepdims=True); lb = b - b.max(1, keepdims=True)
    pa_ = np.exp(la); pa_ /= pa_.sum(1, keepdims=True)
    lpa = la - np.log(np.exp(la).sum(1, keepdims=True)); lpb = lb - np.log(np.exp(lb).sum(1, keepdims=True))
    kl = (pa_ * (lpa - lpb)).sum(1)
    # margin of the reference's top-1 over its second: flips should happen only where it is small
    s = np.sort(a, 1); margin = s[:, -1] - s[:, -2]
    flips = np.where(ta != tb)[0]
    print(f"{len(common)} positions: top-1 agreement {agree * 100:.2f}% ({len(flips)} differ), other's top-1 in ref's top-5 {in5 * 100:.2f}%")
    print(f"  max |logit diff| per position: median {np.median(maxd):.3f}, p99 {np.percentile(maxd, 99):.3f}, max {maxd.max():.3f}")
    print(f"  mean |logit diff| per position: median {np.median(meand):.4f}, max {meand.max():.4f}")
    print(f"  KL(ref||other): median {np.median(kl):.2e}, p99 {np.percentile(kl, 99):.2e}, max {kl.max():.2e}")
    if len(flips):
        print(f"  ref's top-1 margin where they differ: median {np.median(margin[flips]):.3f}, max {margin[flips].max():.3f} (all positions: median {np.median(margin):.3f})")

if __name__ == "__main__":
    main()
