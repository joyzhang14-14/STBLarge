"""What a route trace says about an expert cache: run.npz's routes [positions, layers, 6].

usage: route_stats.py RUN.npz [--from N]   (--from: first position counted, default the first generated one)
Prints, over the decode positions: distinct experts touched per layer and in all; the share of a token's 6 experts per
layer that the previous token also used; and the hit rate of an LRU cache of each size (in experts, all layers
sharing it) replayed over the trace, after a warm-up on the prompt.
"""
import argparse
import collections

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--from", dest="start", type=int, default=None)
    a = ap.parse_args()
    r = np.load(a.run)
    routes = r["routes"].astype(np.int64)
    start = len(r["prompt_ids"]) if a.start is None else a.start
    dec = routes[start:]
    n, L, k = dec.shape
    distinct = [len(np.unique(dec[:, l])) for l in range(L)]
    print(f"decode positions {n}, layers {L}, top-{k}")
    print(f"distinct experts per layer: min {min(distinct)} median {int(np.median(distinct))} max {max(distinct)}; "
          f"all layers {sum(distinct)} of {L * 384}")
    same = np.mean([len(set(dec[t, l]) & set(dec[t - 1, l])) / k for t in range(1, n) for l in range(L)])
    print(f"experts shared with the previous token: {100 * same:.1f}%")
    for cap in (1024, 2048, 3072, 4096, 5120, 6144, 8192):
        lru, hits, total = collections.OrderedDict(), 0, 0
        for t in range(len(routes)):
            for l in range(L):
                for e in routes[t, l]:
                    key = (l, int(e))
                    if key in lru:
                        lru.move_to_end(key)
                        hits += t >= start
                    else:
                        lru[key] = None
                        if len(lru) > cap:
                            lru.popitem(last=False)
                    total += t >= start
        print(f"  LRU {cap:5d} experts ({cap * 18.8 / 1000:5.1f} GB at 18.8 MB): hit rate {100 * hits / total:.1f}%, "
              f"misses per token {(total - hits) / n:.1f}")


if __name__ == "__main__":
    main()
