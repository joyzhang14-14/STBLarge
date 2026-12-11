#!/usr/bin/env python3
"""Replay STBL_DUMP_ROUTES traces against pretend expert caches.

A trace is bare int32: for each forward pass, for each layer, n positions x K routed expert ids. The base engine
(SUITE_NOSPEC=1) decodes one position a pass; a prompt under 64 tokens goes in through the decode path, 8 positions a
pass. So a trace of P prompt tokens and G decoded positions is passes of 8, 8, ..., P % 8, then G passes of 1.

Usage: replay.py --model MODEL_DIR NAME:PROMPT_TOKENS:FILE [...]  (the traces are replayed one after another, the cache kept
between them; MODEL_DIR/config.json gives the layer, routed-expert and top-k counts). The cache sizes in main() and SLOT_MIB
are those of the author's DeepSeek-V4.1-Flash runs.
"""
import json
import os
import sys
from collections import OrderedDict, Counter

import numpy as np

if sys.argv[1:2] != ["--model"] or len(sys.argv) < 3:
    sys.exit("replay.py: --model MODEL_DIR first (its config.json gives the layer, expert and top-k counts)")
_cfg = json.load(open(os.path.join(sys.argv[2], "config.json")))
_cfg = _cfg.get("text_config", _cfg)
LAYERS, K, EXPERTS = _cfg["num_hidden_layers"], _cfg["num_experts_per_tok"], _cfg["n_routed_experts"]
del sys.argv[1:3]
SLOT_MIB = 17.9  # DeepSeek-V4.1-Flash's expert slot


def passes(path, prompt):
    a = np.fromfile(path, dtype=np.int32)
    per = LAYERS * K
    assert a.size % per == 0, (path, a.size)
    total = a.size // per
    sizes = [8] * (prompt // 8) + ([prompt % 8] if prompt % 8 else []) + [1] * (total - prompt)
    assert sum(sizes) == total
    at = 0
    for i, n in enumerate(sizes):
        blk = a[at:at + n * per].reshape(LAYERS, n, K)
        at += n * per
        yield i >= len(sizes) - (total - prompt), n, blk  # (is a decode pass, positions, ids [layer][pos][K])


class Lru:
    def __init__(self, slots):
        self.slots, self.d = slots, OrderedDict()

    def use(self, key):
        """True on a hit."""
        if key in self.d:
            self.d.move_to_end(key)
            return True
        self.d[key] = 1
        if len(self.d) > self.slots:
            self.d.popitem(last=False)
        return False


def run(traces, slots, remote=frozenset()):
    """Per trace: decode tokens, misses, first-touch misses, routed uses in decode, uses served by `remote`."""
    cache, seen, out = Lru(slots), set(), []
    for name, prompt, path in traces:
        tok = miss = first = uses = rem = 0
        for dec, n, blk in passes(path, prompt):
            tok += dec
            for il in range(LAYERS):
                for e in np.unique(blk[il]):
                    key = il * EXPERTS + int(e)
                    if dec:
                        uses += 1
                    if key in remote:
                        rem += dec
                        continue
                    hit = cache.use(key)
                    if dec and not hit:
                        miss += 1
                        first += key not in seen
                    seen.add(key)
        out.append((name, tok, miss, first, uses, rem))
    return out


def popularity(traces):
    c = Counter()
    for _, prompt, path in traces:
        for _, _, blk in passes(path, prompt):
            for il in range(LAYERS):
                for e in np.unique(blk[il]):
                    c[il * EXPERTS + int(e)] += 1
    return c


def show(title, res):
    print(title)
    for name, tok, miss, first, uses, rem in res:
        print(f"    {name:14s} misses/token {miss / tok:6.2f}   first-touch {first / tok:5.2f}   re-read {(miss - first) / tok:5.2f}"
              + (f"   on the worker {100 * rem / uses:4.1f}% of uses" if rem else ""))


def main():
    traces = [(a.split(":")[0], int(a.split(":")[1]), a.split(":")[2]) for a in sys.argv[1:]]
    total = LAYERS * EXPERTS
    pop = popularity(traces)
    touched = len(pop)
    print(f"{total} experts in the model; {touched} ({100 * touched / total:.0f}%) used at least once across these traces")
    ranked = [k for k, _ in pop.most_common()]
    allu = sum(pop.values())
    for frac in (0.25, 0.4, 0.5, 0.8):
        top = sum(pop[k] for k in ranked[:int(total * frac)])
        print(f"    the {int(frac * 100)}% most used experts take {100 * top / allu:.1f}% of all uses")
    one = 6098          # the head's cache on one Spark (this run's log)
    worker = 6400       # a worker with no resident weights: about 112 GiB of 17.9 MiB experts (assumed)
    print()
    show(f"one Spark, cache {one} slots ({one * SLOT_MIB / 1024:.0f} GiB), each sample cold:", [run([t], one)[0] for t in traces])
    show(f"one Spark, cache {one} slots, samples back to back (cache kept):", run(traces, one))
    show(f"pooled memory, {one + worker} slots as one cache, each sample cold:", [run([t], one + worker)[0] for t in traces])
    show(f"pooled memory, {one + worker} slots, samples back to back:", run(traces, one + worker))
    # expert worker: a fixed set resident on the worker, the head's cache for the rest
    parity = frozenset(k for k in range(total) if (k % EXPERTS) % 12 < 5)  # 5 of every 12 ids: 6,400 experts, no trace needed
    show(f"expert worker, fixed set by id (5 of 12, {len(parity)} experts), head cache {one}, each sample cold:",
         [run([t], one, parity)[0] for t in traces])
    show("  same, samples back to back:", run(traces, one, parity))
    # by popularity, measured on the other traces (leave one out), every second rank so both sides get hot ones
    res = []
    for i, t in enumerate(traces):
        others = popularity(traces[:i] + traces[i + 1:])
        rk = [k for k, _ in others.most_common()]
        rk += [k for k in range(total) if k not in others]
        res.append(run([t], one, frozenset(rk[1:2 * worker:2]))[0])
    show(f"expert worker, fixed set = every second expert by use on the OTHER samples ({worker}), head cache {one}, each cold:", res)


if __name__ == "__main__":
    main()
