"""Golden Engram hashes from the official implementation (the checkpoint's inference/engram.py), for test_hash.

usage: python make_golden.py CKPT META OUT.bin [SEED]
Needs numpy, torch, sympy and tokenizers < 0.23 (1.0 dropped get_vocab_size). The token map comes from the
checkpoint's tokenizer.json through the official build_compressed_token_map when it is there, else from META (stbl/meta/*.engram, which ckpt_meta.py made with the
same function). The primes and multipliers are the official functions' (EngramLayout.from_args,
compute_hash_multipliers) and are written too, so the test checks META's against them.

OUT: little-endian, header "ENGH" u32 version 1, u32 layers, u32 cols, u32 n_seq, u32 n_primes, u32 n_mult,
u64 primes[n_primes], u64 multipliers[n_mult], u64 pad_id; then per sequence: u32 len, u32 n_chunks,
u32 chunk_len[n_chunks], i64 token_ids[len] (-1: dead / image position), u64 hashes[len][layers][cols].
"""

import importlib.util
import json
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch


def main():
    ckpt, meta, out = sys.argv[1:4]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    spec = importlib.util.spec_from_file_location("official_engram", os.path.join(ckpt, "inference", "engram.py"))
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    args = SimpleNamespace(**cfg, max_batch_size=1, max_seq_len=4096, engram_pad_id=cfg["engram_pad_token_id"])
    layout = eng.EngramLayout.from_args(args)

    tok_path = os.path.join(ckpt, "tokenizer.json")
    if os.path.exists(tok_path):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tok_path)

        class Tok:
            backend_tokenizer = tok

            def __len__(self):
                return tok.get_vocab_size(with_added_tokens=True)

        token_map, vocab = eng.build_compressed_token_map(Tok())
        source = "tokenizer.json"
        with open(meta) as f:  # META's map (what the engine uses) must be the official one
            for line in f:
                if line.startswith("engram.token_map "):
                    meta_map = [int(x) for x in line.split()[1:]]
        same = meta_map == list(token_map)
        print(f"META token map {'equals' if same else 'DIFFERS from'} the official map from tokenizer.json", file=sys.stderr)
        if not same:
            sys.exit(1)
    else:
        token_map = None
        with open(meta) as f:
            for line in f:
                if line.startswith("engram.token_map "):
                    token_map = [int(x) for x in line.split()[1:]]
        vocab = max(token_map) + 1
        source = "meta"
    assert vocab == cfg["engram_compressed_vocab_size"], vocab
    print(f"token map from {source}: {len(token_map)} tokens, {vocab} compressed ids", file=sys.stderr)

    class FakeTok:  # NgramHashState.__init__ calls build_compressed_token_map(tokenizer): hand it the map made above
        pass

    real_build = eng.build_compressed_token_map
    eng.build_compressed_token_map = lambda _tok: (token_map, vocab)
    state = eng.NgramHashState(args, layout, FakeTok())
    eng.build_compressed_token_map = real_build

    primes = [p for layer in layout.primes for per in layer for p in per]
    mult = state.multipliers.flatten().tolist()
    nl, cols = len(layout.layer_ids), (layout.max_ngram_size - 1) * layout.n_heads

    rng = np.random.default_rng(seed)
    seqs = []
    vocab_size = cfg["vocab_size"]
    # tokens whose compressed ids collide (normalize alike), to hash equal n-grams from different token ids
    inv = {}
    for t, c in enumerate(token_map):
        inv.setdefault(c, []).append(t)
    collide = [ts for ts in inv.values() if len(ts) > 1]
    for s in range(48):
        n = int(rng.integers(1, 200))
        kind = s % 6
        if kind == 0:
            ids = rng.integers(0, vocab_size, n)
        elif kind == 1:  # a small alphabet: repeated n-grams
            ids = rng.choice(rng.integers(0, vocab_size, 5), n)
        elif kind == 2:  # the pad token and specials
            ids = rng.choice([0, 1, 2, 3, int(rng.integers(0, vocab_size))], n)
        elif kind == 3:  # colliding compressed ids
            ids = np.array([collide[int(rng.integers(0, len(collide)))][int(rng.integers(0, 2))] for _ in range(n)])
        elif kind == 4:  # the top of the vocab
            ids = rng.integers(vocab_size - 300, vocab_size, n)
        else:
            ids = rng.integers(0, vocab_size, n)
        ids = ids.astype(np.int64)
        dead = np.zeros(n, dtype=bool)
        if s % 4 == 3 and n > 4:  # an image span
            a = int(rng.integers(0, n - 1))
            b = int(rng.integers(a + 1, min(n, a + 12) + 1))
            dead[a:b] = True
        # prefill / decode split into chunks, as the cache carries it
        chunks, left = [], n
        while left:
            c = int(min(left, rng.integers(1, 40) if s % 2 else left))
            chunks.append(c)
            left -= c
        hashes, start = [], 0
        for c in chunks:
            inp = torch.tensor(ids[start : start + c]).unsqueeze(0)
            mask = None if not dead.any() else torch.tensor(~dead[start : start + c]).unsqueeze(0)
            hashes.append(state(inp, start, mask)[0])
            start += c
        h = torch.cat(hashes, 0)  # [n, layers, cols]
        assert h.shape == (n, nl, cols)
        seqs.append((np.where(dead, -1, ids), chunks, h.numpy().astype(np.uint64)))

    with open(out, "wb") as f:
        f.write(b"ENGH" + struct.pack("<6I", 1, nl, cols, len(seqs), len(primes), len(mult)))
        f.write(struct.pack(f"<{len(primes)}Q", *primes))
        f.write(struct.pack(f"<{len(mult)}Q", *mult))
        f.write(struct.pack("<Q", int(state.pad_id)))
        for ids, chunks, h in seqs:
            f.write(struct.pack("<2I", len(ids), len(chunks)))
            f.write(struct.pack(f"<{len(chunks)}I", *chunks))
            f.write(ids.astype("<i8").tobytes())
            f.write(h.astype("<u8").tobytes())
    print(f"{len(seqs)} sequences, {sum(len(s[0]) for s in seqs)} positions -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
