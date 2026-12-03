"""Greedy generation with the STBLarge engine (libstbl.so), saved for comparison with ref/run_ref.py (scripts/compare.py):
OUT.npz holds prompt_ids, ids, logits [token][vocab], text and passes (JSON).

usage: run.py OUT.npz --prompt TEXT [--system TEXT] [--tokens N] [--ctx N] [--experts N] [--spec] [--reserve GIB]
                  [--model DIR]
The engine, the official tokenizer and the model's chat format (model_registry.py: stbl/models/<model_type>/) read the
checkpoint directory (--model, else STBL_OFFICIAL, else the default model's, ~/models/DeepSeek-V4.1-Flash-1017). The
prompt is fed layer by layer (stbl_prefill; from 64 tokens, STBL_PF_MIN) or, with STBL_PREFILL_LAYERWISE=0, 8 positions per forward. --spec decodes with the DSpark draft head (the checkpoint's
mtp.* layers, STBL_DSPARK=1): each pass verifies the token and its 5 drafts in one
forward and keeps the agreeing prefix; the greedy output is the same as without it. --conf T verifies drafts
while their confidence logit is >= T; --conf auto picks each pass's draft count that minimises the expected
time per token: drafts are accepted with p = sigmoid(1.15 conf - 0.1) (fitted on 96 prompts of 21 kinds,
measured 2026-11-06, the same across kinds), and the verify time is fitted per run as
a + s * positions (exponentially forgotten, with a fixed prior), so its expert reads are priced in. The engine applies that
rule draft by draft (stbl_draft_auto; STBL_DRAFT_LAZY=0: here, after a full draft) and skips the drafts it will not verify.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_registry  # noqa: E402

CKPT = model_registry.default_dir()
# Memory left to other programs (--reserve GIB, default 0): the expert cache takes all the memory it can, less the engine's
# own headroom (STBL_CACHE_HEADROOM_GIB, by default 4 GiB plus 4 KiB per position of ctx: kTurboBaseGiB, kHostPerPos in
# core/engine_types.h) and less --reserve GiB more. Same output either way. --mode is the older form: turbo = --reserve 0;
# agent (15 GiB left free in all, serve.py's default) = --reserve 11 GiB less 4 KiB per position of ctx (agent_reserve).
TURBO_BASE_GIB, HOST_PER_POS = 4.0, 4096  # = kTurboBaseGiB, kHostPerPos


def use_model(path):
    """Points CKPT at the official checkpoint directory; exits with a hint when it is not there."""
    global CKPT
    CKPT = os.path.expanduser(path)
    if not os.path.isfile(os.path.join(CKPT, "config.json")):
        name = os.path.basename(os.path.abspath(CKPT))  # a model's own directory name names its repo
        repos = [v["repo"] for v in model_registry.MODELS.values() if os.path.basename(os.path.expanduser(v["dir"])) == name]
        repos = repos or [v["repo"] for v in model_registry.MODELS.values()]
        sys.exit(f"stblarge: no model in {CKPT} (config.json missing): give the directory that holds it, or its Hugging Face repo "
                 f"id ({' or '.join(repos)}), which is downloaded if needed (README, \"Use it\")")
    return CKPT


class Tok:
    """The checkpoint's tokenizer (tokenizer.json, through the tokenizers package as transformers' fast tokenizer runs it:
    no clean-up of spaces, special tokens kept when decoding), with the few calls the frontends use. eos_token_id: the
    tokenizer_config's eos_token (else generation_config's first), which closes a cut turn; eos_ids: it and every
    generation_config eos_token_id, any of which ends a generation (GLM-5.3-Flash lists three)."""

    def __init__(self, ckpt):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json"))

        def cfg(name):
            path = os.path.join(ckpt, name)
            if not os.path.isfile(path):
                return {}
            with open(path) as f:
                return json.load(f)
        gen = cfg("generation_config.json").get("eos_token_id")
        ids = gen if isinstance(gen, list) else [] if gen is None else [gen]
        eos = cfg("tokenizer_config.json").get("eos_token")
        if eos is None and not ids:
            sys.exit(f"{ckpt}: no eos_token in tokenizer_config.json nor eos_token_id in generation_config.json")
        self.eos_token_id = ids[0] if eos is None else self.t.token_to_id(eos["content"] if isinstance(eos, dict) else eos)
        self.eos_ids = frozenset([self.eos_token_id, *ids])

    def encode(self, text, add_special_tokens=True):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def convert_tokens_to_ids(self, token):
        return self.t.token_to_id(token)


def own_headroom(ctx):
    """The engine's default headroom at ctx, in GiB, as core/engine_load.cu computes it."""
    return TURBO_BASE_GIB + ctx * HOST_PER_POS / 2**30


def agent_reserve(ctx):
    """--mode agent's --reserve at ctx: the 15 GiB it left free (STBL_CACHE_HEADROOM_GIB=15) less the engine's own headroom."""
    return 15 - own_headroom(ctx)


def reserve_arg(s):
    """--reserve's type: GiB, a finite number >= 0."""
    try:
        v = float(s)
    except ValueError:
        v = math.nan
    if not (v >= 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError(f"{s!r} is not a number of GiB >= 0")
    return v


def apply_reserve(reserve, mode, ctx, default="turbo"):
    """Sets the engine's headroom for --reserve (before stbl_open): STBL_CACHE_HEADROOM_GIB = the headroom it has (that
    variable, else the default at ctx) + reserve; 0 sets nothing. reserve None: --mode's (else `default`'s) value, with a line
    on stderr when --mode was given; agent adds nothing to a headroom already in the environment, as it did. Returns it."""
    if reserve is None:
        m = mode or default
        reserve = agent_reserve(ctx) if m == "agent" and "STBL_CACHE_HEADROOM_GIB" not in os.environ else 0.0
        if mode:
            print(f"stbl: --mode {mode} is the older form of --reserve {reserve:.17g} (at ctx {ctx})", file=sys.stderr, flush=True)
    if reserve:
        hr = os.environ.get("STBL_CACHE_HEADROOM_GIB")
        os.environ["STBL_CACHE_HEADROOM_GIB"] = repr((float(hr) if hr else own_headroom(ctx)) + reserve)
    return reserve


class VerifyCost:
    """Verify seconds ~ a + s * positions: weighted least squares over the run's passes (weights decay by
    `keep` per pass) plus a fixed prior of `prior` passes at 2 and at 4 positions."""

    def __init__(self, a=0.10, s=0.025, prior=2.0, keep=0.97):
        self.keep, self.sums = keep, [0.0] * 5
        self.prior = [0.0] * 5
        for n in (2, 4):
            self._add(self.prior, n, a + s * n, prior)

    @staticmethod
    def _add(acc, n, t, w):
        for i, v in enumerate((w, w * n, w * n * n, w * t, w * n * t)):
            acc[i] += v

    def add(self, n, t):
        self.sums = [v * self.keep for v in self.sums]
        self._add(self.sums, n, t, 1.0)

    def fit(self):
        w, wn, wnn, wt, wnt = (x + y for x, y in zip(self.sums, self.prior))
        s = max((w * wnt - wn * wt) / (w * wnn - wn * wn), 0.0)
        return (wt - s * wn) / w, s


def drafts_to_verify(conf, cost, draft_s):
    """The draft count 0..len(conf) (the drafts stbl_draft gave) with the least expected seconds per generated token.
    Acceptance sigmoid(1.15 conf - 0.1): DSpark's fit, the engine's DraftCalib acc_a / acc_b."""
    a, s = cost.fit()
    best, acc, tokens = (float("inf"), 0), 1.0, 1.0
    for n in range(len(conf) + 1):
        if n:
            acc *= 1 / (1 + math.exp(-(1.15 * conf[n - 1] - 0.1)))
            tokens += acc
        per_token = (draft_s + a + s * (n + 1)) / tokens
        if per_token < best[0]:
            best = (per_token, n)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--experts", type=int, default=0)  # 0: sized from free memory
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--conf", default="auto",
                    help="--spec: verify drafts only while the draft head's confidence logit is >= this (at least one), or auto")
    mem = ap.add_mutually_exclusive_group()
    mem.add_argument("--reserve", type=reserve_arg, metavar="GIB",
                     help="GiB of memory left to other programs beyond the engine's own headroom (default 0: the largest expert cache)")
    mem.add_argument("--mode", choices=["turbo", "agent"], help="older form of --reserve: turbo = 0, agent = 11 less 4 KiB per position of ctx")
    ap.add_argument("--model", default=CKPT, help=f"official checkpoint directory (default: STBL_OFFICIAL or {CKPT})")
    a = ap.parse_args()
    use_model(a.model)
    apply_reserve(a.reserve, a.mode, a.ctx)
    auto = a.conf == "auto"
    a.conf = 0.0 if auto else float(a.conf)
    if a.spec:
        os.environ.setdefault("STBL_DSPARK", "1")

    fmt = model_registry.Format(CKPT)
    tok = Tok(CKPT)
    messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
    ids = tok.encode(fmt.encode(messages, "chat"))

    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_timing.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.stbl_lookahead.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_alt.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_lazy.argtypes = [ctypes.c_void_p]
    lib.stbl_draft_auto.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_double]
    lib.stbl_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]

    def step_n(toks):  # -> (logits [n][vocab], greedy next tokens)
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = np.empty((len(toks), vocab), np.float32)
        if lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.ctypes.data), nx) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return buf, list(nx)

    def snapshot():
        sec = (ctypes.c_double * 16)()
        n = lib.stbl_timing(m, sec, 16)
        hits, misses = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(m, ctypes.byref(hits), ctypes.byref(misses))
        return list(sec[:n]), hits.value, misses.value
    err = ctypes.create_string_buffer(512)
    t0 = time.time()
    m = lib.stbl_open(CKPT.encode(), a.ctx, a.experts, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    print(f"stbl: loaded in {time.time() - t0:.0f}s, prompt {len(ids)} tokens", flush=True)

    logits = np.empty(vocab, np.float32)
    t0 = time.time()
    if os.environ.get("STBL_PREFILL_LAYERWISE", "1") not in ("", "0"):
        lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        nxt = lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), ctypes.c_void_p(logits.ctypes.data))
        if nxt < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    else:
        for p in range(0, len(ids), 8):
            buf, nx = step_n(ids[p:p + 8])
        logits[:] = buf[-1]
        nxt = nx[-1]
    print(f"stbl: prefill {len(ids) / (time.time() - t0):.2f} tok/s", flush=True)
    before = snapshot()
    out_ids, all_logits = [], []
    t0 = time.time()
    passes, t_draft, t_verify, pass_log = 0, 0.0, 0.0, []
    cost, draft_avg = VerifyCost(), 0.022
    lazy = auto and lib.stbl_draft_lazy(m)
    while a.spec and len(out_ids) < a.tokens:  # out_ids[-1] / logits: the newest token and what chose it
        if not out_ids:
            out_ids.append(nxt), all_logits.append(logits.copy())
        if out_ids[-1] in tok.eos_ids:
            break
        d, conf = (ctypes.c_int * 7)(), (ctypes.c_float * 7)()  # 7: DSpark's long block (STBL_DRAFT_EXT); the json keeps 7
        t1 = time.time()
        if lazy:
            n_d = lib.stbl_draft_auto(m, out_ids[-1], d, conf, *cost.fit(), draft_avg)
            if n_d < 0:
                sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
            draft_avg = 0.9 * draft_avg + 0.1 * (time.time() - t1)
        elif (nb := lib.stbl_draft(m, out_ids[-1], d, conf)) < 0:  # nb: the drafter's block (DSpark: 5)
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        t2 = time.time()
        if auto and not lazy:
            draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            n_d = drafts_to_verify(list(conf)[:nb], cost, draft_avg)
        elif not auto:
            n_d = 1
            while n_d < nb and conf[n_d] >= a.conf:
                n_d += 1
            if conf[0] < a.conf:
                n_d = 1
        buf, g = step_n([out_ids[-1]] + list(d)[:n_d])
        if auto:
            cost.add(n_d + 1, time.time() - t2)
        t_draft, t_verify = t_draft + t2 - t1, t_verify + time.time() - t2
        k = 0
        while k < n_d and d[k] == g[k]:
            k += 1
        if os.environ.get("STBL_DRAFT_ALT", "0") not in ("", "0"):  # runner-ups and the token the first miss wanted
            alt = (ctypes.c_int * 8)()
            lib.stbl_draft_alt(m, alt)
            pass_log.append((list(conf), n_d, k, list(alt)[:nb], g[k] if k < n_d else -1))
        elif os.environ.get("STBL_DRAFT_TOPK"):  # the drafts and the verify's greedy tokens
            pass_log.append((list(conf), n_d, k, list(d), list(g)))
        else:
            pass_log.append((list(conf), n_d, k))
        if lib.stbl_rollback(m, k + 1) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        passes += 1
        for q in range(k + 1):
            out_ids.append(g[q]), all_logits.append(buf[q].copy())
            print(f"stbl: step {len(out_ids) - 1} token {g[q]} {tok.decode([g[q]])!r}", flush=True)
            if g[q] in tok.eos_ids:
                break
    if a.spec:
        del out_ids[a.tokens:], all_logits[a.tokens:]
        print(f"stbl: spec {passes} passes, {(len(out_ids) - 1) / max(passes, 1):.2f} tokens per pass; per pass "
              f"draft {t_draft / max(passes, 1) * 1000:.0f} ms, verify {t_verify / max(passes, 1) * 1000:.0f} ms", flush=True)
        dh, dm = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh), ctypes.byref(dm))
        print(f"stbl: draft experts hit {dh.value} miss {dm.value} ({dm.value / max(passes, 1):.2f} misses/pass)", flush=True)
        if auto:
            ca, cs = cost.fit()
            print(f"stbl: conf auto: verify ~ {ca * 1000:.0f} + {cs * 1000:.1f} ms x positions at the end; drafts verified "
                  f"{sum(p[1] for p in pass_log) / max(passes, 1):.2f} per pass", flush=True)
    for step in range(0 if a.spec else a.tokens):
        out_ids.append(nxt)
        all_logits.append(logits.copy())
        print(f"stbl: step {step} token {nxt} {tok.decode([nxt])!r}", flush=True)
        if nxt in tok.eos_ids or step == a.tokens - 1:
            break
        nxt = lib.stbl_step(m, nxt, ctypes.c_void_p(logits.ctypes.data))
        if nxt < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    dt = time.time() - t0
    after = snapshot()
    steps = max(len(out_ids) - 1, 1)
    print(f"stbl: generation {steps / dt:.2f} tok/s, experts hit {after[1]} miss {after[2]}"
          f" (generation: {(after[2] - before[2]) / steps:.1f} misses/token)", flush=True)
    if os.environ.get("STBL_TIMING", "0") not in ("", "0"):
        names = ["hc/norm", "engram", "attention", "router", "expert read", "expert compute", "shared expert", "head",
                 "attention per position"]
        per = [(a_ - b_) / steps * 1000 for a_, b_ in zip(after[0], before[0])]
        print("stbl: timing ms/token " + "  ".join(f"{n} {v:.1f}" for n, v in zip(names, per))
              + f"  total {sum(per):.1f}", flush=True)
    if os.environ.get("STBL_LOOKAHEAD", "0") not in ("", "0"):
        la = (ctypes.c_uint64 * 4)()
        lib.stbl_lookahead(m, la)
        print(f"stbl: lookahead top {os.environ['STBL_LOOKAHEAD']}: uncached guesses {la[0]}, routed {la[1]}"
              f" ({la[1] / max(la[0], 1):.0%}); misses {la[2]}, guessed {la[3]} ({la[3] / max(la[2], 1):.0%})", flush=True)
    if os.environ.get("STBL_DSGUESS", "0") not in ("", "0"):
        lib.stbl_dsguess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nl = 40  # V4.1-Flash layers
        dg = (ctypes.c_uint64 * (6 * nl))()
        lib.stbl_dsguess(m, dg)
        for a0 in range(0, nl, 10):
            t = [sum(dg[l * 6 + i] for l in range(a0, min(a0 + 10, nl))) for i in range(6)]
            print(f"stbl: dsguess top {os.environ['STBL_DSGUESS']} layers {a0}-{min(a0 + 10, nl) - 1}: draft guesses {t[0]}, routed {t[1]}"
                  f" ({t[1] / max(t[0], 1):.0%}), covering {t[1] / max(t[2], 1):.0%} of {t[2]} routed; stale guesses {t[3]},"
                  f" routed {t[4]} ({t[4] / max(t[3], 1):.0%}); either covers {t[5] / max(t[2], 1):.0%}", flush=True)
    if os.environ.get("STBL_PREFETCH", "5") not in ("", "0"):
        pf = (ctypes.c_uint64 * 4)()
        lib.stbl_prefetch(m, pf)
        print(f"stbl: prefetch top {os.environ.get("STBL_PREFETCH", "5")}: issued {pf[0]}, routed and landed {pf[1]},"
              f" routed while reading {pf[2]}, cancelled {pf[3]}", flush=True)
    with open(a.out, "wb") as f:  # a file object: np.savez keeps the name as given
        np.savez(f, prompt_ids=np.array(ids, np.int64), ids=np.array(out_ids, np.int64), logits=np.stack(all_logits),
                 text=np.array(tok.decode(out_ids)), passes=np.array(json.dumps(pass_log)))
    print("stbl: text", repr(tok.decode(out_ids)))
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    lib.stbl_close(m)  # writes STBL_TRACE, flushes the dumps


if __name__ == "__main__":
    main()
