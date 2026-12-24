# The Mac engine: C interface, step, memory, budget, build (module `engine`)

This is the integration contract of the Metal engine for DeepSeek-V4.1-Flash-1214 (`docs/mac/PLAN.md`). It says which
functions of `stbl/stbl.h` the Python front end calls and what each must do, how one decode step and one speculative
round run on Metal, how memory is split, where the 45 ms per token goes, and what each other module must provide.

Status (2026-12-19, integration): every module is in (`make -C stbl/mac modules`: stubs none; core from its sources in
the tree, which have no module.mk). `stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214 -p Hello` answers "Hello! How can
I help you today?" (without the drafter, `STBL_DSPARK=0`, and a 6 GiB expert cache: this agent's 20 GB memory budget;
the drafter's path is built but not run end to end here). Against the official implementation's golden runs
(`tests/mac/engine/golden.py`, section 9) the logits are within about the official implementation's own spread, and
every generated position but two near ties picks the golden token.

## 1. The C interface the front end calls

How the library is found: `stbl/run.py` defines `LIB` as `stbl/libstbl.dylib` on macOS (`stbl/libstbl.so` elsewhere).
`run.py`, `cli.py` (`stblarge run`, `stblarge list`), `serve.py` (`--lib` default) and `doctor.py` use it; `run.check_lib`
says to build it with `make -C stbl/mac`. Everything goes through `ctypes.CDLL` with the argtypes those files set, so the
names and C signatures are exactly `stbl/stbl.h`'s. The dylib exports all 69 functions of `stbl.h`
(`tests/mac/engine/test_api.py` checks it), because `serve.py` binds some with `getattr` at load and
`scripts/bench_suite.py` with `hasattr`.

Who calls what, for this model (`grep -o "stbl_[a-z_0-9]*"` over each file, then read at the call):

- `stblarge run MODEL -p PROMPT` and the terminal chat: `cli.chat` -> `serve.Engine` (the same object `stblarge serve`
  uses) -> `chat_cli.run`. So `run` needs everything `serve.Engine` binds.
- `stblarge serve`: `serve.Engine` (`STBL_DSPARK=1` by default, so the drafter is on).
- `stbl/run.py` (the comparison tool for `scripts/compare.py`).
- `scripts/bench_suite.py` (the speed target's measurement; it sets `STBL_DSPARK=1`).

Required means the path fails without it. R: `stblarge run` / `serve`; P: `run.py`; B: `bench_suite.py`.

| Function | Used by | Semantics (stbl.h, core/engine_api.cu) | Mac status |
|---|---|---|---|
| `stbl_open(path, ctx, expert_slots, err, errlen)` | R P B | Load the checkpoint; ctx = max positions; expert_slots <= 0: size the cache from memory. NULL + err on failure. Reads `STBL_*` switches. | required; implemented (engine/api.mm `load`): config, modules, cache sizing under the memory cap (section 3) |
| `stbl_vocab`, `stbl_dim`, `stbl_error`, `stbl_pos` | R P B | vocab 129,280; dim 5,120; last error text; next position | implemented |
| `stbl_step(m, token, logits)` | P | one position; fp32 logits if not NULL; returns argmax or -1 | required; implemented over `forward` |
| `stbl_step_n(m, tokens, n<=8, logits, next)` | R P B | n positions in one pass, bit for bit as n steps; `next[j]` greedy after j | required; implemented (the verify forward, section 2) |
| `stbl_prefill(m, tokens, n, logits)` | R P B | any n; last position's logits; returns greedy token; afterwards rollback has nothing to drop | required; implemented: `prefill::run` when the prefill module is in and n >= its minimum, else forwards of 8 |
| `stbl_rollback(m, keep)` | R P B | keep the first `keep` positions of the last `stbl_step_n` | required; implemented (attn undo log, Engram history, drafter windows; ends a `stbl_draft_auto` round) |
| `stbl_rollback_path(m, keep, leaf, k, miss)` | R P B | rollback with the leaf; without a leaf state it is `stbl_rollback` | implemented as `stbl_rollback` (no leaf on the Mac) |
| `stbl_draft_leaf(m, &depth, &token)` | R P B | 1 when the round hung a leaf | returns 0 (no leaf) |
| `stbl_draft(m, token, ids, conf)` | R P B | the drafter's block (5) after `token`; conf = confidence logits; count or -1 | required (drafter on); forwards to `dspark::draft` |
| `stbl_draft_lazy(m)` | R P B | 1: draft through `stbl_draft_auto` | implemented: drafter loaded and `STBL_DRAFT_LAZY` (default 1) |
| `stbl_draft_auto(m, token, ids, conf, a, s, draft_s)` | R P B | the dynamic-verification rule inside: drafts up to the last worth verifying | required; forwards to `dspark::draft` with the rule (core/spec.cu `draft`) |
| `stbl_head_screen_mode(m)` | R B | 1: forwards without logits use the screened head | implemented: 1 only when block has the screening copy; else 0 and serve asks for full logits |
| `stbl_top1(m, out)` | R B | top logit per position after a screened forward | implemented (from `acts.top`) |
| `stbl_logit_at`, `stbl_sample_gpu`, `stbl_sample_logits` | R | screened-head extras; `stbl_sample_gpu(n=0)` returns the cap or -2 | -2 (serve then samples on the host, and takes `draft_accept_ratio`'s values, from the full logits) |
| `stbl_reset(m)` | R | position 0, drafter calibration to priors | implemented |
| `stbl_cancel(m, on)` | Mac only, any thread | serve.py's watcher of a client that left during a prefill | `stbl_prefill` stops at its next layer pass (or expert wait) with -1 and "cancelled", every pin and borrowed slot given back and the Engram reads not started dropped; the sequence is half written (seq_bad: `stbl_reset` or a state load next) |
| `stbl_state_size/save/load` | R | the sequence's state in host memory (serve's sessions and prefix snapshots) | implemented: format `STBLMAC1` (attn, Engram, drafter sections; section "State") |
| `stbl_cache_keys`, `stbl_cache_warm`, `stbl_cache_free_slots` | R B | the expert cache manifest, read back at the next start | forwarded to `experts::keys / warm / free_slots` |
| `stbl_stats(m, &hits, &misses)` | R P B | expert cache hits / misses | forwarded to `experts::stats` |
| `stbl_draft_stats` | P B | the drafter's expert lookups | forwarded to `dspark::stats` |
| `stbl_close(m)` | R P B | free everything | implemented |
| `stbl_timing`, `stbl_prefetch`, `stbl_lookahead`, `stbl_dsguess`, `stbl_draft_alt` | P | diagnostics behind switches | timing: host seconds (forward, routing waits, read waits); the rest zeros / -1 |
| `stbl_io_bytes`, `stbl_read_wait`, `stbl_blocking`, `stbl_pf_disposition`, `stbl_guess_stats`, `stbl_head_screen_stats`, `stbl_leaf_stats`, `stbl_bw_state` | B | always-on counters in the bench JSON | zeros with the counts stbl.h gives (8, layers, 3, 10, 209, 9, 0, -1); to be filled from experts' counters later |
| `stbl_memguard_poll`, `stbl_mem_lendable/borrow/return/poll` | (serve images) | the cache lending memory | -1 / 0 (not on the Mac) |
| `stbl_dsv_has_vision`, `stbl_dsv_encode`, `stbl_dsv_prefill` | R (images only) | the vision tower | implemented (section 8b): the tower in `stbl/mac/vision`, loaded on the first image; the image positions in `prefill::run`; `stbl_dsv_prefill` with no image is `stbl_prefill` |
| `stbl_conc_*` (13) | serve `--parallel`, conc.py | batched sequence slots | `stbl_conc_open` returns NULL with the reason; the rest -1 |
| `stbl_block_test`, `stbl_last_route`, `stbl_leaf_test`, `stbl_slot_pools`, `stbl_prefill_fast`, `stbl_cluster_*` | tests, tools | | -1 / 0 / mode 0 only; `stbl_last_route` from the last layer's `Route` |

Python changes for darwin (CUDA behaviour unchanged): `run.py` (`LIB`, `MAC`, `MAC_MODELS = ("deepseek_v41",)`
refused otherwise in `use_model`, `check_lib`'s darwin message, `--mem-cap`), `cli.py` (`--lib` default, `stblarge list`'s
hint, `stblarge run --mem-cap`), `serve.py` (`--lib` default, `--mem-cap`), `doctor.py` (macOS checks: machine, memory under
the cap, library, Python, model), `session_files.py` (`STBL_MEM_CAP_GIB` is not part of a saved state's fingerprint), and
the two tests that pinned the old darwin behaviour (`stbl/test_doctor.py`, `stbl/test_cli_errors.py`). `model_registry.py`
needs no change: `deepseek_v41` has no `convert` steps, so `ensure_copies` says "needs no copies" and nothing CUDA-built
runs. The tokenizer (`tokenizers`) and the checkpoint's `encoding/encoding.py` work unchanged on macOS (Python 3.12):
`[{"role": "user", "content": "Hello, who are you?"}]` encodes to `[0, 128803, 19923, 14, 995, 477, 440, 33, 128804,
128822]` (`<｜begin▁of▁sentence｜><｜User｜>Hello, who are you?<｜Assistant｜></think>`), eos 1.

## 2. The step

### What the CUDA engine does (the specification)

`stbl_step_n` -> `forward` (core/engine_forward.cu): the drafter's flush; the recipe's `begin` (Engram history, its row
reads started on a thread, the embeddings into the 4 hc copies, pre_mix one-hot); then per layer `block_front` and
`block_back`, the front of layer il + 1 queued right after the back of il; `final_hidden`; the head (screened FP8 copy +
exact rows, or the full BF16 head); `m->pos += n`.

Per layer (models/deepseek_v41/recipe.cu, core/engine_graph.cu, core/moe_sched.cu, models/deepseek_v41/attn_dsa.cu):

1. Engram (layers 1 and 14): wait for the rows read at `begin` (host), gate them into the stream.
2. `front(part 0)`: mHC mixes of h (Sinkhorn, 20 iterations), hc_pre, RMSNorm (+ FP8 quantization), attention part 0:
   wq_a, q_norm, wkv, kv_norm + RoPE + FP8, wq_b, RoPE; compressor (wkv / wgate) on kv-source layers; indexer q / w on
   index-source layers.
3. `front(part 1)`: per position: the window slot (undo-logged when n > 1), the compressor state and pooled latent, the
   index keys, the indexer's top 512 (`index_pick`: on the host only past 2,048 x 8 positions without `STBL_IDX_BATCH`),
   the sparse attention.
4. `front(part 2)`: the batched sparse attention and window write, inverse RoPE on o, wo_a (grouped), wo_b; hc_post into
   res; the FFN half's mixes, hc_pre, norm.
5. `moe_front`: the router GEMV (and the next layer's router on the same input for the guesses), sqrtsoftplus, the scores
   **copied to the host**, an event; then the shared expert queued behind it.
6. `moe` (host): **wait for the event**, top 6 of score + bias per position on the host, weights; cache lookups; reads of
   the missing experts queued (io_uring, 2 MiB pieces); prefetches of the guesses for il + 1; the cached experts launched,
   then each missing one as it lands; the sum.
7. `back`: hc_post into h.

So the host waits once per routed layer (40 per forward), and the routed experts cannot start before the host has seen
the scores. `rollback` (core/engine_rollback.cu) replays the undo log backwards and cuts the Engram history.

### The Mac step (engine/step.mm)

A host wait per layer as the CUDA engine does it costs 120 to 155 us of commit-and-wait each on Metal (measured below), and
the GPU idles through it: 5 to 6 ms of a forward. The Mac step moves the routing and the cache lookup to the GPU and keeps
the host only for what needs it, the SSD reads:

```
command buffer (4 layers each; two committed ahead of the layer the host serves):
  layer il:
    [Engram il: wait for event ev_rows]  engram::apply
    block::attn_in  [dspark::capture at 37..39]  attn::forward  block::attn_out
    block::router -> Route[il].ids, w          (GPU top-6 of sqrtsoftplus + bias, weights x 1.5)
    block::guess (il+1's router on this xn)    -> Route[il].guess   (prefetch candidates)
    experts::lookup                            -> Route[il].slot, hit, miss list (device slot table)
    signal ev = R(il)
    block::shared                              (shared expert)
    linear::routed pass 0                      (the experts that were cached)
    wait ev >= S(il)
    linear::routed pass 1                      (the experts that were missing, now in their slots)
    block::combine                             (shared + routed in ascending expert id, hc_post -> h)
  after layer 39: block::final_norm, block::head

host, per forward:
  engram::begin (row reads start)  -> encode + commit buffers 0 and 1
  engram::rows_ready -> set ev_rows
  for il in 0..39:
    spin until ev >= R(il)            (shared memory; no copy, no commit)
    misses = experts::resolve(Route[il])   (pin hits; slots for misses, reads started; guesses prefetched)
    if misses: experts::wait(il)      (only then does the host block)
    set ev = S(il); experts::release(il-1); encode + commit the next buffer when due
  wait for the last buffer; logits / top1 from shared memory
```

Why it is exact and safe:

- Event values only grow: R(il) = base + 2 il + 1, S(il) = R(il) + 1, `base` advancing past each forward. The Engram rows
  have their own event (`ev_rows`): on one event the GPU's own R(0) could satisfy a wait meant for the rows.
- Slot reuse: while the host serves layer il, the GPU is at most at layer il's wait, so the only queued kernels that read
  slots are layer il's hit pass. `resolve` pins those; everything else may be evicted, and the slot table entries of later
  layers are read by their own `lookup`, which comes after the host has set S(il).
- Bit-exact sums whatever hit or missed: each (position, rank) writes its own row `acts.routed[j][k]`, and `combine` sums
  them in ascending expert id, the official `MoE.forward` order (block's default; `STBL_MAC_MOE_SUM=rank` gives the CUDA
  engine's rank order); the hit/miss split changes only when a row is computed, not the arithmetic.
- A failing forward sets both events past every value it uses, so everything committed runs out, then rethrows;
  the sequence is marked half written (`stbl_reset` or a state load before the next forward), as the CUDA engine does.
  Once the GPU is done, every layer's expert pins are released and its Engram slot given back (a failed row read is
  not reported again by the next forward). The layers the host never served run their miss pass with the lookup's
  slot -1: `lin_route_prep` leaves such pairs out (up to b4af294 they made one job of up to 48 columns,
  past a job's 16, whose writes corrupted cached experts; `tests/mac/engine/faults.py` checks the cache's CRCs).

Where the SSD reads overlap: a miss's read starts when the host sees R(il) (the GPU then runs the shared expert and the
hit experts meanwhile, about 0.3 ms at decode); the guesses for il + 1 start reading at the same time and land while layer
il finishes and layer il + 1's attention runs (about 0.5 to 0.7 ms). The Engram rows start before anything is encoded.
The next steps for I/O (not in the skeleton): the CUDA engine's stall-time lookahead (run il + 1's attention and router on
a second queue while il waits, only to choose reads), and prefetching the drafter's verify positions' guesses
(`STBL_DSGUESS`).

The verify forward (`stbl_step_n`, n <= 8) is the same sequence with n rows: `attn::forward` handles the causal batch and
logs its overwrites; the router, lookup and `linear::routed` take n positions and read each distinct expert once.

The speculative round as `serve.py` / `run.py` drive it: `stbl_draft_auto(token, a, s, draft_s)` -> `dspark::draft` (its
windows flushed with the kept positions; 3 blocks of the 5-position draft; its MoE through the expert store's groups
40..42, with the same GPU-routing handshake; the Markov head and the rule draft by draft, each argmax on the host since
the next draft's context needs it) -> `stbl_step_n([token, drafts..])` -> the caller compares -> `stbl_rollback_path(keep)`
-> `attn::rollback`, `engram::rollback`, `dspark::rollback`, `dspark::round_end` (online calibration).

### Measured: the GPU <-> host handshake (tests/mac/engine/event_rtt.mm)

`make -C stbl/mac/engine event_rtt`, M5 Max (40-core GPU), macOS 27.2; other agents' GPU tests were running, so the
numbers are upper bounds. Three runs:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| commit + waitUntilCompleted, tiny kernel (p50) | 155 us | 143 us | 131 us |
| one buffer: tiny, signal R, wait S, tiny: commit -> R seen / S set -> done | 116 / 173 us | 109 / 161 us | 94 / 155 us |
| handshake added, 0 us of work between signal and wait | +122 us | +110 us | +117 us |
| ... 25 us between | +53 | +102 | +67 |
| ... 50 us between | +7 | +36 | +23 |
| ... 100 us between | -5 | +4 | +10 |
| ... 200 us between | +8 | +1 | +4 |
| 40 layers, A 250 / B 120 / C 30 us: added per layer | +13.5 us | +10.1 us | +4.3 us |
| 40 layers, A 150 / B 40 / C 20 us | +68 us | +49 us | +31 us |
| 40 layers, nothing between signal and wait | +125 us | +126 us | +127 us |

Reading: a GPU already blocked on `encodeWaitForEvent` takes about 120 us to resume after the host sets the value; if
the host sets it before the GPU gets there (here: with 100 us or more of work between the signal and the wait), the wait
costs nothing. The host's side (spinning on `signaledValue`, then setting it) is fast enough to be hidden by that much
work; its own latency was not isolated (commit-to-seen includes the GPU's start and the work before the signal). Hence the order above: signal as soon as the lookup is done, and put the
shared expert and the hit experts (about 0.3 ms at decode; the shared expert alone is 35 MB, about 70 us) between the
signal and the wait. With misses the resume (about 120 us) adds to the read (about 1.3 ms per expert) on the stalled
layers only.

## 3. Memory

The user's decision: the engine's whole footprint is capped at **90 GiB by default** (what the NestQuant server ran at for two weeks on this Mac; up to 100 when little else is open) (resident weights + attention caches
+ activations + Engram row cache + drafter + the expert cache + the engine's host headroom), leaving about 28 GiB of the
128 to macOS and other programs. The expert cache takes what is left under the cap.

`engine/api.mm cache_bytes`:

```
fixed   = block + attn weights + attn caches(ctx) + Engram (weights, row cache) + drafter + activations
        + the vision tower's weights (0.90 GiB, whether loaded yet or not; STBL_VISION=0: none)
head    = STBL_CACHE_HEADROOM_GIB (default 4 GiB + 4 KiB x ctx, as on CUDA; run.py --reserve adds to it)
        + STBL_CACHE_RESERVE_GIB  (serve's sessions; stblarge run's chat sets 2)
cache   = min(STBL_MEM_CAP_GIB (default 90) - fixed - head,
              GPU working set (recommendedMaxWorkingSetSize: 107.5 GiB here) - fixed - 0.5 GiB,
              STBL_CACHE_MAX_GIB if set)
expert_slots > 0 (stbl_open): that many slots instead
```

Options: `--mem-cap GIB` on `stblarge run` / `stblarge serve` / `run.py` (sets `STBL_MEM_CAP_GIB`; upstream had no
total cap), and upstream's `--reserve`, `--headroom`, `--cache-max-gib` work unchanged. `stbl_open` prints one line with
the cap, the fixed part, the headroom and the cache; `stblarge doctor` shows the cap against the machine's memory.

Measured at load (ctx 32,768): fixed 10.0 GiB without the drafter (block, attn, Engram's 0.36 GB, activations); the
drafter adds 9.99 GB (its experts resident: it does not use the store) and keeps its own 1.32 GB copy of the embedding
(request below). With the drafter: fixed about 19.3 GiB, head 4.1 + 2 (the chat's reserve), cache about 64.6 GiB =
3,680 slots of 18,825,216 B (24% of the 15,360 experts). One MTLBuffer holds at most
maxBufferLength (86.59 GB = 4,599 slots, 80.6 GiB); a larger cache takes more buffers, numbered on the GPU so that the
kernels still bind one pool (docs/mac/experts.md, "Memory").

## 4. Time budget: 45 ms per token (22.2 tok/s)

Spark reference (technical report, Tables C.2 / C.11): 22.2 tok/s on the 13-sample mean with the drafter and dynamic
verification, 1.7 to 6.3 tokens per forward, about 105 ms per pass on prose and chat (drafting included); its base engine
(no drafter) 75.6 ms per token on en-story, of which 15.1 ms GPU idle waiting for the SSD, kernels within 19% of the
bandwidth floor (7.16 GiB resident at 223 GiB/s + 240 experts at 229 GiB/s = 51 ms).

Mac assumptions (E: estimate, M: measured): memory read rate 500 GB/s effective (E; the M5 Pro read 295 GB/s in
docs/metal/phase0-m5pro-results.json, the Max has twice its channels; core / linear measure it); SSD 14 GB/s at expert size
with 8 readers (M on the M5 Pro: docs/metal/phase3-handoff.md; experts measures the Max), one expert 1.35 ms alone; the
handshake hidden (M, section 2); the same tokens per pass as the Spark (the drafter and the rule are the same).

A typical pass: 3 positions verified, 2.4 tokens kept (prose / chat-like; code and tool calls keep more):

| Part | per pass | per token | Basis |
|---|---|---|---|
| Drafter (3 blocks x 5 positions, its experts, Markov head, rule; host argmax per draft) | 8 ms | 3.3 ms | E: Spark 22 ms (run.py's prior draft_avg), half the bytes time and fewer host round trips |
| Resident weights of the verify forward (attention, mHC, router, shared expert, compressor / indexer), read once for the 3 positions | 17 ms | 7.1 ms | 7.2 GiB / 500 GB/s = 15.4 ms + 10% kernel overhead (E) |
| Attention per position (sparse over 128 + 512 rows, the indexer's scores and top 512) | 2 ms | 0.8 ms | E: small at 32 K context; grows with context on the 8 index layers |
| Routed experts compute (about 14 distinct per layer for 3 positions) | 21 ms | 8.8 ms | 560 x 18.8 MB / 500 GB/s (E) |
| Engram (2 layers: gating on the GPU; rows read at the forward's start, overlapped) | 0.5 ms | 0.2 ms | E |
| Output head (FP8 screen 0.62 GiB, or BF16 1.23 GiB, 3 rows) | 1.5 to 2.6 ms | 0.6 to 1.1 ms | E |
| Host: handshakes (40 x about 10 us left), encoding (overlapped), the rule and Python per pass | 1.5 ms | 0.6 ms | M (handshake) + E |
| Expert I/O stalls: about 13 misses per token (Spark: 8.7 to 17.2 by sample; our cache is 20% smaller), 1.35 ms each, 40% hidden behind compute and prefetch, plus 120 us resume per stalled layer | 27 ms | 11 ms | E |
| **Total** | **79 ms** | **33 ms** (30 tok/s) | |
| Target | 108 ms | 45 ms (22.2 tok/s) | |

The margin (12 ms per token) belongs to the I/O: the misses decide the speed, as on the Spark. The GPU part (about 21 ms per
token) is half the Spark's. What moves the budget most: the cache's hit rate under the 90 GiB cap (every 1% of hit rate
is up to 2.4 misses per token: 1% of a token's 240 routed experts), prefetch accuracy and timing, and whether the routed-expert kernels reach the
bandwidth floor at 3 to 8 positions.

## 5. Build and the module convention

`stbl/mac/Makefile` builds `stbl/libstbl.dylib` (objects in `stbl/build/mac/`):

- A module is in when `stbl/mac/<module>/module.mk` exists. The Makefile includes it with `D` = the module's directory
  (relative to `stbl/mac`), and the module.mk only appends: `MAC_SRCS += $(D)/x.cpp $(D)/y.mm` (library sources),
  `MAC_METAL += $(D)/k.metal` (Metal sources), `MAC_METAL_H += $(D)/k.metal.h` (headers they include), `MAC_FLAGS`,
  `MAC_LIBS`. No rules, no targets; the variables are simple (`:=`), so `$(D)` expands when read. Its tests are its own
  `stbl/mac/<module>/Makefile`'s `test` target (`make -C stbl/mac test` runs every module's, then the engine's).
- A module without module.mk is replaced by its stub (`stbl/mac/engine/stubs/<module>/`): the header the engine expects
  (`include/<module>/<module>.h`, first on the include path only while the module is a stub) and an implementation whose
  calls throw "not implemented yet". `make -C stbl/mac modules` lists what is in and what is a stub. `stbl_open` refuses
  a build with stubs unless `STBL_MAC_STUBS=1`.
- core has no stub. Until `stbl/mac/core/module.mk` exists, the library builds core's shared copy
  (`CORE_SHARED`, default `~/src/external/mac-dsv41-shared/core`: `mac_ctx.mm`, `safetensors.cpp`, with
  `STBL_MAC_CORE_SRC_DIR` pointing there for its Metal includes). Without either, make stops and says so.
- Metal: this Mac has no offline Metal toolchain, so kernels compile at load. A module either compiles its `.metal` by path
  (`ctx_library_file(c, core_dir() + "/../<module>/x.metal")`; the engine sets the context's include dirs to `core_dir()`
  and `core_dir()/..`, so `"formats.metal.h"` and `"<module>/x.metal.h"` resolve), or lists it in `MAC_METAL` and compiles
  the embedded text (`stbl_mac_metal_sources`, `{name, text}` ending with `{nullptr, nullptr}`, includes inlined by
  `engine/embed_metal.py`) with `ctx_library_source`, which keeps working away from the source tree.
- C++20, `-ffp-contract=off`, `.mm` with ARC; linked with Metal and Foundation. The engine's own sources: `api.mm` (the C
  interface, load, cache sizing, state), `step.mm` (the forward, rollback), `events.mm`, `config.cpp` (config.json; plain
  C++).

## 6. What each other module must provide

The stub headers are the contract, exactly: `stbl/mac/engine/stubs/<module>/include/<module>/<module>.h`, also copied to
`~/src/external/mac-dsv41-shared/engine/expected/`. The engine's own types are in `stbl/mac/engine/types.h` (`Acts`,
`Route`, `Modules`, `NotImplemented`) and `stbl/mac/engine/config.h` (`ModelCfg`, `kMaxPos = 8`, `kMaxTopk = 8`,
`kMaxGuess = 32`); modules include them as `"engine/types.h"`. All of it is Objective-C++ with ARC on core's types:
`Ctx *` (core's context), `Step &` (one command buffer, its open encoder from `step_encoder(s)`, its command buffer from
`step_cmdbuf(s)`), `id<MTLBuffer>`, `st::Model *` (core's safetensors reader). Every encode call adds work to the step it
is handed and neither commits nor waits; `n` is the forward's positions (rows 0 .. n - 1 of the `Acts` buffers).

core: used as it is published (`core/mac_ctx.h`, `core/safetensors.h`: `ctx_create`, `ctx_destroy`, `core_dir`,
`ctx_alloc`, `buf_ptr` / `buf_as`, `step_begin`, `step_encoder`, `step_cmdbuf`, `step_commit`, `step_wait`,
`st::Model::open`); the engine needs nothing more from it. The shared events of the step are the engine's own
(`engine/events.h`: `make`, `signal`, `wait_for`, `set`, `wait_value` on `id<MTLSharedEvent>`).

block (`block/block.h`, `stbl::mac::block`):
```objc
Block *load(Ctx *c, st::Model *k, const ModelCfg &cfg, std::string &err);  void unload(Block *b);
size_t resident_bytes(const Block *b);
void embed(Block *b, Step &s, const Acts &a, int n);
void attn_in(Block *b, Step &s, int il, const Acts &a, int n);
void attn_out(Block *b, Step &s, int il, const Acts &a, int n);
void router(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
void guess(Block *b, Step &s, int il_next, const Acts &a, int n, const Route &r, int top);
void shared(Block *b, Step &s, int il, const Acts &a, int n);
void combine(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
void final_norm(Block *b, Step &s, const Acts &a, int n);
void head(Block *b, Step &s, const Acts &a, int n, bool full);
bool has_screen(const Block *b);  bool screened_ok(const Block *b, int n);
```
attn (`attn/attn.h`, `stbl::mac::attn`):
```objc
Attn *load(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);  void unload(Attn *a);
size_t resident_bytes(const Attn *a);  size_t cache_bytes(const Attn *a);
void forward(Attn *a, Step &s, int il, int pos0, int n, const Acts &acts);  // xn -> sub, caches written, undo logged
void rollback(Attn *a, Step &s, int keep);  void reset(Attn *a);
size_t state_bytes(const Attn *a, int pos);
bool save(const Attn *a, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Attn *a, int pos, const uint8_t *src, size_t len, std::string &err);
```
experts (`experts/experts.h`, `stbl::mac::experts`):
```objc
Store *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int64_t cache_bytes /* < 0: a slot count */, std::string &err);
void close(Store *x);  int slots(const Store *x);  int free_slots(const Store *x);
size_t expert_bytes(const Store *x, int group);  id<MTLBuffer> pool(const Store *x);
void lookup(Store *x, Step &s, int n, const Route &r);     // GPU: ids -> slot / hit / miss list (device slot table)
int resolve(Store *x, int n, const Route &r);              // host: pins, slots for misses, reads, prefetch of guesses
bool wait(Store *x, int group, uint64_t timeout_ns, std::string &err);
void release(Store *x, int group);
void stats(const Store *x, uint64_t *hits, uint64_t *misses);
int keys(const Store *x, uint64_t *keys, int cap);  int warm(Store *x, const uint64_t *keys, int n);
void prefetch_stats(const Store *x, uint64_t out[4]);
```
linear (`linear/linear.h`, `stbl::mac::linear`): the engine calls only
```objc
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass);   // pass 0: the (position, rank) pairs with hit = 1; pass 1: the others
```
(its dense FP8 / BF16 kernels are attn's, block's, dspark's and prefill's to call).

engram (`engram/engram.h`, `stbl::mac::engram`):
```objc
Engram *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);  void close(Engram *e);
size_t resident_bytes(const Engram *e);  bool has(const Engram *e, int il);
void begin(Engram *e, const int *tokens, int n, int pos0);   // host: history, hashes, row reads started
bool rows_ready(Engram *e, uint64_t timeout_ns, std::string &err);
void apply(Engram *e, Step &s, int il, const Acts &acts, int n);
void rollback(Engram *e, int pos);  void reset(Engram *e);
size_t state_bytes(const Engram *e, int pos);
bool save(const Engram *e, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Engram *e, int pos, const uint8_t *src, size_t len, std::string &err);
```
dspark (`dspark/dspark.h`, `stbl::mac::dspark`):
```objc
struct Rule { double a = 0, s = 0, draft_s = 0; };
Dspark *load(const Modules &m, std::string &err);   // may keep &m: m.experts is set after it
void close(Dspark *d);  size_t resident_bytes(const Dspark *d);  int block(const Dspark *d);
bool is_target(const Dspark *d, int il);
void capture(Dspark *d, Step &s, int il, const Acts &acts, int n);
void forwarded(Dspark *d, int pos0, int n);  void rollback(Dspark *d, int keep);  void reset(Dspark *d);
int draft(Dspark *d, int token, int pos, int n, const Rule *rule, int *ids, float *conf, std::string &err);
void round_end(Dspark *d, int verified, int kept);
void stats(const Dspark *d, uint64_t *hits, uint64_t *misses);
size_t state_bytes(const Dspark *d, int pos);
bool save(const Dspark *d, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Dspark *d, int pos, const uint8_t *src, size_t len, std::string &err);
```
prefill (`prefill/prefill.h`, `stbl::mac::prefill`):
```objc
Prefill *open(const Modules &m, int ctx, std::string &err);   // nullptr with err empty: none (forwards of 8)
void close(Prefill *p);  int min_tokens(const Prefill *p);
int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err);
```
ref: `scripts/bench_suite.py` defaults `--lib` to `stbl/libstbl.so`; on macOS it must default to `stbl/libstbl.dylib`
(stbl/backends.py's Metal row picks it there), or be given `--lib`.

## 7. Switches the engine reads

`STBL_DSPARK` (the drafter; serve and bench set 1), `STBL_DRAFT_LAZY` (1), `STBL_HEAD_SCREEN`, `STBL_PREFETCH` (guesses
per position, 5; 0 none), `STBL_MEM_CAP_GIB` (90), `STBL_CACHE_HEADROOM_GIB`, `STBL_CACHE_RESERVE_GIB`,
`STBL_CACHE_MAX_GIB`, `STBL_MAC_COMMIT_LAYERS` (layers per command buffer, 4), `STBL_MAC_SPIN_US` (host spin before
sleeping, 200), `STBL_MAC_STUBS` (open a build with stub modules), `STBL_MAC_SPEC` (the stall-time guess's experts per
position, 6; 0 off), `STBL_MAC_SPEC_LAZY` (1: the guess is committed only if the layer's reads are still going when the
GPU reaches it, else dropped; see below), `STBL_MAC_PROF_OVERLAP` (1: a profile of the stalled layers' reads and
guesses, printed at exit; it polls, so it slows the run), `STBL_MAC_GUESS_STATS` (1: per guess source, at exit: guesses
routed or not, and what of each was read when its layer resolved; and per index in the guess list),
`STBL_VISION` (unset: the vision tower loaded on the first image; 1: at `stbl_open`; 0: off, its memory back to the
expert cache), `STBL_VISION_VERBOSE` (1: one line per encoded image with its time),
`STBL_MAC_GUESS_LOG` (a path: every guess list, "<forward> <group> <source> <ids>", source 1 the router guess, 2 the
stall-time guess; read with `STBL_MAC_ROUTE_LOG` for offline study).

**The stall-time guess and the layer's reads** (`STBL_MAC_PROF_OVERLAP`, 512 tokens, drafting on, 2026-12-20). The guess
of layer il + 1 starts on the GPU only after layer il's shared and cached experts (P(il)), on average 0.5 ms after the
host commits it (in verify forwards, with many cached experts, up to 1.7 ms), and then runs about 0.5 ms. In 15 to 25%
of the stalled layers the reads landed first and the guess held the layer on (chat 1,264 of 5,116 layers; en-story 973
of 6,295), most often before the guess had even started. Lazy: the host encodes the guess, then polls the reads and
P(il); if the reads land first the guess is never committed and S(il) is set at once (chat 381, en-story 567 guesses
dropped per 512 tokens), else it is committed as before. What still holds a layer: 0.25 s (chat) and 0.47 s (en-story)
per 512 tokens, the cases where the reads land while the guess runs; letting those go too would need the guess's
attention on scratch rows of its own. Computing each missing expert as its read lands would save one expert's compute
(about 36 us at one position) per extra miss: chat has 4,750 extra misses per 512 tokens, about 0.17 s, less than the
extra event waits and dispatches every layer would carry. Neither changes a value (the guess only chooses reads).

## 8. State

`stbl_state_save`: a header (`STBLMAC1`, version 1, positions, which parts, a fingerprint of the model's shape, the three
sections' sizes), then attn's, Engram's and the drafter's sections, each from the module's `save` at that position. A
CUDA engine's state (`STBLSES2`) or another model's is refused: prefill again. A state without the drafter's part loads
with the drafter's windows empty. The expert cache is not part of it.

## 8a. Bits: what the Mac guarantees

`stbl.h` states the CUDA engine's contract: `stbl_step_n` is bit for bit n `stbl_step` calls, and `stbl_prefill` is bit
for bit `stbl_step_n` in chunks of 8, so how a prompt is cut never changes a bit. On the Mac:

| Property | Mac | Checked by |
|---|---|---|
| `stbl_step_n` (n <= 8) = n `stbl_step` calls, every stage | yes (linear.md "Row-count independence") | `tests/mac/engine/rowcount.py` |
| drafting on = drafting off (greedy) | yes | bench_suite A/B |
| the same calls from the same state give the same bits: run to run, process to process, whatever the expert cache holds | yes | `prefill_bits.py` `same` (cold cache, then warm) |
| a state saved and loaded goes on as the sequence it was saved from | yes | `prefill_bits.py` `saved@N` |
| `stbl_prefill` = `stbl_step_n` in chunks of 8 | **no** | `prefill_bits.py` `exact`, `short` |
| one `stbl_prefill` of a prompt = several over its pieces | **no** (a cut at 4,096, a whole pass, measured bit for bit) | `prefill_bits.py` `split@N` |

Why not: a pass of 64 positions or more (`prefill::run`) computes each layer for up to 4,096 positions at once, with the
matmul2d tensor kernels and the prompt pass's own attention, in another FP32 order than a forward; under 64 positions
the forwards of 8 run in `linear::Linear::FastScope`, the simdgroup-matrix kernels from 3 columns, whose sums depend on
the column count (kept so that a prompt's state stayed bit for bit f6a1f4a's). The logits differ by rounding, so the
tokens differ only where two are within a rounding of each other.

What it would cost to match. The prompt pass would have to give every position the bits of a one-row forward: the
row-count independent kernels (linear's xmma / row-dot chains, decode's attention order) at prompt widths, reading the
weights once per 8 positions instead of once per pass of up to 4,096. The nearest measure is the decode path itself,
`stbl_step_n` in chunks of 8: 29.6 tok/s against the pass's 222 tok/s on the same 4,500 tokens (`prefill_bits.py
--sample tau-airline-113 --n 4500`, 2026-12-20; bench_suite's long prompts give the pass 286-290), 7.5 to 10 times
slower. Prefill must stay at 286-290 tok/s, so the pass keeps its order, and the table above is what the Mac promises.
Only the forwards of 8 under 64 tokens could follow `stbl_step_n` cheaply (FastScope off), but that changes the bits,
and so the tokens at near ties, of every short prompt against b4af294: not done.

Measured (`prefill_bits.py`, the same run): one prompt twice, cold cache then warm: bit for bit. Saved after 1,000,
4,096 and 4,100 tokens and loaded: bit for bit with the same cut unsaved. Cut at 1,000 or 4,100: logits differ (max
2.68 and 1.38), greedy tokens of 16 decode steps equal; cut at 4,096 (a whole pass): bit for bit. The pass against
`stbl_step_n` chunks: max 3.57, tokens equal. 40 tokens (forwards of 8 in fast mode) against `stbl_step_n` chunks: max
2.98, greedy tokens differ from the 5th decode step on (a near tie). For scale, the official implementation's own logits
move by up to 4.5 when only its chunking changes (docs/mac/ref.md).

What serve.py does with it. It relies on the four "yes" rows and on nothing else:

- A prefix snapshot is made by prefilling the prefix, saving, then prefilling the rest; a later "prefix hit" loads it and
  prefills the rest: the same calls from the same state, so a hit gives exactly what the request that made it gave. A
  request for the same prompt without the snapshot (a system prompt under `--prefix-min` tokens, a first request with no system message) prefills it in one call
  and may differ at near ties.
- A conversation's checkpoint (`ckpt_at`) cuts the turn's prefill at its history's end. Resumed at that checkpoint, the
  next turn prefills only the new tokens; the same whole prompt sent fresh prefills it in one or two other pieces. Both
  are correct and deterministic, and may differ at near ties (seen: the 20th token of a 3,000-word second turn).
- `--prefill-chunk-s` cuts a streamed prompt's prefill into timed pieces, whose sizes depend on timing: the one case where
  the Mac's tokens can depend on timing. With `stbl_cancel` the Mac does not need it (leave it at 0).

Nothing in serve.py compares states or logits across different cuts; the comments that say "bit for bit" name the CUDA
engine's contract and now say so.

## 8b. Images (the vision tower)

What the CUDA engine does (`models/deepseek_v41/vision_cuda.cu`, `vision_api.cu`, `core/prefill_pass.cu prefill_vl`) and
the Mac does the same way:

- `stbl_dsv_encode(patches, n_h, n_w, types, n_span, out)`: `vision_pre.py`'s patches (FP32 [n_h n_w][588]) through the
  ViT (patch embedding, 32 blocks of RMSNorm, QKV with 2D RoPE, bidirectional attention over the image, output, RMSNorm,
  SwiGLU), the final RMSNorm, the Aligner (3 x 3 unfold, w1, exact GELU, w2), then the span [n_span][5120] BF16 from the
  token types: `image_start`, the aligned rows in order with `image_newline` after each grid row, `image_end`. Every
  BF16 rounding of `vision_cuda.cu` is kept (each biased product rounded once after its FP32 bias add, the residual
  adds, RMSNorm's output, RoPE's outputs, SwiGLU's silu and product, the attention's `bf16(p) . V` over the FP32 sum).
- `stbl_dsv_prefill(tokens, n, img_embeds, img_pos, n_img, logits)`: as `stbl_prefill`, except that each image position
  takes its embedding row instead of its token's, routes with the layer's `ffn.gate.bias_vl` instead of its bias, and
  takes no part in Engram (no rows read, the gate skipped, `kDead` in the history, so no n-gram reaches across an
  image). With `n_img == 0` it is `stbl_prefill` itself. With images it always takes the layer-wise pass, whatever n
  (the forwards of 8 take no image positions). The positions and layout are serve's (`vision_serve.py`): one
  placeholder id per span position, the spans fed in order, chunked or resumed as on CUDA.
- `stbl_dsv_has_vision`: 1 when `config.json` has `vision_config`, every tower tensor and every layer's
  `ffn.gate.bias_vl` are in the checkpoint, the prefill module is in, and `STBL_VISION` is not 0.

The Mac's tower (`stbl/mac/vision`): the products (patch embedding padded from 588 to 640 inputs, QKV, output, w1, w2,
the Aligner's two) are the prefill module's `pf_gemm` on BF16 x BF16 (the matrix units, FP32 sums); `vision.metal` has
the element-wise steps and the attention: 64 queries of one head a threadgroup, key tiles of 64, both products on
`matmul2d`, FlashAttention-2's running max and rescale in threadgroup memory. One command buffer per 8 blocks. The
weights are copied from the checkpoint into Metal buffers on the first image (0.1 to 0.25 s from the page cache); the
encode's scratch (at most 0.54 GiB, an image of 1,024 tokens) is allocated per image and freed after it.

Encode time (M5 Max, `tests/mac/vision`, best of 3; in serve the same within 5%):

| image | ViT patches | span tokens | encode |
|---|---|---|---|
| photo 512 x 512 | 39 x 39 | 184 | 0.08 s |
| text 900 x 500 | 36 x 65 | 278 | 0.14 s |
| screenshot 1000 x 1000 | 72 x 72 | 602 | 0.44 s |
| chart 1636 x 1578 | 90 x 93 | 962 | 0.95 s |

Memory: the weights are 925.8 MiB (BF16 as stored, the norms in FP32). They count in the fixed memory from `stbl_open`
on (section 3), so the expert cache is 0.90 GiB smaller whether or not an image comes, and loading the tower never takes
the engine past the cap; `STBL_VISION=0` gives the slots back. The encode's scratch is transient and comes out of the
headroom, as the prompt pass's does. Serve measured (cap 90 GiB, ctx default): footprint 83 GB before the first image,
85 GB (peak 85) after four.

Correctness (`tests/mac/vision/check_tower.py`): the Mac's spans against a NumPy reference of `vision_cuda.cu`'s
arithmetic on the four images above. Relative error mean |d| / mean |ref| 1.2% (photo), 1.5% (text, chart), 2.7%
(screenshot); max |d| / max |ref| 0.9% to 12%. That is the reference's own spread: the same reference with its products
summed in FP64 instead of FP32 differs from itself by 1.1% (photo) and 2.1% (screenshot), with the same worst rows (a
few spans' rows whose residual stream carries the ViT's large outlier values, where BF16 rounding after a different sum
order carries through 32 blocks). End to end through serve, the answers read the chart's numbers, the notice's text,
the screenshot's tasks and describe the photo correctly (docs/mac/README.md, "Images").

## 9. Tests

`make -C stbl/mac test` runs every module's tests (`make -C stbl/mac/<module> test`), the engine's below, and serve.py's on
the stand-in library (`stbl/test_serve.py`, `tests/mac/serve/test_harden.py`; no weights). `make -C stbl/mac test-model`
runs the suites that load the model (take the engine lock first on a shared machine; `STBL_MEM_CAP_GIB=90` by default):
`tests/mac/engine/rowcount.py`, `faults.py` (a failed expert or Engram read in forwards of 8, a decode step and the
prompt pass, through `stbl_mac_fault`: the forward fails, `stbl_mac_idle` shows no pin, lease or Engram ticket left,
the same sequence after `stbl_reset` gives the same tokens twice, and `stbl_mac_verify_experts` finds every cached expert
equal to the checkpoint's CRC32C) and `prefill_bits.py` (section 8a). `make -C stbl/mac test-all`: both.

`make -C stbl/mac/engine test` (builds the library first):

- `test_config` (C++, ASan/UBSan): the checkpoint's config.json (`tests/mac/engine/data/config.json`, 1214's) read into
  `ModelCfg` field by field; another model_type, a missing key, a missing file and malformed JSON refused; the JSON reader's
  escapes and nesting.
- `test_api.py`: all 69 `stbl.h` functions exported; `stbl_open` refuses a stub build and names the stubs; bad
  directories, another model, a tiny ctx refused; with `STBL_MAC_STUBS=1` it opens, reports vocab / dim / position, a
  forward fails naming the first missing module and marks the sequence, input checks (count, token range), rollback past
  the batch refused, `stbl_sample_gpu(n=0)` = -2, `stbl_conc_open` NULL, the state frame round-trips and a foreign one is
  refused; `STBL_MEM_CAP_GIB` reaches the cache sizing.
- `test_python_darwin.py`: stbl/backends.py's Metal row has the dylib; `check_lib` says `make -C stbl/mac`; `--mem-cap`; `stblarge doctor`
  runs the macOS checks; the chat encoding gives the ids above; `stblarge run DIR -p ...` reaches the engine and stops
  with "not implemented yet" (with and without `STBL_MAC_STUBS`), no traceback.

- `test_python_darwin.py` with `STBL_TEST_REAL=1`: `stblarge run MODEL -p Hello -n 16` on the real checkpoint gives
  tokens ("... help ...").
- `golden.py` (not in `make test`: about 1 minute, 16 GB): the ref module's golden run (`~/mk-ref/dsv41-1214/<sample>/run.npz`)
  fed through `stbl_step_n` (the prompt in forwards of 8, then the golden tokens one by one, teacher-forced), every
  position's logits against the golden ones. `golden_stages.py`: with `STBL_MAC_DUMP=DIR` (engine/step.mm `forward_dump`)
  each stage of the first 8 positions against the golden `call000-prefill.npz`, to find the first stage that differs.

Output on 2026-12-19 (every module in): `test_config: ok`; `test_api.py`: 2 tests OK, 3 skipped (they need stubs);
`test_python_darwin.py`: 7 tests OK (`STBL_TEST_REAL=1`). `stbl/test_doctor.py`: 0 failed; `stbl/test_cli_errors.py`: 0
failed.

`golden.py`, max |dlogit| per position (median / 90th percentile / max), against the official implementation's own
spread when only its chunking changes (docs/mac/ref.md: 1.74 / 3.16 / 4.50):

| Sample | positions | median | 90th | max | generated tokens equal (teacher-forced) | argmax differs at |
|---|---|---|---|---|---|---|
| chat | 43 | 1.71 | 3.15 | 4.45 | 15 of 16 | prompt 2, 14, 19 (margins 0.34, 0.04, 0.20); the first generated token, golden margin 0.014 |
| c-hashtable | 52 | 1.93 | 3.31 | 6.79 | 16 of 16 | prompt 2, 11, 14, 15, 33 (margins 0.34, 0.07, 0.19, 0.20, 0.29) |
| en-story | 45 | 1.97 | 3.31 | 5.61 | 15 of 16 | prompt 2, 28 (margins 0.34, 0.06); prompt 28 is the first generated token |

So the first token that differs, in every sample, is a prompt position whose golden top-2 margin is under 0.35 (a prompt
position's argmax is not used), and the first generated token of chat and en-story differ on golden near ties (0.014,
0.058). The spread is near the official one (medians 1.7 to 2.0 against 1.74) but its tail is longer (max 6.8 against 4.5):
the stage comparison shows errors of 1e-2 to 1e-1 (relative L2) entering at the attention of every layer, the size the
attn module's notes give for an FP8 rounding flip of o or of a cached row; it is the same with one position per forward
and with eight, and the first stage that differs from the golden one by more than 1e-3 is `L00.attn.out` at position 5
(4e-3), with the routed experts and Engram matching once their inputs do.

The bug found on the way: the expert store and linear's routed kernels disagreed on the slot layout (the store puts the
scales 16 KiB after the codes, `experts/layout.h` `SlotOffsets::s1` = 17,711,104; `linear::routed` assumes them right
after, 17,694,720). Every routed expert was computed from wrong scales (layer 0's output 70% off). The engine now
encodes the same kernels with the store's offsets (`engine/routed.mm`) until the two modules agree (request below).

## 10. Not done, and requests

- Not run here: the drafter end to end (`STBL_DSPARK=1`, serve's and `stblarge run`'s default: about 26 GB with even a
  small cache, over this agent's 20 GB budget); speed (the 6 GiB cache misses nearly every expert: 4.3 tok/s, every
  forward cold); the layer-wise prefill (prefill's `run` is not written: prompts go through forwards of 8, about 1.2 s
  per 8 positions cold).
- `stbl/test_cli_run.py` stops with an I/O error writing to its pseudo-terminal when run from this agent's shell (not looked
  into; it may need a real terminal).

Requests to other modules (the engine does what it can in its own glue, said where):

- experts and linear: one slot layout. Either the store drops the 16 KiB gap before the scales (`SlotOffsets::s1` =
  3 x 5,898,240), or `linear::routed` takes the store's offsets (an `ExpertLayout` argument, or `experts::layout()`).
  Until then the engine calls `engine/routed.mm` (linear's `routed_encode`, copied, with the store's `SlotOffsets`).
- block: expose the BF16 embedding table (`id<MTLBuffer> embedding(const Block *)`), and dspark: take it in `load`
  (through `Modules`, or a setter) instead of its own 1.32 GB copy. The engine cannot share it in glue: dspark reads
  `embed.weight` itself in `dspark.mm`.
- block, attn, dspark: the linear module's faster projections (docs/mac/linear.md maps each shape: attention 15.3 ->
  9.4 ms per decode, 33 -> 11.4 ms at 8 rows; the head 6.2 -> 2.7 ms at 16 rows), `gemv_multi` for wq_a + wkv and the
  compressor's pair, `gemv_grouped` for wo_a. These are inside those modules; the engine has no seam for them.
- linear / attn: `block::fp8_input(b)` after `attn_in` / `attn_out` is `act_quant(xn)`; the routed experts and the
  attention quantize `xn` again. Re-quantizing an FP8-quantized row is not exactly idempotent (the block scale can drop a
  power of two when the max rounds down), so a reuse must take `fp8_input` instead of quantizing, not on top of it.
- engram: per-layer readiness (`ev_rows` waits for both layers' rows before layer 1); the engine would take one event
  per Engram layer (`runner(e)`'s) to start layer 1 0.1 to 0.2 ms earlier. The engine calls `experts::hold(true)` before
  `engram::begin` and `hold(false)` after `rows_ready`, as experts and engram asked.
- prefill: `run` (and its `capture_rows` / `forwarded` calls for the drafter, as dspark asks); until then forwards of 8,
  each followed by `dspark::forwarded`.
- core: a `module.mk` (the library builds core's sources from the tree meanwhile).
- ref: `bench_suite.py --lib` default on macOS (`ref/mac/bench_mac.py` does it).

Done for the other modules' requests: experts' `hold` and `io_stats` (`stbl_io_bytes` [0] = bytes read,
`stbl_blocking` [0] = waits that blocked; `stbl_read_wait` from the engine's own per-layer timing); dspark's `forwarded`
after every forward (plain steps, verify forwards, each forward of 8 of a prompt), n = 7 with `STBL_DRAFT_EXT` after a
round that kept its whole block, its 9.99 GB in the cache sizing; attn's rules (a serial encoder, layers 0 .. 39 in
order every forward, `rollback` only with keep below the last forward's rows); block's ascending-expert-id sum kept;
linear's kernels built at load (`warm_routed`: every position count, both passes) so that no decode compiles.
