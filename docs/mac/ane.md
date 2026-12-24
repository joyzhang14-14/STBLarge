# ane: the Apple Neural Engine in the Mac prefill (opt-in)

The prefill can run the attention's dense projections and the shared expert on the Neural Engine (ANE), through Core AI
(macOS 27), while the GPU runs the attention itself, the routed experts and everything else. The two overlap. It is off
by default. Without `STBL_MAC_ANE=1` the engine is bit-identical to `mac-dsv41` (no code path changes).

Since round 3 the models live in a helper process (`stbl_ane_helper`) that runs only during prompt passes of at least
4,096 tokens and exits before decoding: its exit gives the models' 15 GiB back, so decode keeps the expert cache it has
without the ANE (section Round 3). Shorter prompts never start it and are bit-identical to the default path.

Result on the M5 Max (90 GiB cap, prompt lbv2-66f39aa7, 15,834 tokens; lbv2-66fcf2f2, 22,435 tokens):

| | prefill tok/s 15.8K | 22.4K | chip J / prefill token (macmon) | above idle |
|---|---|---|---|---|
| exact (default) | 285-289 | 288 | 0.209 | 0.148-0.154 |
| ANE (`STBL_MAC_ANE=1`) | 389-401 | 381 | 0.139-0.143 | 0.088-0.112 |

So about +38% prefill speed and about -33% chip energy per prefill token. Decode does not use the ANE. Decode after an
ANE prefill ran at 16.5-16.7 tok/s against 17.3-17.4 for the default. The generated text differs, and so does the
drafter's acceptance (2.1-2.2 vs 2.4-2.9 tokens a pass). The verify passes themselves were not slower (116-120 vs
125-156 ms). So the gap comes from the content, not from the 15 GB of wired ANE models. Decode energy: 2.85-3.06 vs
2.56-2.66 chip J/token, for the same reason. (These runs were before round 2, when the ANE models did not count
against the cap. Counted, as now, they shrink the expert cache by 15 GiB and decode by 12-16%: section Memory.)

Default path: with `STBL_MAC_ANE` unset, 64 generated tokens and their top-1 match a build of the branch base
(462df10) exactly on lbv2-66fcf2f2 (checked again after the round-2 changes, at 1c2a263).
Chip = CPU + GPU + ANE + DRAM power from IOReport. The ANE itself draws only 2.6-3.1 W on average.

## Use

```
make -C stbl/mac                       # also builds stbl/libstbl_ane.dylib (the Swift bridge) when the SDK has CoreAI
~/venvs/coreai/bin/python scripts/ane/convert_dsv41.py --layers 0-39      # ~45 s, ~12.4 GB, ~/models-ane/dsv41/S512-fp16
STBL_MAC_ANE=1 <engine...>
```

| Env | Meaning |
|---|---|
| `STBL_MAC_ANE=1` | Turn the ANE prefill on. Loading fails loudly if the models are missing. |
| `STBL_MAC_ANE_DIR` | Model folder (default `~/models-ane/dsv41/S512-fp16`). |
| `STBL_MAC_ANE_ROWS` | Rows per ANE call; must match the converted models (default 512). |
| `STBL_MAC_ANE_WOB=gpu` | Trial: `wo_b` on the GPU (pf_gemm, BF16 input), encoded with the attention two chunks later; the ANE runs `attn_oa` (wo_a only; convert with `--kinds attn_oa`). 389-409 vs 397-401 tok/s: within noise, and the logits are a little further from the exact path. Not recommended. |
| `STBL_MAC_ANE_LIB` | Path of `libstbl_ane.dylib` (default: next to `libstbl.dylib`). |
| `STBL_MAC_ANE_GIB` | Memory the ANE models count for under `STBL_MEM_CAP_GIB` (default: 1.25 x their files). Helper mode: the size of the expert cache's tail that makes room for them while the helper runs. In-process mode: taken off the cache for good (0: not counted). |
| `STBL_MAC_ANE_HELPER=0` | The models in the engine's process, loaded at start and kept (rounds 1-2). Default 1: in `stbl_ane_helper` (round 3). |
| `STBL_MAC_ANE_MIN` | Helper mode: a prompt pass (one `stbl_prefill` call) of at least this many tokens starts the helper (default 4096); shorter ones run the default GPU path. A helper already running (a prompt in pieces) serves every later piece until the next decode forward. |
| `STBL_MAC_ANE_HELPER_BIN` | Path of `stbl_ane_helper` (default: next to `libstbl.dylib`). |
| `STBL_MAC_PREFILL_DUMP=f` | Measuring: append the logits of every 32nd prompt position (`_STRIDE` to change) to `f`, for `scripts/ane/compare_logits.py`. |

The first load of a new model set compiles it (~130 s for 120 programs). Core AI caches the result; later loads take
about 2-30 s. The cache is per executable: the first helper start after building `stbl_ane_helper` compiles again
(135 s), later starts load in 1.4-2.7 s.

## What runs where

Per layer and per pass of up to 4096 rows, in chunks of 512 rows:

| ANE program (per layer) | Content |
|---|---|
| `attn_in` | `qa = wq_a x`, `kv = wkv x`, `q = wq_b(rms_norm(qa) * q_norm)` |
| `attn_out` | `y = wo_b(wo_a o)` (wo_a in its 8 groups) |
| `shared` | the shared expert, `w2(silu(clamp(w1 x)) * clamp(w3 x))` |

The GPU runs the mHC front, the compressor and indexer (BF16), the attention core, the FFN front and router, the
routed experts and the combine. The pipeline per layer:

1. GPU: mHC front for the pass, convert to FP16 per chunk.
2. ANE `attn_in(c+1)` while the GPU runs the attention of chunk c (its FP8 projections are swapped for copies of the ANE
   outputs via the `attn_set_gemm` hook). Then ANE `attn_out(c)` when the GPU's chunk is done.
3. GPU: FFN front and router. ANE: `shared` for every chunk, overlapped with the GPU's routed experts.

Code: `stbl/mac/ane/` (Swift bridge `ane_bridge.swift` -> `libstbl_ane.dylib`, loaded with dlopen by `ane.mm`),
`stbl/mac/prefill/pf_ane.{h,mm}` (models, buffers, the worker thread), `prefill.mm` (the `if (ane)` branches).

Weights are the checkpoint's FP8 E4M3 x UE8M0 values dequantized to FP16. This is exact for normal values. The
activations are FP16 (the exact path quantizes them to FP8 per 32). Against an FP32 reference the ANE layer outputs
are about 10x closer than the exact path's own (2-6e-4 vs 2-4e-2 relative).

## Quality

Logits of every 32nd position of the 15.8K prompt (495 positions), compared with the default path. The
`STBL_MAC_PREFILL_MM=1` trial (exact-class arithmetic, another summation order) is the noise floor:

| vs default | top-1 agree | other top-1 in ref top-5 | median max\|dlogit\| | KL median | KL p99 |
|---|---|---|---|---|---|
| MM trial (noise floor) | 93.1% | 99.6% | 2.31 | 7.5e-3 | 0.22 |
| ANE FP16 | 93.1% | 99.6% | 2.37 | 7.8e-3 | 0.50 |
| ANE + wo_b on GPU | 92.5% | 99.6% | 2.58 | 9.1e-3 | 0.42 |
| ANE INT8 weights | 93.9% | 99.6% | 2.29 | 7.4e-3 | 0.16 (one position max\|d\| 96) |

The ANE path is at the noise floor of a reordered exact sum. Flips happen at near ties (median reference margin 0.12).
Generated answers (256-384 tokens after the prompt) read correctly and say the same things; the texts diverge in
wording after a few dozen tokens, as the MM trial does.

## ANE limits found (M5 Max, macOS 27.2)

- **Throughput.** FP16 matmul about 10 TFLOPS. With K >= 4096 it drops to 5-7 TFLOPS. Splitting K into pieces of 2048
  or less and summing the partial products gives 12-15 TFLOPS. Layout (linear, conv, transposed) does not matter.
- **Power.** 5-10 W when busy, against 100-125 W for the GPU on the same matmul: about 1.3-1.6 TFLOPS/W vs 0.42.
- **Weights dtypes.** Per-channel INT8 works (15.6 TFLOPS, half the size). Per-block INT8 gives wrong results on the
  ANE (correct on CPU). FP8 is not supported: it silently falls back to the GPU. FP4 fails to compile ("Invalid palette
  information").
- **FP16 subnormals.** The ANE flushes subnormal weights to zero (~0.2% of this checkpoint's weights, all tiny).
  Scaling the weights up by 2^6 keeps them, but it overflowed FP16 in some products on a real prompt (NaN logits at 4
  positions). The models use no scaling.
- **Latency.** At least 0.23-0.25 ms per call.
- **Call cost and buffer size.** A call on views into a large MTLBuffer is slower than on a buffer of the view's size
  (attn_in 3.7 -> 5.2 ms with 8x larger buffers). The engine uses one buffer per 512-row chunk; this alone took the
  prefill from 350 to 400 tok/s.
- **Op placement.** `torch.nn.functional.rms_norm` (FP32 internally) is placed partly off the ANE: attn_in then took
  14 ms instead of 4 ms when the GPU was busy with compute. A hand-written `x * rsqrt(mean(x^2))` stays on the ANE.
  Core AI's compute-plan tool reports "GPU" for every op even when the power trace shows the ANE doing the work: trust
  macmon instead.
- **Concurrency.** ANE work and a bandwidth-bound GPU kernel run side by side with no slowdown.
- **Memory.** The 120 models (12.4 GB FP16) wire about 15 GB while loaded. Loading them logs two "no ANE resources
  (transient; retry)" errors. All programs still run on the ANE (power traces and timings). Loading all 120 again takes
  0.42 s once compiled, but a freed model's memory stays wired until the process exits (section Memory). A sliding
  window of 2 layers loaded without running them (`test_window.mm`) took 1.6 s a layer; why it differs is not known.
- **Compile.** First load of a model about 1 s each, then cached (0.1-0.45 s).

## Dead ends

- **Decode.** At 4 rows a call, attn_in takes 0.86 ms and attn_out 1.17 ms on the ANE: about 2.6 ms a layer with the
  shared expert, about 105 ms a pass for the dense part alone. That is weight bandwidth (FP16, ~125 GB/s), against
  ~120 ms for a whole verify pass on the GPU today. The ANE would make decode slower.
- **DSpark drafter on the ANE.** The drafter has its own 128-expert MoE and the 129K-row head; drafting is ~12 ms of a
  ~130 ms pass. Not worth it.
- **Routed experts on the ANE.** They are FP4; the ANE has no FP4, and FP16 copies would be 4x the size.
- **INT8 weights.** Half the size, but no faster once K is split, a little slower in the engine (345 vs 400 tok/s),
  and one position had a large logit error. Kept as `--wq int8` in the converter only.

## Serving (round 2)

`stblarge serve` with `STBL_MAC_ANE=1` (scripts/ane/serve_check.py, 90 GiB cap, ctx 65,536):

- Requests in a row work: the 15.8K prompt (400 tok/s prefill, answer (B)), the same again (resumed at its checkpoint,
  2 positions), a short chat ("391" for 17 x 23, the forwards-of-8 path), the 22K prompt (402 tok/s).
- A client that leaves mid-prefill: the prefill stops at the next layer pass (layer 15 of the second pass, 49 ms after
  stbl_cancel), the conversation goes back to its checkpoint, and the next requests run normally. The ANE worker is
  drained at the start of every run (`PfAne::drain`), so a stopped run leaves no queued call or stale error behind.
- Prefix snapshots: a system-message document made a snapshot (prefix new), a new question on it was a prefix hit (15
  positions prefilled), and after a restart the ANE server found it again on the SSD. A default-path server on the same
  state dir did not find it (prefix new, the whole prompt prefilled at 284 tok/s).
- Snapshot identity: every `STBL_*` variable is already part of the local fingerprint (session_files.fingerprint) and of
  the kv-shared namespace, so `STBL_MAC_ANE`, `_DIR`, `_ROWS` and `_WOB` separate ANE states from default states.
  `STBL_MAC_ANE_LIB` (where the bridge is) and the logits dump switches are now in `NOT_STATE`.
  `stbl/test_ane_namespace.py` checks this (no model needed). `_DIR` is a path, so two Macs with the models in
  different places do not share ANE snapshots (safe, not optimal).
- Cold start: the server answers /health in 4 s with compiled models cached (the ANE models load in 0.4-2.3 s). A first
  start after a reconversion compiles them (about 130 s for 120 programs).

### Memory

The ANE models are wired by the ANE driver, outside Metal's working set (120 FP16 programs: 12.96 GB of files, 15.8 GB
wired; freed when the process exits). Before round 2 the cap did not count them, so an ANE engine used about 15 GiB more
than `STBL_MEM_CAP_GIB`. Now `cache_bytes` takes 1.25 x the model files' size (or `STBL_MAC_ANE_GIB`) off the cap when
`STBL_MAC_ANE=1`:

| | default | ANE (FP16 models, 15.1 GiB) |
|---|---|---|
| bench (ctx 16K, headroom 4.1 GiB) | expert cache 75.5 GiB | 60.4 GiB |
| serve (ctx 64K, headroom + reserve 17.0 GiB) | 62.4 GiB | 47.3 GiB |

That respects the cap but takes 15 GiB (20-25%) from the expert cache, which is what limits decode.
The cost, measured on the default path with the cache bounded (`STBL_CACHE_MAX_GIB`; same 1,500 tokens of lbw-en-98
each time, identical output):

| expert cache | decode tok/s | misses/token | chip J / decode token |
|---|---|---|---|
| 75.5 GiB (bench default) | 21.1 | 16.7 | 2.49 |
| 60.4 GiB (bench with ANE counted) | 18.5 (-12%) | 22.5 | 2.82 (+13%) |
| 47.3 GiB (serve with ANE counted) | 15.7 (-26% vs 75.5) | 30.3 | 3.11 |

So counting the ANE models costs about 12-16% of decode speed for the ANE's 38% of prefill speed. Not counting them
(`STBL_MAC_ANE_GIB=0`) keeps decode as it is but puts the engine about 15 GiB over its cap: 105 GiB at a 90 GiB cap,
past the 100 GiB at which this Mac was seen to swap with apps open. Which to choose is the user's call. Smaller
models halve the cost: INT8 weights are 6.0 GB of files (about 7.5 GiB wired), at the price of the one large logit
error seen in the INT8 comparison.

The ANE driver keeps a freed model's memory: in `tests/mac/ane/test_reload.mm`, after loading and running all 120
programs then freeing them, wired memory fell only from 20.9 to 15.0 GB, and a reload took 0.42 s (the first-ever load
compiled for 130 s). Only the process's exit gives it all back. So loading the models for a long prompt and freeing them
after would not give the expert cache its memory back, in the same process. Round 3 loads them in a helper process
instead, which exits after the prompt.

## Round 2: compressor and indexer projections, decode energy

**Compressor and indexer projections on the ANE: not done, too small.** Only 4 layers have a compressor (wkv and
wgate, 2 x 512 x 5120 BF16) and 8 an indexer (wq_b 4096 x 1280 FP8, weights_proj 32 x 5120 BF16; wk 128 x 512 needs the
compressor's output first). That is about 64M multiply-adds per position for the whole model, against 5,080M for what the
ANE does now (1.3%). The bound, measured: with those projections skipped entirely (a measuring hack, wrong output, not
committed) and `STBL_MAC_ANE_WOB=gpu` (where the GPU is the limit, the best case), prefill went from 39.45 to 37.54 s.
That is the most an ANE version could save, before adding its own ANE time (in the plain ANE mode the ANE is the
limit in the attention phase, so there it would cost time). Two runs; the run-to-run spread is about 1 s. Not worth a
BF16-to-FP16 copy of the weights that is not exact.

**Decode energy: exact switches that exist.** Measured with macmon over the decode window (`energy.py` now takes the
suite's own decode seconds), 256 tokens, default path, 90 GiB cap. Every run in a sample gave the same tokens.

| sample | setting | tok/s | GPU W | chip W | chip J/token |
|---|---|---|---|---|---|
| py-lru | default | 22.4-22.8 | 25-26 | 54-55 | 2.39-2.43 |
| | `STBL_MAC_SPEC=0` (no stall-time guess) | 20.2-20.4 (-10%) | 15 | 41-42 | 2.03 (-15%) |
| | `STBL_MAC_SPEC_SKIP=2` (guess without attention) | 21.4 (-5%) | 18 | 44 | 2.04 (-14%) |
| en-story | default | 18.2-18.6 | 25-27 | 55-57 | 2.92-3.08 |
| | `STBL_MAC_SPEC=0` | 17.7-18.0 (-3%) | 23-24 | 49-50 | 2.70-2.82 (-8%) |
| | `STBL_MAC_SPEC_SKIP=2` | 18.4 (-1%) | 24.5 | 50 | 2.72 (-7%) |
| c-hashtable | default | 25.6 | 20.5 | 45.8 | 1.79 |
| | `STBL_MAC_SPEC=0` | 22.2 (-13%) | 9.7 | 34.1 | 1.53 (-14%) |
| | `STBL_MAC_SPEC_SKIP=2` | 23.6 (-8%) | 11.5 | 36.7 | 1.55 (-13%) |

- The stall-time guess (step.mm: while a layer's expert reads are in flight, the GPU runs the next layer on a guessed
  input to choose the next reads) costs about 10 W of GPU power in decode. Turning it off, or running it without its
  attention (`STBL_MAC_SPEC_SKIP=2`, so far a debugging switch), saves 7-15% chip J/token, but costs 1-13% speed. The
  output is unchanged either way. So these are a speed-for-energy trade, not a free win; `SPEC_SKIP=2` is the better
  trade (about two thirds of the speed loss for nearly all the energy). Single runs: the spread is about 2%.
- Host spin (`STBL_MAC_SPIN_US=0` instead of 200 us before sleeping): about 1 W less, speed the same, within noise.
- Drafting off (`SUITE_NOSPEC=1`): worse where drafts are accepted (py-lru 3.21 vs 2.40 J/token), a little better
  where they are not (en-story 2.84 vs 3.07). Drafting stays on.
- CPU is 15-20 W in decode against 12-17 W idle (other apps), so CPU threads are not where the energy goes.

## Round 3: the models in a helper process (memory)

Goal: count the ANE models under the cap and still decode with the expert cache the engine has without the ANE.

**Design.** `stbl_ane_helper` (`stbl/mac/ane/ane_helper.mm`, `ane_proc.h`) loads the 120 models and runs one call per
request on a socket. The pass's FP16 rows (the chunk buffers of `PfAne`) live in a shared-memory region (`shm_open`,
unlinked at once; the helper inherits the descriptor) that both processes wrap as no-copy Metal buffers, one per chunk
piece (768 MB for 4,096 rows). The engine's ANE worker thread sends (kind, layer, chunk) and waits for the reply, as it
waited for the in-process call before; nothing else in the pipeline changed. A pass of at least `STBL_MAC_ANE_MIN`
tokens (4,096) starts the helper; the next forward that is not a prompt pass (`stbl_step`, `stbl_step_n`, a prompt
short enough for forwards of 8) ends it (`prefill::ane_release`): quit, `waitpid` (13-60 ms).

**The expert cache's tail.** The cache is sized as without the ANE (`cache_bytes` no longer subtracts the models). Its
last 15.1 GiB (`STBL_MAC_ANE_GIB`, 1.25 x the model files; 862 slots) are a buffer of their own (`CacheConfig::tail_slots`,
contiguous GPU numbering as for caches past one buffer). Before the helper starts, `experts::shed` takes the tail's
slots out of the cache (their experts dropped, reads into them waited for) and releases the buffer; after the helper
exits it allocates a new one (its GPU address may differ: the slot numbering is recomputed, which only needs it above
the pool's first buffer) and gives the slots back empty. So the engine plus the helper stay under the cap at every
moment, and decode has the whole cache again, its tail refilled from the SSD by later misses.

Two things kept the released buffer alive, found by its reference count (3 before the release, 2 now): the drafter's
command buffers (retained references, autoreleased on Python's thread, which has no autorelease pool: never freed) and
`objc_getAssociatedObject` on the pool's reach array (an atomic association: retained and autoreleased on every
`use_reach`). Each API call now drains a pool (`guarded`, `stbl_open`) and the association is non-atomic. With them the
engine's footprint falls from 86.6 to 71.7 GiB while the helper runs. Marking the buffer purgeable-empty instead freed
nothing (`tests/mac/ane/test_purge.mm`: footprint and wired unchanged, contents kept); releasing a buffer frees it.

**Exactness.** Default path (`STBL_MAC_ANE` unset), after all of round 3: bfcl-multiple_0 (`SUITE_NOSPEC=1`) and
lbv2-66f39aa7 (64 tokens) gen_ids and top equal to the references (`~/mk-runs/gate-pk/B`, `~/mk-runs/long-check2/pass`).
ANE on with a short prompt (bfcl-multiple_0, 685 tokens: the helper never starts) gives the default path's gen_ids and
top. ANE helper, in-process counted and in-process uncounted all give the same gen_ids and top on lbv2-66f39aa7 (64 and
256 tokens): the helper changes where the models run, not what they compute.

**Bench, 90 GiB cap**, lbv2-66f39aa7 (15,834 tokens) then 256 tokens with the drafter, single runs (macmon, as
`energy.py`; the machine had other apps busy, so prefill rates were lower than in rounds 1-2):

| | expert cache | prefill tok/s | chip J / prefill token | decode tok/s | misses/token | chip J / decode token |
|---|---|---|---|---|---|---|
| ANE in-process, counted (round 2) | 60.4 GiB | 325 | 0.126 | 12.8 | 42.7 | 3.14 |
| ANE helper (round 3) | 75.5 GiB (60.4 during the prompt) | 323 | 0.135 | 13.9 | 33.3 | 3.05 |
| ANE helper, rerun on the final build | same | 344 | 0.126 | 14.6 | 33.2 | 2.99 |
| ANE in-process, not counted (over the cap) | 75.5 GiB | 307 | 0.127 | 14.7 | 32.9 | 2.52 |

(The first helper run was before the autorelease fix, so the tail's memory was not yet given back during its prompt;
decode is not affected by that. The decode rates move with the drafter's tokens per pass, 1.7-1.9 for the helper runs
and 2.2-2.3 for the in-process ones on the same text: single runs, spread about 5%.)

The helper decodes with the misses of the full cache (33.3 against 32.9 a token, against 42.7 counted). Short prompts
(under 4,096 tokens, e.g. lbw-en-98's 1,500 tokens of decode) do not start the helper, so they run as without the ANE:
21.1 tok/s and 2.49 J/token at 75.5 GiB (round 2's table), not 18.5 and 2.82.

**Serve's reserve (idea 3).** Serve's expert cache was 13 GiB smaller than the bench's at the same cap because serve.py
defaulted to `--mode agent`: 15 GiB left free in all (the engine's own 4.25 GiB headroom at ctx 65,536 plus a 10.75 GiB
reserve), plus its 2 GiB session budget (`STBL_CACHE_RESERVE_GIB`), against the bench's 4.1 GiB headroom. The agent
reserve comes from the CUDA engine, which has no total cap; on the Mac the cap (default 90 of 128 GiB) already leaves the
rest to macOS and the apps, so the reserve was counted twice. serve.py now defaults to `--reserve 0` on macOS
(`--reserve` / `--mode agent` still give the old behaviour): headroom and reserve 6.2 GiB, expert cache 73.2 GiB
(+10.8 GiB; 62.4 before). The rest of the gap to the bench (2.3 GiB) is the session budget and ctx 65,536's
attention caches, which serve uses. The same change was made and measured independently in
`docs/mac/decode-small.md` (with serve's peak footprint under load, and the idle-residency default); serve.py has one
implementation of it.

**Serve, 90 GiB cap** (`scripts/ane/serve_mem.py`: lbv2-66f39aa7 streamed, then a short chat, 256 tokens each,
single runs):

| | expert cache | prefill tok/s | decode tok/s after the long prompt (J/token) | short chat decode tok/s (J/token) |
|---|---|---|---|---|
| before: ANE in-process, agent reserve | 47.3 GiB | 253 | 10.8 (3.34), 51.0 misses | 13.7 (3.01), 35.7 misses |
| ANE helper, reserve 0 | 73.2 GiB | 338 | 15.7 (2.66), 32.5 misses | 17.8 (2.76), 21.2 misses |
| no ANE, reserve 0 | 73.2 GiB | 174 | 14.4 (2.50), 28.7 misses | 15.4 (2.32), 20.0 misses |

The ANE helper's serve run was repeated: in the first one (prefill 221 tok/s, decode 12.7 and 14.2 tok/s, 2.79 and 2.49
J/token, the same misses) the ANE calls took 50 s instead of 18 s (other apps were using the machine, Zoom among them,
which may use the ANE). Decode after the long prompt keeps the misses of the cache without the ANE (32.5 against 28.7
for the default path, whose text differs; 51.0 before), and the short chat's are the same (21.2 against 20.0; 35.7
before). So in serve the ANE now costs no decode memory, and the reserve fix gives every mode, the default path
included, 10.8 GiB more cache.

**Not done.** Ideas 2 and 4 (part of the layers on the ANE, smaller models) would trade prefill speed or exactness for
memory during the prompt only; with the helper the models cost nothing in decode, so they matter less now. Warming the
tail after the prompt (reading the hottest uncached experts into it) was not needed: the misses after an ANE prompt
were already those of the full cache.

## Tools

- `scripts/ane/convert_dsv41.py` (converter), `check_layer.py` (layer vs FP32/exact references), `compare_logits.py`,
  `energy.py` (macmon around a bench run, J/token per window), `micro_*.py` (microbenchmarks).
- `tests/mac/ane/test_bridge.mm` (correctness, latency, GPU concurrency), `test_contend.mm` (call times beside GPU
  load; `BIG=k` for the buffer-size effect), `test_mem.mm`, `test_window.mm`, `test_reload.mm`, `test_purge.mm`
  (purgeable-empty against releasing a Metal buffer), `test_helper.mm` (a helper on shared memory: round trip against the in-process call; written for round 3, the engine runs above are what was measured).
- `scripts/ane/serve_mem.py` (serve's memory lines, speed and chip energy per turn).

## Next

- The routed experts (~14.6 s of the 39 s on the GPU) and the attention core are now the limit; the ANE has spare time
  in the FFN phase.
- The GPU is now the limit: dense 15-18 s plus routed experts 14.6-15.5 s of a 39 s prefill. Moving more work to the
  GPU's attention phase is what is left; the compressor and indexer projections are too small to matter (section
  Round 2).
- Memory: done in round 3 (the helper process); below, the earlier attempt to shrink the models. Tried to shrink them: FP16 attn_in with
  INT8 attn_out and shared (`~/models-ane/dsv41/S512-mix`, symlinks) counts 9.9 GiB instead of 15.1 (expert cache 65.6
  instead of 60.4 GiB at the bench's settings) at the same speed (396 tok/s). But its logits have outliers: max |dlogit|
  125 at one position (15455) and 48 at another, against 13-27 for FP16 and the MM noise floor; top-1 92.3%, KL median
  7.8e-3. The top-1 token held at those positions, but the size of the error is not at the noise floor, so INT8 is not
  adopted. Why per-channel INT8 gives these outliers (an activation outlier hitting a coarse channel scale?) is not known.
