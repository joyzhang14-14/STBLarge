# `ref`: the official implementation on this Mac, golden data, tolerances, the bench

Owner of `ref/mac/`, `tests/mac/ref/`, this file, and the golden data in `~/mk-ref/dsv41-1214/`.

## What runs

`ref/mac/run_ref_mac.py` runs **DeepSeek's own `inference/model.py`** (shipped in the checkpoint, revision
`1589ebaa`, unmodified) on the CPU of this Mac (torch 2.16, Python 3.12, venv in `ref/mac/.venv`, gitignored):

- The official `kernel.py` is tilelang (CUDA). Upstream's `ref/kernel.py` replaces it, as on the Spark: the same
  arithmetic in plain PyTorch (FP32 compute; activation FP8 quantization with power-of-two UE8M0 scales rounded up by
  the same exponent test; FP4 quantization ties-to-even with E8M0 or E4M3 scales as the kernel picks; GEMMs on the
  exact dequantized FP8 / FP4 values, FP32 accumulation, BF16 output; sparse attention with the sink in the
  denominator and the probabilities cast to BF16 before P x V; the same Sinkhorn). I checked it line by line against
  the official tilelang kernels: the only differences are summation order and, in `sparse_attn`, the online softmax
  (the kernel casts P to BF16 relative to the running max of 64-key blocks, the stand-in relative to the global max).
  Both are "order of computation" differences, which is what the tolerance below measures.
- Weights as the official `convert.py` makes them at world size 1: `wo_a` dequantized to BF16 (FP8 x 32x32 E8M0, in
  FP32, then BF16); routed experts kept FP4 (I8 in the file viewed as `float4_e2m1fn_x2`) with E8M0 scales; every
  other tensor in its stored dtype, BF16 -> FP32 where the model declares an FP32 parameter (the head, the
  compressors at ratio 2, the DSpark confidence projection). No requantization, nothing skipped.
- Memory: dense weights are zero-copy views of the memory-mapped shards; only the converted ones are copied (5.3 GiB).
  Routed experts are `pread` on first use into an LRU (`STBL_REF_EXPERTS`, default 256 = 4.6 GB). Engram rows are read
  from the 101 GB tables per lookup. Measured on the full model: **max RSS 24.1 GB (file pages included), peak
  footprint 14.8 GB**, under the 40 GB cap.
- Only complete shards are used (`ckpt.py`: header's last offset + header length + 8 == file size); a run that needs a
  missing shard stops and names it. `--n-layers N` builds the first N layers only (tests).
- Speed (8 threads, other agents running): prefill of 29 tokens 31-41 s, decode 5 s per token (about 260 routed experts
  read per token, 4.7 GB), DSpark adds about 1 s.

```bash
cd ref/mac && uv venv -p 3.12 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install "torch>=2.10" "transformers>=4.57.6,<5" \
    tokenizers "safetensors>=0.7" numpy sympy pillow tqdm pytest huggingface_hub
.venv/bin/python run_ref_mac.py OUT --system "You are a helpful assistant" --prompt "What is the capital of France?" \
    --tokens 6 --dspark
# ref: 1265 dense tensors in 1s (5.3 GiB copied, the rest mapped), prompt 17 tokens, 8 threads
# ref: step 0 token 671 'The' 30.7s experts loaded 1834
# ... ref: text 'The capital of France is Paris' (57s)        max RSS 24.1 GB, peak footprint 14.8 GB
```

Options: `--stepwise` (prompt one token at a time), `--dspark` (the official DSpark draft head after every step, its
drafts saved; the generated tokens stay plain greedy), `--golden` (activations, below), `--layers-detail` (default
`0,1,2,8,14,20,24,37,38,39`), `--calls` (default `0,1,2`), `--streams` (every layer's output stream at every
position), `--ids` instead of `--prompt`, `--ctx` (default 1024), `--no-eos-stop`. `STBL_OFFICIAL` = checkpoint dir,
`STBL_REF_THREADS` (default 8).

`ref/mac/make_golden.sh [golden|stepwise|compare|routes]` regenerates everything in `~/mk-ref/dsv41-1214`.

Tests: `ref/mac/.venv/bin/python -m pytest tests/mac/ref -q` (10 tests: the shard reader and completeness check;
every code of E4M3, E8M0 and E2M1 against its definition; the kernel stand-ins against FP64 computations from the
stored values; one real layer batched against stepwise, when the shards are there).

## Golden data (`~/mk-ref/dsv41-1214/`, described file by file in its `README.md`)

Three prompts, exactly the first prefill of three `bench_suite.py` samples (system "You are a helpful assistant",
chat mode; ids checked equal to `bench_suite.py build`'s): `en-story` (29 tokens), `chat` (28, Chinese),
`c-hashtable` (37). Each: 16 greedy tokens, DSpark on.

- `<prompt>/run.npz`: `prompt_ids`, `ids`, `logits` [16, 129280] (fp32, the model's own, `scripts/compare.py`
  format), `prompt_logits` [prompt, 129280] (every prompt position), `routes` / `route_weights` [positions, 40, 6],
  `streams` [positions, 40, 4, 5120] (each layer's output stream), `drafts` [steps, 5], `mtp_routes`.
- `<prompt>/call000-prefill.npz`: module boundaries of the prompt for layers 0, 1, 2, 8, 14, 20, 24, 37, 38, 39:
  block in/out streams and pre-mix, mHC `pre/post/comb` of both sublayers, attention input (after `attn_norm`), q after
  RoPE, the KV rows attended (window + compressed), the top-k indices, the raw attention output, the attention
  output and the stream after it; the compressor's latent and the indexer's top-k on source layers; the router's
  logits, weights and chosen experts; every routed expert call's input rows, weights and output; the shared expert;
  the MoE output; Engram input, hash ids, looked-up rows and output on layers 1 and 14; the embedding; the final
  norm and the logits of every position.
- `call002-step.npz`, `call004-step.npz`: the same for the first two decode steps (with the KV caches the prompt
  filled). `call001/003/005-spec.npz`: DSpark (seed call, then two draft calls): `main_hidden`, the three MTP blocks'
  boundaries, draft ids, draft logits [5, 129280], confidence.
- `stepwise/<prompt>/`: the same prompts run one token at a time (the self-comparison).
- `routes/c-hashtable/run.npz`: the route trace for the `experts` module: 384 generated tokens, `routes`
  [positions, 40, 6] int16 and `route_weights`, plus `mtp_routes` of the drafter.

## Tolerances: the official implementation against itself (batched prefill vs `--stepwise`)

The official implementation, run twice on this Mac with only the chunking changed (the prompt in one prefill, against
one token at a time with `--stepwise`), on the three golden prompts, 16 greedy tokens each. All three generate the
same 16 tokens both ways. Every position up to the first differing token is compared, as in Appendix A of the technical
report (`ref/mac/selfcompare.py`, results in `~/mk-ref/dsv41-1214/selfcompare-*.{txt,json}`). This official
`model.py` can only prefill at position 0 or feed one token at a time (its decode path writes one KV slot), so
"blocks of 2, 3, 4" and a chunked mode as in the report's 1017 baseline are not available; token by token is the
variant.

| Statistic (logits, per position) | prompt positions (94) | generated positions (45) | all (139) | report, 1017 baseline |
|---|---|---|---|---|
| largest \|dlogit\| over the vocabulary, median | 1.74 | 2.28 | 2.03 | 2.22 |
| ... 90th percentile | 3.22 | 3.14 | 3.16 | 3.76 |
| ... maximum | 4.50 | 4.08 | 4.50 | |
| \|dlogit\| at the reference's top token, median | 0.28 | 0.67 | 0.32 | 0.48 |
| ... 90th percentile | 0.81 | 2.45 | 1.48 | 1.44 |
| ... maximum | 1.46 | 3.23 | 3.23 | 10.6 |
| KL(batched \|\| stepwise), median | 1.1e-2 | 1.3e-4 | 9.0e-3 | 8.3e-6 |
| ... 90th percentile | 9.2e-2 | 7.0e-2 | 8.2e-2 | 6.0e-2 |
| ... maximum | 0.31 | 0.19 | 0.31 | 1.27 |
| positions with a different top token | 13 (13.8 %) | 0 | 13 (9.4 %) | 3.6 % |

`scripts/compare.py` on the same pairs: `same 16 tokens; worst max|dlogit| 4.0800, worst KL 1.87e-01` (en-story),
`3.5998, 7.54e-02` (chat), `2.8208, 1.34e-02` (c-hashtable).

**The bar for the Mac engine** (the report's criteria, Table A.1, with this baseline): run `stbl/run.py` (or the
engine's equivalent) on the three golden prompts, save its logits in the `compare.py` format, and compare every
position with the golden `run.npz` (`prompt_logits` and `logits`): largest |dlogit| median and p90, |dlogit| at the
reference's top token median and p90, KL median and p90 within **1.5x** the baseline column; maxima and the share of
positions with a different top token within **2x**; where a generated token differs, the reference's lead there must
be small (the report's limit: the reference's own largest lead at a flip; here 1.07, the largest top-1/top-2 gap of
the batched run at the 13 positions where stepwise picked another token). The
engine must also reproduce its own output when run token by token.

**Why it is this large: FP8 activations.** Every FP8 linear quantizes its input to E4M3 (3 mantissa bits) with a
power-of-two scale per 32 values; a change of the input in the 4th significant digit flips some elements by one FP8
step (6-12 %). The residual stream (BF16) therefore drifts: relative RMS difference of the stream, batched vs
stepwise, mean over positions, by layer: 0: 0.06 %, 1: 2 %, 2: 4 %, 8: 7-9 %, 14: 9-11 %, 20: 12-13 %, 39: 12-35 %
(`selfcompare-*.json`, `streams`). Comparing full streams layer by layer against the golden ones is therefore only
meaningful for the first layers; deeper, compare module by module from recorded inputs.

**Module tests from the golden files**: feed a module the recorded input of the same call and compare its output
with the recorded output. With identical inputs, the official code differs from itself by order only; measured on
layer 0 (identical inputs both ways), batched vs stepwise, per position:

| boundary | rel. RMS, median | rel. RMS, worst position | max \|d\| / max \|ref\| |
|---|---|---|---|
| `attn.q` | 1e-8 | 3e-5 | 2e-4 |
| `attn.o` (sparse attention) | 0 | 6e-5 | 6e-4 |
| `attn.out` | 0 | 2.0e-3 | 2.1e-3 |
| `attn.stream_out` | 9e-6 | 1.4e-3 | 4.0e-3 |
| `hc_ffn.comb` | 7e-7 | 6e-5 | 6e-5 |
| `gate.logits` | 3e-6 | 3e-4 | 5e-4 |
| `shared.out` | 4e-7 | 1.3e-2 | 5.8e-3 |
| `ffn.out` | 3e-4 | 1.2e-2 | 5.3e-3 |
| `block.x_out` | 3e-4 | 5e-3 | 7.6e-3 |

So: a module that computes what the official code computes, with FP32 accumulation in any order, matches the
golden output to about 1e-3 relative RMS at most positions, with single positions up to about 1-2 % where an FP8
rounding of an activation flipped. A module test should check both (median small, worst position bounded), and the
router's chosen experts should agree except where the recorded scores (`gate.logits` -> sqrt(softplus) + bias) of
the 6th and 7th expert are within that noise. Bit-exact equality is not the bar; the end-to-end table above is.

## The bench

`scripts/bench_suite.py` drives the engine through the C library (`ctypes`, `--lib`), not the HTTP server: one process
per sample, cold expert cache, greedy, DSpark drafts with `--spec --conf=auto` as `stbl/run.py`. Two things in it are
Linux-only (the default `--lib stbl/libstbl.so` and `machine_state()` reading `/proc` and `/dev/shm`);
`ref/mac/bench_mac.py` replaces just those on macOS and calls its `main()`, so nothing measured changes. `fetch` and
`build` run here (done: `~/mk-ref/bench/deepseek`, 13 samples). `run` needs the engine module's `stbl/libstbl.dylib`
with the functions `bench_suite.run()` calls: `stbl_open`, `stbl_vocab`, `stbl_error`, `stbl_stats`, `stbl_step_n`,
`stbl_rollback`, `stbl_draft`, `stbl_draft_stats`, `stbl_close`, `stbl_prefetch`, and `stbl_prefill` (required; the
chart's default `STBL_PREFILL_LAYERWISE=1` prefills with it, `=0` feeds the prompt through `stbl_step_n` in chunks of
8); `stbl_head_screen_mode`/`stbl_top1`,
`stbl_draft_lazy`/`stbl_draft_auto`, `stbl_draft_leaf`/`stbl_rollback_path`/`stbl_leaf_stats`, `stbl_io_bytes`,
`stbl_read_wait`, `stbl_blocking`, `stbl_guess_stats`, `stbl_head_screen_stats`, `stbl_pf_disposition`,
`stbl_bw_state`, `stbl_cache_warm`/`stbl_cache_free_slots` (optional, detected with `hasattr`).

The Spark chart's command (its defaults: every sample's own token cap, ctx from the sample, DSpark on), on the Mac:

```bash
B=~/mk-ref/bench/deepseek   # fetch + build done once:
# ref/mac/.venv/bin/python ref/mac/bench_mac.py fetch --bench $B && ref/mac/.venv/bin/python ref/mac/bench_mac.py build --bench $B
for s in c-hashtable py-lru en-story zh-essay chat bfcl-simple_python_0 bfcl-multiple_0 bfcl-parallel_0 \
         tau-airline-113 lbv2-66f39aa7 lbv2-66fcf2f2 lbw-en-98 lbw-zh-95; do
  ref/mac/.venv/bin/python ref/mac/bench_mac.py run out-mac $s --bench $B --model ~/models/DeepSeek-V4.1-Flash-1214
done
ref/mac/.venv/bin/python ref/mac/bench_mac.py summary out-mac --bench $B
```

The summary's "Combined mean" is the number to set against the Spark's 22.2 tok/s decode; prefill tok/s per sample
against 277. The short check of `CONTRIBUTING.md` is the same with `--tokens 512` and two samples. Outputs are
compared with `cmp out-a/X.ids.json out-b/X.ids.json`.

## Not done

- The route trace and the long-position golden step (`routes/c-hashtable`, 600 tokens): ROUTES_STATUS
- Only the token-by-token variant of the self-comparison (see above); 3 prompts, 139 positions (the report pooled
  1,119 positions of 5 samples). More prompts or longer generations would tighten the percentiles; `make_golden.sh`
  takes about 5 minutes per prompt and run on this Mac with other jobs.
- Positions beyond the golden prompts: the indexer's top-512 selection only happens past 512 compressed positions
  (ratio-1 layers: the 600-token route run records its last step at position 635; ratio-2 layers would need 1,024+
  positions, candidate blocks 16,384+). No golden data there yet; a long prefill on the CPU reads nearly every
  expert of every layer (about 280 GB) and was not run.
- Images (vision) are off: the reference builds the text model only.
- No reference on the GPU (MPS): the CPU is exact enough (FP32 accumulation) and fast enough (5 s per token).
- `bench_mac.py run` cannot run until the engine module's `libstbl.dylib` exists; `fetch` and `build` were run.

## Requests to other modules

- `engine`: `stbl/libstbl.dylib` exporting the functions listed under "The bench" with `stbl.h`'s signatures;
  `bench_mac.py` then runs as is (it imports only `Tok`, `VerifyCost` and `drafts_to_verify` from `stbl/run.py`; the
  `libstbl.so` name in `run.py`'s own `main` is yours for `stblarge run`).
- Everyone: compare with the golden files at the tolerances above, not bit-exactly; the reference is itself
  only defined up to them.
