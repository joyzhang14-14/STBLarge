# DeepSeek-V4.1-Flash-1214 on Apple silicon (Metal)

The Mac engine runs DeepSeek-V4.1-Flash-1214 on a 128 GB Apple silicon Mac with Metal kernels. It uses the released
weights as they are: FP8 with 32x32 block scales, FP4 routed experts and BF16. Nothing is requantized. The Python front
end (`stblarge run`, `stblarge serve`, `scripts/bench_suite.py`) is the same as on Linux. The engine behind it lives in
`stbl/mac/`. It builds `stbl/libstbl.dylib` and implements the same C interface as the CUDA engine (`stbl/stbl.h`).
It runs DeepSeek-V4.1 only; on macOS, `stblarge` refuses other checkpoints with a message that says so.

Tested only on an Apple M5 Max (40-core GPU, 128 GB), macOS 27.2.1 (Darwin 27.2.0, page size 16384).

## Speed

Decode speed in tokens per second, from `scripts/bench_suite.py` at its defaults: one sample per process, cold start,
greedy, DSpark drafting on. Measured on the M5 Max above: under the default 90 GiB memory cap on 2026-12-21, and under a
100 GiB cap (`STBL_MEM_CAP_GIB=100`) on 2026-12-20. Both write the same tokens. The DGX Spark figures are the README's
chart.

| Sample | Mac, 90 GiB cap | Mac, 100 GiB cap | DGX Spark |
|---|---:|---:|---:|
| Code, C | 29.9 | 32.5 | 31.0 |
| Code, Python | 25.8 | 28.3 | 26.7 |
| Tool call, simple | 25.8 | 28.0 | 26.4 |
| Tool call, parallel | 21.1 | 23.2 | 26.2 |
| Tool call, multiple | 25.2 | 28.1 | 26.2 |
| Airline support | 20.4 | 22.6 | 22.2 |
| Chat | 22.8 | 24.1 | 19.3 |
| Long document 1 (15,834-token prompt) | 18.2 | 20.5 | 21.3 |
| Long writing, English | 21.5 | 21.0 | 18.4 |
| Long writing, Chinese | 20.7 | 20.4 | 19.0 |
| Essay, Chinese | 19.6 | 20.4 | 17.4 |
| Story, English | 19.4 | 19.5 | 15.5 |
| **Average of these 12** | **22.5** | **24.1** | **22.5** |

- Long document 2 (a 22,435-token prompt) decodes at 19.9 tokens per second (21.7 under the 100 GiB cap).
- Prefill of the two long prompts is 284 and 293 tokens per second, against the Spark's 277. The prompt pass runs
  layer by layer, so each layer's experts are read from the SSD once per prompt, and the next layer's are read while
  this one computes. Its attention runs 128 rows per call, with each row's sums in the same order as at one row.
- With the opt-in ANE prefill (`STBL_MAC_ANE=1`, below) the same prompts prefill at 381 to 401 tokens per second on
  a quiet machine.
- What limits decode is reading routed experts from the SSD. The expert cache is 75.6 GiB under the 90 GiB cap and
  85.6 GiB under the 100 GiB cap, against about 104 GiB on the Spark.
- Under the 100 GiB cap the cache takes two Metal buffers, since one is at most 80.6 GiB on this GPU
  ([experts.md](experts.md), "Memory"). The process's peak footprint is 99.0 GiB, on the 22,435-token prompt. macOS
  can still swap at this cap when other large apps are open.

## ANE prefill (opt-in)

`STBL_MAC_ANE=1` runs the prefill's attention projections and the shared expert on the Neural Engine, through Core AI
(macOS 27), while the GPU runs the rest. The two overlap. Decode does not use the ANE. The activations are FP16 on the
ANE, so the output differs from the default path's. It is off by default, and without it the engine is bit-identical
to the default path. The ANE models are converted once with `scripts/ane/convert_dsv41.py` (about 12 GB).

Prompts of 4,096 tokens or more start a helper process (`stbl_ane_helper`, built by `make -C stbl/mac`) that holds the
ANE models. While it runs, the last 15.1 GiB of the expert cache is given back to make room for it. The helper exits
before decode, so decode keeps the full cache. Shorter prompts never start it. `STBL_MAC_ANE_MIN` sets the prompt
length, and `STBL_MAC_ANE_HELPER=0` loads the models in the engine's own process instead.

Prefill on Long document 1 (15,834 tokens), 90 GiB cap, single runs with other apps open:

| | ANE off | ANE on |
|---|---:|---:|
| `scripts/bench_suite.py` | 260 tok/s | 320-344 tok/s |
| `stblarge serve` | 174-191 tok/s | 338 tok/s |

Decode after the prompt is about the same either way, since the cache is the same size (serve: 14.4 tok/s off, 15.7
on). On a quiet machine prefill went from 285-289 to 389-401 tok/s, and chip energy per prompt token from 0.21 to about
0.14 J. See [ane.md](ane.md).

## Quality

- Every weight keeps the bits of the released checkpoint. Activations are quantized as the official code quantizes
  them, and sums are kept in FP32.
- Against the official implementation, run on the Mac's CPU (`ref/mac/`, [ref.md](ref.md)), the logit differences
  are, at the median, the same size as the official implementation's own differences when only its chunking
  changes. The largest differences are somewhat bigger (6.8 against 4.5).
- With drafting off, the output is identical across cache sizes, and with the stall-time guess on or off.
- With drafting on, the output is the same tokens as with drafting off, and the same from run to run. Every kernel of
  a forward gives a position the same bits whatever the forward's row count (up to 8): the matrix kernels keep the
  one-row order at 2 to 8 rows ([linear.md](linear.md), "Row-count independence"; `tests/mac/engine/rowcount.py`
  checks every stage of every layer).

## Serving

- When a client leaves during a prompt pass, the pass stops at its next layer, within about a second (`stbl_cancel`),
  and the conversation goes back to its last checkpoint. `--prefill-chunk-s` is not needed for this on the Mac.
- Bad requests get a 400 or 413 reply. A second SIGINT or SIGTERM cuts the running request; a third exits at once.
- `--kv-shared HOST:PORT` (or `STBL_KV_SHARED`) also keeps prefix snapshots in a Kvrocks or Redis server that other
  Macs running the same model and engine build can reach. On a local miss the server looks there, for at most 3 s
  (`--kv-shared-deadline-s`), before it prefills; new snapshots are pushed in the background. If the server cannot be
  reached, the local disk is used as before. The password is read from `--kv-shared-pass-file`. Keys expire after 7
  days. The namespace holds the served model name and a hash of the engine sources, its switches and a sample of the
  weights, so two different checkpoints never share states. See `stbl/kv_shared.py`.
- On macOS `stblarge serve` keeps no `--mode agent` reserve by default. The memory cap already leaves the rest of the
  machine free, so the reserve only shrank the expert cache: 62.4 GiB before, 73.2 GiB now. `--reserve GIB` or
  `--mode agent` gives the old behaviour. Other systems keep the 15 GiB default.
- Serve also keeps the expert pool resident through idle time on macOS (`STBL_MAC_POOL_RESIDENT_MS=100`), so the
  first request after a pause starts faster (time to first token 1.94 to 1.34 s after 3 s idle). It does not change
  any output. See [decode-small.md](decode-small.md).
- `/v1/stbl/stats` includes `engine_idle`: what the engine holds between requests (pinned cache slots, reads in
  flight, store leases, Engram tickets, a draft round open, a half-written sequence, and the position).

## What you need

- An Apple silicon Mac with 128 GB of memory.
- Xcode 26 with its licence accepted (`sudo xcodebuild -license accept`).
- [`uv`](https://docs.astral.sh/uv/) and Python 3.12.
- About 810 GB of free disk: 510 GB for the checkpoint and 296 GB for the packed copy of the experts.

## Quick start: one command

```bash
curl -fsSL https://raw.githubusercontent.com/joyzhang14-14/STBLarge/main/scripts/mac-setup.sh | bash
```

It checks the Mac (Apple silicon, 128 GB, Xcode and its licence, free disk), installs `uv` if needed, clones and builds
the engine, downloads the checkpoint (510 GB, resumes if cut off), writes the packed experts (296 GB) and starts a chat.
Each step is skipped when it is already done, so after an interruption run it again. `STBL_DRY_RUN=1` only checks the
Mac and says what it would download; `STBL_NO_RUN=1` sets up without starting the chat. Run from a checkout, it uses
that checkout. The steps it runs are below.

## Install and run (by hand)

From the top of the repository:

```bash
uv venv .venv --python 3.12 && . .venv/bin/activate && uv pip install -e .
make -C stbl/mac                      # builds stbl/libstbl.dylib (stbl/backends.py's Metal row)
```

Download the checkpoint (about 510 GB) to `~/models/DeepSeek-V4.1-Flash-1214`. The tested revision is
`1589ebaad349c28fa53ee02584ff0b48c1728522`.

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir ~/models/DeepSeek-V4.1-Flash-1214
```

Write the packed copy of the routed experts. This one-time step takes a few minutes and writes 296 GB to
`~/models/DeepSeek-V4.1-Flash-1214.mac-experts`. Each expert becomes one page-aligned block, so a cache miss is one
direct read. Without it, the engine reads from the shards; a lone miss then takes 3.1 ms instead of 1.9 ms, and the
cache simulator puts decode about 25% slower.

```bash
make -C stbl/mac/experts pack
stbl/build/mac/experts/pack --rev 1589ebaad349c28fa53ee02584ff0b48c1728522
stbl/build/mac/experts/pack --check --deep   # optional: re-reads every expert and checks its CRC
```

Then run it as on Linux:

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214            # chat in the terminal
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214          # HTTP API on port 8008
```

## Images

`stblarge serve` takes images on macOS as it does on CUDA: OpenAI `image_url` parts (base64 `data:` URLs), through the
same `stbl/models/deepseek_v41/vision_serve.py` and `vision_pre.py`. The vision tower
(`stbl/mac/vision`) runs on the GPU. It is loaded on the first image request, in about 0.25 s.

- **Speed.** Encoding takes 0.08 s for a 512 x 512 photo (184 image tokens), 0.44 s for a 1000 x 1000 screenshot (602)
  and 0.95 s for a 1636 x 1578 chart (962, near the 1,024-token limit). The image's tokens are then part of the prompt
  pass. Right after a start, with a cold expert cache, these short prompts took 4.9 s (194 tokens) to 15.5 s (1,005
  tokens, the tower's first load and the encode included): the SSD reads of short prompts, as for text. A follow-up
  turn about the same image resumes the conversation (21 new tokens, 1.0 s) and does not encode it again.
- **Memory.** The tower's weights take 0.90 GiB. They are counted at load whether an image comes or not, so the expert
  cache is 0.90 GiB smaller and the 90 GiB cap holds. Encoding one image also takes up to 0.54 GiB for a moment, out of the
  headroom. `STBL_VISION=0` turns images off and gives the 0.90 GiB back to the cache.
- **Quality.** The tower's output is within the reference's own rounding spread (engine.md, section 8b). In serve, with
  temperature 0, the answers on four test images were right:
  - Chart: "The model with the highest decode speed is Qwen4-35B-A3B (official BF16 weights) at 75.7 tok/s.
    DeepSeek-V4.1-Flash-1214 shows a prefill speed of 277 tok/s."
  - Photo of a macaw: "This close-up image features the profile of a vibrant red macaw, highlighting its textured white
    facial patch and pale yellow eye. ..."
  - A printed notice: the street, the date, the times and the phone number, and the full text, word for word.
  - A to-do app screenshot: "a task management / to-do list application"; it listed the three tasks still open.
- A prefix snapshot never holds an image, locally or in `--kv-shared`. Snapshots are keyed by token ids, and two images
  of the same size have the same placeholder ids. Conversations with images resume through their sessions, which
  compare the images too.
- `tests/mac/vision/check_tower.py` checks the tower alone against a NumPy reference.

## Memory

The engine keeps about 18 GiB of weights resident: attention, shared experts, the head, the DSpark drafter and
Engram's small parts. The vision tower's 0.90 GiB is counted too (see Images). Everything left under the cap is the
expert cache.

- `--mem-cap GIB` (`stblarge run`, `stblarge serve`, `stbl/run.py`; or `STBL_MEM_CAP_GIB`) bounds the engine's whole
  footprint. The default is **90 GiB**, which leaves room for macOS and a few apps. The CUDA engine does not read it.
- `--mem-cap 100` is about 7% faster on average when little else is open (24.1 against 22.5 tokens per second).
- `--reserve`, `--headroom` and `--cache-max-gib` still work. On macOS, serve's `--reserve` defaults to 0.
- `scripts/ane/serve_mem.py` starts serve, sends one long prompt and a short chat, and prints each turn's rates,
  memory lines, footprint and chip power.
- Nothing else large can run at the same time.

## Benchmark

```bash
python scripts/bench_suite.py fetch && python scripts/bench_suite.py build
python scripts/bench_suite.py run OUT SAMPLE --lib stbl/libstbl.dylib   # one sample; repeat for each
python scripts/bench_suite.py summary OUT
```

`SUITE_FORCE_ND=DIR` (an earlier run's output directory, or one sample's json) makes each round verify as many drafts
as that run's round did, so two builds go through the same rounds and can be compared token for token.

## Tests

```bash
make -C stbl/mac test         # every module's tests, the engine's, and serve.py's on the stand-in library (no weights)
make -C stbl/mac test-model   # the suites that load the model (about 90 GiB)
```

Several module tests also check the kernels on the checkpoint's own tensors, read from
`~/models/DeepSeek-V4.1-Flash-1214`.

## Where things are

| Path | What it is |
|---|---|
| [PLAN.md](PLAN.md) | The plan: goals, quality bar, modules |
| `docs/mac/<module>.md` | Each module: what it computes, how it was checked, measured times, what is not done |
| `stbl/mac/core/` | Metal context, checkpoint reader, FP8 / FP4 / BF16 decoding |
| `stbl/mac/linear/` | FP8 and BF16 matrix kernels for 1 to 16 rows, and the fused FP4 expert kernels |
| `stbl/mac/experts/` | The SSD expert stream: cache, reader threads, packed copy, simulator |
| `stbl/mac/attn/` | Attention of all 40 layers: compressed KV, indexer, candidate blocks |
| `stbl/mac/block/` | mHC, router, shared expert, embedding, screened output head |
| `stbl/mac/engram/` | Engram on layers 1 and 14, rows read from the SSD |
| `stbl/mac/dspark/` | The DSpark drafter and the draft-and-verify protocol |
| `stbl/mac/prefill/` | The layer-wise prompt pass, and the image positions of a prompt |
| `stbl/mac/vision/` | The vision tower (ViT and Aligner) for images |
| `stbl/mac/ane/`, `scripts/ane/` | The opt-in ANE prefill: the Core AI bridge and the model converter |
| `stbl/mac/engine/` | The step, the stall-time guess of the next layer's experts, and the C interface |
| `ref/mac/` | The official implementation on the CPU, golden data, comparisons |

## Known limits

1. A lone expert miss takes about 1.9 ms to read, more than one layer's compute. Answers with few accepted drafts
   (chat, stories) read only 7 to 8 GB/s of the SSD's 13.7, waiting on misses one layer at a time.
2. The stall-time guess is committed only if the layer's reads are still going when the GPU reaches it
   (`STBL_MAC_SPEC_LAZY`, [engine.md](engine.md)); what still holds layers is 0.25 to 0.5 s per 512 tokens.
3. Prefill of short prompts (under about 1,000 tokens) still waits on SSD reads.

The engine's design (a dispatcher on one queue, expert slots in one Metal buffer filled by reader threads) follows
the earlier Metal port of [Yide-Milo-Li/STBLarge-MacBook](https://github.com/Yide-Milo-Li/STBLarge-MacBook), which is
in `stbl/metal/`, `metal/` and `docs/metal/`.
