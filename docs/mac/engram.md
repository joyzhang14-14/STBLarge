# Engram on Metal (`stbl/mac/engram/`)

Engram is in layers 1 and 14 of DeepSeek-V4.1-Flash-1214. It looks up hashed n-gram embedding tables of 384 M rows
each and gates the result into the four hc copies of the residual stream. This module does it as the CUDA engine
(`stbl/models/deepseek_v41/engram.cu`, `kernels_engram.cu`, `core/row_table.cu`) and the official implementation
(`inference/engram.py`, `model.py` `Engram`) do. The tables stay on the SSD. A token's rows are read with `pread`
from the checkpoint as it is stored, through a row cache, and the reads start as soon as the token ids are known.

Status: everything below works and is tested on this Mac against the official hashing and FP64 references,
including the real tables and weights. The engine's expected interface (`open`, `begin`, `rows_ready`, `apply`,
`rollback`, `reset`, `save`/`restore`) is implemented, and `module.mk` puts the module in the library. Running it
inside the engine's step is the `engine` module's part.

## What Engram computes

For position `p` and Engram layer `l`:

1. **Compressed ids.** `c = token_map[token]` maps 129,280 token ids onto 99,092 ids. Tokens that normalize alike
   (NFKC, lowercase, whitespace) share an id; see `build_compressed_token_map`. The map comes from
   `stbl/meta/c90dfa01249db1be.engram`, which `stbl/ckpt_meta.py` made with the official function. It is checked
   equal to the map that the official function builds from this checkpoint's `tokenizer.json` (same sha256).
   Image positions are `DEAD` (-1).
2. **Hash.** The tokens `p, p-1, p-2, p-3` are walked in that order. Lookback stops at the start of the sequence and
   at the first DEAD position, and every slot after that holds `pad` (= `c[2]` = 2). Then:
   `rolling_s = XOR_{t<=s} (tok_t * mult[l][t])`, and for n-gram order `i = 2..4` and head `h = 0..7`:
   `row[(i-2)*8 + h] = rolling_{i-1} mod prime[l][i-2][h] + offset[l][i-2][h]`.
   - There are 48 distinct primes: the smallest primes above 16,000,000 not yet used, drawn per layer, per order,
     per head. Each order restarts its search at 16,000,000.
   - `offset` is the running sum of the primes within a layer, so every (order, head) owns its own bucket range.
     Each layer's primes sum to `engram_num_embeddings` (384,006,168 and 384,016,682).
   - `mult` are odd numbers below `2*(INT64_MAX // 99092 // 2)`, drawn from `np.random.default_rng(10007*layer_id)`.
     Because they are bounded, no product overflows int64, so unsigned 64-bit arithmetic gives the same results.
   - The result is 24 rows per layer and position.
3. **Lookup.** Each row is 256 E4M3 values and 8 E8M0 scales, one scale per 32 values:
   `e = bf16(e4m3 * 2^(s-127))`. The 24 rows concatenate into `e[6144]`.
4. **Projection.** `kv = bf16(wkv(e))`. `wkv` is FP8 E4M3 `[25600][6144]` with 32x32 UE8M0 block scales. As in
   every FP8 linear, `e` is first quantized to FP8 per 32 values with scale
   `2^ceil(log2(max(amax,1e-4)/448))` (`act_quant`, `scale_fmt=ue8m0`). The result splits into
   `key[c] = kv[c*5120 ..]` for c < 4, and `value = kv[20480 ..]`.
5. **Gate**, per hc copy `c`, normalized per copy over 5,120 values:
   `d = sum(h[c] * q[c]*k[c] * key[c]) * rsqrt(mean(h[c]^2)+eps) * rsqrt(mean(key[c]^2)+eps) / sqrt(5120)`, then
   `gate = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))` and `h[c] = bf16(h[c] + gate * value)`. Here eps = 1e-20, and
   `q_weight` and `k_weight` are BF16 `[4][5120]`, used only as their product.
6. **Where.** This happens before the layer's own mHC pre-mix, at the layer's input (CUDA: `DsRecipe::layer_input`;
   official: `Transformer.forward`, before `layer(h, ...)`). A DEAD position gets gate 0, so its `h` is unchanged.

## The tables on the drive

| Tensor (shard) | dtype, shape | Bytes | Offset in the file |
|---|---|---|---|
| `layers.1.engram.embed.weight` (47) | F8_E4M3 [384,006,168, 256] | 98.31 GB | 664 |
| `layers.1.engram.embed.scale` (47) | F8_E8M0 [384,006,168, 8] | 3.07 GB | 98,305,579,672 |
| `layers.1.engram.{q,k}_weight`, `wkv.weight`, `wkv.scale` (47) | BF16 [4,5120] x2, F8_E4M3 [25600,6144], F8_E8M0 [800,192] | 157.5 MB | after the scales |
| `layers.14.engram.*` (48) | the same, 384,016,682 rows | 101.54 GB | values at 672 |

Shards 47 and 48 hold nothing else (101.5 GB each). The values and the scales of a row are in two separate regions,
so one row costs two reads of 256 B and 8 B. Upstream does not convert these tables:
`entconv`, `entxconv` and `gdec` are the entropy coding of the routed experts' FP8 matrices. The CUDA engine reads
the Engram rows from the checkpoint as stored, through a `RowTable` with a companion table for the scales.

## I/O per token

- Per decode position: 2 layers x 24 rows = 48 rows. That is 12,672 useful bytes and **96 preads** (48 of 256 B and
  48 of 8 B), or 48 preads when the scale tables are resident (`IoOptions::resident_scales`, 2 x 3.07 GB of RAM).
  On the drive each pread is at least a 4 KiB page read, so about 0.4 MB of flash reads per token.
- Per verify batch of a DSpark draft (block 5, 6 positions): 288 rows and 576 preads (288 with resident scales).
  Rows repeated within a batch are read once.
- With a row cache of 65,536 rows per layer (2 x 17 MB), decoding 6,129 tokens of real English text (this
  checkpoint's README and STBLarge's `docs/server.md` and `docs/doctor.md`, through the real tokenizer):
  - 28.4% of rows hit the cache: mostly the 2-gram heads, for frequent word pairs and markup.
  - That leaves 68.8 preads per token instead of 96.
  - 16 K rows give 23.2%. 256 K rows and 1 M rows both give 28.7%, so the default is 64 K.

## Measured on this Mac (M5 Max, internal SSD)

`make -C stbl/mac/engram bench-ssd` runs `tests/mac/engram/bench_ssd.cpp`. All reads are random, over the two
98 GB value tables, with `F_NOCACHE` and no read-ahead. Mincore found 0 to 15 of 40,000 sampled table pages in the page
cache, so these are drive reads. Other modules were benchmarking the same SSD in this session, and its load is given
with each number: "quiet" means about 1 GB/s of other traffic, "loaded" means 6 to 12 GB/s.

Raw random preads, quiet (latency per read, microseconds):

| Size | Threads | Reads/s | p50 | p99 |
|---|---|---|---|---|
| 256 B | 1 | 12,090 | 80 | 133 |
| 256 B | 16 | 159,613 | 95 | 150 |
| 256 B | 32 | 231,588 | 128 | 211 |
| 256 B | 64 | 253,084 | 240 | 389 |
| 8 B | 64 | 245,172 | 243 | 494 |
| 4 KiB | 64 | 223,195 | 279 | 388 |
| 16 KiB | 64 | 212,174 (3.5 GB/s) | 294 | 386 |

The drive does about 80 us per random read at queue depth 1 and saturates near 250 K reads/s, whatever the size up
to 16 KiB.

Time for one step's rows, measured with `RowReader` as the engine would use it: one prepare per step, cold rows
(random tokens, no cache), 2 ms between steps. Times run from prepare to all rows in, in ms. "L1" is the moment the
first Engram layer's rows are in.

| Threads | Scales | Positions | L1 p50 | p50 | p90 | p99 |
|---|---|---|---|---|---|---|
| 32 | read | 1 | 0.56 | 0.77 | 1.87 | 5.79 |
| 48 | read | 1 | 0.51 | 0.64 | 0.68 | 0.93 |
| 64 | read | 1 | 0.58 | 0.67 | 0.75 | 0.88 |
| 64 | read | 6 | 1.70 | 2.82 | 2.93 | 3.06 |
| 64 | resident | 1 | 0.44 | 0.46 | 0.54 | 0.91 |
| 64 | resident | 6 | 1.03 | 1.49 | 1.70 | 2.77 |

Real text with the 64 K-row cache, back to back with no idle gap: 0.38 ms p50 and 0.61 ms p99 per token. The quiet
runs above vary between sessions:
- a second quiet run had p99 up to 3 to 5 ms at 64 threads;
- a third run, started on a quiet drive while others resumed, gave 0.80 ms p50 and 1.6 ms p99 for one position at 64
  threads, and 3.2 ms p50 for 6 positions. Under load, with another
module streaming 6 to 12 GB/s from the same drive, the step's rows took:
- 1.2 to 1.8 ms p50 with p99 of 6 to 28 ms for one position;
- 7 to 12 ms p50 for 6 positions.

The Engram reads queue behind large expert reads, which is the case to plan for: see "Requests".

The host cost of `prepare` is the time on the caller's thread for hashing, cache lookups and queuing:
- now about 17 us p50, whatever the thread count;
- before, 25 + 1.3 us per thread, 93 us at 64 threads. Most of that was `notify_all` of the readers, which now wake
  each other in a doubling chain.

GPU time per Engram layer, best of 5 command buffers, with real weights:

| Kernels | 1 position | 5 positions | 16 positions |
|---|---|---|---|
| rows_quant | 0.0045 ms | | |
| gemv_fp8 (157 MB of FP8 weights) | 0.38 to 0.40 ms (400 GB/s) | 0.60 ms | 1.25 ms |
| gate | 0.007 ms | | |
| Whole layer (`encode`) | 0.33 to 0.40 ms | | |

Both Engram layers together cost about 0.8 ms of GPU time per decode step.

## How the latency is hidden

The engine's decode step is about 45 ms at the 22.2 tok/s target. Layer 1 runs after about 1 ms (the embedding and
layer 0), and layer 14 after about 15 ms. The reads are arranged as follows:

- **Started at the earliest point.** `prepare(tokens, pos0, n)` hashes the rows and queues the reads as soon as the
  ids are known: the sampled token for decode, or the draft block for a verify. It runs before the embedding.
  `reserve(n)` and `fill(...)` split it in two, so that the whole step's command buffer, with its waits, can be
  encoded and even committed before the ids exist. The test shows the GPU waiting and the result unchanged.
- **The first layer first.** Layer 1's reads are queued before layer 14's, and each layer is counted separately. In
  the quiet runs, layer 1's rows were in after about 0.5 ms p50, inside layer 0's time. Layer 14's rows were in long
  before layer 14.
- **The GPU waits, the CPU does not.** Each staging slot and layer has an `MTLSharedEvent`, and the reader thread
  that finishes a layer's reads signals it with the ticket number. `encode_layer` ends the open encoder and encodes
  `encodeWaitForEvent`, then the kernels. The GPU stalls only if the rows are late. `wait()` is the CPU alternative.
  The staging is an `MTLBuffer` in shared memory, so the reads land where the kernel reads them, with no copy.
- **Fewer reads.**
  - A CLOCK cache of 64 K rows per layer takes 28% of the rows on real text.
  - Rows repeated within a batch are read once.
  - The scale tables can be held resident, which halves the reads: 6.1 GB of RAM taken from the expert cache.
  - `prefetch(tokens, pos0, n)` reads the rows of guessed tokens, such as draft candidates, into the cache only,
    after all prepared reads.
- **Several steps in flight.** `IoOptions::slots` (default 4) staging slots let a speculative step's reads start
  while the previous command buffer still runs. `pos0` below the history's end rolls the history back, for rejected
  drafts.
- **What upstream does.** The CUDA engine submits one io_uring batch of all rows at the forward's start (after layer
  0's front half is queued) and reaps per Engram layer. The reads use O_DIRECT by default (`STBL_ENG_DIRECT=3`),
  because through the page cache they piled up 0.2 to 0.3 MiB per token until reclaim swapped the process. Its
  non-io_uring fallback is 32 threads (5.7 to 2.2 ms per token waited). macOS has no io_uring or O_DIRECT. Here the
  threads are the queue depth, and `F_NOCACHE` with `F_RDAHEAD 0` keeps the page cache out of it.

## Accuracy

The tests run with `make -C stbl/mac/engram test` and `make -C stbl/mac/engram test-real`.

| What | Against | Result |
|---|---|---|
| Hashing | the official `NgramHashState.forward` (`tests/mac/engram/make_golden.py` runs it) | **bit for bit**: 225,984 row ids over 48 random sequences and 4,708 positions. The sequences cover uniform ids, small alphabets (repeats), the pad and special ids, ids colliding after compression, the top of the vocab, image (DEAD) spans, and prefill/decode chunking. |
| Primes, multipliers, pad id | the official `EngramLayout.from_args` and `compute_hash_multipliers` | equal. The primes are also recomputed at load. |
| Token map in `stbl/meta` | the official `build_compressed_token_map` on `tokenizer.json` | equal (all 129,280) |
| Reader | a pattern naming every row, in sparse 384 M-row tables | every staged byte correct: decode, batches of 8 and 16, two slots in flight, cache, repeats, image spans, rollback, prefetch, resident scales; a failed read is reported by `wait` and `release` |
| `rows_quant` (BF16 dequant + FP8 act quant) | CPU | **bit for bit**: 98,304 values, including zero rows, subnormals and tiny scales. Both are exact operations on exact inputs. |
| `gemv_fp8` | FP64 | within one BF16 ulp + 2^-20 sum\|w x\|; 99.99% equal to bf16(FP64) at 1, 3 and 16 positions |
| `gate` | FP64 (from the GPU's kv) | 100% equal to bf16(FP64); DEAD positions unchanged bit for bit; gates from 0.0002 to 0.9998 tested |
| The engine's interface, real checkpoint | the Runner; and itself one position at a time | equal bit for bit to the Runner. A 20-position forward equals 20 one-position forwards. save, reset, restore and the next position equal straight on. Corrupt or mismatched states are refused. |
| Whole path, real tables and weights | CPU: own preads, exact dequant/quant, FP64 GEMV rounded to BF16 as `fp8_gemm` writes it, FP64 gate; layer 1 then layer 14 on one stream | 245,760 stream values, all within 2 BF16 ulps; 99.994% equal |

Tolerances: the kernels round their outputs to BF16 as the official model does. The only inexact operation is
the FP32 accumulation of the 6,144-term dot products, against FP64. It can flip a BF16 rounding, hence one ulp per
rounding.

## Resident memory

| What | Size |
|---|---|
| Weights, 2 layers (wkv + scales + q*k as FP32) | 315.0 MB |
| Staging (4 slots x 16 positions x 2 x 24 x 264 B) | 0.8 MB |
| Scratch: x and kv (4 slots x 16 positions) | 8.1 MB |
| Row caches (2 x 64 K rows, plus the map) | about 40 MB |
| Optional resident scale tables | 6.14 GB |

## API (`stbl/mac/engram/engram.h`)

There are two levels.

The engine's interface is the one in `docs/mac/engine.md` and its `expected/engram/engram.h`, implemented in
`engram_api.mm`:

```cpp
Engram *e = engram::open(ctx, &ckpt, cfg, ctx_len, err);  // layout by tokenizer.json's sha256, tables, weights
engram::begin(e, tokens, n, pos0);                        // host: history cut to pos0, rows hashed, reads started
engram::rows_ready(e, timeout_ns, err);                   // host: until every Engram layer's rows are in
engram::apply(e, step, il, acts, n);                      // GPU: layer il's Engram on acts.h (il = 1, 14)
engram::rollback(e, pos); engram::reset(e);
engram::save(e, pos, dst, cap, err); engram::restore(e, pos, src, len, err);  // "ENG1", n, int32 ids: 8 + 4 n bytes
```

- `begin` releases the previous forward's rows, so it must come after that forward's command buffers have completed.
- `n` can be up to `STBL_ENGRAM_MAX_POS` (default 32). The GEMV runs 16 positions per dispatch, and a 20-position
  forward equals 20 one-position forwards bit for bit.
- Other options come from the environment: `STBL_ENGRAM_THREADS`, `STBL_ENGRAM_CACHE_ROWS`,
  `STBL_ENGRAM_RESIDENT_SCALES`, `STBL_ENGRAM_NOCACHE`, and `STBL_ENGRAM_META` for the layout file.

The module's own `Runner` gives finer control:
- an event per Engram layer;
- `reserve` and `fill`, to encode and commit before the ids exist;
- `prefetch`.

`runner(e)` reaches it from the engine's handle:

```cpp
Layout L = load_layout(meta_path, ckpt + "/config.json");      // checked against config.json
st::Model m; m.open(ckpt);                                       // core's safetensors reader
std::vector<TableSrc> T = {find_table(m, 1), find_table(m, 14)};
std::vector<LayerWeights> W = {load_layer_weights(ctx, m, 1), load_layer_weights(ctx, m, 14)};
Runner E(ctx, L, T, W, RunnerOptions{});
// each step
uint64_t t = E.prepare(tokens, pos0, n);        // or t = E.reserve(n) ... E.fill(t, tokens, pos0)
...                                             // layer 0
E.encode_layer(step, t, /*li=*/0, h, h_off);    // before layer 1: GPU wait on the rows, kernels on h [n][4][5120]
...                                             // layers 1..13
E.encode_layer(step, t, /*li=*/1, h, h_off);    // before layer 14
step_commit(step); ... ; E.release(t);          // after the command buffer has completed
```

`h` is FP32 holding BF16 values, `[n][hc=4][5120]`, updated in place. `dead[j]` (optional) marks image positions.
The module builds on the core module's `mac_ctx` and `safetensors` (the shared copy until `stbl/mac/core` is in the
tree; the Makefile picks whichever exists).

## Not done

- **Running inside the engine's step.** The interface is implemented and tested on its own (`test_api`), but not yet
  inside `engine/step.mm`.
- **Prefill.** A chunk of hundreds of positions needs `wkv` as a GEMM, not this GEMV (at most 16 positions per
  dispatch), and a reader with `max_pos` set to the chunk size. At a 256-position chunk, that is 12,288 rows and
  about 24,500 preads: roughly 0.1 s at 250 K reads/s, which must overlap the chunk's other layers. The CUDA engine's
  layer-wise prefill reads them in the background per chunk (`RowBatch`).
- **The GEMV runs at about 400 GB/s out of about 550.** A variant with 32 bytes a lane was slower. The `linear`
  module's FP8 GEMV can replace it if faster (same format and shape).
- **No converted table layout.** Interleaving the scales with the values (264 B rows, one read per row) would halve
  the reads without 6.1 GB of RAM, at the cost of a 203 GB copy on the drive. That is worth doing only if the
  resident scales do not fit and the reads turn out to be on the critical path.
- **Images.** DEAD positions are handled in the hashing (tested against the official implementation), the reader
  and the gate; the prompt pass marks image positions DEAD (stbl_dsv_prefill, engine.md section 8b), checked end to
  end through serve with real images.
- **Run-to-run variance.** The measurements share the drive with the other modules' benchmarks. The quiet numbers
  vary between runs, mostly in p99.

## Requests to other modules

- **engine:** the interface is as expected, with these notes.
  - `begin` releases the previous forward's rows: call it after that forward's last command buffer has completed, as
    the step already does.
  - `rows_ready` waits for both layers before `ev_rows` is set, so layer 1's `apply` also waits for layer 14's rows.
    In the quiet runs layer 1's rows were in after 0.5 ms and layer 14's after 0.7 ms. Two events, one per Engram
    layer, would let layer 1 start 0.1 to 0.2 ms earlier. `runner(e)` gives per-layer readiness (`Runner::wait_for`
    per layer, or the per-layer `MTLSharedEvent`s that `encode_wait` uses).
  - The engine plans 1 GiB for the row cache. The default is 2 x 64 K rows, about 40 MB, because more did not raise
    the hit rate (28.4% at 64 K rows, 28.7% at 1 M rows on 6,129 tokens).
  - `resident_bytes` is about 364 MB.
  - Decide on `STBL_ENGRAM_RESIDENT_SCALES=1`: +6.1 GB of RAM, half the reads, and verify-batch rows in 1.5 ms
    instead of 2.8 ms p50 on a quiet drive.
- **experts:** the Engram reads are about 100 small latency-critical reads per step. Behind a 6 to 12 GB/s expert
  stream they took 1.2 to 1.8 ms p50 with p99 up to 28 ms, against 0.7 ms on a quiet drive.
  - Please leave queue depth for them: cap the in-flight expert pieces as upstream does, which keeps 16 of 2 MiB in
    flight.
  - Or hold back the step's expert prefetch until the Engram reads of layer 1 are in (`RowReader::ready(slot, 0)`,
    or the `on_ready` callback).
- **dspark:** draft candidates beyond the chosen chain can be handed to `prefetch` to warm the row cache. It is
  cheap only if the guesses are few: each costs up to 96 reads.
- **linear:** an FP8 E4M3 GEMV with 32x32 UE8M0 scales for `[25600][6144]` at 1 to 16 positions. If yours beats
  0.38 ms at 1 position, Engram will call it instead of its own.
- **prefill:** Engram over a chunk needs the `wkv` GEMM (FP8 activations per 32, as above). `RowReader` works with
  `max_pos` = chunk size, and its hashing and kernels can be reused.
- **core:** nothing blocking. Engram uses `ctx_library_file`, `ctx_pipeline`, `ctx_alloc`, `step_cmdbuf` and
  `step_encoder` as they are.
