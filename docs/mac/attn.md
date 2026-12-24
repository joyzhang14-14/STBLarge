# attn: DeepSeek-V4.1-Flash attention on Metal

The attention of all 40 layers, for decode (1 row) and the speculative verify (2 to 16 rows), as the official
implementation defines it (the checkpoint's `inference/model.py`: `Attention`, `Compressor`, `Indexer`,
`select_candidate_blocks`, `precompute_freqs_cis`, `apply_rotary_emb`; `inference/kernel.py`: `act_quant`,
`fp4_act_quant`, `sparse_attn`) and as the CUDA engine runs it (`stbl/models/deepseek_v41/attn_dsa.cu`,
`kernels_dsa.cu`, `stbl/ops/{attn_mqa,act_quant,rope,norm,topk,kv_ring}.cu`). Weights stay in the checkpoint's
formats (FP8 E4M3 with 32x32 UE8M0 scales, BF16, F32) and are read in place by the kernels.

| File | What |
|---|---|
| `stbl/mac/attn/attn.h`, `attn.mm` | The engine's interface (`stbl::mac::attn`): `load`, `unload`, `forward`, `rollback`, `reset`, `state_bytes` / `save` / `restore`, `resident_bytes`, `cache_bytes`; plus `config_of`, `read_layer`, `core` for tests and the prefill |
| `stbl/mac/attn/attn_core.h`, `attn_core.mm` | The kernels' host API: `attn_create`, `attn_set_layer`, `attn_encode` (one layer, n rows), `attn_linear` (the one projection hook), the caches' accessors |
| `stbl/mac/attn/attn_internal.h` | The pieces `attn_encode` chains, exposed for the unit tests and the prefill |
| `stbl/mac/attn/attn.metal` | The kernels (compiled at load from the library's embedded text, safe math mode: no fast math) |
| `stbl/mac/attn/module.mk` | `MAC_SRCS += attn.mm attn_core.mm`, `MAC_METAL += attn.metal` |
| `stbl/mac/attn/Makefile` | `make test` (all tests), `make bench` (timings); builds against core's and the engine's shared copies |
| `tests/mac/attn/ref.h`, `ref.cpp` | The CPU reference, written from the official Python (not from the CUDA code) |
| `tests/mac/attn/test_attn.mm` | Unit tests of every piece, the layer stack (decode + verify + rollback), real layers, the engine interface, timings |

## What one layer computes (`attn_encode`)

Rows j = 0 .. n - 1 at positions p = pos + j. Activations are FP32 buffers holding bf16 values where the official code
keeps bf16; every rounding point of the official code is kept (bf16 casts, FP8 / FP4 quantize-dequantize).

1. **q** (`Attention.forward`): `x` FP8-quantized per 32 (`act_quant`, UE8M0 power-of-two scales), `wq_a` (FP8, 1280 x
   5120), `q_norm` (RMSNorm, eps 1e-20, bf16 out; the same kernel writes the FP8 copy that `wq_b` and the indexer's
   `wq_b` take), `wq_b` (32768 x 1280) to 64 heads x 512, RoPE on the last 64 dims of each head (adjacent pairs).
2. **window KV** (`_window_kv`): `wkv` (512 x 5120), `kv_norm`, RoPE, FP8 per 32 over the whole row (RoPE tail
   included), stored bf16 into the layer's window ring. One kernel does norm + RoPE + FP8 + store.
3. **RoPE tables**: `precompute_freqs_cis` in fp32 (`1.0f / powf(theta, 2i / 64)`, the YaRN ramp with
   factor 16, original 65,536, beta 32 / 1, then cos / sin of `(float)p * freq`): theta 10,000 without YaRN for ratio-0
   layers, compressed theta 160,000 with YaRN for compressed layers (the official `Attention.__init__` choice), one
   table each, [ctx][32][cos, sin].
4. **Compressor** (kv source layers 2, 8, 14, 20; `Compressor.forward`, decode branch): ratio 1: `compressor.wkv` (BF16
   Linear, bf16 out) then `compressor.norm`; ratio 2: `wkv` and `wgate` in FP32 (the official promotes them), the
   row's two vectors into the state ring at slot p % 256, and when the group completes (`(p + 1) % 2 == 0`) the pool
   `bf16(sum_r kv_r * softmax_r(score_r))` per channel, then the norm. One kernel (`k_comp_finish`) does state +
   pool + norm, keeps the pre-RoPE latent for the indexer, and stores RoPE (at the group's first position,
   `p + 1 - ratio`) + FP4 per 16 with E4M3 scales into compressed row `p / ratio`.
5. **Index keys** (`Indexer.forward`, owners only): `indexer.wk` (BF16, 128 x 512) on the pre-RoPE latent,
   `k_norm`, RoPE at `p + 1 - ratio`, FP4 per 32 with UE8M0 scales, stored into the index-key row `p / ratio`.
6. **Indexer** (index source layers 2, 8, 14, 20, 24, 28, 32, 36): `indexer.wq_b` (FP8, 4096 x 1280) on the FP8 copy
   of qr, RoPE, FP4 per 32; `weights_proj` (BF16, 32 x 5120) times `128^-0.5 * 32^-0.5` (bf16); scores over the
   owner's `(p + 1) / ratio` keys:
   `score_t = bf16(sum_h bf16(relu(bf16(q_h . k_t)) * w_h))` (the official einsum in bf16, relu, weights, sum).
   Layers 24 .. 36 read layer 20's keys (`shared_attn.index_k`).
7. **Candidate blocks** (layer 20, `select_candidate_blocks`): blocks of 8 positions scored by their best score, the
   newest (partial) block pinned to +inf, the best 2,048 blocks kept; later index sources (24 .. 36) mask their scores
   outside the kept blocks. With no more than 2,048 blocks (p < 16,384 at ratio 1) every block is kept.
8. **Top-k** (`topk(min(512, n)).indices.sort()`): the 512 best scores, the lowest index first among equal scores (as
   the CUDA engine), in ascending order, on the GPU (no host round trip at any length). Layers that are not index
   sources reuse the last source's picks (`shared_attn.topk_idxs`).
9. **Sparse attention** (`sparse_attn`): the window (positions `p - 127 .. p`) and the picked compressed rows of the
   layer's kv source; `q . kv * 512^-0.5`; the softmax with the head's `attn_sink`; MQA, the 512-dim row is both key and
   value. It follows the official kernel's blocking exactly: the official list (128 window slots oldest first,
   unfilled ones -1, then the picks) in blocks of 64 with a running max, the probabilities rounded to bf16 against
   their block's running max, FP32 sums. (The CUDA engine rounds them against the global max: a chunking difference.)
10. **Output**: o's RoPE removed (conjugate rotation, bf16), FP8 per 32, `wo_a` block-diagonal over the 8 groups
    (8192 x 4096 FP8: group g's 1,024 rows read o's 4,096 values of heads 8g .. 8g + 7; the official einsum on the
    dequantized copy, which equals the FP8 product exactly), bf16, FP8 per 32, `wo_b` (5120 x 8192), bf16.

Dispatches per layer: 14 on a reader layer, 22 on the index sources 24 .. 36, 27 on the ratio-2 sources, 30 on layer 20
(the top-k's histogram and count passes are skipped while the counts are small).

### Verify rows

Row j of an n-row call computes what a decode of position `pos + j` computes after rows 0 .. j - 1: all rows' window
rows, compressor states, latents and keys are written first (rows read only positions <= their own), then each row's
indexer, candidate blocks, picks and attention use its own counts (`(p + 1) / ratio` keys, `min(128, p + 1)` window
rows). The official code has no multi-row decode; this is the sequential definition, and the tests check it against the
reference run one position at a time.

## Caches, rollback, state

All caches are addressed by absolute position:

| Cache | Layers | Layout | Bytes |
|---|---|---|---|
| window ring | all 40 | [256][512] bf16, position p at slot p % 256 | 10.5 MB fixed |
| compressed KV | 2, 8, 14 (ratio 2), 20 (ratio 1) | [ctx / ratio + 1][512] bf16, group g at row g | 2.5 rows x 1,024 B per token |
| index keys | the same | [ctx / ratio + 1][128] bf16 | 2.5 rows x 256 B per token |
| compressor state | 2, 8, 14 | [256][512] f32 wkv and wgate outputs, position p at slot p % 256 | 3.1 MB fixed |
| RoPE tables | | [ctx][32][2] f32, two tables | 512 B per token |

**KV bytes per token: 3,200** (bf16 storage of the dequantized FP8 / FP4 values, exact); with the RoPE tables 3,712.
Measured `cache_bytes` (caches, tables, scratch): 50.6 MB at 4K, 159 MB at 32K, 283 MB at 64K, 530 MB at 128K.
Weights resident: 5.15 GB for the 40 layers.

**Rollback needs no undo log.** The rings have 256 slots, at least window (128) + rows (16): a call writing positions
`pos .. pos + n - 1` overwrites slots of positions `<= pos + n - 1 - 256 < pos - 128`, which no position `>= pos` reads.
Compressed rows and keys are written at `p / ratio` only by the position completing the group, so the rows of dropped
positions are written again by the next forward before any position reads them. `rollback(a, s, keep)` therefore
encodes nothing; it records that the next forward starts at `pos0 + keep` (a forward that would skip positions throws).

**State** (`save` / `restore` at pos): header (7 x int32: `ATN1`, version 1, pos, layers, head_dim, idx_dim, window),
then per layer: the window rows of positions `max(0, pos - 128) .. pos - 1`; on kv sources the compressed rows and index
keys `0 .. pos / ratio - 1`, and with ratio 2 the state of the open group (positions `pos - pos % 2 .. pos - 1`, f32 wkv
then wgate). 1.32 MB at pos 30; about 3,200 B per position plus 5.2 MB.

## Accuracy

The reference (`tests/mac/attn/ref.cpp`) transcribes the official Python one position at a time with the official
caches (a 128-slot ring, a 2-slot compressor state, the shared runtime): dot products in FP64, the official rounding
points kept. The bar is the PLAN's: no further from the reference than the official math is from itself when only the
order of its computation changes. The tests measure that spread with a second reference that sums in FP32 in reverse
order, and require the GPU's error to be within it (max below 2x the reordered reference's max, mean below 3x its mean).

Why a single rounding flip shows: a cached row that differs in one FP8 code (an FP32-vs-FP64 sum straddling a rounding
boundary) changes the attention output of every position whose window holds it (128 positions), and o's FP8
quantization before `wo_a` turns that into some 1e-2 relative difference of the output. The reordered reference shows
the same effect, more often.

`make test` (all pass; 112 s, 13 GB peak, M5 Max):

| Test | Result |
|---|---|
| act_quant FP8 [16][5120] | 0 of 81,920 values differ |
| projections (FP8 n = 1, 5, 16; grouped wo_a; BF16; F32), FP32 sums vs FP64 | rel err <= 1.9e-7 |
| RMSNorm | bit-exact |
| RoPE + quantization + store (q; kv FP8 ring; index q FP4/32; latent FP4/16 E4M3; key; o inverse + FP8) at positions 0, 70,001, 131,060 | bit-exact |
| indexer scores (32K keys ratio 1, 20K ratio 2) | bit-exact |
| top-512 and candidate blocks (2,048 of 8) at 304, 20K and 131K scores, many ties | identical to the sort |
| sparse attention + inverse RoPE + FP8 (window; window + 512 picks) | rel err 3e-4 / 8e-8 |
| synthetic stack, 6 layers of every kind, 300 positions, 85 calls of 1 to 16 rows, 28 rollbacks (topk 64, candidates 8 x 8) | caches: 2 of 921,600 window values differ, compressed KV and keys identical; per layer mean rel err 8e-4 to 7e-3 (reordered reference 1.7e-3 to 1.3e-2) |
| checkpoint layers 1, 2, 3, 20, 21, 24 as a stack, the model's topk and candidates, 200 positions | mean 3.5e-4 to 1.3e-3, max <= 1.2e-2 (reordered: mean 7.7e-4 to 4.2e-3, max <= 2.9e-2) |
| the same with topk 64, candidates 8 x 8, 300 positions | mean 4.5e-4 to 1.7e-3 (reordered 1.8e-3 to 1.2e-2) |
| engine interface: `load` of all 40 layers (0.6 s from the page cache), decode + 8-row verifies keeping 5, layers 0 - 2 against the reference | max rel err 6.0e-3 |
| `save` at 30, `reset`, `restore`: the next forward's outputs | 0 of 204,800 values differ |

Not covered by a test against the reference: candidate selection at the model's sizes inside the stack (it needs more
than 16,384 positions at ratio 1; the selection kernels are tested at those sizes alone, and the stack with small
sizes).

## Timings

`make bench`, M5 Max 40-core GPU, the checkpoint's weights, GPU time of command buffers (the GPU idle before; other
agents' jobs may have started during the run). Decode, one row:

| Layer kind (count) | 1K | 8K | 32K |
|---|---|---|---|
| ratio 0 (2) | 407 µs | 352 µs | 371 µs |
| ratio 2 kv + index source (3) | 458 | 464 | 517 |
| ratio 2 reader (15) | 393 | 357 | 386 |
| ratio 1 kv + index + candidate source (1) | 419 | 479 | 550 |
| ratio 1 reader (15) | 310 | 353 | 380 |
| ratio 1 index source with candidates (4) | 365 | 434 | 471 |
| **40 layers in one command buffer** | **15.3 ms (382 µs/layer)** | **15.3 ms** | **15.2 ms** |
| verify, 8 rows, 40 layers | 33.0 ms | 33.7 ms | 35.1 ms |

Pieces (`test_attn pieces`, µs per call in long command buffers): wq_b 99 (42 MB), wo_a 73 (34 MB), wo_b 106 (42 MB),
wq_a 33, index wq_b 8, wkv 6; indexer scores 13 / 17 / 47 at 1K / 8K / 32K keys; top-512 15 / 20 / 22; candidate
blocks 28 at 32K; sparse attention 45 (one row) / 178 (8 rows).

The projections are 127 MB of FP8 per layer: about 250 µs at the M5 Max's bandwidth, so decode is at about 65% of the
floor; the remainder is the simple GEMV kernels (wq_a, wo_a, wo_b below 400 GB/s), 14 to 30 dispatches (3.4 µs each, per
core's measurement) and the attention kernels. The verify's cost is the GEMVs at n = 8 (they read x per row of
weights).

## Not done

- The projections use this module's simple kernels (`k_lin<dtype, n>`, one simdgroup per output row, 16 bytes of weight
  per lane). They go through `attn_linear` only, for the linear module's GEMVs (see Requests).
- Sparse attention at decode: 45 µs per layer (1.8 ms per token) on FP32 FMAs; simdgroup-matrix QK^T and P.V would
  cut it. The indexer scores (47 µs at 32K keys, 8 index layers) likewise.
- KV stored as bf16 (exact, 3,200 B per token). Packed FP8 window / FP4 compressed rows and keys (as the official stores
  them) would be about 890 B per token and a quarter of the indexer's key reads at long contexts.
- The RoPE tables are per position (512 B per token); computing cos / sin in the kernels would need a bit-exact fp32
  cos / sin of the official angle.
- Timings at 64K / 128K contexts (only allocation measured there).
- The prefill path (official `start_pos == 0` with a long chunk) is the prefill module's; `forward` takes at most 16
  rows per call.
- The drafter's attention (DSparkAttention, mtp layers 40 - 42) is the dspark module's.

## Requests to other modules

- **engine**: `rollback(a, s, keep)` encodes nothing (no undo log: the caches are position-addressed, see above) and
  throws when keep exceeds the last forward's n. `forward` needs a serial compute encoder (step_encoder's default) and
  every layer 0 .. 39 run in order for each forward (sources publish to later layers). It takes up to 16 rows. Extra
  functions in `attn.h`: `config_of`, `read_layer`, `core` (not needed by the engine).
- **linear**: one hook to replace, `attn_linear(m, enc, w, scale, rows, k, groups, x, xstride, y, ystride, n,
  round_out)` in `attn_core.mm`: FP8 weights with UE8M0 32x32 scales (input already FP8-quantized per 32 in a float
  buffer), BF16 and F32 weights (input bf16 values), n = 1 .. 16, outputs FP32 or rounded to bf16, block-diagonal
  groups for `wo_a` (8 groups of 1,024 rows x 4,096). Wanted fusions: `act_quant(x)` into the GEMV; `wq_a` + `wkv` on
  the same x; `compressor.wkv` + `wgate`; `wo_a` with `act_quant` of its output. Shard offsets are 8-byte aligned (the
  module copies each layer's tensors into one buffer, 256-byte aligned).
- **prefill**: to hand over a prompt, write the caches for positions 0 .. P - 1 in the layout above (window ring slot p
  % 256 for the last 128 positions; compressed rows and index keys `p / ratio` after RoPE and FP4, as bf16; for ratio 2
  the open group's wkv / wgate f32 rows at slot p % 256) through `attn::core(a)` and the accessors in `attn_core.h`,
  then `attn_set_filled(core(a), P)`. Or run `attn::forward` in chunks of 16 rows (correct, slow). The pieces in
  `attn_internal.h` (RoPE + quantization + store, indexer scores, top-k, candidate blocks, sparse attention) take any n
  up to the module's max_rows.
- **core**: none; kernels compile with `newLibraryWithSource` in safe math mode from the embedded table entry
  `attn/attn.metal` (the tests' Makefile makes the same table).
