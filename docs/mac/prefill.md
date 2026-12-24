# prefill: the prompt path on Metal

Module `prefill` of `docs/mac/PLAN.md`: `stbl/mac/prefill/`, tests in `tests/mac/prefill/`. It holds the batched
kernels of the prompt path on the checkpoint's stored formats, the grouping of a chunk's routes by expert, the cost model
of a chunk, and the plan of the layer-wise pass. The pass itself (`prefill::run`) is not written yet: it needs multi-row
entry points of `attn`, `block`, `engram` and `experts` (see "Requests to other modules"). Until then `prefill::open`
declines and the engine feeds prompts as forwards of 8 positions.

## Files

| File | What |
|---|---|
| `prefill.h`, `prefill.mm` | The engine's interface (`docs/mac/engine.md` section 6): `open`, `close`, `min_tokens`, `run`. `open` returns nullptr with an empty error (the engine falls back to forwards of 8). With `STBL_MAC_PREFILL=1` it returns the reason instead. |
| `pf_kernels.h`, `pf_kernels.mm` | The kernels' host side: `pf_act_quant_fp8`, `pf_gemm` (dense), `pf_group_routes`, `pf_expert_tiles`, `pf_gather_rows`, `pf_experts` (routed experts), `pf_moe_sum`, slot layouts. Each call encodes into the compute encoder it is given. It does not commit or wait. |
| `pf_ctx.h` | A small Metal context (device, queue, library, pipeline cache). `pf_ctx_init_with(dev, queue)` takes core's device and queue. |
| `prefill.metal` | The kernels. It has no includes and is compiled at load (Metal 4, `MTLMathModeSafe`). It is embedded when this module's Makefile has generated `build/prefill.metal.inc`. Otherwise it is read from this directory, or from `STBL_MAC_PREFILL_DIR`. |
| `pf_plan.h`, `pf_plan.cpp` | The chunk cost model: distinct experts per chunk, read and compute time, tok/s. Plain C++. |
| `module.mk` | Adds the sources to the engine's library. |
| `Makefile` | `make test` runs `test_prefill`, `test_real` and the API compile check. `make bench` runs the timings. |

## Kernels

All products run on the M5's matrix units through MetalPerformancePrimitives' `matmul2d` (cooperative tensors,
`multiply_accumulate`, FP32 destination).

**Arithmetic, and why it is exact up to the order of additions.** A weight tile of 64 rows x 64 inputs is decoded in
threadgroup memory to BF16. The BF16 value equals the stored value exactly. An E4M3 code times its UE8M0 scale has 4
significant bits, and an E2M1 code times its scale has 2. BF16 has 8 bits and FP32's exponent range, so nothing is
rounded. The decode is integer arithmetic on the exponent field. Scale byte 0 gives 0, as the CUDA engine does. Every FP8
or FP4 product takes activations that were first quantized by the official `act_quant(x, 32, ue8m0)` (`pf_act_quant_fp8`,
bit for bit the CUDA `k_act_quant_fp8`). The quantized values are BF16 exactly too. So every product is exact in FP32, and
the sums accumulate in FP32. The only difference from the CUDA engine is the order of the FP32 additions. That is the
variation the quality bar allows: the official implementation differs from itself by as much when only the order or
chunking of its computation changes. The outputs that the official implementation keeps in BF16 are rounded to BF16
(`round_out`, gate/up, the expert outputs, `moe_sum`), as in the CUDA engine.

Unlike the CUDA engine, prefill and decode do not give the same bits here. The CUDA prefill was built to match its decode
kernels bit for bit. On the Mac the `linear` module's decode kernels add in a different order. Both are within the bar.

Precision of the other activation types: F16 activations (exact for FP8-quantized values in range) give the same errors
as BF16. F32 activations go to the matrix units as FP32 operands. The observed error is about 3 times the BF16 case
(5.6e-7 against 1.9e-7 of sum|x w| at K = 5,120), so those products are not computed exactly. Use F32 only for
activations that are not BF16 values.

**Dense GEMM** (`pf_gemm`): `y[m][g*y_gn + n] = sum_k x[m][g*x_gk + k] * W[g*N + n][k]`.

- Weights FP8 E4M3 with `[rows/32][K/32]` UE8M0 scales, or BF16.
- Activations BF16, F16 or F32, with any row stride.
- Groups for `wo_a`: 8 groups of 1,024 rows, each on its own 4,096 inputs.
- Optional BF16 rounding of the outputs. K must be a multiple of 64. Rows past N read the matrix's last row and are not
  stored.
- Tiles (rows x columns of the output, simdgroups): 32x64, 64x64, 128x64 (4 simdgroups), 256x64 and 128x128 (8). The
  tile is chosen from M: 256x64 from 1,024 positions up.
- The weight tile is double-buffered, with one barrier per k step.

**Routed experts** (`pf_experts`), FP4 E2M1 with 1x32 UE8M0 scales, grouped by expert:

1. `pf_group_routes` (host) sorts the chunk's (position, rank) pairs by expert. Within an expert they stay in position
   order. It gives each pair its row `q`, its position `xi[q]`, its output row `yi[q] = j*topk + r` and its weight.
2. `pf_gather_rows` copies the FP8-quantized activations into pair rows `xg[q]`.
3. gate/up is one product over w1 and w3 rows (4,608 outputs). Its outputs are rounded to BF16.
4. `pf_swiglu_quant`: `mid = bf16(silu(min(g, 10)) * clamp(u, -10, 10) * w)`, then act_quant of `mid`, in one pass. This is
   the CUDA `k_pf_swiglu` followed by `stbl_act_quant_fp8`.
5. down writes `eo[yi[q]]` in BF16.
6. `pf_moe_sum` gives `out[j] = bf16(sum_r eo[j*6 + r] + shared[j])`, adding in rank order (CUDA `k_pf_moe_sum`).

An expert's weights are addressed as a slot of one buffer (byte offset per batch entry) plus the offsets of its six
segments. Two layouts are provided:

- `pf_slot_layout_checkpoint`: the checkpoint's own order, so an expert is two preads (codes w1 w2 w3, then scales w1 w2
  w3; core/FORMATS.md).
- `pf_slot_layout_packed`: w1, s1, w3, s3, w2, s2.

Row tiles are planned on the host (`pf_expert_tiles`). Each expert's rows are covered by 256-row tiles, and the rest by the
smallest tile that holds it, because each tile decodes the expert's weights once. Tiles read past an expert's last row
into the next expert's rows or into padding, and those outputs are not stored. So `xg` and `midq` carry 256 rows of
padding, and no bounds-checked slices are needed.

## Tests (`make -C stbl/mac/prefill test`)

All pass on this Mac (M5 Max). The tolerances, and why, are in the header of `tests/mac/prefill/test_prefill.mm`:

- `act_quant` and `moe_sum`: bit for bit.
- Dense products: |err| <= K * 2^-24 * sum|x w|, the bound of FP32 summation. Products are exact.
- With BF16 output: one BF16 step on top of that bound.
- Experts: `midq` is bit for bit act_quant(`mid`). `mid` is within 2^-7 of the FP64 reference, since one BF16 step of the
  rounded g or u moves it by about that much. down is checked like a dense product with BF16 output.

`test_prefill`: synthetic data at the real shapes, FP64 CPU references on sampled rows (all columns):

```
act_quant_fp8: 327680 values, 0 differ from the reference
moe_sum: 37 x 5120, 0 differ (bit for bit, the same order of FP32 additions)
wq_a fp8 bf16-x                    M   200 N  1280 K  5120 x1 auto: 5120 outputs checked, max err/sum|xw| 1.91e-07
wq_a fp8 bf16-x round              M  2048 N  1280 K  5120 x1 auto: 3840 outputs checked, max err/sum|xw| 0.000451
wkv fp8 tile 32x64                 M    77 N   512 K  5120 x1 32x64: 2048 outputs checked, max err/sum|xw| 1.71e-07
wq_b fp8 tile 128x128              M   130 N 32768 K  1280 x1 128x128: 65536 outputs checked, max err/sum|xw| 0.00155
wo_a fp8 grouped 8                 M   300 N  1024 K  4096 x8 64x64: 16384 outputs checked, max err/sum|xw| 0.000603
wo_b fp8 tile 128x64               M   129 N  5120 K  8192 x1 128x64: 10240 outputs checked, max err/sum|xw| 2.39e-07
shared w2 fp8 tile 256x64          M   513 N  5120 K  2304 x1 256x64: 15360 outputs checked, max err/sum|xw| 3.03e-07
rows past N (N 32)                 M   100 N    32 K  5120 x1 auto: 96 outputs checked, max err/sum|xw| 1.38e-07
wq_a fp8 f16-x                     M   100 N  1280 K  5120 x1 auto: 3840 outputs checked, max err/sum|xw| 3.08e-07
wq_a fp8 f32-x                     M   100 N  1280 K  5120 x1 auto: 3840 outputs checked, max err/sum|xw| 5.58e-07
router bf16-w bf16-x               M   256 N   384 K  5120 x1 auto: 1536 outputs checked, max err/sum|xw| 6.27e-08
router bf16-w f32-x                M   256 N   384 K  5120 x1 auto: 1536 outputs checked, max err/sum|xw| 1.69e-07
experts rows 32   n   64 E 12: 384 pairs, widest 64; 27 rows checked (138240 down outputs); max mid err/scale 0.00434, down err/sum|xw| 0.00106
experts rows 64   n  300 E 24: 1800 pairs, widest 300; 57 rows checked (291840 down outputs); ...
experts rows 128  n  300 E 12: 1800 pairs, widest 300; 33 rows checked (168960 down outputs); ...
experts rows 256  n  520 E  8: 3120 pairs, widest 520; 25 rows checked (128000 down outputs); ...
experts rows 0    n  700 E 40: 4200 pairs, widest 700; 89 rows checked (455680 down outputs); ...
experts rows 0    n 1100 E  6: 6600 pairs, widest 1100; 21 rows checked (107520 down outputs); ...
test_prefill: all passed
```

The "err/sum|xw|" of the rows marked round and of the experts is the BF16 rounding of the outputs, as expected. Without
rounding the error is about 2e-7 of sum|x w|. The FP8 test codes include subnormals. The expert tests use skewed routes:
one expert is in every position, so tiles of every class and the edges are covered.

`test_real`: the real tensors of layer 2 (`~/models/DeepSeek-V4.1-Flash-1214`) with synthetic activations:

```
layers.2.attn.wq_a                           FP8   [  1280,  5120] x1, M 160: 3840 outputs, max err/sum|xw| 1.74e-08
layers.2.attn.wkv                            FP8   [   512,  5120] x1, M 160: 1536 outputs, max err/sum|xw| 1.75e-08
layers.2.attn.wq_b                           FP8   [ 32768,  1280] x1, M 160: 98304 outputs, max err/sum|xw| 2.27e-08
layers.2.attn.wo_a                           FP8   [  8192,  4096] x8, M 160: 24576 outputs, max err/sum|xw| 2.03e-08
layers.2.attn.wo_b                           FP8   [  5120,  8192] x1, M 160: 15360 outputs, max err/sum|xw| 2.33e-08
layers.2.ffn.shared_experts.w1               FP8   [  2304,  5120] x1, M 160: 6912 outputs, max err/sum|xw| 2.2e-08
layers.2.ffn.shared_experts.w3               FP8   [  2304,  5120] x1, M 160: 6912 outputs, max err/sum|xw| 2.1e-08
layers.2.ffn.shared_experts.w2               FP8   [  5120,  2304] x1, M 160: 15360 outputs, max err/sum|xw| 1.89e-08
layers.2.ffn.gate                            BF16  [   384,  5120] x1, M 160: 1152 outputs, max err/sum|xw| 8.37e-08
layers.2.attn.indexer.wq_b                   FP8   [  4096,  1280] x1, M 160: 12288 outputs, max err/sum|xw| 2.28e-08
layers.2.attn.compressor.wkv                 BF16  [   512,  5120] x1, M 160: 1536 outputs, max err/sum|xw| 5.92e-08
layers.2.ffn.experts.0-15 (FP4, slot = two preads): n 200, 1200 pairs; midq 0 differ, mid 0 out (max err/scale 0.0036), down 0 of 163840 out (max err/sum|xw| 0.000665)
test_real: all passed
```

`test_real [layer] [dir]` runs on any layer. It also checks that the experts' byte layout is the one core documented
(w2, w3 and the scales follow w1).

## Measurements (`make bench`)

These are GPU times from the command buffers, best of several runs, 8 calls per command buffer. Other modules' jobs were
running on the GPU during most runs. The table below comes from the quietest run, and earlier runs varied by up to 2x on
the small shapes. Treat the small-M entries as upper bounds.

The dense products of one layer, in ms per call and TFLOPS. Activations are BF16 (FP8-quantized) and the output FP32.

| product | M=64 | 256 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| wq_a 1280x5120 | 0.213 / 3.9T | 0.291 / 11.5T | 0.308 / 43.6T | 0.640 / 42.0T | 1.420 / 37.8T |
| wkv 512x5120 | 0.197 / 1.7T | 0.240 / 5.6T | 0.255 / 21.1T | 0.309 / 34.8T | 0.680 / 31.6T |
| wq_b 32768x1280 | 0.285 / 18.8T | 0.789 / 27.2T | 2.313 / 37.1T | 4.460 / 38.5T | 8.831 / 38.9T |
| wo_a 8x(1024x4096) | 0.251 / 17.1T | 0.699 / 24.6T | 2.554 / 26.9T | 6.054 / 22.7T | 13.902 / 19.8T |
| wo_b 5120x8192 | 0.548 / 9.8T | 0.687 / 31.3T | 2.130 / 40.3T | 5.068 / 33.9T | 12.136 / 28.3T |
| shared w1 / w3 2304x5120 | 0.40 / 3.8T | 0.44 / 13.7T | 0.95 / 25.4T | 1.90 / 25.5T | 3.93 / 24.6T |
| shared w2 5120x2304 | 0.223 / 6.8T | 0.264 / 22.8T | 0.901 / 26.8T | 1.898 / 25.5T | 3.757 / 25.7T |
| router 384x5120 (BF16) | 0.241 / 1.0T | 0.291 / 3.5T | 0.298 / 13.5T | 0.363 / 22.2T | 0.719 / 22.4T |
| indexer wq_b 4096x1280 (8 of 40 layers) | 0.074 | 0.128 | 0.413 | 0.736 / 29.2T | 1.443 / 29.8T |
| compressor wkv+wgate (BF16, 4 of 40) | 0.251 | 0.293 | 0.329 | 0.664 / 32.3T | 1.407 / 30.5T |
| **dense per layer** | 2.82 ms | 4.20 ms | 10.8 ms / 31.5T | 22.8 ms / 29.7T | 49.7 ms / 27.3T |
| **dense per position per layer** | 44 us | 16.4 us | 10.5 us | 11.1 us | 12.1 us |

The best single products reach 40 to 44 TFLOPS. For comparison, a plain BF16 x BF16 `matmul2d` with both operands in
device memory (scratchpad experiment, 2048x5120x5120) reaches 63 TFLOPS, so decoding the weight tiles costs about a third.

Under 256 positions the dense products are short of threadgroups, because each threadgroup runs the whole K. They need
split-K (not done). The prefill runs them on sub-chunks of 1,024 to 2,048 positions, where they are efficient.

The routed experts of one layer: 384 experts of 18.80 MB in one buffer, uniform routes, gather + gate/up + SwiGLU/quant +
down + sum. These are the best of 3 runs over the session:

| positions n | experts | rows per expert | ms per layer | TFLOPS | us per position per layer |
|---|---|---|---|---|---|
| 64 | 247 | 1.6 | 23.5 | 1.2 | 367 |
| 256 | 377 | 4.1 | 37.9 | 2.9 | 148 |
| 512 | 383 | 8 | 40.1 | 5.4 | 78 |
| 1,024 | 384 | 16 | 44.9 | 9.7 | 44 |
| 2,048 | 384 | 32 | 60.4 | 14.4 | 29.5 |
| 4,096 | 384 | 64 | 99.9 | 17.4 | 24.4 |
| 8,192 | 384 | 128 | 209.6 | 16.6 | 25.6 |
| 16,384 | 384 | 256 | 390.6 | 17.8 | 23.8 |

At small n the cost is about 0.096 ms per expert: decoding the expert's 35 M weights once. Reading the same expert from the
SSD takes 1.9 ms at 10 GB/s, so this is far below its read time. At large n the experts run at 16 to 18 TFLOPS. They are
slower than the dense products because the 256-row tile of the expert kernel was slower than 64/128 in every sweep (not
understood yet), and because each expert is decoded once per row tile.

Attention-side proxies: the matrix products only, keys already gathered, no softmax. These are lower bounds for the
`attn` kernels.

- Sparse attention, per position per layer: Q [64 heads][512] x K [640 = 128 window + 512 picks][512]^T, then P x V. It
  takes 6.0 us per position per layer (14 TFLOPS).
- Indexer, per index layer (8 of 40): [queries x 32 heads][128] x keys^T. It takes 1.1 us per position at 2,048 keys and
  4.7 us at 8,192 keys (15 TFLOPS), and grows with the context.

**Compute per position over 40 layers** in a pass of 16,384 positions:

| part | per position |
|---|---|
| dense part | 40 x 11 us = 0.44 ms |
| routed experts | 40 x 24 us = 0.95 ms |
| attention, taken as 2 x the proxy | 40 x 12 us = 0.48 ms |
| indexer (8 layers, ~n/3 keys) | about 0.1 ms |
| **total** | **about 2.0 ms, i.e. about 500 tok/s if nothing waited for the SSD** |

## Orchestration of a chunk (the plan for `prefill::run`)

This follows the CUDA engine (`prefill_dense.cu`, `core/prefill_pass.cu`, technical report section 2.4).

**Pass.** The pass is layer by layer over a chunk ("pass") of up to P positions. P should be the whole prompt up to the
memory limit. The CUDA engine uses 16,384, but every pass reads every expert again, so on the Mac the pass should be as
long as memory allows. Prompts shorter than `min_tokens` (64) go through the forwards of 8.

**Per layer, for the pass's positions,** dense part in sub-chunks of S = 2,048 positions (the CUDA engine uses 256; here
256 would run the dense products at 16 us per position instead of 11):

1. Layer input: the residual streams `hb` (4 x 5,120 BF16 per position, kept for the whole pass). For Engram layers (1 and
   14), the rows of the chunk's tokens are read before the layer by the `engram` module's reader, started at the pass's
   start as in the CUDA `pf_begin`. Then `engram.wkv` (FP8 [25600, 6144], via `pf_gemm`) and the gate.
2. mHC pre (`block`, multi-row), RMSNorm, `act_quant` (`pf_act_quant_fp8`).
3. `wq_a`, `wkv` (`pf_gemm`), q_norm, kv_norm, RoPE, act_quant of the KV rows; `wq_b` (32,768 outputs).
4. Compressed KV of the groups that complete in the sub-chunk (kv source layers: compressor wkv/wgate BF16 `pf_gemm`, the
   pool over ratio 2, norm, RoPE, FP4 quant). Index keys (indexer wk, BF16). This is the `attn` module's math run over
   many rows.
5. Indexer (index source layers): q (`indexer.wq_b`, `pf_gemm`), weights_proj (BF16 `pf_gemm`), and the scores of 64 to
   1,024 queries against all compressed keys so far. The scores are a GEMM, [queries x 32 heads][128] x [keys][128]^T,
   followed by the weighted ReLU sum over heads, the candidate blocks (layer 20 on), and the top-512 per query.
6. Sparse attention per query. It is MQA, so the 64 heads are the M dimension of a matmul2d against the 640 gathered
   latents (window + picks), with a softmax that carries the attention sink. The output's RoPE and act_quant follow.
   `wo_a` (8 groups) and `wo_b` run through `pf_gemm`.
7. mHC post, mHC pre for the FFN side, RMSNorm, act_quant (`block`). Shared expert: w1, w3, SwiGLU, w2 through `pf_gemm`
   (or through `pf_experts`' kernels with one expert). Router (BF16 `pf_gemm` + `block`'s scoring, noaux_tc top 6, weights).
8. **Routed experts, over the whole pass at once.** `pf_group_routes` on the host gives this layer's experts. The
   `experts` store is asked for each expert's slot. Experts already cached go first (their batch is encoded at once). The
   missing experts are read into a borrowed pool of slots and encoded in batches as their reads land, in landing order.
   Each expert is read from the SSD once per pass, and all the pass's positions that route to it are computed with that
   one read (gather -> gate/up -> SwiGLU+quant -> down). `pf_moe_sum` adds the shared expert in rank order. The routed
   outputs of a position stay in rank order, as `block::combine` expects.
9. mHC post into `hb`. Write the KV cache and compressor state rows that the decode path would have written (window ring,
   half-block state, as CUDA `pf_write_state`).
10. While layer l computes, the next layer's experts are read ahead. They are ordered by how many positions this layer's
    router puts on them, like the CUDA read-ahead, which runs the next layer's router on this layer's FFN input.

After the last layer: hc_pre of the last position, the final norm and the head (`block`), and the logits.

**I/O.** Every layer of a long pass touches every expert. A chunk of n positions routes to
E(1 - (1 - 6/E)^n) distinct experts per layer, with E = 384 (`pf_expected_distinct`):

| n | 64 | 128 | 256 | 512 | 2,048 |
|---|---|---|---|---|---|
| distinct experts per layer (uniform model) | 244 | 339 | 377 | 384 | 384 |

The real router is skewed, but at the thousands of positions of a long prompt nearly every expert is hit. A pass
therefore reads about 384 x 40 x 18.8 MB = 289 GB from the SSD, less what the cache already holds. Reads overlap
computation (layer l+1's experts land while layer l computes). The first layer's 7.2 GB is not hidden.

**Balance.** One layer's experts take 0.72 s to read at 10 GB/s (1.03 s at 7, 0.52 s at 14). A position costs about 50 us of
compute per layer. Compute and I/O balance at n = 0.72 s / 50 us, about 14,000 positions per pass at 10 GB/s (about
20,000 at 7 GB/s, 10,000 at 14 GB/s). Shorter passes wait for the SSD.

**Estimated prefill speed** (bench_prefill's table, from the timings above and `pf_chunk_cost`, cold expert cache, one pass
for the whole prompt):

| prompt n | compute | read @7 GB/s | tok/s @7 | read @10 | tok/s @10 | read @14 | tok/s @14 |
|---|---|---|---|---|---|---|---|
| 1,024 | 3.4 s | 41.4 s | 24 | 29.0 s | 34 | 20.7 s | 48 |
| 2,048 | 5.3 s | 41.4 s | 48 | 29.0 s | 69 | 20.7 s | 96 |
| 4,096 | 9.2 s | 41.4 s | 96 | 29.0 s | 138 | 20.7 s | 193 |
| 8,192 | 17.0 s | 41.4 s | 193 | 29.0 s | 276 | 20.7 s | 386 |
| 15,834 (lbv2-66f39aa7) | 31.6 s | 41.4 s | 373 | 29.0 s | 490 | 20.7 s | 493 |
| 22,435 (lbv2-66fcf2f2) | 44.4 s | 41.4 s | 494 | 29.0 s | 498 | 20.7 s | 500 |
| 32,768 | 64.6 s | 41.4 s | 499 | 29.0 s | 501 | 20.7 s | 503 |

The compute column uses the attention proxy x 2. The `attn` module's real kernels may cost more.

- **On the two long-input samples the estimate is 370 to 500 tok/s, above the Spark's 277.** This holds if each prompt is
  one pass. Split into passes of 16,384 positions as on CUDA, 22,435 positions would read the experts twice: about 360
  tok/s at 10 GB/s, 270 at 7.
- **Short prompts are read-bound.** 1,000 to 4,000 positions with a cold cache give tens to about 140 tok/s. The cache
  decides there: whatever the expert cache holds from load or earlier turns is not read. The Spark has the same limit (its
  bfcl-multiple, 685 tokens, took 19 s).
- The SSD rate is my own quick measurement, 10.5 GB/s: 18.8 MB reads, `F_NOCACHE`, 8 threads, while another module's SSD
  benchmark was running. The `experts` module's measurement should replace it. With 16 threads it was lower (8.5 GB/s).

**Memory of a pass** (n positions, S = 2,048 sub-chunk):

- `hb` streams: 40 KB per position.
- Dense scratch per sub-chunk: q and o 128 KB each per position, so about 0.6 GB at S = 2,048.
- Routed experts for the whole pass: xg 61 KB, gu 55 KB, midq 28 KB, eo 61 KB, so about 205 KB per position, 3.4 GB at
  16,384 and 4.6 GB at 22,435.
- These can be borrowed from the expert cache's slots during the pass, as CUDA does. The expert part can also run in
  position sub-batches without more reads: the expert stays in its slot for the layer, and only the decode repeats.

## Not done

- (Done since: `prefill::run` runs layers outer and passes inner. Each layer's experts are read once per prompt, the
  next layer's are read while this one computes, and prompts past 16,384 positions keep the candidate-block flags per
  position. 15,834 and 22,435 tokens: about 240 tok/s, with the same tokens as the passes-outer order. See the header
  of `stbl/mac/prefill/prefill.mm`.)
- Sparse attention, indexer scoring and top-k, and compressor construction for many rows: only their matrix products
  were measured, as proxies. `attn` owns the math. I can write the multi-row kernels with matmul2d as described in step 6
  once `attn`'s single-row versions fix the conventions (sink, RoPE layout, FP4 KV quant).
- Split-K for small M (dense products under 256 positions are 3 to 30 times short of peak).
- The expert kernel at 256-row tiles (slower than expected; the tile plan could cap at 128 if quiet-GPU runs confirm
  it). The decode could also be shared between gate/up row tiles.
- The timings were taken with other jobs on the GPU. They need a quiet re-run (`make bench`).
- The F32-activation path is not exact (3x the BF16 error). The weights `hc_*_fn` (F32 [24, 20480]) are not covered by
  `pf_gemm` (no F32 weights). mHC is `block`'s.
- The kernels do not use core's `formats.metal.h` or `ctx_library_*` yet. They have their own decoders, tested bit for bit,
  and their own context stand-in (`pf_ctx_init_with` takes core's device and queue).

## Resident bytes

None beyond what the caller allocates. The pass's scratch is listed under "Memory of a pass". The library compiles at
`pf_ctx_init`: 0.48 s the first time, 0.03 s once the system's shader cache has it.

## Requests to other modules

- **experts**: a per-pass mode as CUDA's prefill uses it:
  1. Look up a layer's list of experts (cached: slot now; missing: queued).
  2. A borrowed pool of slots for the misses (CUDA `STBL_PF_POOL`).
  3. Completion per expert (an event, or a counter the host polls) so its batch can be encoded as it lands.
  4. Read-ahead of the next layer's list.
  5. Keep some of the pass's experts afterwards (CUDA `STBL_PF_KEEP` / `RETAIN`).

  The slot layout: either of mine works (`pf_slot_layout_checkpoint` = the two-pread order). Slots must be 4-byte aligned.
  Please publish the sustained read rate for 18.8 MB reads with your thread count, since the estimate above turns on it.
- **attn**: multi-row versions, or the conventions so that I can write them on matmul2d:
  1. RoPE / YaRN on n rows at positions pos0..
  2. Compressor groups completing within a chunk.
  3. Indexer scores for many queries (M = queries x 32 heads), candidate blocks, top-512 per query.
  4. Sparse attention per query with picks and sink.
  5. KV cache and compressor state writes for a chunk.

  `pf_gemm` serves every attention projection (FP8 and BF16, `wo_a` grouped).
- **block**: multi-row mHC (hc_mixes, Sinkhorn, pre/post), RMSNorm, router scoring and top-6 writing a `Route` for n
  positions (the host reads ids/w for `pf_group_routes`), the head for the last position. The router product can be
  `pf_gemm` (BF16 weights).
- **engram**: row reads for a whole prompt, started at the pass's start and completed per (layer, position), as CUDA
  `row_batch_read`. The `engram.wkv` product can be `pf_gemm`.
- **engine**: `prefill::run` will need the pass's scratch (above) and a way to borrow it from the expert cache. Until
  `run` exists, keep `open()`'s nullptr fallback.
- **linear**: `pf_gemm` / `pf_experts` take FP8-quantized activations in BF16 (`pf_act_quant_fp8` makes them). If you
  want them for verify (2 to 16 rows), use the 32x64 tile. Under 32 rows your kernels are likely better.
