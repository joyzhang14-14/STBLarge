# linear: the matrix-vector kernels of decode and verify on Metal

`stbl/mac/linear/` holds the kernels that multiply the checkpoint's weights, in their stored formats, by 1 to 16 activation
rows. It covers decode (1 row) and the speculative verify (2 to 8 rows), giving each row the same bits whatever the row
count up to 8 ("Row-count independence"). It also holds the routed-expert path the engine
calls (`routed`), the fused gate+up+SwiGLU kernels of the routed and shared experts, and the FP8 activation quantization
those inputs need. Nothing is requantized: FP8 E4M3 with 32x32 UE8M0 scales, FP4 E2M1 with 1x32 UE8M0 scales, BF16 and
F32 are read as the shards store them.

| File | What |
|---|---|
| `linear.h` | The API: `Linear` (dense GEMV, multi-matrix and grouped GEMV, expert kernels, act quant), `Job`, `ExpertLayout`, `Cfg`, `routed` / `routed_encode` |
| `linear.metal` | The kernels (compiled at load: this Mac has no offline Metal toolchain) |
| `linear.mm` | Pipelines (built on first use per configuration, or all at once by `prepare()`), encoders |
| `routed.mm` | `linear::routed`, the engine's call (docs/mac/engine.md), and `routed_encode` (the same without the engine's types) |
| `module.mk` | The library build's sources: `linear.mm routed.mm`, Metal `linear.metal` |
| `Makefile` | `make test` (tests below), `make bench`, `build/bench_linear tune [name]` |
| `tests/mac/linear/` | `test_linear.mm` (synthetic, FP64 reference), `test_routed.mm` (routed through core's Step and the engine's Acts / Route), `test_real.mm` (the checkpoint's tensors), `bench_linear.mm`, `ref.h` (CPU reference), `harness.h` |

## API (linear.h)

Every call encodes into the compute encoder it is given and never commits or waits. Activations are FP32. The k values of
a row are contiguous, and rows are `stride` floats apart.

- `Linear::init(device)`. Kernels compile on first use: one small library per (kernel, format, configuration). Call
  `prepare()` at load so that decode never compiles.
- `gemv(enc, Matrix m, x, x_stride, y, y_stride, ncol, round_bf16)` computes y[c] = W x[c] for c < ncol <= 16.
  `round_bf16` rounds every output to BF16, the dtype the official GEMMs return; use it everywhere the official code has
  a bf16 linear output. Leave it off for the router and the compressor, which compute in FP32.
- `gemv_grouped(...)` handles a block-diagonal matrix: `wo_a`, 8 groups of 1,024 rows, each reading its own 4,096 inputs.
- `gemv_multi(enc, m[], y[], ...)` runs several matrices of one format and k that read the same input in one dispatch:
  wq_a + wkv, compressor wkv + wgate, indexer, and so on. This is the CUDA engine's `STBL_GEMV_MERGE`. Each dispatch costs
  about 3.4 us, so merge where you can. The matrices must share one weight buffer and one scale buffer (any offsets) and
  one output buffer.
- `gemv_jobs(...)` is the general form: a table of `Job`s in a buffer (it can be filled on the GPU). Each job is one
  matrix at byte offsets `woff` / `soff`, with its own row count (optional), `ncol` columns, an input row `xrow[c]`, an
  output row `yrow[c]`, a routing weight `weight[c]`, and `xoff` / `yoff` offsets. A job with `ncol` 0 is skipped.
- `expert_gate_up(enc, ExpertLayout, slots, jobs, ...)` handles routed experts. Each job is one expert slot and its
  columns. It writes mid = act_quant_fp8(bf16(silu(min(bf16(w1 x), 10)) * clamp(bf16(w3 x), -10, 10) * weight)), the
  input of the down projection. Gate, up, SwiGLU, routing weight and FP8 quantization happen in one kernel; a
  threadgroup owns 32 intermediate rows, which is exactly one quantization block.
  `expert_down(...)` computes y = bf16(w2 mid). Both can take an indirect grid.
- `shared_gate_up(enc, w1, w3, x, ..., scratch)` is the shared expert (FP8) with the same epilogue and weight 1. Pass a
  `scratch` buffer (ncol x 2 x 2304 floats). From 3 rows on, gate/up then go through `gemv_multi` plus `swiglu_quant`
  (two dispatches). The fused kernel has only 72 threadgroups and leaves the GPU part idle at those sizes. The values are
  the same either way. The down projection is `gemv(w2, mid, round_bf16 = true)`.
- `act_quant_fp8(enc, src, dst, n)` is the official `act_quant(x, 32, ue8m0)` as a quantize-dequantize to FP32, the way
  the CUDA engine keeps activations: per 32 values, s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) s).
- `expert_jobs(...)` builds the job tables on the GPU (see `routed`).
- `routed(Step&, ModelCfg, pool, expert_bytes, topk, Acts, n, Route, pass)` is exactly the engine's expected signature.
  It encodes into `step_encoder(s)` and runs three dispatches at one position, five at two and
  seven from three (fast mode: three up to two, five above):
  1. `lin_route_prep` (one dispatch) reads `Route.w / hit / slot` on the GPU and builds the job tables. Pass 0 takes the
     pairs with `hit`, pass 1 the others. The pairs of one slot become one job, so each expert is read once per pass.
     Jobs of 1 position, of 2 and of 3+ go to three tables (fast mode: 1-2 and 3+), so a one-position job runs decode's
     own kernel. It writes the indirect grids and quantizes `acts.xn` to FP8 in the same dispatch.
  2. Gate/up and down for each table: the row-dot kernels for 1 and 2 columns, the simdgroup-matrix kernels for 3+.

  Each (j, k) writes row j * kMaxTopk + k of `acts.routed`, BF16, with the weight applied inside the SwiGLU
  (`WeightAt::kInAct`). Rows of the other pass are untouched. `routed_encode` is the same call without the engine's
  types.
- `ExpertLayout` gives a slot's matrix offsets. The default is the checkpoint's own order, which two preads give:
  w1, w2, w3 codes (17,694,720 B), then w1, w2, w3 scales (1,105,920 B). `ExpertLayout::cuda()` is the CUDA engine's
  order, and `expert_layout(dim, inter, expert_bytes)` builds the default for a slot pitch.
- `Cfg` overrides a kernel configuration (`bench_linear tune` explores them). `pick()` / `resolve()` show the built-in
  choice for a shape.

### Drop-in for attn's `attn_linear` and block's matrix-vector kernels

attn and block asked for this (their notes: their own kernels re-read activations per weight row, so 8 rows cost
2.2x to 5x one row). Every attention and block shape of the checkpoint is covered and measured below. Each weight is
read once for all rows: by the row-dot kernel at 1-2 rows, by the simdgroup-matrix kernel at 3-16.

| Caller's matrix | Call |
|---|---|
| wq_a [1,280 x 5,120] + wkv [512 x 5,120] (same input) | `gemv_multi(enc, {wq_a, wkv}, {y_q, y_kv}, ..., x = the FP8-quantized attn_norm output, round_bf16 = true)` |
| wq_b [32,768 x 1,280] (64 heads x 512), indexer wq_b [4,096 x 1,280] | `gemv(...)`, `round_bf16 = true` |
| wo_a, 8 groups of [1,024 x 4,096] | `gemv_grouped(enc, wo_a, 1024, 4096, x = o [n][8][4096] quantized, x_stride 32768, ...)`, `round_bf16 = true` |
| wo_b [5,120 x 8,192] | `gemv(...)`, `round_bf16 = true` |
| compressor wkv + wgate (BF16 [512 x 5,120]), indexer weights_proj, wk (BF16) | `gemv_multi` / `gemv`, `round_bf16 = false` (the official code runs them in FP32) |
| router gate (BF16 [384 x 5,120]) | `gemv(..., round_bf16 = false)` |
| shared expert | `shared_gate_up(..., scratch)` then `gemv(w2, mid, round_bf16 = true)` |
| head (BF16 [129,280 x 5,120]) | `gemv(..., round_bf16 = false)`; 1 row 2.3 ms, 16 rows 2.7 ms (block's own: 2.5 / 6.2 ms) |

Inputs to FP8 matrices must be the official `act_quant` values (block's `fp8_input` already gives them). `Matrix` takes the
tensor's codes and scales as `Buf`s (buffer + byte offset), so a shard's mmap wrapped once by `ctx_wrap` works without
copies.

Weights may be only 8-byte aligned, as a shard's mmap gives them: the kernels' 16-byte loads return the same bits at an
8-byte offset (tested). k must be a multiple of 32. The simdgroup-matrix kernels need k % 64 (FP8, BF16) or k % 128 (FP4),
and other shapes fall back to the row-dot kernel. Every shape of the checkpoint fits.

## The kernels

**Row-dot (`lin_gemv`, `lin_gate_up`)** is the decode kernel: 1 row, and 2. A simdgroup's 32 lanes form G groups,
and each group owns RS weight rows. Lane i takes 32-value blocks i, i + 32/G, ... of the row with 16-byte loads (FP8: 32
bytes, FP4: 16, BF16: 64). It decodes them by bit moves into half, which is exact: an E4M3 value / 256 and an E2M1 value /
16,384 are halves. It multiplies by the block's power-of-two scale (exact) and accumulates in 4 FP32 FMA chains per row
and column (one per float4 lane). The chains are added pairwise, then an xor butterfly adds the group's lanes.

**Simdgroup-matrix (`lin_gemv_mma`, `lin_gate_up_mma`)** handles 3-16 rows (2 for BF16). It uses
`simdgroup_multiply_accumulate` on 8x8 FP32 tiles: weights x columns. k is permuted inside each chunk of 8 S values, so
that the thread holding the A elements of a row needs 2 S contiguous weights (one 16-byte load, decoded once per chunk) and
the thread holding B elements needs S contiguous inputs. Each input fragment then serves every row tile, which removes the
row-dot kernel's input re-reads: that kernel is load-bound beyond 1-2 rows. The sum over k does not depend on the
permutation.

**Exact simdgroup-matrix (`lin_gemv_xmma`, `lin_gate_up_xmma`)** handles 3-8 rows of forwards (`kExactCols`). It gives
each column the bits of the row-dot kernel at one column, at the simdgroup-matrix kernel's work per weight. FP32
`simdgroup_multiply_accumulate` is a sequential FMA chain over its 8 k steps, starting from C: on the M5 Max it matched
`fma(a7, b7, .. fma(a0, b0, c))` bit for bit on 1.28 M random elements (a probe, not kept in the tree). So one MMA with
k = Q, A[m][Q] = w[m][32 kb + 4 Q + i] and B[Q][n] = x[n][32 kb + 4 Q + i] is 8 steps of the row-dot kernel's chain i of
lane kb mod L (L = 32 / G lanes per row) for 8 rows x 8 columns. A simdgroup holds the chains of the lanes congruent to
its index modulo NSG, at most 4 lanes in registers at a time (more spill: 30x slower). It adds the 4 chains pairwise and
does the butterfly's upper levels in registers, and the lower levels across simdgroups through threadgroup memory, in
the row-dot kernel's order. R = 2 row tiles per simdgroup (one lane at a time then) read each input fragment once for 16
rows: x is 8 times the weight bytes for FP4 and 4 times for FP8, so this pays for FP4, the shared gate/up, the BF16 head
and wo_a (R = 4 spills). The gate/up variant runs 8 row tiles (4 gate, 4 up) as 8 / R tile slots x KS k parts.

**Measured limits on this GPU** (`mmabench`, a microbenchmark not kept in the tree): simdgroup MMA runs at about
7.5 TMAC/s, with FP32 or FP16 operands alike. FP4 at 8 rows needs about 16 MACs per weight byte, roughly 9 TMAC/s at full
bandwidth. So FP4 experts with 3+ columns are compute-bound at about 60% of bandwidth. In practice that is rare: in a
verify most experts are shared by only 1-2 positions, and `routed` sends those jobs to the row-dot kernel.

## Numerics, compared with the official implementation and the CUDA engine

- **Inputs.** The official `linear()` quantizes the activation to FP8 (block 32, UE8M0) before every FP8 and FP4 GEMM, and
  its GEMMs then multiply FP8 by FP8 in blocks. The CUDA engine (and this module) keeps the quantized activation as FP32
  values (`act_quant_fp8`, or fused into the producer as the CUDA engine's `k_norm_q`). A product w x of an FP8 or FP4
  weight and an FP8-quantized activation is then exact in FP32, as on the tensor cores. `routed` quantizes `xn` itself;
  dense callers pass quantized inputs (block / attn fuse the quantization into their norms).
- **Scales.** UE8M0 is decoded as the CUDA engine does (`e8m0`): code s gives the float with exponent field s. So code 0
  gives 0 (the true value is 2^-127) and 255 gives inf (true: NaN). The real scales are 108 to 127. E4M3 codes 0x7f / 0xff
  (NaN in the format) decode to +-480. No checkpoint tensor has them; the tests cover all 256 codes with these semantics.
- **Accumulation order** differs from the official kernels, which accumulate an FP8 MMA per 32-k block and then add
  scaled block sums in FP32. The CUDA engine uses a 32-product xor tree per block, then block sums in order. Here:
  - row-dot, and the exact simdgroup-matrix kernel (3-8 rows): 4 FMA chains per lane, then a butterfly;
  - simdgroup-matrix (9-16 rows, and fast mode): one FP32 accumulator per (row, column) per simdgroup over its chunks
    (MMA order inside), then the simdgroups in order.

  All of them are FP32 sums of the same exact products, so they differ only in rounding. The measured error against
  FP64, relative to sum |terms|, is about 1e-8 for FP8/FP4 (exact products) and up to 2.7e-7 for BF16 x FP32 at 6
  columns on the head. That last figure comes from the length of the MMA accumulator chain (one simdgroup over all
  5,120 k): it falls to 4e-8 with 8 simdgroups. It is not reduced precision in the MMA. These errors are 3 to 5 orders of
  magnitude below the BF16 rounding of the outputs (2^-9), which is the same as in the official code. So they change a
  BF16 output only where an FP32 sum sits on a rounding boundary, which is what "differs only by summation order" means
  (technical report, Appendix A).
- **SwiGLU** follows the official `Expert.forward`: gate and up are rounded to BF16 (the GEMM output dtype), then
  up = clamp(up, -10, 10), gate = min(gate, 10), and h = bf16(silu(gate) * up * weight) with silu = g / (1 + exp(-g))
  (`precise::exp`, as the CUDA engine's `expf`). Then the FP8 quantization of h for the down projection, as the
  official `w2` linear does.
- Fast math is off for every kernel (`MTLMathModeSafe`).

## Row-count independence

A speculative verify runs 1 + d positions in one forward, and d depends on timing. If a position's values depended on
the row count, a near-tie between two tokens could resolve differently from run to run, and differently from decode.
So up to `kExactCols` (8, the engine's widest forward) every kernel gives each column the bits of the one-column call:

- `pick` / `pick_gate_up`: 1-2 columns the row-dot kernel with decode's G (`decode_g`: 32 lanes per row from k 512, 8
  at k 256 and for the routed down projection, 4 below), 3-8 the exact simdgroup-matrix kernel with the same G. RS, NSG
  and the column count do not change the order: a column's chains and butterfly depend only on G.
- `routed` / `routed_encode`: the job tables (1, 2 and 3+ positions per expert) through `pick`.
- `shared_gate_up`: the fused kernel up to 8 columns (the scratch path, `gemv_multi` + SwiGLU, has another order and is
  used only above).
- Above 8 columns the faster simdgroup-matrix and matmul2d kernels are used as before.

Fast mode (`Linear::FastScope`, per thread) restores the earlier choice (the simdgroup-matrix kernels from 3 columns)
for work whose bits cannot reach the tokens through the row count: the prompt pass (`stbl_prefill`, layer-wise and its
forwards of 8; so a prompt's state is bit for bit f6a1f4a's), the draft head (drafts only change speed) and the output
head's FP8 screening pass (the bound holds for any order, and the winner is re-scored exactly). Forwards
(`stbl_step_n`: decode and verify) run with it off. On the Mac `stbl_step_n` is now bit for bit n `stbl_step` calls,
as `stbl.h` states; `stbl_prefill`'s forwards of 8 are not bit for bit `stbl_step_n` in chunks of 8 any more (they
use fast mode's kernels), and the layer-wise prefill never was.

**Cost.** The exact kernels are slower than the simdgroup-matrix ones they replace at 3-8 rows (`bench_linear tune`
with `LIN_TUNE_G`, 6 rows, us per call): wq_b 91 against 78, wo_b 95 / 88, wo_a 77 / 74, shared w2 30 / 26, wkv 12.4 /
9.9, indexer wq_b 15.6 / 12.1, router 12.7 / 10.3, compressor 13.7 / 12.1, the BF16 head (5-8 rows, once per
forward) 2,245 / 2,224, the routed gate/up 252 / 188 and down 122 / 96 for 6 jobs of 6 columns; wq_a equal, and the
shared gate/up equal (69 / 68). Two row tiles per simdgroup (R = 2) brought the FP4, shared gate/up, head and wo_a
numbers down from 281, 126, 87, 2,283 and 80. At 2 columns the routed gate/up keeps decode's 32 lanes per row: 193 us
for 6 two-column jobs against 160 with the earlier 16. The routed one-position jobs of a verify run decode's own
kernel (their own table) instead of the two-column one. In all, `routed` per layer and verify of 6 positions (GPU time,
both passes) 880-930 us against 960-970 before those two changes. `bench_suite.py --tokens 512`, drafting on, the same
tokens, mean of 3 against 1e3ce3c (before them): c-hashtable 29.02 / 28.63 tok/s, py-lru 23.46 / 23.38, chat 23.23 /
22.50, en-story 18.64 / 18.56, bfcl-multiple_0 25.40 / 25.26. 1e3ce3c against f6a1f4a (the fast kernels), 2026-12-20:
where both give the same text the loss was 0 to 1.2% (c-hashtable 28.47 / 28.36 against 28.77 tok/s, replayed rounds
28.77 / 28.86 against 29.16 / 29.15; bfcl-multiple_0 25.20 / 25.32 against 25.45, replayed 25.32 / 25.35 against
25.07 / 25.49). Elsewhere f6a1f4a's drafting-on text is not its drafting-off text (chat from token 26, en-story 53,
lbw-en-98 14), so the rates compare different answers (chat 22.72 / 22.92 against 22.30, en-story 18.70 / 18.59
against 19.29, lbw-en-98 20.17 / 20.26 against 19.03; the five samples' mean 23.07 against 22.97).

The other modules' kernels already compute each row alone: attention (per-row index counts, scores, softmax, PV),
block's norms, mHC, router scores and head screen, Engram. `tests/mac/engine/rowcount.py` checks the whole forward.

## Tests (`make -C stbl/mac/linear test`)

Tolerance: a sum must be within gamma_n x sum |terms| of the FP64 reference, with gamma_n = n u / (1 - n u),
u = 2^-24, and n the longest chain of additions the kernel's order gives one output. That is the standard bound for FP32
summation, so a wrong product, block, scale or order larger than rounding fails it, while any legal summation order
passes. The roundings are checked bit for bit against the same operations applied to the kernel's own unrounded sums
(BF16 outputs, FP8 act quant, SwiGLU). For the SwiGLU, up to 0.1% of values may sit one FP8 step off, where `exp` differs
by an ulp between the CPU and the GPU; none have so far.

`make test` runs four programs, all passing (2026-12-20):

- `test_linear`, synthetic data at the model's shapes:
  - Every FP8 E4M3 code (all 256) at three scales, and every FP4 code byte (both nibbles) at three scales, decoded exactly.
  - `act_quant_fp8` bit-exact against the CPU over magnitudes 0 to 1e3, and idempotent (re-quantizing block's
    `fp8_input` changes nothing).
  - GEMV for 1, 2, 3, 5, 6, 8, 12 and 16 rows on wq_a, wq_b, wkv, wo_b, shared w1/w2, ragged rows (100 x 160), the
    grouped wo_a, the BF16 router and head (rows sampled), F32, and FP4 at both expert shapes. Largest error / bound: 0.08.
  - `gemv_multi` bit-identical to separate calls; weights at an 8-byte offset bit-identical to aligned ones.
  - Routed experts at decode (1 x top 6) and verify (6 and 16 x top 6) over 12 slots, in both slot layouts. 12% of the
    sums go past the 10.0 clamp, so the clamps are exercised. The SwiGLU+quant output matches the reference
    recomputation from the kernel's own sums at 0 differences.
  - The shared expert, fused and through scratch.
- `test_routed`: `linear::routed` through core's `Step` and the engine's `Acts` / `Route` (the shared copies of their
  headers) for 1, 2, 3, 6 and 8 positions, two passes. Every row is bit-identical to the direct kernels run on that
  pair alone, and no foreign value is written. Up to 36 jobs, 11 of them with 3+ columns.
- `test_rowcount`: every entry point (gemv on each dense shape and format, with and without BF16 output; grouped;
  multi; shared gate/up and its sums; `routed_encode`; expert gate/up and down as `routed` configures them) gives each
  column of a 2-8 column call bit for bit the value of that column alone. All 35 cases pass with 0 differing values.
- `tests/mac/engine/rowcount.py` (the model; takes the engine lock): prefills a sample's prompt but its last 8 tokens,
  then runs those 8 as forwards of 1x8, 8, 2x4, 4x2, 3+5, 5+3, 6+2, 7+1, 1+7 and 2+3+3 rows with `STBL_MAC_DUMP`, and
  compares every stage of every layer of each position bit for bit with the 1-row forwards. At f6a1f4a the first
  difference was in layer 0 (attention output, shared expert) from 3 rows, and the greedy tokens differed. Now: no
  difference in any stage, `ROWCOUNT PASS`.
- `test_real`, on the checkpoint's own tensors (all 48 shards present), layer 2: wq_a, wq_b, wkv, wo_a (grouped),
  wo_b, compressor wkv / wgate (BF16), indexer wq_b / weights_proj / wk, router, shared w1 / w2, the head, mtp.0
  main_proj [5,120 x 15,360], and routed experts {0, 7, 42, 133, 256, 383} read into slots as two preads each (which
  also checks the layout claim). Inputs are random FP8-quantized activations. Max error relative to sum |terms|: 1e-8 to
  5e-8 for FP8 / FP4, up to 2.7e-7 for BF16 at 6 rows. The down projections show 8e-4: that is the BF16 rounding of
  the output, which is allowed for separately.

## Measured (M5 Max, 40-core GPU)

Peak read bandwidth: the probe kernels (`lin_bw_read*`, 2 GiB) give 506-575 GB/s depending on the run. The fastest
stream seen is the BF16 head GEMV, 1,323.8 MB in 2,292.5 us = **577 GB/s**, measured on an idle GPU. Percentages below
are against 577 GB/s.

**Other modules' jobs were running on this GPU for most of the session** (test_prefill, the CPU reference, and others):
consecutive runs of one cell differ by up to 1.8x. Each cell below is the fastest of 3 to 5 runs (each run: the best of 5
command buffers of 4 to 60 serial calls on weights rotated over >= 512 MiB, so every call reads DRAM). Configurations
are the current defaults. `make bench` reproduces it (`LIN_BENCH_ROUNDS=n`; it waits for an idle GPU first).

us per call (% of 577 GB/s), n = input rows:

| Kernel (weights + scales per call) | MB | n=1 | n=2 | n=4 | n=6 | n=8 | n=12 | n=16 |
|---|---|---|---|---|---|---|---|---|
| wq_a fp8 [1280 x 5120] | 6.56 | 14.6 (78%) | 16.1 (71%) | 16.8 (68%) | 16.5 (69%) | 16.9 (67%) | 29.2 (39%) | 30.0 (38%) |
| wq_b fp8 [32768 x 1280] | 41.98 | 74.3 (98%) | 86.8 (84%) | 81.7 (89%) | 81.8 (89%) | 83.6 (87%) | 149.1 (49%) | 151.0 (48%) |
| wkv fp8 [512 x 5120] | 2.62 | 6.7 (68%) | 8.4 (54%) | 9.8 (46%) | 10.1 (45%) | 10.3 (44%) | 17.5 (26%) | 17.9 (25%) |
| wo_a fp8 grouped [8 x 1024 x 4096] | 33.59 | 61.3 (95%) | 66.1 (88%) | 71.8 (81%) | 75.5 (77%) | 81.3 (72%) | 142.2 (41%) | 144.1 (40%) |
| wo_b fp8 [5120 x 8192] | 41.98 | 77.2 (94%) | 84.0 (87%) | 87.3 (83%) | 88.2 (82%) | 93.6 (78%) | 157.4 (46%) | 158.1 (46%) |
| shared w2 fp8 [5120 x 2304] | 11.81 | 23.5 (87%) | 26.3 (78%) | 29.2 (70%) | 29.3 (70%) | 29.3 (70%) | 56.9 (36%) | 57.3 (36%) |
| shared gate+up fp8 [2 x 2304 x 5120], fused | 23.62 | 52.7 (78%) | 56.9 (72%) | 69.6 (59%) | 69.7 (59%) | 70.0 (58%) | 137.0 (30%) | 138.0 (30%) |
| shared gate+up fp8, scratch path | 23.62 | 54.4 (75%) | 60.1 (68%) | 60.1 (68%) | 60.1 (68%) | 59.4 (69%) | 121.6 (34%) | 125.9 (33%) |
| router bf16 [384 x 5120] | 3.93 | 9.1 (75%) | 10.6 (64%) | 10.4 (65%) | 10.6 (64%) | 10.8 (63%) | 19.8 (34%) | 17.3 (39%) |
| head bf16 [129280 x 5120] | 1323.83 | 2292.5 (100%) | 2301.3 (100%) | 2313.2 (99%) | 2328.4 (99%) | 2379.7 (96%) | 2540.7 (90%) | 2677.8 (86%) |
| routed gate+up fp4, 6 experts x [2 x 2304 x 5120] | 75.20 | 149.9 (87%) | 189.5 (69%) | 211.9 (62%) | 219.6 (59%) | 222.6 (59%) | 585.4 (22%) | 601.2 (22%) |
| routed down fp4, 6 experts x [5120 x 2304] | 37.60 | 82.6 (79%) | 92.3 (71%) | 100.1 (65%) | 105.7 (62%) | 123.1 (53%) | 292.6 (22%) | 305.9 (21%) |

The routed rows give every one of the 6 experts all n columns: the worst case, which a real verify rarely reaches.

Small matrices (wkv, wq_a, router) sit at 45-78% because a dispatch costs a few us whatever its size: merge them with
`gemv_multi`.

Per layer at decode, attention's projections take 235 us (40 layers: 9.4 ms; attn's own kernels: 15.3 ms) and 286 us at
8 rows (11.4 ms; attn's own: 33 ms). The shared expert takes 76 us at 1 row and 89 us at 8.

`routed` as the engine calls it (both passes, gate/up and down, the GPU-built jobs; pass 1 empty costs 2.7 us). Bytes are
the distinct experts read x 18.8 MB, positions overlapping as drafts do:

| Hits | Positions | Expert reads | us per layer | GB/s | % of 577 |
|---|---|---|---|---|---|
| 100% | 1 | 6 | 282 | 400 | 69% |
| 100% | 3 | 17 | 750 | 426 | 74% |
| 100% | 6 | 21 | 985 | 401 | 69% |
| 100% | 8 | 28 | 1,286 | 409 | 71% |
| 70% | 1 | 6 | 267 | 422 | 73% |
| 70% | 3 | 17 | 713 | 448 | 78% |
| 70% | 6 | 25 | 1,156 | 423 | 73% |
| 70% | 8 | 33 | 1,548 | 401 | 70% |

Decode's routed experts take about 0.27 ms per layer, 10.8 ms per token over 40 layers, of a 45 ms budget at
22.2 tok/s. A 6-position verify takes about 1.0-1.2 ms per layer.

## Resident bytes

None of the weights (they belong to the callers). `routed` keeps about 2.8 MB of scratch: FP8 inputs 16 x 5,120, mid 256 x
2,304, two job tables of 256 jobs, the indirect grids. Pipelines are a few MB.

## Not done

- FP4 experts at 3+ columns per expert reach 53-65% of bandwidth (22% at 12-16), and dense matrices at 12-16 rows 25-49%. FP4 is compute-bound
  on the simdgroup MMA (7.5 TMAC/s), and the dense 12-16-row case has twice the MMA work per byte of the 8-row case. The
  M5's GPU neural accelerators (Metal 4 tensor ops, FP16 / INT8) could lift this. FP16 operands would be exact here only
  with a per-32-block rescale of the inputs, so it is not done.
- `routed` keeps one set of scratch buffers per process. Its dispatches must run in GPU order on one queue (they do in the
  engine's step). Two queues running `routed` at once would need a scratch set each.
- The routed-expert path does not overlap with other work by itself: concurrent dispatch is the engine's choice.
- `pick()` is tuned at the model's shapes on this Mac, from sweeps taken while other modules' GPU jobs were running.
  Re-run `bench_linear tune` on an idle machine to refine it.
- The official `act_quant` can also produce FP8 codes and scales (1 byte per value). The kernels read FP32 inputs instead:
  an input row is 20 KB, against MBs of weights.

## Requests to other modules

- **experts**: store a slot in the checkpoint's order (two preads: the codes of w1, w2, w3 from `w1.weight`'s offset,
  then their scales from `w1.scale`'s), at any `expert_bytes` pitch of at least 18,800,640 B. `routed` reads
  `expert_layout(dim, inter, expert_bytes)`. Slots need only 8-byte alignment.
- **engine**: `routed` is the expected signature. Build: `module.mk` lists `linear.mm routed.mm` and `linear.metal`.
  `linear.mm` takes its Metal text from a global, unmangled `stbl_mac_metal_sources` table of `{name, text}` pairs. It
  finds the entry whose name ends in `linear.metal`; linear defines a weak empty table, which the library's strong one
  replaces. If that table is absent, it uses the copy its own Makefile embeds, then `linear.metal` next to `linear.mm`.
  Call `Linear::prepare()` (or one routed call) during load so that the first decode does not compile kernels: tens of ms
  each, a few dozen configurations.
- **block / attn / dspark**: hand the dense kernels FP8-quantized inputs for FP8 weights, as the CUDA engine's `k_norm_q`
  / `quant8_warp` do. Set `round_bf16` where the official linear returns bf16. Use `gemv_multi` for matrices that share
  an input (wq_a + wkv; compressor wkv + wgate; indexer wq_b and weights_proj have different formats, so they stay
  separate). Use `gemv_grouped` for wo_a. Give the shared expert a `scratch` buffer for verify.
- **core**: nothing needed. linear's decodes are the same bit moves as `formats.metal.h` and are checked over all codes
  here too.
