# dspark: the DSpark drafter and the speculative protocol on Metal

The module `stbl/mac/dspark/` ports the CUDA engine's DSpark draft head (`stbl/models/deepseek_v41/dspark.cu`,
`dspark_load.cu`) and its draft round (`stbl/core/spec.cu`, `core/drafter.h`, `core/draft_cal.h`), and writes down the
verify / accept / rollback protocol that the engine runs around it. Tests are in `tests/mac/dspark/`.

```
make -C stbl/mac/dspark test     # protocol, the engine's interface, golden (real weights), drafter vs FP64 reference
make -C stbl/mac/dspark bench    # timings
```

The kernels compile at load from `dspark.metal`. In the library they come from the embedded table (`module.mk` lists the
file in `MAC_METAL`); in the tests they come from the file path compiled in (`DSPARK_METAL` overrides it).

| File | What |
|---|---|
| `dspark.h`, `dspark.mm` | The engine's interface (its stub's header exactly, plus `capture_rows` for a layer-wise prefill). Loads through core's `st::Model`. |
| `drafter.h`, `drafter.mm` | The drafter: weights, buffers, kernels' sequencing, `draft` / `draft_auto`, the feature ring, the windows. |
| `dspark.metal` | Its kernels. |
| `protocol.h` | Plain C++: `DraftCalib`, `RuleState`, `run_rule` (the `stbl_draft_auto` rule), `verify_chain`, `accept`, `RoundEnd`. |
| `formats.h`, `st_reader.*` | Host BF16 / E4M3 / E2M1 / UE8M0 helpers and act_quant; a local safetensors reader for the tests. |
| `module.mk` | `MAC_SRCS += dspark.mm drafter.mm st_reader.cpp`, `MAC_METAL += dspark.metal`. |

## The drafter's math

This follows the official implementation (`inference/model.py`: `Transformer.forward_spec`, `DSparkBlock`,
`DSparkAttention`, `DSparkMarkovHead`, `DSparkConfidenceHead`) at the CUDA engine's rounding points. Activations are FP32
holding BF16 values wherever the official model holds BF16. A quantized linear takes its input through `act_quant` (FP8
E4M3 per 32 values, power-of-two scales), and its output is rounded to BF16.

Configuration (config.json): `num_nextn_predict_layers` 3 blocks, `dspark_block_size` 5, noise token 128,799, target
layers [37, 38, 39], `dspark_markov_rank` 256, 128 experts with top 3, plus the main model's attention shape (64 heads of
512, RoPE 64, q rank 1,280, o rank 1,024 in 8 groups, window 128), hc 4, Sinkhorn 20, eps 1e-20, SwiGLU limit 10, and
route scale 1.5.

- **Target features.** At every main forward, at the attention input of layers 37, 38 and 39, the BF16 mean of the 4 hc
  copies of the stream (`main_hidden`, [3 x 5120] a position). The drafter keeps these in a ring by position (136 rows), so
  that forwards may follow each other with no draft between them.
- **Windows (flush).** For every kept position p not yet written: `main_x = main_norm(main_proj(main_hidden))`, where
  `main_proj` is FP8 [5120 x 15360]. Then per block: `kv = act_quant(rope_p(kv_norm(wkv(main_x))))` into slot p % 128 of
  that block's window. This happens lazily at the next draft, so positions a rollback drops never enter a window
  (`ds_flush`).
- **Blocks.** The draft block is n = 5 rows: the token, then 4 noise tokens, embedded (the main embedding) into 4 hc
  copies, with a one-hot `pre_mix`. Each of the 3 blocks runs:
  - `hc_mixes(attn)`, which computes the mixes over the flattened 20,480-wide stream and runs Sinkhorn (`hc_split_sinkhorn`).
  - `hc_pre`, attention-input norm, then DSpark attention: `qr = q_norm(wq_a x)`; `q = rope(wq_b qr)`;
    `kv = act_quant(rope(kv_norm(wkv x)))`. Every row of the block attends to the window's `min(128, i + 1)` slots and to
    all n rows of the block, k = v (MQA), with the head's sink. The probabilities are rounded to BF16 for the PV
    product. Then inverse RoPE, `act_quant`, grouped `wo_a` (8 x [1024 x 4096] FP8) and `wo_b`. Positions are
    i + 1 .. i + n, with plain RoPE (theta 10,000, no YaRN: the drafter's compress ratio is 0).
  - `hc_post`, then `hc_mixes(ffn)`, `hc_pre` with the attention's pre, the FFN norm, and the MoE: a BF16 router
    (FP32 products), `sqrt(softplus)`, top 3 of score + bias (ties to the lower id), and weights
    `score / (sum + 1e-20) * 1.5`. The routed experts are FP4: gate and up rows rounded to BF16 and clamped, then
    `weight * silu(g) * u` rounded to BF16, `act_quant`, the down projection, and a BF16 output. The shared expert is FP8.
    The sum runs in rank order with the shared expert added, then rounded to BF16.
  - `hc_post`.

  The last block's `hc_pre` output is the confidence head's input (the features). Its norm is the output head's input.
- **Draft k.** `logits = head8(act_quant(x_k))` (screened, as the CUDA engine's `STBL_DS_SCREEN`, below), where head8 is the CUDA engine's FP8 copy of the BF16 output head
  (32 x 32 tiles, UE8M0, nearest even; `STBL_DS_HEAD8`'s default). Then add `bias = markov_head(embed_markov[token before
  draft k])` (BF16 [129,280 x 256] times the BF16 embedding row in FP32), and take the argmax (ties to the lower id) and
  the top two values (the margin). The confidence is `proj . [features_k, markov_embed_k]` in FP64 on the host.

**The screen** (`STBL_DS_SCREEN`, default on; `STBL_DS_SCREEN_C`, default 0.1). At load the FP8 copy is quantized
again to MXFP4 (per 32 values, UE8M0), and each row's bound `cb` of the difference is computed (Cauchy-Schwarz with the
FP32 roundings). A draft scores every row with the MXFP4 copy (A, half the bytes). Each pick then computes exactly, from
the FP8 copy, the rows whose window `A + B +- c cb |xq|` reaches the second-largest window bottom, and takes their argmax
and top two. This is a window and not a proof, as in the CUDA engine. On the golden runs a pick computes a median of 11
rows (p90 59, max 241), and the drafts are those of the unscreened head in all 45 rounds.

Weights are the checkpoint's own bytes: `mtp.{0,1,2}.*`, `embed.weight`, and `head.weight` (from which the FP8 copy is
made at load; the whole load takes 1.1 s with the shards in the page cache). Everything is **resident**, including the 3 x 128 routed experts in the CUDA cache's slot layout
(the checkpoint's order, which linear's routed kernels read: the codes of w1, w2, w3, then their scales; 18,800,640
bytes a slot). This is the CUDA engine's `STBL_DRAFT_RESIDENT=1`. It does not
use the expert store.

| Resident | Bytes |
|---|---|
| Routed experts (3 x 128 x 18.8 MB) | 7.22 GB |
| Embedding | 0: the block module's table (`block::embed_buffer`); 1.32 GB with `DSPARK_OWN_EMBED=1` or no block (tests) |
| Draft head FP8 copy + scales | 0.66 GB |
| Its MXFP4 screening copy, scales and row bounds | 0.35 GB |
| Dense block weights (3 x: attention 127 MB, shared expert 35 MB, router 1.3 MB, mHC 3.9 MB) | 0.50 GB |
| Markov head + embedding (2 x 66 MB), its bias cache (66 MB) | 0.20 GB |
| main_proj (FP8 [5120 x 15360]) | 0.08 GB |
| **Total** (`resident_bytes`) | **9.01 GB** (10.33 GB with a copy of the embedding) |
| Activations, feature ring, windows (3 x 128 x 512) | about 20 MB |

## The protocol (protocol.h; what the engine runs)

- **Verify.** `stbl_draft_auto` returns nv drafts (0 to 5; up to 7 with `STBL_DRAFT_EXT`'s long block, which the drafter
  supports via `n`). The verify forward is the chain `[token, ids[0 .. nv)]` at positions pos .. pos + nv: one forward of
  nv + 1 <= 8 rows. There is no tree and no leaf: DeepSeek-V4.1's recipe makes no `StblLeaf` (only GLM-5.3 and Qwen4-exp
  do), so `stbl_draft_leaf` is 0 and `stbl_rollback_path` is `stbl_rollback`.
- **Accept** (`run.py`, `serve.py`). `picks[q]` is the main model's token after row q. Greedy, it is the argmax.
  Sampled, it is serve.py's Gumbel-max pick at the absolute position pos + q + 1, whose noise (Philox on (seed, choice) at
  counter (0, position)) depends on the position alone. Then k = the first draft that differs from its pick (nv if
  none), keep = k + 1, the emitted tokens are `picks[0 .. k]`, and `picks[k]` is the next round's token. With sampling,
  this gives exactly the tokens of one-at-a-time sampling: the pick at a position is the same whatever was verified.
  Sampling stays in serve.py on the verify's logits. The drafter itself always drafts greedily.
- **Rollback.** The target keeps the first `keep` rows of the forward (attention undo log, Engram history). The drafter
  calls `rollback(keep)`, which only sets its position: its windows hold positions below the last flush, and rows past
  `keep` are never flushed.
- **The rule** (`run_rule`, which is `core/spec.cu draft()` with a rule; the defaults are `STBL_CONF_MARGIN=1`,
  `STBL_CONF_DYN_VER=1`, no forget, no `STBL_DRAFT_CAL`):
  - Priors: `dc_b = 0.9 dc_b + 0.1 * (blocks' seconds)`; `H = max(dc_hm - dc_m, 0)`.
  - Score: `score(nv, tokens) = (dc_b + (nv ? H + nv dc_m : 0) + a + s (nv + 1)) / tokens`. With `DYN_VER=0`, `draft_s`
    replaces the measured price; with `DYN_VER=2`, the score is `rate * sec - tokens`.
  - P(right): draft k is right with `p_k = sigmoid(0.6607 conf_k - 0.8429 + 0.4208 margin_k)`, minus 0.25 past the
    trained block.
  - Draft 0's head is skipped when even `score(1, 1 + p(conf_0, margin 4.0))` does not beat `score(0, 1)`.
  - Drafts are taken while the score falls (`tokens += prod p`). Step prices `dc_hm` (head + first pick) and `dc_m` (a
    later pick) are moving averages.
  - `round_end` updates `rt_tok` and `rt_sec` and the long block's `ext_next`, as `stbl_rollback` does.
  - Only how many drafts are verified changes; the tokens never change. On the Mac the picks run chained on the GPU (see
    timings), so `dc_m` measures that.
- **State.** `save` / `restore` hold the 3 windows (after a flush) and the rule's 5 doubles: 786,496 bytes.

## The engine's interface (dspark.h)

```
load(Modules&, err)         mtp.* + embed + head via m.ckpt onto m.ctx (DSPARK_SYNTHETIC=<seed>: random weights)
capture(d, step, il, acts, n)   at layers 37..39, on the step's encoder: mean of acts.h's hc copies into the ring
capture_rows(d, step, il, h, off, pos0, n)   the same from any buffer (a layer-wise prefill's last <= 128 positions)
forwarded(d, pos0, n)       after the forward; rollback(d, keep); reset(d)
draft(d, token, pos, n, rule, ids, conf, err)   rule null: stbl_draft (n drafts); else stbl_draft_auto -> nv
round_end(d, verified, kept); stats -> 0, 0 (resident); state_bytes / save / restore
```

`capture` takes the drafter's current position as the forward's first, so it must come between `forwarded` calls in
forward order, which is how `step.mm` calls it. `draft` refuses a `pos` that is not the drafter's.

## Accuracy

1. **Stages** (`test_drafter`, 1 block on synthetic weights at the real shapes, the reference given the GPU's window
   rows). The reference is an FP64 CPU port of the official math (`tests/mac/dspark/ref_dspark.cpp`); "equal" below
   means bit for bit.

   | Stage | 20-slot window | 128-slot window |
   |---|---|---|
   | window rows | equal | 2.4e-4 rel |
   | q_norm, q (RoPE), kv | equal | equal |
   | attention output | 1.5e-4 rel | 3.6e-5 rel |
   | wo_a | 3.0e-4 rel | 1.2e-4 rel |
   | router products | 9.0e-4 rel | 1.7e-4 rel |
   | routed experts, on the GPU's own routing and input | equal | equal |

   The shared expert and the MoE sum are at 0.8 to 1.3e-2. The reason is FP8 act_quant of an input that differs in its
   last bits: an element on the other side of an FP8 boundary moves by 6 to 12 %.
2. **End to end** (3 blocks, synthetic weights). The bar is the reference's own drift when it sums in FP32 in reverse
   order (the plan's quality bar: the implementation against itself under a change of order), times 3. That drift is 7e-2
   to 2.2e-1 on the features; the GPU is at 2e-2 to 1.7e-1. Routing differences are checked to be near ties (the K-th
   and K+1-th keys closer than 4x the measured router error). Drafts are equal up to the first near tie.
3. **Real weights against the official implementation** (`test_golden`; the ref module's golden files
   `~/mk-ref/dsv41-1214`, `inference/model.py` on the CPU, greedy; 3 samples x 15 decode steps; the target streams of
   every position go through the GPU capture):

   | | Result |
   |---|---|
   | Drafts equal | 210 of 225 (93.3 %); whole blocks equal 37 of 45 |
   | First difference | always a near tie: our top-two margin <= 0.32 logit (the head is the FP8 copy, as the CUDA engine's; the official uses the BF16 head) |
   | Routing sets equal | 667 of 675 (98.8 %) |
   | Confidences | within 0.18 |
   | Markov-biased logits | within 3.7e-2 rel L2 |
   | Drafts right against the true continuation | ours 91, the official drafts' 91, over 45 rounds |

4. **Protocol** (`test_protocol`). A stand-in target with a per-position state chained like a KV cache: speculative
   decoding emits exactly the step-by-step tokens, greedy and sampled (position-keyed Gumbel noise), with drafts right 0 /
   50 / 90 / 100 % of the time, all 5 verified or the rule's choice. The same holds with the Metal drafter in the loop.
   The rule's corner cases are covered: a hopeless round runs no head; free verification takes every draft; the long
   block works.
5. **Engine interface** (`test_engine_api`, real weights through core's reader and context). The prompt is captured in
   forwards of 8 with no draft between them, then 6 `draft_auto` rounds with verify / rollback / round_end. A wrong
   position is refused. A draft after `restore` equals the draft after `save`, bit for bit.

## Timings

M5 Max, 40-core GPU, real weights. Other agents' GPU jobs were often running: these are medians, and they may be a few
% high. The products go through the linear module's kernels (`DSPARK_OWN=1`: this module's own, as below in brackets).

| Piece | us |
|---|---|
| A 5-draft `stbl_draft` on the real features (golden), host wall | **5,100** (6,700 before linear and the screen) |
| - flush (1 position) + 3 blocks, one command buffer | 3,000 to 3,300 GPU (3,700) |
| - head (MXFP4 screen) + 5 chained picks, one command buffer | 1,560 GPU (2,600 with the FP8 head, before linear) |
| Draft head without the screen, FP8 662 MB, 5 rows | 1,320 to 1,500 |
| One chained pick (Markov context, 66 MB bias, screen or argmax) | 150 to 190 |
| Per block: attention (127 MB of weights) | 445 (450) |
| Per block: wq_b, wo_b, wo_a (42, 42, 33.5 MB) | 61, 66, 54 (88, 90, 76) |
| Per block: MoE (synthetic routing: 15 distinct experts; real blocks use 5 to 8) | 506 (613) |
| Per block: hc_mixes (two a block) | 15 |
| First draft after load (warmed at load) | 11,000 to 19,000 |

`stbl_draft_auto` with run.py's prior (a = 0.1 s, s = 0.025 s) on synthetic weights takes about 5.5 ms. The head and
picks 0 and 1 go in one command buffer and the rest in a second one only when the rule reaches draft 2.

The CUDA engine on the Spark costs about 22 ms a round (run.py's `draft_avg` prior); the engine's budget here is 8 ms.

## Not done

- A device-side Markov bias cache. The CUDA engine's `STBL_DS_MK_CACHE` keeps the bias of the last 128 context tokens.
  With the picks chained on the GPU the context token is not on the host, so the bias is always computed (66 MB, about
  0.11 ms a pick). The host cache remains for `markov_bias()` only.
- `STBL_DRAFT_CAL`, `STBL_DRAFT_FORGET` and `STBL_CONF_FORCE` / `STBL_CONF_LOG` (off by default for DeepSeek-V4.1),
  `STBL_DS_NOWAIT`, and the diagnostics `stbl_draft_alt`, `STBL_DRAFT_TOPK` and `STBL_DSGUESS`.
- Attention rounding differs slightly from the official kernel. That kernel takes keys in chunks of 64 with an online
  softmax, so its BF16-rounded probabilities are relative to the running max; ours are relative to the global max. Its
  window plus block is at most 136 keys. This is a last-bit difference.
- Routed experts through the expert store (groups 40 to 42) instead of resident. They are resident by design (the
  brief): 7.2 GB, and no SSD misses in the draft.

## Requests to other modules

- **engine**:
  - `capture` must see `acts.h` as the layer's **input** stream. In `step.mm` it follows `block::attn_in`, which only
    writes `xn`, so that is right as written.
  - Call `forwarded` for every forward, including plain steps and prefill chunks of 8; the feature ring keeps them, and
    no extra flush is needed.
  - For `STBL_DRAFT_EXT`, pass n = 7 to `draft` when the last round kept its whole block (`RoundEnd::ext_next` logic in
    protocol.h).
  - The drafter's resident bytes (9.01 GB with block's embedding) go into the cache sizing. `resident_bytes` reports them.
- **block**: done. `embed_buffer` is used by `dspark::load` (block loads first).
- **prefill**: at layers 37 to 39 of a layer-wise prefill, call `dspark::capture_rows` with the input streams of the
  pass's last <= 128 positions, then `dspark::forwarded(pos0, n)`.
- **linear**: done. `gemv`, `gemv_grouped` (wo_a), `shared_gate_up`, `routed_encode` (resident slots, all hits), and
  the FP4 `gemv` of the screen. The draft head's FP8 shape (129,280 x 5,120, 5 rows) runs at about 450 to 500 GB/s against
  690 for wq_b. A configuration tuned for it would save about 0.3 ms a draft without the screen; with the screen, the
  same holds for the FP4 copy's shape. `prepare()` does not build the FP4 head shape.
- **ref**: the golden files made the real-weight test possible. A note for other users: `run.npz`'s `streams` are each
  layer's *output*, so the input of layer l is entry l - 1. More spec calls with their stages (only the first two decode
  steps' are recorded) would let the test compare every stage of every block on real data.
