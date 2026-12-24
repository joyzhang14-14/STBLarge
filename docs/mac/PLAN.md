# DeepSeek-V4.1-Flash-1214 on Apple silicon (Metal): the plan every module works from

## Goal

`stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214` and `stblarge serve ...` on a 128 GB Apple M5 Max (40-core GPU,
macOS 27, Xcode 26 installed), with:

- **Quality: the same as the CUDA engine.** Every weight keeps the exact bits of the released checkpoint (FP8 E4M3 with
  32x32 UE8M0 block scales; routed experts FP4 E2M1 with their scales; BF16 where the checkpoint has BF16). No
  requantization, no pruning, no skipped computation. Accumulate in FP32. The output is compared with the official
  implementation position by position, as `CONTRIBUTING.md` describes (`ref/run_ref.py`, `scripts/compare.py`): the
  engine may differ from the official implementation by no more than the official implementation differs from itself
  when only the order or chunking of its computation changes (technical report, Appendix A).
- **Speed: at least the single DGX Spark's**, measured the same way (`scripts/bench_suite.py`, its 13 samples, single
  stream, cold start): **22.2 tok/s decode on average** (15.5 to 31.0 per sample) and **277 tok/s prefill**.

The Mac has about twice the Spark's memory bandwidth (M5 Max about 550 GB/s against 273) and the same 128 GB, so the
target is reachable if the expert stream from the SSD keeps up.

## Where things are

- The CUDA engine is the specification of *what* to compute and of *how the I/O is scheduled*:
  `stbl/models/deepseek_v41/` (the model: `recipe.cu` the layer sequence, `attn_dsa.cu` attention, `ffn_front.cu`
  and `experts.cu` the MoE, `engram.cu`, `dspark.cu`, `load.cu`, `state.h`, `kernels_*.cu`, `prefill_*.cu`) on top of
  `stbl/core/` (expert store and cache, prefetch and guessing, drafting, rollback, sessions) and `stbl/ops/`.
  `stbl/stbl.h` is the C interface the Python front end (`stbl/run.py`, `stbl/serve.py`, `stbl/cli.py`,
  `scripts/bench_suite.py`) calls through ctypes. Read `docs/STBLarge-technical-report.pdf` for the techniques.
- The official implementation (DeepSeek's own Python) is the reference for the math: `ref/` drives it.
- `stbl/metal/`, `stbl/models/qwen4_moe/metal/`, `metal/` and `docs/metal/` are an earlier, unfinished Metal port for
  Qwen4-35B-A3B (Yide-Milo-Li). Reuse what fits: the Metal dispatcher, the SSD expert cache with its reader threads
  and slots in one `MTLBuffer` (`docs/metal/expert-cache.md`, `phase3-handoff.md`), and its measurements of this kind
  of hardware. Do not copy its process overhead (JSON session reports): tests and notes are enough.
- The weights: `~/models/DeepSeek-V4.1-Flash-1214` (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`, 48
  safetensors shards, 510 GB). **Read-only.** The download may still be in progress: use the shards that are
  complete (a shard is complete when its safetensors header's last offset + header length + 8 equals the file size),
  and test on synthetic data shaped like the model until the shards you need arrive.

## The model (text_config, the parts that matter)

hidden 5,120; 40 layers; vocab 129,280; attention: 64 heads, 1 KV head, head_dim 512 (64 of it RoPE), q_lora_rank
1,280, o_lora_rank 1,024 in 8 groups, sliding window 128, compress_ratios per layer (0 / 2 / 1), compressed-KV RoPE
theta 160,000, YaRN (factor 16 from 65,536), kv_source_layer_ids [2, 8, 14, 20] (KV shared by later layers),
an indexer (32 heads of 128, top 512) on index_source_layer_ids, candidate blocks (layer 20, top 2,048 blocks of 8);
mHC hyper-connections (hc_mult 4, 20 Sinkhorn iterations); MoE: 384 routed experts, top 6, intermediate 2,304,
sqrtsoftplus scoring, noaux_tc, routed_scaling_factor 1.5, swiglu_limit 10, one shared expert; Engram on layers 1 and
14 (n-gram hashed embedding tables of about 384 M rows each, 8 heads of 256); DSpark drafter: 3 next-token layers on
target layers 37 to 39, block 5, Markov rank 256, 128 experts top 3. Exact definitions: the checkpoint's `config.json`
and the CUDA engine.

## Layout and ownership

The Mac engine is `stbl/mac/`, one directory per module. **Each module owns only its directory**, its tests under
`tests/mac/<module>/` and its notes `docs/mac/<module>.md`. Nothing outside these is edited by a module, except where
its row below says so. A change another module needs is written in your notes under "Requests to other modules".

| Module | Owns | Does |
|---|---|---|
| `core` | `stbl/mac/core/` | The Metal context every module uses: device, queues, library loading (`.metal` sources compiled at load or a built `.metallib`), buffer allocation, one command buffer per step with encoders handed to modules, timing. The safetensors reader (mmap and pread, tensor lookup by name, dtype, shape, byte range). FP8 / FP4 / BF16 decode helpers shared by kernels (`stbl/mac/core/formats.metal.h`). |
| `linear` | `stbl/mac/linear/` | The dense linear kernels on the checkpoint's formats: FP8 E4M3 with 32x32 UE8M0 scales, BF16, at 1 row (decode) and 2 to 16 rows (verify), fused where the CUDA engine fuses. The routed-expert kernels on FP4 E2M1 with their scales (gate/up with SwiGLU and the 10.0 limit, down), reading expert slots from the cache's buffer. |
| `experts` | `stbl/mac/experts/` | The SSD expert stream: which bytes of which shard make one routed expert, reader threads with `pread` into slots of one `MTLBuffer`, the cache (pinning, eviction, prefetch and guesses as `core/expert_store.cu`, `guess_front.cu` and the technical report do it), and a measurement of this Mac's SSD (sequential and random reads at expert size, with several threads). |
| `attn` | `stbl/mac/attn/` | The attention of every layer as `attn_dsa.cu` and `kernels_dsa.cu` compute it: q/kv low-rank paths, RoPE with YaRN, compressed KV (ratios 0/1/2), sliding window, KV sharing from source layers, the indexer and its top-512, candidate blocks, the output's grouped low-rank projection; the KV cache and its rollback. |
| `block` | `stbl/mac/block/` | Everything of a layer outside attention, MoE experts and Engram: mHC (hyper-connections with Sinkhorn), RMSNorm (eps 1e-20), the router (sqrtsoftplus, noaux_tc grouping, top 6, scaling 1.5), the shared expert, the combine of routed outputs, the residual, the embedding and the output head (vocab 129,280) with its argmax / top-k. |
| `engram` | `stbl/mac/engram/` | Engram on layers 1 and 14 as `engram.cu` and `kernels_engram.cu` do it: the n-gram hashing, the lookups in the SSD-resident tables (pread of the rows a token needs, with a cache), and its gating into the hidden state. |
| `dspark` | `stbl/mac/dspark/` | The DSpark drafter (`dspark.cu`, `dspark_load.cu`, `core/drafter.h`, `core/draft_*.{h,cu}`): its layers, Markov head, its own experts, the draft tree or chain, and the verify / accept / rollback protocol the engine runs. |
| `prefill` | `stbl/mac/prefill/` | The prompt path (`prefill_dense.cu`, `prefill_index.cu`, `kernels_prefill.cu`, `stbl/prefill*.cu`): batched GEMM kernels on the stored formats (simdgroup matrix), chunking, experts grouped by expert across the chunk's tokens. Target 277 tok/s or better. |
| `engine` | `stbl/mac/engine/`, `stbl/mac/Makefile`, and on the Python side only what must change for darwin (`stbl/cli.py`, `stbl/doctor.py`, library name `libstbl.dylib`, CUDA-only checks) | One decode step and the speculative step as `recipe.cu` and `core/engine_*.cu` sequence them, built from the other modules' functions; the C interface of `stbl/stbl.h` that `run.py`, `serve.py` and `bench_suite.py` call for this model (list exactly which functions they call and implement those); state save/load and rollback; `stblarge run` and `serve` working on the Mac. |
| `ref` | `ref/mac/`, `tests/mac/ref/` | The reference on this Mac: the official implementation run on the CPU with the weights memory-mapped (slow is fine), producing per-position logits and per-layer activations for short prompts; golden files other modules test against (`~/mk-ref/dsv41-1214/`); `compare.py` and the chunking self-comparison; `bench_suite.py` running against the Mac engine. |

## Interfaces

Each module exposes a C++ header `stbl/mac/<module>/<module>.h` with plain functions and structs, no Python. A
module's kernels encode into a `MTLComputeCommandEncoder` it is handed (or a command buffer, when it needs its own
passes); it does not commit or wait unless its header says so. Buffers are `MTLBuffer` (shared storage on this unified
memory). Activations are FP32 unless a module documents otherwise; weights stay in their stored formats.

The `core` module publishes its header first (within your first hour): others may start against a stand-in and switch.

## Tests and the bar for "done"

- Every kernel has a test against a CPU reference in FP64 or FP32 on synthetic data with the model's shapes, and,
  once the weights are there, on real tensors. State the tolerance and why.
- A module is done when its tests pass on this Mac (`make -C stbl/mac/<module> test`), its notes say what it does,
  what it measured (time per call at the model's shapes), what is not done, and its requests to other modules.
- Commit on your branch, small commits with clear messages, ending with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push.
- One job at a time on the GPU for timings: correctness tests may run together; report timings as measured with a
  note if other jobs were running.

## Memory

128 GB unified, about 115 GB usable by the GPU. Everything but the routed experts and the Engram tables should be
resident; the routed experts (FP4, about 18 MB each, 15,360 of them, about 280 GB) stream from the SSD into a cache
that takes what is left. The `experts` and `engine` modules size it; others report their resident bytes in their notes.
