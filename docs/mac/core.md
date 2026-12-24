# core: the Metal context, the safetensors reader, the format decoders

Module `core` of the Mac port (`docs/mac/PLAN.md`). Owns `stbl/mac/core/`, `tests/mac/core/` and this file.
A shared copy of the public files is in `~/src/external/mac-dsv41-shared/core/`, with a README.

`make -C stbl/mac/core test` builds `build/libstblmaccore.a`, `build/inspect` and the four tests and runs them.

## What it does

| File | What |
|---|---|
| `mac_ctx.h`, `mac_ctx.mm` | The Metal context (Objective-C++, ARC). It holds the device, a main queue and an aux queue. It compiles `.metal` sources at load: this Mac has no offline `metal` toolchain (`xcrun metal` says the Metal Toolchain is not installed), so it uses the runtime compiler. `#include "x.h"` is inlined by `core` from the source's own dir, then `CtxOptions::include_dirs` (`ctx_default()` puts `stbl/mac/core` there), then the extra dirs. Each file is inlined once, with `#line` kept. `<...>` includes are left to the compiler. You can pass preprocessor macros. Libraries are cached by (path, macros). Pipelines are cached by (library, function, function constants). Buffers use shared storage: `ctx_alloc`, `ctx_upload`, and `ctx_wrap` (no copy of page-aligned host memory, including a whole `mmap`'ed shard). A step is one command buffer: `step_begin` → `step_encoder` (one compute encoder, serial or concurrent, kept open across modules) / `step_cmdbuf` (ends the encoder so a module can add its own blit pass) → `step_commit` / `step_wait` / `step_run`. `step_gpu_ms` reads GPUEndTime − GPUStartTime. Helpers: `dispatch_1d`, `dispatch_groups`, `set_buffers`, `set_value`. Every Metal object is handed out as is (`id<MTLDevice>`, `id<MTLBuffer>`, `id<MTLComputeCommandEncoder>`). |
| `safetensors.h`, `safetensors.cpp` | Plain C++. `st::Model::open(dir)` reads `model.safetensors.index.json` when it exists, and otherwise scans `*.safetensors`. dtype, shape and the absolute byte range come from each shard's own header. Lookups: `find` / `need(name)` → `Tensor{dtype, shape, shard, offset, nbytes}`. Reads: `read` (pread loop, partial ranges), `pread_range`, `fd(shard)` for your own pread, `map_shard` / `map_tensor` (read-only mmap). Completeness: `8 + header_len + max(data_offsets end) == file size`, with `refresh()` to recheck. `OpenOptions::extra_files` parses more files, such as partial downloads. A small JSON parser is built in. |
| `formats.metal.h` | Kernel helpers in namespace `stbl_fmt`. Decodes: `fp8_e4m3_to_float`, `fp8_e4m3_to_half_fast` (2 ALU ops, exact for all but the NaN codes), `fp8x4_e4m3_to_float4`, `ue8m0_to_float` (the CUDA engine's convention), `ue8m0_to_float_exact`, `fp4_e2m1_to_float/half` (by bits, no table), `fp4x2_to_float2/half2` (byte → (low nibble, high nibble)), `fp4x8_to_float/half` (uint → 8 values, nibble j = element j), `fp4x4_to_half4` (vectorised), `kFp4Table`, `bf16_to_float`, `bf16x2_to_float2`. Encodes: `float_to_fp8_e4m3` (RNE, saturating to ±448 like CUDA `__nv_fp8_e4m3` satfinite, NaN → 0x7F) and `float_to_bf16` (RNE). |
| `inspect.cpp` | `build/inspect <dir> [--shards] [--names] [--scales] [--extra files]`. Prints every tensor class (layer and expert indices folded) with dtype, shape, count and bytes, and sums by category. `--scales` prints the range of UE8M0 codes per category, the FP4 nibble histogram of one expert, and the FP8 NaN-code count of one dense weight. |

## Tests (all pass on this Mac, M5 Max, macOS 27)

```
formats: e4m3 256 codes (+254 fast-half), ue8m0 256 x2 variants, fp4 16 codes + 256 bytes + 4096 packed words, bf16 65536 + 32768 pairs, encodes 4194304 floats: ok
ctx: device Apple M5 Max; empty step 0.023 ms wall; 100 tiny dispatches 0.340 ms GPU, 0.466 ms wall; copy 1 GiB 538 GB/s (read+write)
ctx: ok
safetensors synthetic: ok
safetensors real: 48 shards (48 complete), index yes, 96085 tensors, 8 class checks, 64 pread==mmap: ok
real: layers.3.attn.wkv.weight FP8 x 32x32 UE8M0, 2621440 values: ok
real: layers.3.ffn.experts.7.w1.weight FP4 x 1x32 UE8M0, 11796480 values, GPU 0.183 ms: ok
real: layers.3.ffn.experts.7.w2.weight FP4 x 1x32 UE8M0, 11796480 values, GPU 0.193 ms: ok
real: layers.3.ffn.experts.7.w3.weight FP4 x 1x32 UE8M0, 11796480 values, GPU 0.182 ms: ok
real: wrapped 7.42 GB shard mmap as one MTLBuffer in 0.28 ms (maxBufferLength 86.6 GB): ok
```

- `test_formats`: the GPU decoders are compared bit for bit with CPU decoders written from the format definitions (not
  from the kernel code). The comparison covers all 256 E4M3 codes, all 256 UE8M0 codes, the 16 E2M1 codes, the 256
  bytes as nibble pairs, 4,096 packed words through every packed path, and all 65,536 BF16 values. The encodes are
  checked on every E4M3 boundary, midpoint and neighbour against an exhaustive nearest-code search, then on 4 M random
  floats by a nearest-with-ties-to-even property. Tolerance is zero (bit-exact). Four mutants are each caught: a
  swapped nibble order, round-half-up instead of RNE, a wrong half scale, and a wrong UE8M0 zero.
- `test_ctx`: checks nested include inlining (each file once), macros, function constants, cache identity, a
  blit pass between compute passes in one step, `ctx_wrap`, and that compile, missing-function and missing-include
  errors are reported.
- `test_safetensors`: runs on synthetic shards: with and without an index, an incomplete shard, a header that has not
  fully arrived, partial and out-of-range reads, pread against mmap. It then runs on the real checkpoint: the
  completeness rule for every shard, dtypes and shapes of 8 classes, and pread == mmap on 64 sampled tensors.
- `test_real`: wraps the whole 7.42 GB shard 6 mmap as one `MTLBuffer`. The GPU dequantizes `layers.3.attn.wkv`
  (FP8 with 32x32 scales) and the w1/w2/w3 of expert 7 (FP4 with 1x32 scales) in place, and the result is compared bit
  for bit with a CPU decode of pread bytes.

## Measured (M5 Max 40-core GPU; other modules' jobs may have been running)

- Empty step (begin, encoder, commit, wait): 0.02 to 0.06 ms of host time.
- **Dispatch cost: 100 tiny dispatches in one serial encoder take 0.34 ms of GPU time, about 3.4 µs each.** At
  22 tok/s the step budget is 45 ms. Every 300 dispatches cost about 1 ms of GPU time even when they do nothing, so
  the engine should fuse.
- GPU copy kernel: 538 to 548 GB/s (read + write, 1 GiB, float4).
- `newBufferWithBytesNoCopy` over a 7.42 GB file mmap: 0.28 ms. `maxBufferLength` is 86.6 GB.
- Dequantizing one expert matrix (11.8 M values, byte-per-thread kernel, data in page cache): 0.18 ms.
- `inspect --scales` reads every scale tensor of the checkpoint (about 23 GB) in about 40 s.

## The checkpoint's formats (from the real shard headers, all 48; revision 1589ebaa)

510.29 GB, 96,085 tensors, 48 shards. Shard 1 holds vision patch_embed and the aligner. Shard 2 holds `embed`.
Shards 3 to 42 hold layers 0 to 39, one layer per shard with all of that layer's experts in it. Shard 43 holds `head`
and `norm`. Shards 44 to 46 hold `mtp.0` to `mtp.2`, the DSpark drafter. Shards 47 and 48 hold the Engram tables of
layers 1 and 14.

**Formats.**

- **FP8 E4M3** (`F8_E4M3`, e4m3fn) is used for every dense projection matrix: attention wq_a, wq_b, wkv, wo_a and wo_b;
  the shared expert; indexer wq_b; engram wkv; and dspark main_proj. Its scale is `<name>.scale` in `F8_E8M0`, one
  per **32x32 block**, shape `[rows/32][cols/32]`. The value is `e4m3(w[r][c]) * 2^(s[r/32][c/32] - 127)`. In
  `layers.0.attn.wkv` no NaN code (0x7F/0xFF) occurs, and the largest magnitude code is 0x7E (448).
- **FP4 E2M1** is used for the routed experts (main 384 per layer and dspark 128 per mtp layer). It is stored as
  safetensors **`I8`** `[rows][cols/2]`, two codes per byte. **Byte i holds element 2i in its low nibble and element
  2i+1 in its high nibble.** This is checked three ways: the official `inference/convert.py` (`low = x & 0x0F`,
  stacked first), the CUDA engine (`stbl/ops/convert.cu`, `experts.cu:61`, `draft_screen.cu`), and `test_real`. The
  scale is `F8_E8M0` with one per **1x32 block along the input dim**, shape `[rows][cols/32]`. The value table is
  `{0, .5, 1, 1.5, 2, 3, 4, 6}`, with the sign in bit 3. Code 8 (−0) is about as common as code 0 in real experts.
  The official table maps it to +0 and the CUDA engine and `core` map it to −0. A product is zero either way.
- **UE8M0** (`F8_E8M0`) scales: over all 48 shards, codes run 108 to 127 (2^−19 to 2^0). No 0 or 255 code
  occurs, so the engine's `s << 23` decode is exact here.

| Category | Range of codes |
|---|---|
| dense attention | 113 to 118 |
| indexer | 114 to 120 |
| shared expert | 114 to 121 |
| routed w1 | 116 to 125 |
| routed w2 | 117 to 127 |
| routed w3 | 118 to 126 |
| dspark dense | 115 to 121 |
| dspark experts | 111 to 127 |
| engram (tables and wkv) | 108 to 123 |

- **BF16** is used for the norms, `embed`, `head`, the router `ffn.gate.weight`, the compressor, indexer wk and
  weights_proj, engram q_weight and k_weight, the dspark markov_head and confidence_head, and all of vision.
- **F32** is used for mHC (`hc_*`), `attn.attn_sink`, and the router's `gate.bias` and `gate.bias_vl`.

**Per layer** (`layers.L.`, L = 0..39; also under `mtp.M.` for M = 0..2):

| Tensor | dtype | shape | scale shape |
|---|---|---|---|
| `attn_norm.weight`, `ffn_norm.weight` | BF16 | [5120] | |
| `attn.wq_a.weight` | F8_E4M3 | [1280, 5120] | [40, 160] |
| `attn.q_norm.weight` | BF16 | [1280] | |
| `attn.wq_b.weight` | F8_E4M3 | [32768, 1280] | [1024, 40] |
| `attn.wkv.weight` | F8_E4M3 | [512, 5120] | [16, 160] |
| `attn.kv_norm.weight` | BF16 | [512] | |
| `attn.wo_a.weight` (8 groups x 1024 rows; input 4096) | F8_E4M3 | [8192, 4096] | [256, 128] |
| `attn.wo_b.weight` | F8_E4M3 | [5120, 8192] | [160, 256] |
| `attn.attn_sink` | F32 | [64] | |
| `hc_attn_fn`, `hc_ffn_fn` | F32 | [24, 20480] | |
| `hc_attn_base`, `hc_ffn_base` | F32 | [24] | |
| `hc_attn_scale`, `hc_ffn_scale` | F32 | [3] | |
| `ffn.gate.weight` (router) | BF16 | [384, 5120] (mtp: [128, 5120]) | |
| `ffn.gate.bias`, `ffn.gate.bias_vl` | F32 | [384] (mtp: [128]) | |
| `ffn.shared_experts.w1/w3.weight` | F8_E4M3 | [2304, 5120] | [72, 160] |
| `ffn.shared_experts.w2.weight` | F8_E4M3 | [5120, 2304] | [160, 72] |
| `ffn.experts.E.w1/w3.weight` (gate/up) | I8 = FP4 x2 | [2304, 2560] (5120 in) | [2304, 160] |
| `ffn.experts.E.w2.weight` (down) | I8 = FP4 x2 | [5120, 1152] (2304 in) | [5120, 72] |

**Only on some layers:**

| Layers | Tensors |
|---|---|
| 2, 8, 14, 20 (= `kv_source_layer_ids`) | `attn.compressor.wkv.weight` BF16 [512, 5120]; `attn.compressor.norm.weight` BF16 [512]; `attn.indexer.wk.weight` BF16 [128, 512]; `attn.indexer.k_norm.weight` BF16 [128] |
| 2, 8, 14 only | `attn.compressor.wgate.weight` BF16 [512, 5120] |
| 2, 8, 14, 20, 24, 28, 32, 36 (= `index_source_layer_ids`) | `attn.indexer.wq_b.weight` F8_E4M3 [4096, 1280] (scale [128, 40]); `attn.indexer.weights_proj.weight` BF16 [32, 5120] |
| 1, 14 (Engram) | `engram.embed.weight` F8_E4M3 [384,006,168 / 384,016,682, 256] (one row = 256 bytes); `engram.embed.scale` F8_E8M0 [rows, 8] (1x32 blocks per row, a separate region at the end of the shard); `engram.wkv.weight` F8_E4M3 [25600, 6144] (scale [800, 192]); `engram.q_weight` and `engram.k_weight` BF16 [4, 5120] |

**Top level:**

| Tensor | dtype | shape |
|---|---|---|
| `embed.weight` | BF16 | [129280, 5120] |
| `head.weight` | BF16 | [129280, 5120] |
| `norm.weight` | BF16 | [5120] |
| `image_start`, `image_end`, `image_newline` | BF16 | [5120] |
| `aligner.w1` | | [5120, 9216] + bias |
| `aligner.w2` | | [5120, 5120] + bias |
| `vision.*` | BF16 | |

There is no `hc_head` tensor.

**DSpark** (`mtp.0` to `mtp.2`): each has a full layer of the table above, with 128 experts (FP4) and a router of 128.
Some tensors exist on only one of them:

| mtp | Tensor | dtype | shape | scale shape |
|---|---|---|---|---|
| `mtp.0` | `main_norm.weight` | BF16 | [5120] | |
| `mtp.0` | `main_proj.weight` | F8_E4M3 | [5120, 15360] | [160, 480] |
| `mtp.2` | `norm.weight` | BF16 | [5120] | |
| `mtp.2` | `markov_head.embed.weight` | BF16 | [129280, 256] | |
| `mtp.2` | `markov_head.head.weight` | BF16 | [129280, 256] | |
| `mtp.2` | `confidence_head.proj.weight` | BF16 | [1, 5376] | |

**Bytes.**

| Part | Size |
|---|---|
| Routed experts (main) | 288.78 GB = 15,360 x 18,800,640 B |
| Engram tables (weights and scales) | 202.76 GB |
| Everything else | 18.75 GB |

"Everything else" breaks down as:

| Part | Size |
|---|---|
| dense attention | 5.07 GB |
| shared experts | 1.42 GB |
| embed | 1.32 GB |
| head | 1.32 GB |
| dspark dense | 0.71 GB |
| dspark experts | 7.22 GB |
| vision | 0.97 GB |
| engram wkv, q, k | 0.31 GB |
| mHC | 0.16 GB |
| router | 0.16 GB |
| compressor and indexer | 0.08 GB |

**Byte layout of one routed expert, for `experts`.**

- For all 15,744 experts (main and dspark), `w1.weight`, `w2.weight` and `w3.weight` are **contiguous in that order**
  (w1 then w2 then w3): 17,694,720 bytes at `w1.weight.offset`.
- Their three scales are also contiguous in the order w1, w2, w3: 1,105,920 bytes at `w1.scale.offset`, in a separate
  region of the same shard.
- So one expert is two preads.
- Experts are stored in lexicographic name order (0, 1, 10, 100, ...), not numeric order.
- Tensor offsets are only **8-byte aligned**, not 16, and the offset mod 16384 varies. A kernel that reads the
  mmap'ed shard in place must use loads of 8 bytes or fewer, or pread the data into aligned slots.

## Not done

- No offline `.metallib`: the Metal Toolchain is not installed (`xcodebuild -downloadComponent MetalToolchain` would
  add it). The runtime compile of each library takes tens of ms and happens once per process. The library cache does
  not watch file mtimes.
- No `MTLResidencySet` or heap helpers. `buf_reach` / `use_reach` make the buffers a kernel reaches through another
  buffer's pointer resident for an encoder (`useResource`): the expert pool's other slot buffers (docs/mac/experts.md).
- No GPU-side timestamp counters inside a command buffer: timing is per step (command buffer). For finer timing, split
  the work into several steps in a test.

## Requests to other modules

- **experts**: read an expert as two preads, from `need(".../experts.E.w1.weight").offset` (17,694,720 B) and
  `need(".../experts.E.w1.scale").offset` (1,105,920 B). Use `Model::fd(shard)`. Shard files are complete, so a
  completeness check at load (`Shard::complete`) is enough.
- **linear / prefill**: decode with `formats.metal.h`. `fp8_e4m3_to_half_fast` and `fp4x4_to_half4` are the cheap
  paths and are exact for every non-NaN code. Activation FP8 quantization should use `float_to_fp8_e4m3` to match the
  CUDA engine's satfinite RNE.
- **engine / block / attn**: weights that stay resident can be read in place. Wrap a shard mmap with `ctx_wrap(map,
  file_size)` (no copy) and pass the tensor's byte offset to the kernel. Watch the 8-byte alignment. Or `ctx_alloc`
  and `read` into it. Keep the 3.4 µs per-dispatch cost in mind: fuse small ops.
- **engram**: one row is 256 FP8 bytes plus 8 UE8M0 bytes, in two separate regions of the shard. The scales of both
  tables are 6.1 GB, small enough to keep resident so that each lookup becomes one 256-byte pread.
- Everyone: report anything that `core`'s API makes awkward under "Requests to other modules" in your notes, and I
  will extend it. Resident bytes of `core` itself: none beyond what callers allocate.
