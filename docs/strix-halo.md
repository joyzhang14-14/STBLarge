# STBLarge on AMD Strix Halo (ROCm HIP)

STBLarge builds for AMD Strix Halo (Radeon 8060S, `gfx1151`, RDNA 3.5) beside the DGX Spark CUDA build. The CUDA build is the default and is unchanged. This page lists what the HIP build runs, what it refuses, and what each refusal costs. Hardware validation on a real Strix Halo machine is tracked in issue #10 of this repository. Until that run lands, read every status below as code-complete and not yet measured on hardware.

## Machine facts that shape the port

- One unified memory pool serves RAM and GPU. The expert cache is sized from `MemAvailable` as on DGX Spark, and the engine's own headroom rules apply unchanged. There is no separate device memory to account for, and no host/device band mapping worth doing: direct slots, the memory guard's band mapping, and the prefill devtmp path stay off on HIP.
- The GPU runs wave32. The kernels hardcode 32-lane warps, so they match. The load asserts warp size 32 and stops on any other value instead of miscomputing quietly.
- gfx1151 has no block-scaled FP4/FP8 tensor MMA, no `cp.async`, and no programmatic dependent launch. Units that need them do not compile for HIP. Their entry points are stubbed in `stbl/core/hip_stubs.cpp`: mode probes return the off value their headers document, work entries throw naming the missing instruction, and pure helpers (buffer sizes, log strings, no-image vision answers) keep their exact behavior.
- HIP graph capture on gfx1151 replays stale device pointers into large graphs. CUDA graphs stay off on HIP whatever `STBL_GRAPH` says. Plain launches serialize on the stream.

## Build

Install ROCm for your distribution, then:

```bash
make -C stbl GPU_BACKEND=hip
```

Detection: `nvcc` on PATH or in `CUDA_HOME/bin` selects CUDA (a machine with both toolkits builds CUDA, exactly as before). `hipcc` on PATH or in `$(ROCM_HOME)/bin` selects HIP. The HIP arch comes from `rocminfo`, then `$(ROCM_HOME)/bin/rocminfo`, then `$(ROCM_HOME)/bin/rocm_agent_enumerator`; pass `HIP_ARCH=gfx1151` to override, as the Docker build does. Missing `hipcc` or missing agent stops `make` with a message naming what is missing. `make clean` works with no GPU toolchain at all. Switching `GPU_BACKEND` rebuilds the library and the shared GPU objects: `build/backend` records the backend and moves whenever the value changes.

Force either backend explicitly with `GPU_BACKEND=cuda` or `GPU_BACKEND=hip`. An `NVCC` taken from the environment must belong to the selected backend: the other backend's exact compiler name (`nvcc` under HIP, `hipcc` under CUDA) stops the build instead of compiling with the wrong flags. Wrapper names such as `ccache` pass.

## Per-model status

Decode means single-token steps. Prefill means prompt processing (see the cost note under Known costs).

| Model | Decode | Prefill | Notes |
|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 (default) | Portable kernels | Exact GEMV path (layerwise off by default) | The port's primary target. Vision tower gated: no cuBLAS encoder in the HIP build, text-only. |
| Hy4-flash | Portable kernels (validation pending) | Exact GEMV path (validation pending) | Xbatch prefill probes return off; the GEMV path runs. Hardware validation pending. Not listed as running on HIP until its token check passes. |
| GLM-5.3-Flash | Gated at load | Gated at load | FP8B linears and FP8 experts stop the load; FP8 attention quantization would throw at forward time as defense in depth behind those gates. All three need PTX FP8 kernels. A BF16 GLM checkpoint is unsupported on either backend (`glm_config` requires an FP8 quantization config). |
| Qwen3.8-Flash-Next (BF16) | Gated at load | Gated at load | Decode attention (qk post, KV write, index, QSA) runs PTX BF16 tensor kernels with no software replacement yet. |
| Qwen3.8-Flash-Next-NVFP4 (local-inference-lab and huginnfork Abliterated repos) | Gated at load | Gated at load | NVFP4 experts and MXFP8 dense projections need block-scaled MMA. Same attention gate as above. |
| Qwen4-35B-A3B | Gated at load | Gated at load | Runs the Qwen4Exp recipe, so both gates apply. |
| Inkling 2 | Gated at load | Gated at load | PTX attention, dense, and vision kernels plus arch-a block-scaled FP4/FP8 MMA units need tensor instructions gfx1151 does not have. |
| Mistral Large 5 | Gated at load | Gated at load | Tensor-core prefill (`kernels_ml5_xtc`) and vision kernels are PTX with no gfx1151 form. |

Gated means the load stops with a message naming the missing kernels. It never falls back to other weights or other math in silence.

## Kernel status

Portable (compiled by `hipcc` through `stbl/hip_compat.h`): the GEMV decode kernels and everything they call. Launch goes through plain stream launches. `pdl_wait()` and `pdl_prefetch()` are no-ops. FP8 pair decode in `gemv_n.cu` reads E4M3 bytes directly instead of the fp8x2 cvt intrinsic, same values and order.

Excluded and stubbed: the layer-wise prefill tree, xsum, and FP8 GEMM prefill paths, plus the prefill bench probes and the PF_FAST=4 tensor prefill units (`pf_tc`, DeepSeek `kernels_pftcx`); GLM kc10/p7c and FP8B linears; Hy4 xbatch; Qwen NVFP4/MXFP8 experts and pipes, QSA attention, BF16/Q4 pipes, and vision; both vision towers; Inkling 2's attn, dense, and vision kernels and its arch-a FP4/FP8 MMA units; Mistral Large 5's xtc prefill and vision kernels. Two excluded-kernel replacements do run on HIP because their kernels are plain scalar code with no PTX: `stbl_pf_strided` (copied from `prefill_tree.cu`, bit-identical) and `stbl_kc14_make_tables` (the portable `gdec_build_gt` loop).

Follow-up software kernels, specified in issue #8: NVFP4 routed experts, MXFP8 dense projections, and QSA attention. Each needs hardware verification against CUDA output before it can ungate its model. `stbl/test_qwen_cpu_oracle.py` defines their exact-arithmetic math in stdlib-only Python (run by CI), so a software kernel can be checked against it on hardware.

## Known numeric differences from CUDA

- FP8 activation scales use IEEE division (`__fdiv_rn`) instead of `div.full.f32`. The scale can differ in the last ulp, which can flip an activation code at a rounding boundary. The same applies to the router softmax helpers (`exp2f` and `__frcp_rn` in place of the PTX approximations). Tokens can therefore differ from a DGX Spark run. The validation run (#10) compares against the official implementation and its own self-comparison to size this.
- The software E4M3 codec (used when `<hip/hip_fp8.h>` is absent; a lone 6.x `<hip/hip_fp8.hpp>` is not trusted for the native typedefs) is exact: decode is exact for every code including -0.0, encode rounds to nearest even and saturates at 448. `stbl/test_e4m3_codec.cpp` proves it against an independent oracle (200k cases). When the HIP FP8 header exists, the native type is used instead.
- Prefill on HIP runs the exact GEMV arithmetic (forwards of at most 8 positions) with default settings, so prefill and decode agree with each other by construction. The tensor prefill paths that normally run are the excluded ones. Forcing `STBL_PREFILL_LAYERWISE=1` instead throws from the prefill-tree stub at prefill time; graphs by contrast are forced off regardless of `STBL_GRAPH`.

## Known costs

- Prefill is slower than the tensor path by design on HIP with default settings: prompts run as forwards of 8 positions. Not yet measured on hardware. The validation run records prefill and decode tokens/s here.
- No CUDA graphs, no direct slots, and no band mapping. Each is a CUDA-only optimization with no unified-memory equivalent worth building. Wave pinning is not disabled on HIP; it runs as it does on CUDA.
- Vision is text-only on HIP for every model.

## Validation status

Not yet run on gfx1151 hardware. Issue #10 owns the run: clean HIP build, kernel and layer tests, token comparison against the official implementation (with its self-comparison beside it), bench short check, serve smoke, and the Docker smoke. `scripts/validate_halo.sh` runs that sequence end to end (the Docker smoke is opt-in via `--docker`) and writes `report.md` plus per-step logs under its output directory (use `--dry-run` to print the planned commands without executing). Its results replace the "not yet measured" notes on this page. Until then, treat the HIP build as unproven on hardware: the CUDA side is proven unchanged (identical build commands, guard-only diffs), and the HIP side is proven only to the level of dry runs, host syntax checks, and CPU oracle tests.

### First-compile audit (static, ROCm 7.2.1 headers)

The compat shim was audited against the installed ROCm 7.2.1 headers (read from the `rocm-7.2.1` tag of ROCm/rocm-systems; the fetched headers are not committed, and the pinned Docker tag `rocm/dev-ubuntu-24.04:7.2.1` was confirmed to exist). No compile ran; this is a spelling-level check, and the first `hipcc` build in the #10 run remains the real test.

Found and fixed:

- ROCm 7 renamed the float16 headers (`hip_fp16.hpp` to `hip_fp16.h`, likewise FP8), and the BF16 conversions moved to `hip_bf16.h`. The shim includes `hip_bf16.h` on ROCm 7 and falls back to the 6.x `hip_bfloat16.hpp` name; the legacy `hip_bfloat16.h` type (member `data`) is never included.
- The shared-memory opt-in device attribute is `hipDeviceAttributeSharedMemPerBlockOptin` in HIP, not the CUDA-shaped name the shim mapped. Any current callers sit in excluded units, so nothing compiled for HIP referenced the wrong name yet; the mapping is corrected anyway.

Verified present at 7.2.1: every other runtime name the shim maps (graph instantiate-with-flags, event-record-with-flags, occupancy, capture status, the `hipDeviceAttribute*` values used, `hipFuncAttributes`); the plain `__hip_fp8_e4m3` struct with `__x`, a float constructor, `operator float`, and `__hip_fp8x2_storage_t` — the `_fnuz` variant is a different format and is never mapped; `__float2bfloat16` (no `_rn` suffix), `__bfloat162float`, `__bfloat16_as_ushort`. When `<hip/hip_fp8.h>` is present the native type is used; otherwise the software codec runs. The CPU oracle test for that codec passes under local fake header sets for the software-codec cases (legacy names, and ROCm 7 names without an FP8 header), and the ROCm 7 include chain compiles against a fake native FP8 header. The fake headers committed under `stbl/testhip` cover only the legacy (6.x) header names, so CI exercises only those include branches; the ROCm 7 header chains above were checked locally against fake ROCm 7 headers that are not committed. CI (`.github/workflows/ci.yml`) runs the codec oracle, the Qwen CPU oracles, the doctor and CLI suites, and both Makefile dry-runs on every push. The first real compile is part of the #10 run.

Still unconfirmed until the first compile: the warp shuffle and ballot declarations (they appear in no fetched HIP header; ROCm's own BF16 header calls the integer overloads, so the device compiler provides them, and the kernels' three-argument default-width form is assumed), and `__grid_constant__` (dropped by macro in the shim, so its native spelling does not matter). Signature-level mismatches that a name grep cannot see remain possible everywhere.
