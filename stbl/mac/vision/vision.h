// stbl/mac/vision: DeepSeek-V4.1's vision tower (ViT + Aligner + the image delimiters) on Metal, the Mac engine's
// stbl_dsv_encode (docs/mac/engine.md, "Images"). The same arithmetic as models/deepseek_v41/vision_cuda.cu: BF16
// weights and activations, FP32 sums, the same roundings; the products on the matrix units through the prefill module's
// pf_gemm, the attention in FlashAttention-2's form (vision.metal).
#pragma once
#ifndef __OBJC__
#error "stbl/mac/vision is Objective-C++ (Metal): include from .mm files"
#endif
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/mac_ctx.h"
#include "core/safetensors.h"
#include "engine/config.h"

namespace stbl::mac::prefill {
struct PfCtx;
}

namespace stbl::mac::vision {

struct Vision;

// Token types of an image span (official image_processor.py; vision_pre.py image_token_types)
enum TokType : int { kStart = 0, kImage = 1, kNewLine = 2, kEnd = 3 };

// The bytes the tower's weights take once loaded (the checkpoint's vision.*, aligner.* and image_* tensors, the patch
// embedding padded to 64 inputs), and the most one encode allocates for its activations (an image of max_image_tokens).
// 0 when the checkpoint has none. For the engine's memory cap (engine/api.mm cache_bytes).
size_t weight_bytes(const st::Model &k, const ModelCfg &c);
size_t workspace_bytes(const ModelCfg &c);
// The checkpoint has every tensor the tower needs; else false with why.
bool present(const st::Model &k, const ModelCfg &c, std::string &why);

// Loads the weights (about 0.9 GiB) and compiles vision.metal. pk: the prefill module's kernels (pf_gemm). nullptr
// with err on failure.
Vision *open(Ctx *c, st::Model *k, const ModelCfg &cfg, prefill::PfCtx *pk, std::string &err);
void close(Vision *v);
size_t resident_bytes(const Vision *v);

// One image: patches FP32 [n_h * n_w][3 * patch^2] (vision_pre.py's layout) through the ViT and the Aligner, then the span
// [n_span][dim] BF16 assembled from types (kStart, kImage in row order, kNewLine, kEnd). Runs on the engine's queue and
// waits; between forwards only. Throws std::runtime_error.
void encode(Vision *v, const float *patches, int n_h, int n_w, const int *types, int n_span, uint16_t *out);

}  // namespace stbl::mac::vision
