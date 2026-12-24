// STUB of stbl/mac/linear/linear.h: the part of linear's interface the engine calls itself (docs/mac/engine.md). The
// dense kernels (FP8 / BF16 GEMV at 1 to 16 rows) are called by attn, block, dspark and prefill, not by the engine.
// Replaced by the real header when stbl/mac/linear/module.mk exists.
#pragma once
#include <cstddef>

#include "engine/types.h"

namespace stbl::mac::linear {

// The routed experts of one layer for n positions, from the cache's slots (FP4 E2M1 with UE8M0 scales, the layout the
// experts module stores): for every (j, k) with k < topk, acts.routed[j][k] = down(swiglu(w[j][k] * gate x_j, up x_j))
// as the CUDA engine computes it (the weight in the SwiGLU, limit 10.0; x_j = acts.xn row j, quantized as the checkpoint's
// recipe does), where pass 0 computes the pairs whose r.hit is 1 and pass 1 the others (their r.slot written by the host
// before the GPU passes the layer's release event). An expert routed by several positions is read once per pass.
// pool: the slot buffer(s) of experts::Store (expert_bytes apart).
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts,
            int n, const Route &r, int pass);

}  // namespace stbl::mac::linear
