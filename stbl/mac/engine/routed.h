// The routed experts of one layer on the expert store's slots (engine/routed.mm): linear::routed's work on the store's
// slot layout. linear::routed assumes the checkpoint's order with the scales right after the codes (ExpertLayout's
// default, s1 = 17,694,720); the store puts the scales 16 KiB further (experts/layout.h SlotOffsets::s1 = 17,711,104, so
// that both preads land page-aligned). Until the two agree (docs/mac/engine.md, requests), the engine encodes the same
// kernels with the store's offsets.
#pragma once
#include "engine/types.h"

namespace stbl::mac {

// As linear::routed (linear/linear.h): pass 0 the pairs with r.hit != 0, pass 1 the others.
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass);

}  // namespace stbl::mac
