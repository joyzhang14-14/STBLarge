// The types the engine hands to every module (docs/mac/engine.md, "What each module provides"). Owned by the engine
// module; the other modules include it as "engine/types.h" and must not redefine these. Objective-C++ (ARC): the
// buffers are core's id<MTLBuffer> (shared storage: [b contents] is the host's view, no copies).
#pragma once
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "core/mac_ctx.h"
#include "core/safetensors.h"
#include "engine/config.h"

namespace stbl::mac {

// One forward's activations: rows for up to kMaxPos positions, FP32 unless said, one shared-storage MTLBuffer each.
// The engine allocates them at load; modules read and write them in the order the step runs (engine/step.mm).
struct Acts {
    id<MTLBuffer> tokens;  // int32 [n] this forward's tokens
    id<MTLBuffer> h;       // [n][hc][dim] the residual streams: a layer's input and, after block::combine, its output
    id<MTLBuffer> res;     // [n][hc][dim] the streams after the layer's attention half (block::attn_out writes)
    id<MTLBuffer> xn;      // [n][dim] the sublayer input, normed (block::attn_in / attn_out / final_norm write)
    id<MTLBuffer> sub;     // [n][dim] the attention's output (attn::forward writes, block::attn_out reads)
    id<MTLBuffer> shared;  // [n][dim] the shared expert's output
    id<MTLBuffer> routed;  // [n][kMaxTopk][dim] each routed expert's output, weight applied (summed in rank order by combine)
    id<MTLBuffer> logits;  // [n][vocab] the full output head's logits
    id<MTLBuffer> top;     // the head's greedy token and its logit per position: int32 id [kMaxPos], then float value [kMaxPos]
};

// One MoE layer's routing for the forward's n positions (block::router writes ids / w; experts::lookup writes hit / slot
// and the miss list; block::guess writes the next layer's guesses). Shared storage: the host reads it after the layer's
// routed event without a copy. One per routed layer (main layers, then the drafter's), so that the host reads layer il's
// while the GPU goes on.
struct Route {
    int group = 0;        // the expert store's group: the layer (0 .. layers - 1), then the drafter's layers
    id<MTLBuffer> ids;    // int32 [kMaxPos][kMaxTopk] expert ids in rank order (the router's top-k of score + bias)
    id<MTLBuffer> w;      // float [kMaxPos][kMaxTopk] their weights (score / sum * routed_scaling_factor)
    id<MTLBuffer> hit;    // int32 [kMaxPos][kMaxTopk] 1 when the expert's slot was valid at lookup (computed before the wait)
    id<MTLBuffer> slot;   // int32 [kMaxPos][kMaxTopk] its cache slot (lookup writes hits'; the host writes misses' before S)
    id<MTLBuffer> miss;   // int32 [1 + kMaxPos * kMaxTopk] the count, then the distinct missing expert ids, by position then rank
    id<MTLBuffer> guess;  // int32 [1 + kMaxGuess] the count, then the next layer's guesses, interleaved by rank (block::guess)
};

}  // namespace stbl::mac

// The modules (forward declarations, so that a module's header may take another's handle without its header).
namespace stbl::mac::block { struct Block; }
namespace stbl::mac::attn { struct Attn; }
namespace stbl::mac::experts { struct Store; }
namespace stbl::mac::engram { struct Engram; }
namespace stbl::mac::dspark { struct Dspark; }
namespace stbl::mac::prefill { struct Prefill; }

namespace stbl::mac {
// Every module of one loaded model (for prefill, which runs them layer by layer, and dspark). Lives as long as the model.
struct Modules {
    Ctx *ctx = nullptr;          // core's context (core/mac_ctx.h)
    st::Model *ckpt = nullptr;   // core's safetensors reader (core/safetensors.h)
    const ModelCfg *cfg = nullptr;
    block::Block *block = nullptr;
    attn::Attn *attn = nullptr;
    experts::Store *experts = nullptr;
    engram::Engram *engram = nullptr;
    dspark::Dspark *dspark = nullptr;
    prefill::Prefill *prefill = nullptr;
    Acts *acts = nullptr;
    std::vector<Route> *routes = nullptr;
};

// A module's call that its stub stands for (engine/stubs/): thrown, caught at the C interface into stbl_error.
struct NotImplemented : std::exception {
    std::string msg;
    explicit NotImplemented(const char *what) {
        msg = std::string("not implemented yet: ") + what + " (its module is a stub in this build: stbl/mac/engine/stubs, docs/mac/engine.md)";
    }
    const char *what() const noexcept override { return msg.c_str(); }
};

}  // namespace stbl::mac
