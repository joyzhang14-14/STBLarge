// stbl/mac/prefill/prefill.h: the prompt path as the engine calls it (docs/mac/engine.md, section 6). The kernels are in
// pf_kernels.h, the chunk plan in pf_plan.h; docs/mac/prefill.md has the design and the measurements.
#pragma once
#include <atomic>
#include <string>

#include "engine/types.h"

namespace stbl::mac::prefill {

struct Prefill;  // batched GEMM scratch, chunking, the experts grouped by expert across a chunk
struct PfCtx;    // pf_ctx.h: the prefill kernels' library (the vision tower's products use pf_gemm through it)

// nullptr with err empty: no layer-wise prefill in this build (the engine feeds the prompt as forwards of 8).
Prefill *open(const Modules &m, int ctx, std::string &err);
void close(Prefill *p);
// The memory the ANE prefill's models will take while loaded (wired by the ANE driver, outside Metal's working set), for
// the engine's cap (engine/api.mm cache_bytes): 0 unless STBL_MAC_ANE=1; STBL_MAC_ANE_GIB if set; else 1.25 x the size of
// the model files it would load (measured: 120 FP16 programs, 12.96 GB of files, wired 15.8 GB). Callable before open().
double ane_bytes(int layers);       // the ANE models' memory under the cap when they stay in this process, else 0
double ane_tail_bytes(int layers);  // helper mode (STBL_MAC_ANE=1): the expert cache's tail that makes room for them
double ane_model_bytes(int layers); // the models' memory: 1.25 x their files (STBL_MAC_ANE_GIB to override)
// Helper mode: ends the helper process if it runs (its exit frees the models' memory) and gives the expert cache its
// tail back. The engine calls it before a forward that is not a prompt pass. True if a helper was running.
bool ane_release(Prefill *p);
int min_tokens(const Prefill *p);
// A flag (stbl_cancel) run() checks before each pass of each layer: set, it stops there as on an error ("cancelled"; every
// pin and borrowed slot given back), the caches part written.
void set_cancel(Prefill *p, const std::atomic<int64_t> *flag);  // the flag: when it was set (steady-clock ns), 0 off  // below it the engine feeds the prompt as forwards of 8 positions

// The library of the prefill kernels (pf_kernels.h), for another module's products (the vision tower: stbl/mac/vision).
PfCtx *kernels(Prefill *p);

// Image positions of a run (stbl_dsv_prefill): pos[0 .. n - 1] strictly ascending in 0 .. the run's n - 1, each taking the
// BF16 embedding emb[k * dim ..] instead of its token's row, the router's bias_vl[layer] (each [experts] FP32) instead of
// its bias, and no Engram (no rows, the gate skipped, kDead in the history), as the CUDA engine's prefill_vl.
struct Images {
    const uint16_t *emb = nullptr;
    const int *pos = nullptr;
    int n = 0;
};

// Positions pos0 .. pos0 + n - 1, layer by layer over chunks, each position's result as the forwards of 8 would give it
// (the caches, the Engram history and the drafter's windows written as they would). logits: the last position's [vocab]
// when not null. Returns the greedy token after the last position, or -1 with err.
// img: the run's image positions (nullptr or n == 0: none, the text path unchanged).
int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err, const Images *img = nullptr);
// The router biases of the image positions are in this build's checkpoint (every layer's ffn.gate.bias_vl).
bool has_bias_vl(const Prefill *p);

}  // namespace stbl::mac::prefill
