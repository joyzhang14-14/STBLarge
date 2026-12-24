// The prefill's chunk plan as numbers: how many distinct experts a chunk routes to, what a chunk costs in reads and in
// computation, and the prompt speed that follows. Plain C++ (no Metal): docs/mac/prefill.md uses it with the kernels'
// measured times, and the engine can use it to choose the chunk (pass) size.
#pragma once
#include <vector>

namespace stbl::mac::prefill {

// Expected number of distinct experts among n positions x topk routes, each position choosing topk distinct experts
// uniformly from E: E * (1 - (1 - topk / E)^n). Real routers are skewed (fewer distinct experts); pf_distinct_counts
// counts them from routes.
double pf_expected_distinct(double n, int E = 384, int topk = 6);
// The distinct experts of routes ids [n][topk] (ids < E).
int pf_distinct(const int *ids, int n, int topk, int E);

// What a chunk of n positions costs, summed over the layers.
struct PfCostModel {
    int layers = 40, E = 384, topk = 6;
    double expert_bytes = 18.88e6;   // one routed expert (FP4 codes and scales of w1, w3, w2)
    double ssd_bytes_per_s = 7.0e9;  // sustained expert read rate (the `experts` module measures it)
    double cached_frac = 0.0;        // fraction of the experts a chunk needs already in the cache
    // per layer, seconds, as functions of n (from the kernel timings): dense part (attention side, shared expert, router,
    // mHC, norms) and the routed experts' compute for n positions
    double dense_s_per_pos = 0, dense_s_fixed = 0;
    double expert_s_per_pair = 0, expert_s_per_expert = 0;  // per (position, expert) pair; per distinct expert (its fixed cost)
    double attn_s_per_pos = 0;       // attention + indexer per position (grows with the context; an average over the chunk)
};
struct PfChunkCost {
    double n, distinct_per_layer, read_bytes, read_s, compute_s, chunk_s, tok_per_s;
};
// Reads overlap computation (an expert is read once per chunk while the layers before it compute): a chunk takes
// max(read, compute) plus the first layer's reads, which nothing hides.
PfChunkCost pf_chunk_cost(const PfCostModel &m, double n);

}  // namespace stbl::mac::prefill
