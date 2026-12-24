#include "pf_plan.h"

#include <algorithm>
#include <cmath>

namespace stbl::mac::prefill {

double pf_expected_distinct(double n, int E, int topk) { return E * (1.0 - std::pow(1.0 - (double)topk / E, n)); }

int pf_distinct(const int *ids, int n, int topk, int E) {
    std::vector<char> seen(E, 0);
    int d = 0;
    for (int i = 0; i < n * topk; i++)
        if (ids[i] >= 0 && ids[i] < E && !seen[ids[i]]) seen[ids[i]] = 1, d++;
    return d;
}

PfChunkCost pf_chunk_cost(const PfCostModel &m, double n) {
    PfChunkCost c{};
    c.n = n;
    c.distinct_per_layer = pf_expected_distinct(n, m.E, m.topk);
    const double per_layer_bytes = c.distinct_per_layer * (1.0 - m.cached_frac) * m.expert_bytes;
    c.read_bytes = per_layer_bytes * m.layers;
    c.read_s = c.read_bytes / m.ssd_bytes_per_s;
    const double layer_s = m.dense_s_fixed + n * (m.dense_s_per_pos + m.attn_s_per_pos) + n * m.topk * m.expert_s_per_pair +
                           c.distinct_per_layer * m.expert_s_per_expert;
    c.compute_s = layer_s * m.layers;
    c.chunk_s = std::max(c.read_s, c.compute_s) + per_layer_bytes / m.ssd_bytes_per_s;
    c.tok_per_s = n / c.chunk_s;
    return c;
}

}  // namespace stbl::mac::prefill
