// The expert-stream simulator: from a route trace (the experts each layer routes each token to), the cache's hits and
// misses at a given slot count (same policy as ExpertCache), the bytes read, and the time blocked on the SSD per
// token, with this Mac's measured SSD rates; then the decode speed the I/O allows.
//
// Route trace file (text): a header line `routes <layers> <experts> <topk>`, then one line per token and layer:
// `<token> <layer> <e1> ... <ek>`. The engine and ref modules write these; until real ones exist, synth_trace() makes
// traces with a reuse model calibrated to the CUDA engine's reported miss counts (docs/mac/experts.md).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace stbl::mac::experts {

struct Trace {
  int layers = 40, experts = 384, topk = 6;
  std::vector<uint16_t> ids;  // [token][layer][topk]
  int tokens() const { return (int)(ids.size() / ((size_t)layers * topk)); }
  const uint16_t* at(int t, int l) const { return &ids[((size_t)t * layers + l) * topk]; }
};
bool load_trace(const std::string& path, Trace* t, std::string* err);
bool save_trace(const std::string& path, const Trace& t, std::string* err);

// Synthetic routes. For each layer: a fixed popularity (Zipf with exponent `zipf`, random order of experts); each of
// a token's top-k picks is, with probability `reuse`, a draw from the picks of this layer in the last `window`
// tokens (so frequently used experts come back more often), else a draw from the popularity; no duplicates in a token.
// `drift_every` > 0 re-draws the popularity order of a random 1/8 of the experts every that many tokens (a topic
// change).
struct SynthParams {
  int tokens = 2000, layers = 40, experts = 384, topk = 6;
  double reuse = 0.8, zipf = 1.0;  // calibrated: ~11 misses/token at 5,900 slots (expert_sim --calibrate)
  int window = 128, drift_every = 0;
  uint64_t seed = 1;
};
Trace synth_trace(const SynthParams& p);

// The SSD: aggregate GB/s for c concurrent expert-sized reads (c = 1..), and the latency of one read alone.
struct SsdModel {
  std::vector<double> gbps;  // gbps[c-1]: aggregate rate with c reads in flight; the last entry holds for more
  double expert_bytes = 18800640;
  // Time to read n experts with up to `readers` in flight.
  double read_ms(int n, int readers) const;
  static SsdModel measured_m5max();         // this Mac, the cache reading the packed copy (docs/mac/experts.md)
  static SsdModel measured_m5max_shards();  // this Mac, the cache reading the shards (aligned cover + move)
};

struct SimConfig {
  int slots = 4800;
  double half_life = 128, tail_frac = 0.5;  // eviction policy, as ExpertCache
  int readers = 8;
  int step_tokens = 1;      // positions verified per forward (speculative decoding): routes of that many tokens
  double accepted = 1;      // tokens produced per step on average
  double gpu_ms_step = -1;  // GPU time per step outside the expert stream; <0: estimate from bytes / bandwidth
  double gpu_gbps = 550 * 0.7;
  double dense_bytes = 8.5e9;  // non-routed weights read per step: attention 5.15 GB, shared experts 1.42, head 1.32,
                               // norms/routers/hc 0.63 (summed from the checkpoint headers)
  double guess_cover = 0;   // fraction of each layer's misses whose reads start `guess_lead_ms` early
  double guess_lead_ms = 1.0;
  double guess_waste = 0;   // extra reads per step of guesses not used, as a fraction of misses
  int warm_tokens = 0;      // tokens whose misses are not counted (the cache filling from a prompt)
  // Oracle eviction (route logs only), to bound what a prediction of the coming tokens' experts could gain:
  // oracle_fwd > 0: never evict an expert the next oracle_fwd forwards use (unless every candidate is so);
  // belady: evict the expert whose next use is furthest away (the optimum for these demand reads).
  int oracle_fwd = 0;
  bool belady = false;
};

struct SimResult {
  int tokens = 0, steps = 0;
  double lookups = 0, misses = 0;           // per counted token... see per_token below
  double misses_per_token = 0, hit_rate = 0, gb_per_token = 0;
  double stall_ms_per_token = 0;            // time blocked on reads (after overlap with guesses)
  double io_ms_per_token = 0;               // SSD busy time per token
  double gpu_ms_per_token = 0;
  double tok_s = 0;                         // 1000 / (gpu + stall) per token
  double tok_s_io_bound = 0;                // if reads overlapped compute perfectly: 1000 / max(io, gpu)
  std::string str() const;
};

// The engine's route log (STBL_MAC_ROUTE_LOG, written by the store's resolve): a header `routelog 1 <layers> <experts>
// <topk> <groups>`, then one line per resolve: `<forward> <group> <n> <ids, n x topk>` (groups >= layers: the drafter's).
struct RouteLog {
  int layers = 40, experts = 384, topk = 6, groups = 43;
  struct Rec {
    int64_t fwd;
    int group, n;
    std::vector<uint16_t> ids;
  };
  std::vector<Rec> recs;
};
bool load_route_log(const std::string& path, RouteLog* log, std::string* err);
// Main-model positions of the log, in order, as a Trace (each forward's positions become consecutive tokens).
Trace log_to_trace(const RouteLog& log);

// Replays a route log through the cache policy (every resolve an acquire of its distinct experts, the drafter's groups
// included) and the SSD model. Resolves of the first `warm_positions` main-model positions are not counted (the
// prompt); `tokens` is the number of tokens the counted part produced (for per-token figures; 0: one per position).
// gpu_ms_step: the time per counted forward outside expert stalls (0: none; tok_s then is the I/O-only bound).
SimResult simulate_log(const RouteLog& log, const SimConfig& cfg, const SsdModel& ssd, int64_t warm_positions,
                       double tokens, double gpu_ms_token);

// Replays the trace through the cache policy and the timing model.
SimResult simulate(const Trace& tr, const SimConfig& cfg, const SsdModel& ssd);

// The cache policy alone (used by simulate, and by the test that checks it against ExpertCache): returns, per
// lookup in trace order (token, layer, pick; duplicates within a token skipped), whether it hit.
std::vector<bool> replay_policy(const Trace& tr, int slots, double half_life, double tail_frac, int step_tokens = 1);

}  // namespace stbl::mac::experts
