// CPU reference of DeepSeek-V4.1's attention, written from the official inference/model.py (Attention, Compressor,
// Indexer, select_candidate_blocks, precompute_freqs_cis, apply_rotary_emb, RMSNorm, linear) and kernel.py (act_quant,
// fp4_act_quant, sparse_attn), not from the CUDA engine. Dot products in FP64; the official rounding points kept
// (bf16 casts of the activations, FP8 / FP4 quantize-dequantize, bf16 probabilities in sparse_attn).
//
// The official caches: a 128-slot window ring, a Compressor kv_state / score_state of `ratio` slots, compress_kv_cache
// and the indexer's k_cache, and the SharedAttentionRuntime (compress_kv, index_k, topk_idxs, candidates). One
// position per call (the decode path, start_pos > 0; at position 0 it equals the prefill path for one token).
#pragma once
#include <cstdint>
#include <vector>

namespace ref {

// 0: dot products in FP64 (the reference); 1: in FP32, summed in reverse order -- the official math in another
// order, whose distance to the reference is the bar for the GPU's (PLAN.md: no more than the official differs from
// itself when only the order of its computation changes)
extern int g_accum;

float bf16(float x);
float e4m3_value(uint8_t b);
float e4m3_round(float x);      // round-to-nearest-even onto the E4M3 grid (|x| <= 448)
float fp4_round(float x);       // onto the E2M1 grid (|x| <= 6)
float pow2_ceil(float t);       // official fast_round_scale's 2^ceil(log2 t)
void act_quant_fp8(float *x, int n);                    // act_quant(x, 32, ue8m0, inplace=True)
void fp4_act_quant(float *x, int n, int block, bool e4m3_scale);  // fp4_act_quant(x, block, True, scale dtype)

struct Cfg {
    int hidden = 5120, heads = 64, head_dim = 512, rope = 64, q_rank = 1280, o_rank = 1024, o_groups = 8, window = 128;
    double eps = 1e-20;
    std::vector<int> ratio, kv_source, index_source;
    int idx_heads = 32, idx_dim = 128, index_topk = 512;
    int cand_layer = 20, cand_blocks = 2048, cand_block = 8;
    double rope_theta = 10000, comp_rope_theta = 160000, yarn_orig = 65536, yarn_factor = 16, beta_fast = 32, beta_slow = 1;
};

// A weight dequantized to float (exact: FP8 * power-of-two scale, BF16).
struct W {
    int rows = 0, k = 0;
    std::vector<float> v;  // [rows][k]
    bool fp8 = false;      // the official linear() quantizes the input to FP8 first
};
W dequant_fp8(const uint8_t *w, const uint8_t *s, int rows, int k);
W from_bf16(const uint16_t *w, int rows, int k);
W from_f32(const float *w, int rows, int k);
std::vector<float> vec_bf16(const uint16_t *w, int n);

struct LayerW {
    W wq_a, wq_b, wkv, wo_a, wo_b;
    std::vector<float> q_norm, kv_norm, sinks;
    W c_wkv, c_wgate, i_wk, i_wq_b, i_proj;
    std::vector<float> c_norm, i_k_norm;
};

// y = linear(x) as official linear(): FP8 weights quantize x per 32 first; out rounded to bf16 when round_out
std::vector<float> linear(const W &w, const float *x, bool round_out);
std::vector<float> rms_norm(const float *x, const std::vector<float> &w, int dim, double eps);
std::vector<float> freqs_cis(int dim, int pos, double orig, double base, double factor, double fast, double slow);  // [dim/2][cos,sin]
void rotary(float *x, const std::vector<float> &cs, int rope, bool inverse);  // the last `rope` of x, bf16

// sparse_attn for one query: q [heads][d], kv rows by index (-1: none), sinks; blocks of 64 with the online softmax.
std::vector<float> sparse_attn(const float *q, int heads, int d, const std::vector<const float *> &rows,
                               const float *sinks, double scale);
// select_candidate_blocks for one decode query over `n` scores
std::vector<char> select_candidate_blocks(const std::vector<float> &s, int n, int topk_blocks, int block);
// topk(k).indices.sort(): the k largest (lowest index first among equal), ascending
std::vector<int> topk_sorted(const std::vector<float> &s, int k);

struct Model {
    Cfg c;
    int ctx;
    std::vector<LayerW *> w;
    struct L {
        std::vector<float> window;            // [window][head_dim]
        std::vector<float> kv_state, score_state;  // [ratio][head_dim]
        std::vector<float> comp, kcache;      // [ctx / ratio][head_dim], [..][idx_dim]
    };
    std::vector<L> st;
    // SharedAttentionRuntime
    int comp_owner = -1, index_owner = -1;
    std::vector<int> topk_idxs;  // compressed picks (already + window offset), -1 none
    std::vector<char> candidates;
    // debug: the picks the last index source layer made (without offset)
    std::vector<int> last_picks;

    Model(const Cfg &c, int ctx, std::vector<LayerW *> w);
    std::vector<float> forward(int layer, int pos, const float *x);
};

}  // namespace ref
