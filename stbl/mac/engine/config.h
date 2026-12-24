// config.json's text_config read into ModelCfg (engine/config.cpp). Plain C++: tests and host-only code include it
// without Metal.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace stbl::mac {

constexpr int kMaxPos = 8;      // positions of one forward (stbl_step_n's n; stbl.h kMaxPos)
constexpr int kMaxTopk = 8;     // routed experts per position, at most (main model 6, drafter 3)
constexpr int kMaxGuess = 32;   // the next layer's guesses (prefetch candidates) of one forward, at most

// config.json's text_config, the parts the engine and the modules read (engine/config.cpp parses it; names as in
// config.json, with the derived values below them).
struct ModelCfg {
    std::string dir;  // the checkpoint directory
    int vocab = 0, dim = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, rope_dim = 0;
    int q_rank = 0, o_rank = 0, o_groups = 0, window = 0;
    int experts = 0, topk = 0, inter = 0, shared_experts = 0;
    float eps = 0, hc_eps = 0, route_scale = 0, swiglu_limit = 0;
    std::string scoring, topk_method;
    bool norm_topk = false;
    double rope_theta = 0, comp_rope_theta = 0, yarn_factor = 0, yarn_beta_fast = 0, yarn_beta_slow = 0;
    int yarn_orig = 0, max_pos = 0;
    std::vector<int> ratio;          // compress_ratios, one per layer (the list may be longer than layers: extra entries are the drafter's)
    std::vector<int> kv_source, index_source;
    int index_heads = 0, index_dim = 0, index_topk = 0;
    int cand_layer = -1, cand_blocks = 0, cand_block = 0;
    int hc = 0, sinkhorn = 0;
    std::vector<int> engram_layers;
    std::vector<int64_t> engram_rows;
    int engram_ngram = 0, engram_heads = 0, engram_head_dim = 0, engram_pad = 0;
    int64_t engram_vocab = 0, engram_cvocab = 0;
    int ds_layers = 0, ds_block = 0, ds_noise = 0, ds_markov = 0, ds_experts = 0, ds_topk = 0;
    std::vector<int> ds_targets;
    int bos = 0, eos = 0, pad = 0, image_token = -1;
    // quantization_config
    std::string quant, scale_fmt, expert_dtype;
    int block_rows = 0, block_cols = 0;
    bool vision = false;  // a vision_config is there (the vision tower: stbl/mac/vision, docs/mac/engine.md "Images")
    // vision_config (defaults: DeepSeek-V4.1-Flash's)
    int vis_layers = 32, vis_dim = 1024, vis_heads = 16, vis_inter = 2816, vis_patch = 14, vis_down = 3, vis_max_tokens = 1024;
    float vis_theta = 10000.f;
};

// Parses dir/config.json; false with err on a missing file, another model_type or a missing key the engine needs.
bool read_config(const std::string &dir, ModelCfg &c, std::string &err);

}  // namespace stbl::mac
