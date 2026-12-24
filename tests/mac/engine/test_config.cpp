// engine/config.cpp: the checkpoint's config.json (tests/mac/engine/data/config.json, DeepSeek-V4.1-Flash-1214's) read into
// ModelCfg, and the config files it must refuse.
//   test_config DATA_DIR
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

#include "engine/json.h"
#include "engine/config.h"

using namespace stbl::mac;

static int fails = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c), fails++; \
    } while (0)

static std::string tmpdir_with(const std::string &text) {
    char tmpl[] = "/tmp/stbl_cfg_XXXXXX";
    std::string d = mkdtemp(tmpl);
    std::ofstream(d + "/config.json") << text;
    return d;
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: test_config DATA_DIR\n"), 2;
    ModelCfg c;
    std::string e;
    CHECK(read_config(argv[1], c, e));
    if (!e.empty()) fprintf(stderr, "  %s\n", e.c_str());
    CHECK(c.vocab == 129280 && c.dim == 5120 && c.layers == 40);
    CHECK(c.heads == 64 && c.kv_heads == 1 && c.head_dim == 512 && c.rope_dim == 64);
    CHECK(c.q_rank == 1280 && c.o_rank == 1024 && c.o_groups == 8 && c.window == 128);
    CHECK(c.experts == 384 && c.topk == 6 && c.inter == 2304 && c.shared_experts == 1);
    CHECK(c.eps == 1e-20f && c.hc_eps == 1e-6f && c.route_scale == 1.5f && c.swiglu_limit == 10.0f);
    CHECK(c.scoring == "sqrtsoftplus" && c.topk_method == "noaux_tc" && c.norm_topk);
    CHECK(c.rope_theta == 10000 && c.comp_rope_theta == 160000 && c.yarn_factor == 16 && c.yarn_orig == 65536);
    CHECK(c.yarn_beta_fast == 32 && c.yarn_beta_slow == 1);
    CHECK(c.ratio.size() == 43 && c.ratio[0] == 0 && c.ratio[2] == 2 && c.ratio[20] == 1 && c.ratio[39] == 1);
    CHECK((c.kv_source == std::vector<int>{2, 8, 14, 20}));
    CHECK((c.index_source == std::vector<int>{2, 8, 14, 20, 24, 28, 32, 36}));
    CHECK(c.index_heads == 32 && c.index_dim == 128 && c.index_topk == 512);
    CHECK(c.cand_layer == 20 && c.cand_blocks == 2048 && c.cand_block == 8);
    CHECK(c.hc == 4 && c.sinkhorn == 20);
    CHECK((c.engram_layers == std::vector<int>{1, 14}) && c.engram_rows.size() == 2 && c.engram_rows[0] == 384006168);
    CHECK(c.engram_ngram == 4 && c.engram_heads == 8 && c.engram_head_dim == 256 && c.engram_pad == 2);
    CHECK(c.engram_vocab == 16000000 && c.engram_cvocab == 99092);
    CHECK(c.ds_layers == 3 && c.ds_block == 5 && c.ds_noise == 128799 && c.ds_markov == 256);
    CHECK(c.ds_experts == 128 && c.ds_topk == 3 && (c.ds_targets == std::vector<int>{37, 38, 39}));
    CHECK(c.bos == 0 && c.eos == 1 && c.pad == 2 && c.image_token == 129264 && c.vision);
    CHECK(c.quant == "fp8" && c.scale_fmt == "ue8m0" && c.expert_dtype == "fp4" && c.block_rows == 32 && c.block_cols == 32);

    // refused: another model, a missing key, no file, malformed JSON
    ModelCfg x;
    std::string d = tmpdir_with(R"({"model_type": "qwen4_moe", "text_config": {}})");
    CHECK(!read_config(d, x, e) && e.find("deepseek_v41") != std::string::npos);
    d = tmpdir_with(R"({"model_type": "deepseek_v41", "text_config": {"vocab_size": 10}})");
    e.clear();
    CHECK(!read_config(d, x, e) && e.find("text_config.hidden_size") != std::string::npos);
    e.clear();
    CHECK(!read_config("/nonexistent/stbl", x, e) && e.find("cannot be read") != std::string::npos);
    d = tmpdir_with(R"({"model_type": "deepseek_v41", "text_config": {)");
    e.clear();
    CHECK(!read_config(d, x, e) && e.find("JSON") != std::string::npos);

    // the JSON reader: escapes, nesting, numbers
    json::Value v = json::parse(R"({"a": [1, -2.5e3, true, null, "x\"\u00e9\ud83d\ude00"], "b": {"c": {}}})");
    CHECK(v.get("a")->arr.size() == 5 && v.get("a")->arr[1].num == -2500 && v.get("a")->arr[2].b);
    CHECK(v.get("a")->arr[4].str == "x\"\xc3\xa9\xf0\x9f\x98\x80");
    CHECK(v.get("b")->get("c")->kind == json::Value::Object);
    bool threw = false;
    try {
        json::parse("[1, 2,]");
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);

    printf(fails ? "test_config: %d FAILED\n" : "test_config: ok%.0d\n", fails);
    return fails ? 1 : 0;
}
