// config.json -> ModelCfg (engine/types.h), and the JSON reader it uses (engine/json.h).
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "engine/json.h"
#include "engine/config.h"

namespace stbl::mac::json {
namespace {
struct Parser {
    const std::string &s;
    size_t i = 0;
    [[noreturn]] void fail(const char *what) { throw std::runtime_error(std::string("JSON: ") + what + " at byte " + std::to_string(i)); }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++;
    }
    bool lit(const char *w) {
        size_t n = strlen(w);
        if (s.compare(i, n, w) == 0) {
            i += n;
            return true;
        }
        return false;
    }
    static void utf8(std::string &o, uint32_t cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) o += (char)(0xc0 | cp >> 6), o += (char)(0x80 | (cp & 0x3f));
        else if (cp < 0x10000) o += (char)(0xe0 | cp >> 12), o += (char)(0x80 | ((cp >> 6) & 0x3f)), o += (char)(0x80 | (cp & 0x3f));
        else o += (char)(0xf0 | cp >> 18), o += (char)(0x80 | ((cp >> 12) & 0x3f)), o += (char)(0x80 | ((cp >> 6) & 0x3f)), o += (char)(0x80 | (cp & 0x3f));
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) fail("short \\u escape");
        uint32_t v = (uint32_t)std::stoul(s.substr(i, 4), nullptr, 16);
        i += 4;
        return v;
    }
    std::string string() {
        if (s[i] != '"') fail("expected a string");
        i++;
        std::string o;
        while (true) {
            if (i >= s.size()) fail("unterminated string");
            char c = s[i++];
            if (c == '"') break;
            if (c != '\\') {
                o += c;
                continue;
            }
            if (i >= s.size()) fail("bad escape");
            char e = s[i++];
            switch (e) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp < 0xdc00 && lit("\\u")) cp = 0x10000 + ((cp - 0xd800) << 10) + (hex4() - 0xdc00);
                    utf8(o, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return o;
    }
    Value value() {
        ws();
        if (i >= s.size()) fail("unexpected end");
        Value v;
        char c = s[i];
        if (c == '{') {
            v.kind = Value::Object;
            i++;
            ws();
            if (i < s.size() && s[i] == '}') return i++, v;
            while (true) {
                ws();
                std::string k = string();
                ws();
                if (i >= s.size() || s[i] != ':') fail("expected ':'");
                i++;
                v.obj[k] = value();
                ws();
                if (i < s.size() && s[i] == ',') {
                    i++;
                    continue;
                }
                if (i < s.size() && s[i] == '}') return i++, v;
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.kind = Value::Array;
            i++;
            ws();
            if (i < s.size() && s[i] == ']') return i++, v;
            while (true) {
                v.arr.push_back(value());
                ws();
                if (i < s.size() && s[i] == ',') {
                    i++;
                    continue;
                }
                if (i < s.size() && s[i] == ']') return i++, v;
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.kind = Value::String;
            v.str = string();
            return v;
        }
        if (lit("true")) return v.kind = Value::Bool, v.b = true, v;
        if (lit("false")) return v.kind = Value::Bool, v;
        if (lit("null")) return v;
        char *end = nullptr;
        v.num = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) fail("unexpected character");
        v.kind = Value::Number;
        i = end - s.c_str();
        return v;
    }
};
}  // namespace

Value parse(const std::string &text) {
    Parser p{text};
    Value v = p.value();
    p.ws();
    if (p.i != text.size()) p.fail("trailing text");
    return v;
}
}  // namespace stbl::mac::json

namespace stbl::mac {
namespace {
struct Need {
    const json::Value *o;
    std::string where;
    std::vector<std::string> missing;
    const json::Value *at(const char *k) {
        const json::Value *v = o ? o->get(k) : nullptr;
        if (!v || v->kind == json::Value::Null) missing.push_back(where + k);
        return v;
    }
    double num(const char *k, double dflt = NAN) {
        const json::Value *v = o ? o->get(k) : nullptr;
        if (v && v->kind == json::Value::Number) return v->num;
        if (v && v->kind == json::Value::Bool) return v->b;
        if (std::isnan(dflt)) missing.push_back(where + k);
        return std::isnan(dflt) ? 0 : dflt;
    }
    int i(const char *k, double dflt = NAN) { return (int)num(k, dflt); }
    std::string str(const char *k, const char *dflt = nullptr) {
        const json::Value *v = o ? o->get(k) : nullptr;
        if (v && v->kind == json::Value::String) return v->str;
        if (!dflt) missing.push_back(where + k);
        return dflt ? dflt : "";
    }
    template <class T>
    std::vector<T> list(const char *k, bool required = true) {
        const json::Value *v = o ? o->get(k) : nullptr;
        std::vector<T> out;
        if (!v || v->kind != json::Value::Array) {
            if (required) missing.push_back(where + k);
            return out;
        }
        for (const auto &x : v->arr) out.push_back((T)x.num);
        return out;
    }
};
}  // namespace

bool read_config(const std::string &dir, ModelCfg &c, std::string &err) {
    const std::string path = dir + "/config.json";
    std::ifstream f(path);
    if (!f) {
        err = path + ": cannot be read (is this a checkpoint directory?)";
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value root;
    try {
        root = json::parse(ss.str());
    } catch (const std::exception &e) {
        err = path + ": " + e.what();
        return false;
    }
    Need top{&root, "", {}};
    const std::string mt = top.str("model_type", "");
    if (mt != "deepseek_v41") {
        err = path + ": model_type " + (mt.empty() ? "(none)" : "'" + mt + "'") +
              ": the Mac engine runs DeepSeek-V4.1 (deepseek_v41) only (docs/mac/PLAN.md)";
        return false;
    }
    const json::Value *tc = root.get("text_config");
    Need t{tc ? tc : &root, tc ? "text_config." : "", {}};
    c.dir = dir;
    c.vocab = t.i("vocab_size"), c.dim = t.i("hidden_size"), c.layers = t.i("num_hidden_layers");
    c.heads = t.i("num_attention_heads"), c.kv_heads = t.i("num_key_value_heads", 1), c.head_dim = t.i("head_dim");
    c.rope_dim = t.i("qk_rope_head_dim"), c.q_rank = t.i("q_lora_rank"), c.o_rank = t.i("o_lora_rank");
    c.o_groups = t.i("o_groups"), c.window = t.i("sliding_window");
    c.experts = t.i("n_routed_experts"), c.topk = t.i("num_experts_per_tok"), c.inter = t.i("moe_intermediate_size");
    c.shared_experts = t.i("n_shared_experts", 1);
    c.eps = (float)t.num("rms_norm_eps"), c.hc_eps = (float)t.num("hc_eps"), c.route_scale = (float)t.num("routed_scaling_factor");
    c.swiglu_limit = (float)t.num("swiglu_limit", 0);
    c.scoring = t.str("scoring_func"), c.topk_method = t.str("topk_method", "");
    c.norm_topk = t.num("norm_topk_prob", 1) != 0;
    c.rope_theta = t.num("rope_theta"), c.comp_rope_theta = t.num("compress_rope_theta");
    c.max_pos = t.i("max_position_embeddings", 0);
    Need rs{t.o ? t.o->get("rope_scaling") : nullptr, t.where + "rope_scaling.", {}};
    if (rs.o) {
        c.yarn_factor = rs.num("factor", 1), c.yarn_orig = rs.i("original_max_position_embeddings", 0);
        c.yarn_beta_fast = rs.num("beta_fast", 32), c.yarn_beta_slow = rs.num("beta_slow", 1);
    }
    c.ratio = t.list<int>("compress_ratios");
    c.kv_source = t.list<int>("kv_source_layer_ids");
    c.index_source = t.list<int>("index_source_layer_ids");
    c.index_heads = t.i("index_n_heads"), c.index_dim = t.i("index_head_dim"), c.index_topk = t.i("index_topk");
    c.cand_layer = t.i("candidate_source_layer_id", -1), c.cand_blocks = t.i("candidate_topk_blocks", 0);
    c.cand_block = t.i("candidate_block_size", 0);
    c.hc = t.i("hc_mult"), c.sinkhorn = t.i("hc_sinkhorn_iters");
    c.engram_layers = t.list<int>("engram_layer_ids", false);
    c.engram_rows = t.list<int64_t>("engram_num_embeddings", false);
    c.engram_ngram = t.i("engram_max_ngram_size", 0), c.engram_heads = t.i("engram_n_heads", 0);
    c.engram_head_dim = t.i("engram_head_dim", 0), c.engram_pad = t.i("engram_pad_token_id", 0);
    c.engram_vocab = (int64_t)t.num("engram_vocab_size", 0), c.engram_cvocab = (int64_t)t.num("engram_compressed_vocab_size", 0);
    c.ds_layers = t.i("num_nextn_predict_layers", 0), c.ds_block = t.i("dspark_block_size", 0);
    c.ds_noise = t.i("dspark_noise_token_id", -1), c.ds_markov = t.i("dspark_markov_rank", 0);
    c.ds_experts = t.i("dspark_n_routed_experts", 0), c.ds_topk = t.i("dspark_num_experts_per_tok", 0);
    c.ds_targets = t.list<int>("dspark_target_layer_ids", false);
    c.bos = top.i("bos_token_id", 0), c.eos = top.i("eos_token_id", 1), c.pad = top.i("pad_token_id", 2);
    c.image_token = top.i("image_token_id", -1);
    c.vision = root.get("vision_config") != nullptr;
    if (c.vision) {
        Need v{root.get("vision_config"), "vision_config.", {}};
        c.vis_layers = v.i("num_hidden_layers", c.vis_layers), c.vis_dim = v.i("hidden_size", c.vis_dim);
        c.vis_heads = v.i("num_attention_heads", c.vis_heads), c.vis_inter = v.i("intermediate_size", c.vis_inter);
        c.vis_patch = v.i("patch_size", c.vis_patch), c.vis_down = v.i("downsample_ratio", c.vis_down);
        c.vis_max_tokens = v.i("max_image_tokens", c.vis_max_tokens), c.vis_theta = (float)v.num("rope_theta", c.vis_theta);
    }
    Need q{root.get("quantization_config"), "quantization_config.", {}};
    if (q.o) {
        c.quant = q.str("quant_method", ""), c.scale_fmt = q.str("scale_fmt", ""), c.expert_dtype = q.str("expert_dtype", "");
        std::vector<int> bs = q.list<int>("weight_block_size", false);
        if (bs.size() == 2) c.block_rows = bs[0], c.block_cols = bs[1];
    }
    std::vector<std::string> miss = top.missing;
    miss.insert(miss.end(), t.missing.begin(), t.missing.end());
    miss.insert(miss.end(), q.missing.begin(), q.missing.end());
    if (!miss.empty()) {
        err = path + ": lacks";
        for (const auto &m : miss) err += " " + m;
        return false;
    }
    if ((int)c.ratio.size() < c.layers) {
        err = path + ": compress_ratios has " + std::to_string(c.ratio.size()) + " entries for " + std::to_string(c.layers) + " layers";
        return false;
    }
    if (c.topk > kMaxTopk || c.ds_topk > kMaxTopk) {
        err = path + ": more routed experts per token than the engine's kMaxTopk";
        return false;
    }
    if (c.dim <= 0 || c.layers <= 0 || c.vocab <= 0 || c.hc <= 0) {
        err = path + ": hidden_size, num_hidden_layers, vocab_size and hc_mult must be positive";
        return false;
    }
    return true;
}

}  // namespace stbl::mac
