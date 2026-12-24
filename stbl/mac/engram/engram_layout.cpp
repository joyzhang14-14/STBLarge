// The Engram hash layout (stbl/meta/*.engram), the n-gram hashing, the CPU number formats and the table lookup in
// the checkpoint's safetensors headers (a local stand-in until the core module's reader is used).
#include "engram.h"

#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace stbl::mac::engram {
namespace {

std::string slurp(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

// The numbers of a JSON key's value (a number or a flat list of numbers), first occurrence in the file.
std::vector<uint64_t> json_uints(const std::string &js, const std::string &key) {
    const size_t k = js.find("\"" + key + "\"");
    if (k == std::string::npos) throw std::runtime_error("config.json: no " + key);
    size_t i = js.find(':', k) + 1;
    while (i < js.size() && isspace((unsigned char)js[i])) i++;
    std::vector<uint64_t> out;
    const bool list = js[i] == '[';
    if (list) i++;
    for (;;) {
        while (i < js.size() && (isspace((unsigned char)js[i]) || js[i] == ',')) i++;
        if (i >= js.size() || js[i] == ']' || js[i] == '}') break;
        char *end = nullptr;
        out.push_back(strtoull(js.c_str() + i, &end, 10));
        i = end - js.c_str();
        if (!list) break;
    }
    return out;
}

bool is_prime(uint64_t x) {
    if (x < 2) return false;
    for (uint64_t d = 2; d * d <= x; d++)
        if (x % d == 0) return false;
    return true;
}

}  // namespace

Layout load_layout(const std::string &meta_path, const std::string &config_json_path) {
    std::map<std::string, std::vector<uint64_t>> kv;
    {
        std::istringstream in(slurp(meta_path));
        for (std::string line; std::getline(in, line);) {
            std::istringstream ls(line);
            std::string key;
            if (!(ls >> key) || key[0] == '#' || key == "tokenizer.sha256") continue;
            std::vector<uint64_t> &x = kv[key];
            for (std::string t; ls >> t;) x.push_back(strtoull(t.c_str(), nullptr, 10));
        }
    }
    const auto need = [&](const char *k) -> const std::vector<uint64_t> & {
        auto it = kv.find(k);
        if (it == kv.end() || it->second.empty()) throw std::runtime_error(meta_path + ": missing " + k);
        return it->second;
    };
    const std::string cfg = slurp(config_json_path);
    for (const char *k : {"vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id", "engram_layer_ids",
                          "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_num_embeddings"})
        if (json_uints(cfg, k) != need(k)) throw std::runtime_error(meta_path + ": " + k + " differs from config.json");
    Layout L;
    for (uint64_t v : need("engram.layer_ids")) L.layer_ids.push_back((int)v);
    if (need("engram.layer_ids") != need("engram_layer_ids")) throw std::runtime_error(meta_path + ": layer ids differ");
    L.num_embeddings = need("engram_num_embeddings");
    L.ngram = (int)need("engram_max_ngram_size")[0];
    L.heads = (int)need("engram_n_heads")[0];
    L.head_dim = (int)json_uints(cfg, "engram_head_dim")[0];
    L.compressed_vocab = need("engram_compressed_vocab_size")[0];
    L.primes = need("engram.primes");
    L.mult = need("engram.multipliers");
    L.pad = need("engram.pad_id")[0];
    const std::vector<uint64_t> &tm = need("engram.token_map");
    if (tm.size() != need("vocab_size")[0]) throw std::runtime_error(meta_path + ": token_map size");
    uint64_t next = 0;  // numbered in order of first appearance (build_compressed_token_map)
    for (uint64_t x : tm) {
        if (x > next) throw std::runtime_error(meta_path + ": token_map not in order of first appearance");
        next += x == next;
        L.token_map.push_back((uint32_t)x);
    }
    if (next != L.compressed_vocab || L.pad != tm.at(need("engram_pad_token_id")[0]))
        throw std::runtime_error(meta_path + ": token_map does not fit config.json");
    // primes as EngramLayout.from_args: per layer, n-gram size, head, the smallest prime above engram_vocab_size - 1
    // (restarting per n-gram size) not handed out yet
    const int nl = L.layers(), per = L.rows_per_layer();
    std::set<uint64_t> seen;
    std::vector<uint64_t> primes;
    for (int l = 0; l < nl; l++) {
        uint64_t sum = 0;
        for (int n = 0; n + 1 < L.ngram; n++) {
            uint64_t cur = need("engram_vocab_size")[0] - 1;
            for (int h = 0; h < L.heads; h++) {
                do cur++;
                while (!is_prime(cur) || seen.count(cur));
                seen.insert(cur), primes.push_back(cur), sum += cur;
            }
        }
        if (sum != L.num_embeddings[l]) throw std::runtime_error("engram_num_embeddings differs from the bucket layout");
    }
    if (primes != L.primes) throw std::runtime_error(meta_path + ": primes differ from the bucket layout");
    L.offsets.resize(primes.size());
    for (int l = 0; l < nl; l++) {
        uint64_t off = 0;
        for (int j = 0; j < per; j++) L.offsets[(size_t)l * per + j] = off, off += primes[(size_t)l * per + j];
    }
    // multipliers (compute_hash_multipliers): odd, below 2 * max(1, int64 max // compressed vocab // 2) + 1
    const uint64_t bound = std::max<uint64_t>(1, (uint64_t)INT64_MAX / L.compressed_vocab / 2);
    if ((int)L.mult.size() != nl * L.ngram) throw std::runtime_error(meta_path + ": number of multipliers");
    for (uint64_t x : L.mult)
        if (x % 2 == 0 || x >= 2 * bound) throw std::runtime_error(meta_path + ": multiplier out of range");
    return L;
}

void hash_rows(const Layout &L, int li, const int64_t *history, int64_t p, uint64_t *rows) {
    const int per = L.rows_per_layer();
    const uint64_t *mult = L.mult.data() + (size_t)li * L.ngram;
    const uint64_t *primes = L.primes.data() + (size_t)li * per, *offs = L.offsets.data() + (size_t)li * per;
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < L.ngram; shift++) {
        uint64_t tok = L.pad;
        if (!blocked && p >= shift) {
            const int64_t v = history[p - shift];
            if (v == kDead) blocked = true;
            else tok = (uint64_t)v;
        } else {
            blocked = true;
        }
        // tok < compressed vocab and mult < int64 max / vocab: no overflow, every value non-negative, so the
        // official int64 product, xor and floor mod equal these unsigned ones
        const uint64_t prod = tok * mult[shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < L.heads; h++) {
            const int j = (shift - 1) * L.heads + h;
            rows[j] = rolling % primes[j] + offs[j];
        }
    }
}

// ---- formats ----

float bf16_round(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &b, 4);
    return x;
}

float e4m3_value(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return NAN;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return s ? -v : v;
}

float e4m3_round(float x) {
    const float a = std::fabs(x);
    float r;
    if (a < 0.015625f) {  // below 2^-6: the subnormal grid, steps of 2^-9
        r = std::nearbyint(a * 512.0f) / 512.0f;
    } else {
        int e;
        std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
        const float step = std::ldexp(1.0f, e - 4);  // 3 mantissa bits
        r = std::nearbyint(a / step) * step;
    }
    return std::copysign(r, x);
}

float e8m0_value(uint8_t s) {
    uint32_t b = (uint32_t)s << 23;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// ---- the tables in the checkpoint ----

TableSrc find_table(const st::Model &m, int layer_id) {
    const std::string b = "layers." + std::to_string(layer_id) + ".engram.embed.";
    const st::Tensor &w = m.need(b + "weight"), &s = m.need(b + "scale");
    if (w.dtype != st::DType::F8_E4M3 || s.dtype != st::DType::F8_E8M0 || w.shape.size() != 2 || s.shape.size() != 2 ||
        w.shape[1] != kRowBytes || s.shape[1] != kScaleBytes || w.shape[0] != s.shape[0])
        throw std::runtime_error("unexpected Engram table in layer " + std::to_string(layer_id));
    if (!m.readable(w) || !m.readable(s)) throw std::runtime_error("Engram table of layer " + std::to_string(layer_id) + ": shard incomplete");
    TableSrc t;
    t.values_path = m.shards()[w.shard].path, t.values_off = w.offset;
    t.scales_path = m.shards()[s.shard].path, t.scales_off = s.offset;
    t.rows = (uint64_t)w.shape[0];
    return t;
}

}  // namespace stbl::mac::engram
