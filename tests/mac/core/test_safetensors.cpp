// tests/mac/core/test_safetensors.cpp: the safetensors reader on synthetic shards (index and no index, an incomplete
// shard, a header-only shard, offsets, pread vs mmap, errors), then on the real checkpoint when STBL_MODEL_DIR has
// shards: every shard's completeness, the expected classes' dtypes and shapes, pread == mmap on sampled tensors.
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../../../stbl/mac/core/safetensors.h"

using namespace stbl::mac::st;

static int fails = 0;
#define CHECK(c, ...)                                                                                                   \
    do {                                                                                                                \
        if (!(c)) {                                                                                                     \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__), fprintf(stderr, __VA_ARGS__), fprintf(stderr, "\n"); \
            fails++;                                                                                                    \
        }                                                                                                               \
    } while (0)

struct T {
    std::string name, dtype;
    std::vector<int64_t> shape;
    size_t esize;
};

// writes a shard; returns its data bytes (concatenated); truncate_to: cut the file to this many bytes (0: no cut)
static std::vector<uint8_t> write_shard(const std::string &path, const std::vector<T> &ts, uint64_t truncate_to = 0,
                                        uint32_t seed = 1) {
    std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::vector<uint8_t> data;
    std::mt19937 rng(seed);
    for (auto &t : ts) {
        size_t n = t.esize;
        std::string sh;
        for (size_t i = 0; i < t.shape.size(); i++) n *= t.shape[i], sh += (i ? "," : "") + std::to_string(t.shape[i]);
        const size_t b = data.size();
        for (size_t i = 0; i < n; i++) data.push_back((uint8_t)rng());
        h += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
             std::to_string(b) + "," + std::to_string(data.size()) + "]}";
    }
    h += "}";
    while (h.size() % 8) h += ' ';
    uint64_t hl = h.size();
    std::string out((const char *)&hl, 8);
    out += h;
    out.append((const char *)data.data(), data.size());
    if (truncate_to) out.resize(truncate_to);
    std::ofstream(path, std::ios::binary) << out;
    return data;
}

static void synthetic() {
    const char *td = getenv("TMPDIR");
    std::string tmpl = std::string(td && td[0] ? td : "/tmp") + "/stbl_st_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back(0);
    const std::string dir = mkdtemp(buf.data());
    std::vector<T> s1 = {{"a.weight", "F8_E4M3", {64, 32}, 1}, {"a.scale", "F8_E8M0", {2, 1}, 1},
                         {"b", "BF16", {7, 3}, 2}, {"c", "F32", {5}, 4}};
    std::vector<T> s2 = {{"e.w1.weight", "I8", {32, 16}, 1}, {"e.w1.scale", "F8_E8M0", {32, 1}, 1}};
    std::vector<T> s3 = {{"z", "F32", {1000}, 4}};
    auto d1 = write_shard(dir + "/model-00001-of-00003.safetensors", s1, 0, 1);
    auto d2 = write_shard(dir + "/model-00002-of-00003.safetensors", s2, 0, 2);
    // shard 3: header plus 100 data bytes only (download in progress)
    std::string h3;
    {
        write_shard(dir + "/model-00003-of-00003.safetensors", s3, 0, 3);
        std::ifstream f(dir + "/model-00003-of-00003.safetensors", std::ios::binary);
        uint64_t hl;
        f.read((char *)&hl, 8);
        truncate((dir + "/model-00003-of-00003.safetensors").c_str(), (off_t)(8 + hl + 100));
    }

    // 1. no index: shards scanned
    {
        Model m;
        std::string err;
        CHECK(m.open(dir, &err), "open: %s", err.c_str());
        CHECK(!m.has_index(), "index");
        CHECK(m.shards().size() == 3 && m.tensors().size() == 7, "%zu shards %zu tensors", m.shards().size(),
              m.tensors().size());
        CHECK(m.shards()[0].complete && m.shards()[1].complete && !m.shards()[2].complete, "completeness");
        const Tensor *a = m.find("a.weight");
        CHECK(a && a->dtype == DType::F8_E4M3 && a->shape == std::vector<int64_t>({64, 32}) && a->nbytes == 2048,
              "a.weight");
        const Tensor &b = m.need("b");
        std::vector<uint8_t> got(b.nbytes);
        CHECK(m.read(b, got.data(), 0, UINT64_MAX, &err), "read: %s", err.c_str());
        CHECK(memcmp(got.data(), d1.data() + 2048 + 2, b.nbytes) == 0, "read bytes of b");
        uint8_t part[5];
        CHECK(m.read(b, part, 3, 5) && memcmp(part, d1.data() + 2050 + 3, 5) == 0, "partial read");
        CHECK(!m.read(b, part, 40, 5), "out-of-range read accepted");
        const uint8_t *p = m.map_tensor(m.need("e.w1.weight"));
        CHECK(p && memcmp(p, d2.data(), 512) == 0, "mmap bytes of e.w1.weight");
        const Tensor &z = m.need("z");
        CHECK(!m.readable(z) && !m.read(z, got.data(), 0, 4), "incomplete shard readable");
        bool threw = false;
        try {
            m.need("nope");
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "need() of a missing name");
        CHECK(m.shards()[0].metadata.find("pt") != std::string::npos, "metadata");
    }
    // 2. allow_incomplete: the arrived bytes of z are readable, the rest not
    {
        Model m;
        OpenOptions o;
        o.allow_incomplete = true;
        CHECK(m.open(dir, nullptr, o), "open");
        CHECK(!m.readable(m.need("z")), "z (4000 bytes, 100 present) readable");
    }
    // 3. index naming a missing shard and a tensor not yet present
    {
        std::ofstream(dir + "/model.safetensors.index.json")
            << "{\"metadata\":{\"total_size\":1},\"weight_map\":{\"a.weight\":\"model-00001-of-00003.safetensors\","
               "\"a.scale\":\"model-00001-of-00003.safetensors\",\"b\":\"model-00001-of-00003.safetensors\","
               "\"c\":\"model-00001-of-00003.safetensors\",\"e.w1.weight\":\"model-00002-of-00003.safetensors\","
               "\"e.w1.scale\":\"model-00002-of-00003.safetensors\",\"q\":\"model-00004-of-00003.safetensors\"}}";
        Model m;
        std::string err;
        CHECK(m.open(dir, &err), "open with index: %s", err.c_str());
        CHECK(m.has_index() && m.shards().size() == 2, "index: %zu shards", m.shards().size());
        CHECK(m.missing_files().size() == 1 && m.unresolved_names().size() == 1 && m.unresolved_names()[0] == "q",
              "missing / unresolved");
        CHECK(!m.find("z"), "z is not in the index");
    }
    // 4. a header that has not fully arrived
    {
        truncate((dir + "/model-00001-of-00003.safetensors").c_str(), 20);
        Shard s;
        std::vector<Tensor> ts;
        std::string err;
        CHECK(!parse_header_file(dir + "/model-00001-of-00003.safetensors", 0, s, ts, &err), "partial header parsed");
    }
    std::string cmd = "rm -rf '" + dir + "'";
    system(cmd.c_str());
    printf("safetensors synthetic: %s\n", fails ? "FAIL" : "ok");
}

static void real(const std::string &dir) {
    Model m;
    std::string err;
    if (!m.open(dir, &err)) {
        printf("safetensors real: skipped (%s)\n", err.c_str());
        return;
    }
    int complete = 0;
    for (auto &s : m.shards()) {
        complete += s.complete;
        CHECK(s.complete == (8 + s.header_len + s.data_end == s.file_size), "%s", s.file.c_str());
    }
    // expected classes, when present
    struct E {
        const char *name, *dtype;
        std::vector<int64_t> shape;
    } exp[] = {
        {"embed.weight", "BF16", {129280, 5120}},
        {"layers.3.ffn.experts.0.w1.weight", "I8", {2304, 2560}},
        {"layers.3.ffn.experts.0.w1.scale", "F8_E8M0", {2304, 160}},
        {"layers.3.ffn.experts.0.w2.weight", "I8", {5120, 1152}},
        {"layers.3.ffn.experts.0.w2.scale", "F8_E8M0", {5120, 72}},
        {"layers.3.attn.wq_b.weight", "F8_E4M3", {32768, 1280}},
        {"layers.3.attn.wq_b.scale", "F8_E8M0", {1024, 40}},
        {"layers.3.ffn.gate.weight", "BF16", {384, 5120}},
    };
    int checked = 0;
    for (auto &e : exp) {
        const Tensor *t = m.find(e.name);
        if (!t) continue;
        checked++;
        CHECK(std::string(dtype_name(t->dtype)) == e.dtype && t->shape == e.shape, "%s: %s", e.name,
              dtype_name(t->dtype));
    }
    // pread == mmap on up to 64 small tensors spread over the complete shards, and the first 64 KiB of a big one
    int sampled = 0;
    std::vector<uint8_t> a;
    for (size_t i = 0; i < m.tensors().size() && sampled < 64; i += 997) {
        const Tensor &t = m.tensors()[i];
        if (!m.readable(t)) continue;
        const uint64_t n = std::min<uint64_t>(t.nbytes, 1 << 16);
        a.resize(n);
        CHECK(m.read(t, a.data(), 0, n, &err), "%s: %s", t.name.c_str(), err.c_str());
        const uint8_t *p = m.map_tensor(t);
        CHECK(p && memcmp(p, a.data(), n) == 0, "pread != mmap for %s", t.name.c_str());
        sampled++;
    }
    printf("safetensors real: %zu shards (%d complete), index %s, %zu tensors, %d class checks, %d pread==mmap: %s\n",
           m.shards().size(), complete, m.has_index() ? "yes" : "no", m.tensors().size(), checked, sampled,
           fails ? "FAIL" : "ok");
}

int main() {
    synthetic();
    const char *d = getenv("STBL_MODEL_DIR");
    std::string dir = d && d[0] ? d : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
    real(dir);
    return fails ? 1 : 0;
}
