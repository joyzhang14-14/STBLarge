// stbl/mac/core/inspect: prints the checkpoint's tensor classes (dtype, shape, count, bytes) summed by category, and the
// shard completeness. Layer and expert indices are folded (layers.L., experts.E.) so each class is one line.
//
//   inspect <model dir> [--shards] [--names] [--scales] [--extra <file>...]
//     --shards  one line per shard (header length, data end, file size, complete)
//     --names   every tensor (unfolded)
//     --scales  histogram of UE8M0 scale codes over the scale tensors of complete shards (min / max code, 0 and 255
//               counts) and of the FP4 nibbles of one routed expert, as a sanity check of the formats
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "safetensors.h"

using namespace stbl::mac::st;

static std::string category(const std::string &n) {
    auto has = [&](const char *s) { return n.find(s) != std::string::npos; };
    if (n.rfind("vision.", 0) == 0 || n.rfind("aligner.", 0) == 0 || n.rfind("image_", 0) == 0) return "vision";
    if (n.rfind("mtp.", 0) == 0) {
        if (has(".experts.")) return "dspark routed experts";
        return "dspark";
    }
    if (n.rfind("embed.", 0) == 0) return "embedding";
    if (n.rfind("head.", 0) == 0 || n.rfind("norm.", 0) == 0 || n.rfind("hc_head", 0) == 0) return "head";
    if (has(".engram.")) return "engram";
    if (has(".ffn.experts.")) {
        if (has(".w1.weight")) return "routed expert w1 (gate)";
        if (has(".w3.weight")) return "routed expert w3 (up)";
        if (has(".w2.weight")) return "routed expert w2 (down)";
        if (has(".w1.scale")) return "routed expert w1 scale";
        if (has(".w3.scale")) return "routed expert w3 scale";
        if (has(".w2.scale")) return "routed expert w2 scale";
        return "routed expert other";
    }
    if (has(".ffn.shared_experts.")) return "shared expert";
    if (has(".ffn.gate.")) return "router";
    if (has(".hc_")) return "mHC";
    if (has(".attn.indexer.") || has(".indexer.")) return "attention indexer";
    if (has(".attn.compressor.") || has(".compressor.")) return "attention compressor";
    if (has(".attn.") || has("attn_norm")) return "dense attention";
    if (has("ffn_norm")) return "norms (ffn)";
    return "other";
}

static std::string fold(const std::string &n) {
    static const std::regex ex(R"(\.experts\.\d+\.)"), ly(R"((^|\.)layers\.\d+\.)"), mt(R"(^mtp\.\d+\.)"),
        vb(R"(blocks\.\d+\.)");
    std::string s = std::regex_replace(n, ex, ".experts.E.");
    s = std::regex_replace(s, ly, "$1layers.L.");
    s = std::regex_replace(s, mt, "mtp.M.");
    s = std::regex_replace(s, vb, "blocks.B.");
    return s;
}

static std::string shape_str(const std::vector<int64_t> &sh) {
    std::string s = "[";
    for (size_t i = 0; i < sh.size(); i++) s += (i ? "," : "") + std::to_string(sh[i]);
    return s + "]";
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: inspect <model dir> [--shards] [--names] [--scales] [--extra file...]\n");
        return 2;
    }
    bool shards = false, names = false, scales = false;
    OpenOptions oo;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--shards")) shards = true;
        else if (!strcmp(argv[i], "--names")) names = true;
        else if (!strcmp(argv[i], "--scales")) scales = true;
        else if (!strcmp(argv[i], "--extra")) {
            while (i + 1 < argc && argv[i + 1][0] != '-') oo.extra_files.push_back(argv[++i]);
        }
    }
    Model m;
    std::string err;
    if (!m.open(argv[1], &err, oo)) {
        fprintf(stderr, "inspect: %s\n", err.c_str());
        return 1;
    }
    int ncomplete = 0;
    uint64_t on_disk = 0;
    for (auto &s : m.shards()) ncomplete += s.complete, on_disk += s.file_size;
    printf("model %s: index.json %s, %zu shard headers read (%d complete), %zu tensors, %.2f GB on disk\n",
           m.dir().c_str(), m.has_index() ? "yes" : "NO (shards scanned)", m.shards().size(), ncomplete,
           m.tensors().size(), on_disk / 1e9);
    if (!m.missing_files().empty()) printf("  missing shard files: %zu\n", m.missing_files().size());
    if (!m.unresolved_names().empty())
        printf("  index names without a readable header: %zu (e.g. %s)\n", m.unresolved_names().size(),
               m.unresolved_names()[0].c_str());
    if (shards) {
        printf("\nshards:\n");
        for (auto &s : m.shards())
            printf("  %-36s header %8llu  data_end %13llu  size %13llu  %s\n", s.file.c_str(),
                   (unsigned long long)s.header_len, (unsigned long long)s.data_end, (unsigned long long)s.file_size,
                   s.complete ? "complete" : "INCOMPLETE");
    }

    struct Cls {
        std::string cat;
        int64_t count = 0;
        uint64_t bytes = 0;
        std::set<int> shards;
    };
    std::map<std::string, Cls> cls;  // key: folded name | dtype | shape
    std::map<std::string, std::pair<int64_t, uint64_t>> cat_sum;
    uint64_t total = 0;
    for (auto &t : m.tensors()) {
        const std::string key = fold(t.name) + "|" + dtype_name(t.dtype) + "|" + shape_str(t.shape);
        Cls &c = cls[key];
        c.cat = category(t.name);
        c.count++;
        c.bytes += t.nbytes;
        c.shards.insert(t.shard);
        cat_sum[c.cat].first++;
        cat_sum[c.cat].second += t.nbytes;
        total += t.nbytes;
    }
    printf("\nby category (tensors, GB):\n");
    for (auto &kv : cat_sum)
        printf("  %-28s %8lld %10.3f\n", kv.first.c_str(), (long long)kv.second.first, kv.second.second / 1e9);
    printf("  %-28s %8zu %10.3f\n", "TOTAL", m.tensors().size(), total / 1e9);

    printf("\nclasses (category | folded name | dtype | shape | count | MB total):\n");
    std::vector<std::pair<std::string, const Cls *>> v;
    for (auto &kv : cls) v.push_back({kv.second.cat + "\x01" + kv.first, &kv.second});
    std::sort(v.begin(), v.end());
    std::string last;
    for (auto &[k, c] : v) {
        if (c->cat != last) printf("[%s]\n", c->cat.c_str()), last = c->cat;
        const std::string key = k.substr(k.find('\x01') + 1);
        size_t a = key.find('|'), b = key.find('|', a + 1);
        printf("  %-58s %-8s %-16s x%-6lld %12.3f\n", key.substr(0, a).c_str(), key.substr(a + 1, b - a - 1).c_str(),
               key.substr(b + 1).c_str(), (long long)c->count, c->bytes / 1e6);
    }
    if (names) {
        printf("\nall tensors:\n");
        for (auto &t : m.tensors())
            printf("  %s %s %s shard=%s off=%llu bytes=%llu\n", t.name.c_str(), dtype_name(t.dtype),
                   shape_str(t.shape).c_str(), m.shards()[t.shard].file.c_str(), (unsigned long long)t.offset,
                   (unsigned long long)t.nbytes);
    }
    if (scales) {
        // UE8M0 code ranges by category (complete shards only; reads each scale tensor fully: small).
        std::map<std::string, std::vector<uint64_t>> hist;
        std::vector<uint8_t> buf;
        for (auto &t : m.tensors()) {
            if (t.dtype != DType::F8_E8M0 || !m.readable(t)) continue;
            buf.resize(t.nbytes);
            if (!m.read(t, buf.data())) continue;
            auto &h = hist[category(t.name)];
            h.resize(256);
            for (uint8_t x : buf) h[x]++;
        }
        printf("\nUE8M0 scale codes (complete shards): category: min max  n(0) n(255)  [2^(min-127), 2^(max-127)]\n");
        for (auto &kv : hist) {
            int lo = -1, hi = -1;
            for (int i = 0; i < 256; i++)
                if (kv.second[i]) {
                    if (lo < 0) lo = i;
                    hi = i;
                }
            printf("  %-28s %3d %3d  %llu %llu  [2^%d, 2^%d]\n", kv.first.c_str(), lo, hi,
                   (unsigned long long)kv.second[0], (unsigned long long)kv.second[255], lo - 127, hi - 127);
        }
        // FP4 nibble histogram of the first readable routed expert w1
        for (auto &t : m.tensors()) {
            if (t.name.find(".ffn.experts.") == std::string::npos || t.name.find(".w1.weight") == std::string::npos ||
                !m.readable(t))
                continue;
            buf.resize(t.nbytes);
            if (!m.read(t, buf.data())) break;
            uint64_t lo[16] = {}, hi[16] = {};
            for (uint8_t x : buf) lo[x & 15]++, hi[x >> 4]++;
            printf("\nFP4 nibble histogram of %s (low nibble | high nibble):\n", t.name.c_str());
            for (int i = 0; i < 16; i++) printf("  code %2d: %10llu | %10llu\n", i, (unsigned long long)lo[i], (unsigned long long)hi[i]);
            break;
        }
        // FP8 E4M3 code histogram of one dense weight: NaN codes (0x7F/0xFF) should not occur
        for (auto &t : m.tensors()) {
            if (t.dtype != DType::F8_E4M3 || !m.readable(t)) continue;
            buf.resize(t.nbytes);
            if (!m.read(t, buf.data())) break;
            uint64_t nan = 0, negz = 0, maxmag = 0;
            for (uint8_t x : buf) nan += (x & 0x7F) == 0x7F, negz += x == 0x80, maxmag = std::max<uint64_t>(maxmag, x & 0x7F);
            printf("\nFP8 E4M3 %s: NaN codes %llu, -0 codes %llu, largest magnitude code 0x%02llx\n", t.name.c_str(),
                   (unsigned long long)nan, (unsigned long long)negz, (unsigned long long)maxmag);
            break;
        }
    }
    return 0;
}
