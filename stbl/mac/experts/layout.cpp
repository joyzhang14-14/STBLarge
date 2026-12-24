#include "layout.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <regex>
#include <sys/stat.h>

namespace stbl::mac::experts {

namespace {

// A small JSON reader for safetensors headers: an object of name -> {dtype, shape, data_offsets} (and __metadata__).
struct P {
  const char* s;
  const char* e;
  bool ok = true;
  void ws() {
    while (s < e && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t')) ++s;
  }
  bool eat(char c) {
    ws();
    if (s < e && *s == c) { ++s; return true; }
    return false;
  }
  std::string str() {
    ws();
    std::string r;
    if (s >= e || *s != '"') { ok = false; return r; }
    ++s;
    while (s < e && *s != '"') {
      if (*s == '\\' && s + 1 < e) { r.push_back(s[1]); s += 2; continue; }
      r.push_back(*s++);
    }
    ++s;
    return r;
  }
  int64_t num() {
    ws();
    char* end = nullptr;
    long long v = strtoll(s, &end, 10);
    if (end == s) ok = false;
    s = end;
    return v;
  }
  void skip() {  // skip any value
    ws();
    if (s >= e) { ok = false; return; }
    if (*s == '"') { str(); return; }
    if (*s == '{' || *s == '[') {
      int depth = 0;
      bool in_str = false;
      for (; s < e; ++s) {
        if (in_str) { if (*s == '\\') ++s; else if (*s == '"') in_str = false; continue; }
        if (*s == '"') in_str = true;
        else if (*s == '{' || *s == '[') ++depth;
        else if (*s == '}' || *s == ']') { if (--depth == 0) { ++s; return; } }
      }
      ok = false;
      return;
    }
    while (s < e && *s != ',' && *s != '}' && *s != ']') ++s;
  }
};

}  // namespace

bool read_safetensors_header(const std::string& path, std::vector<StTensor>* out, uint64_t* data_end,
                             std::string* err) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { *err = "cannot open " + path; return false; }
  uint64_t n = 0;
  if (fread(&n, 8, 1, f) != 1 || n == 0 || n > (1ull << 30)) { fclose(f); *err = "bad header length"; return false; }
  std::string h(n, '\0');
  if (fread(h.data(), 1, n, f) != n) { fclose(f); *err = "short header (file still downloading?)"; return false; }
  fclose(f);
  const uint64_t base = 8 + n;
  P p{h.data(), h.data() + h.size()};
  uint64_t last = 0;
  if (!p.eat('{')) { *err = "header is not an object"; return false; }
  while (p.ok && !p.eat('}')) {
    std::string name = p.str();
    if (!p.eat(':')) { p.ok = false; break; }
    if (name == "__metadata__") { p.skip(); p.eat(','); continue; }
    StTensor t;
    t.name = name;
    if (!p.eat('{')) { p.ok = false; break; }
    while (p.ok && !p.eat('}')) {
      std::string k = p.str();
      p.eat(':');
      if (k == "dtype") t.dtype = p.str();
      else if (k == "shape") {
        p.eat('[');
        while (p.ok && !p.eat(']')) { t.shape.push_back(p.num()); p.eat(','); }
      } else if (k == "data_offsets") {
        p.eat('[');
        t.begin = base + p.num();
        p.eat(',');
        t.end = base + p.num();
        p.eat(']');
      } else p.skip();
      p.eat(',');
    }
    last = std::max(last, t.end);
    out->push_back(std::move(t));
    p.eat(',');
  }
  if (!p.ok) { *err = "cannot parse header of " + path; return false; }
  *data_end = std::max(last, base);
  return true;
}

const ExpertExtents* CheckpointMap::find(int l, int e) const {
  auto it = layer.find(l);
  if (it == layer.end() || e < 0 || e >= (int)it->second.size()) return nullptr;
  return it->second[e].present() ? &it->second[e] : nullptr;
}

int CheckpointMap::complete_layers(int n_experts) const {
  int n = 0;
  for (auto& [l, v] : layer) {
    if ((int)v.size() < n_experts) continue;
    bool all = true;
    for (auto& x : v) {
      if (!x.present()) { all = false; break; }
      for (auto& e : x.ext) all = all && file_complete[e.file];
    }
    n += all;
  }
  return n;
}

CheckpointMap scan_checkpoint(const std::string& dir) {
  CheckpointMap m;
  std::vector<std::string> names;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (n.rfind("model-", 0) == 0 && n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0)
        names.push_back(n);
    }
    closedir(d);
  }
  std::sort(names.begin(), names.end());
  static const std::regex re(R"(^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$)");
  // Per expert, the six tensors found: index 0..2 weights w1 w2 w3, 3..5 scales.
  struct Parts { int file = -1; uint64_t b[6] = {}, e[6] = {}; bool have[6] = {}; };
  std::map<std::pair<int, int>, Parts> parts;
  for (auto& n : names) {
    std::string path = dir + "/" + n;
    std::vector<StTensor> ts;
    uint64_t data_end = 0;
    std::string err;
    int fi = (int)m.files.size();
    m.files.push_back(path);
    struct stat st{};
    stat(path.c_str(), &st);
    if (!read_safetensors_header(path, &ts, &data_end, &err)) {
      m.file_complete.push_back(false);
      m.problems.push_back(err);
      continue;
    }
    m.file_complete.push_back((uint64_t)st.st_size == data_end);
    for (auto& t : ts) {
      std::smatch mm;
      if (!std::regex_match(t.name, mm, re)) continue;
      int l = std::stoi(mm[2]) + (mm[1] == "mtp" ? kLayers : 0);
      int e = std::stoi(mm[3]);
      int w = mm[4].str()[1] - '1';
      int k = (mm[5] == "weight" ? 0 : 3) + w;
      auto& p = parts[{l, e}];
      if (p.file >= 0 && p.file != fi) m.problems.push_back(t.name + ": expert split across shards");
      p.file = fi;
      p.b[k] = t.begin;
      p.e[k] = t.end;
      p.have[k] = true;
      const uint64_t want[6] = {kW13Bytes, kW2Bytes, kW13Bytes, kS13Bytes, kS2Bytes, kS13Bytes};
      if (t.end - t.begin != want[k]) m.problems.push_back(t.name + ": unexpected size");
    }
  }
  const uint64_t dst[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                           SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  for (auto& [key, p] : parts) {
    auto& v = m.layer[key.first];
    if ((int)v.size() <= key.second) v.resize(key.second + 1);
    bool all = true;
    for (bool h : p.have) all = all && h;
    if (!all) { m.problems.push_back("layer " + std::to_string(key.first) + " expert " +
                                     std::to_string(key.second) + ": missing tensors"); continue; }
    auto& x = v[key.second].ext;
    bool wcont = p.e[0] == p.b[1] && p.e[1] == p.b[2];
    bool scont = p.e[3] == p.b[4] && p.e[4] == p.b[5];
    if (wcont && scont) {
      x.push_back({p.file, p.b[0], p.e[2] - p.b[0], dst[0]});
      x.push_back({p.file, p.b[3], p.e[5] - p.b[3], dst[3]});
      ++m.n_two_extent;
    } else {
      for (int k = 0; k < 6; ++k) x.push_back({p.file, p.b[k], p.e[k] - p.b[k], dst[k]});
      ++m.n_split;
    }
  }
  return m;
}

}  // namespace stbl::mac::experts
