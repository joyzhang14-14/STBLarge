// test_layout: the expert byte map on a synthetic shard laid out like the real checkpoint, then (when present) on the
// real shards in ~/models/DeepSeek-V4.1-Flash-1214: every expert is 2 extents of 17,694,720 + 1,105,920 bytes, and
// the bytes read through the map equal the bytes of each named tensor.
#include "../../../stbl/mac/experts/layout.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace stbl::mac::experts;
static int fails = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } \
  } while (0)

// Writes a shard with 3 experts of layer 5 in the checkpoint's order: all scales first, then all weights, experts in
// lexicographic name order (0, 1, 2 here), plus an unrelated tensor. Contents: byte = hash(tensor index, position).
static std::string write_synth(const std::string& dir) {
  std::string path = dir + "/model-00001-of-00001.safetensors";
  struct T { std::string name, dtype, shape; uint64_t n; };
  std::vector<T> ts;
  ts.push_back({"layers.5.ffn.gate.bias", "F32", "[384]", 1536});
  for (int e = 0; e < 3; ++e)
    for (int w : {1, 2, 3})
      ts.push_back({"layers.5.ffn.experts." + std::to_string(e) + ".w" + std::to_string(w) + ".scale", "F8_E8M0",
                    w == 2 ? "[5120,72]" : "[2304,160]", w == 2 ? kS2Bytes : kS13Bytes});
  for (int e = 0; e < 3; ++e)
    for (int w : {1, 2, 3})
      ts.push_back({"layers.5.ffn.experts." + std::to_string(e) + ".w" + std::to_string(w) + ".weight", "I8",
                    w == 2 ? "[5120,1152]" : "[2304,2560]", w == 2 ? kW2Bytes : kW13Bytes});
  std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0;
  for (auto& t : ts) {
    h += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape + ",\"data_offsets\":[" +
         std::to_string(off) + "," + std::to_string(off + t.n) + "]}";
    off += t.n;
  }
  h += "}";
  while (h.size() % 8) h += ' ';
  FILE* f = fopen(path.c_str(), "wb");
  uint64_t n = h.size();
  fwrite(&n, 8, 1, f);
  fwrite(h.data(), 1, n, f);
  for (size_t i = 0; i < ts.size(); ++i) {
    std::vector<uint8_t> b(ts[i].n);
    for (size_t j = 0; j < b.size(); ++j) b[j] = (uint8_t)(i * 131 + j * 7 + (j >> 9));
    fwrite(b.data(), 1, b.size(), f);
  }
  fclose(f);
  return path;
}

// Reads one expert through the map into a slot-shaped buffer.
static std::vector<uint8_t> read_expert(const CheckpointMap& m, const ExpertExtents& x) {
  std::vector<uint8_t> slot(kSlotBytes, 0);
  for (auto& e : x.ext) {
    int fd = open(m.files[e.file].c_str(), O_RDONLY);
    size_t got = 0;
    while (got < e.len) {
      ssize_t r = pread(fd, slot.data() + e.dst + got, e.len - got, e.off + got);
      if (r <= 0) break;
      got += r;
    }
    close(fd);
  }
  return slot;
}

// Compares the slot with each tensor read by name from the header.
static void check_against_tensors(const CheckpointMap& m, int file, int layer, int e, const std::vector<uint8_t>& slot) {
  std::vector<StTensor> ts;
  uint64_t end;
  std::string err;
  CHECK(read_safetensors_header(m.files[file], &ts, &end, &err));
  const char* names[6] = {"w1.weight", "w2.weight", "w3.weight", "w1.scale", "w2.scale", "w3.scale"};
  const uint64_t dst[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                           SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  std::string pre = (layer >= kLayers ? "mtp." + std::to_string(layer - kLayers) : "layers." + std::to_string(layer)) +
                    ".ffn.experts." + std::to_string(e) + ".";
  int fd = open(m.files[file].c_str(), O_RDONLY);
  for (int k = 0; k < 6; ++k) {
    bool found = false;
    for (auto& t : ts) {
      if (t.name != pre + names[k]) continue;
      found = true;
      std::vector<uint8_t> b(t.end - t.begin);
      CHECK(pread(fd, b.data(), b.size(), t.begin) == (ssize_t)b.size());
      CHECK(memcmp(b.data(), slot.data() + dst[k], b.size()) == 0);
    }
    CHECK(found);
  }
  close(fd);
}

int main() {
  // 1. Synthetic shard.
  std::string dir = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test_layout_synth";
  system(("rm -rf " + dir + " && mkdir -p " + dir).c_str());
  write_synth(dir);
  CheckpointMap m = scan_checkpoint(dir);
  CHECK(m.problems.empty());
  CHECK(m.n_two_extent == 3 && m.n_split == 0);
  CHECK(m.file_complete.size() == 1 && m.file_complete[0]);
  for (int e = 0; e < 3; ++e) {
    const ExpertExtents* x = m.find(5, e);
    CHECK(x && x->ext.size() == 2);
    if (!x) continue;
    CHECK(x->ext[0].len == 3 * kW13Bytes && x->ext[1].len == 3 * kS13Bytes && x->ext[1].dst == SlotOffsets::s1);
    check_against_tensors(m, 0, 5, e, read_expert(m, *x));
  }
  CHECK(m.find(5, 3) == nullptr && m.find(4, 0) == nullptr);
  printf("synthetic shard: 3 experts, 2 extents each, bytes match the named tensors\n");
  system(("rm -rf " + dir).c_str());

  // 2. The real checkpoint, if any shard is down.
  std::string real = std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
  CheckpointMap r = scan_checkpoint(real);
  if (r.files.empty()) {
    printf("real checkpoint: not found, skipped\n");
  } else {
    int complete = 0;
    for (bool c : r.file_complete) complete += c;
    printf("real checkpoint: %zu shards (%d complete), %zu expert layers seen, %d experts as 2 extents, %d split, "
           "%d complete layers, %zu problems\n",
           r.files.size(), complete, r.layer.size(), r.n_two_extent, r.n_split, r.complete_layers(), r.problems.size());
    for (size_t i = 0; i < r.problems.size() && i < 5; ++i) printf("  problem: %s\n", r.problems[i].c_str());
    CHECK(r.n_split == 0);
    // Check bytes of a few experts in complete shards.
    int checked = 0;
    for (auto& [l, v] : r.layer) {
      for (int e : {0, 1, 2, 191, 383}) {
        if (e >= (int)v.size() || !v[e].present() || !r.file_complete[v[e].ext[0].file]) continue;
        CHECK(v[e].ext.size() == 2);
        check_against_tensors(r, v[e].ext[0].file, l, e, read_expert(r, v[e]));
        ++checked;
      }
      if (checked >= 10) break;
    }
    printf("real checkpoint: %d experts read through the map match their named tensors\n", checked);
  }
  printf(fails ? "test_layout: FAILED (%d)\n" : "test_layout: OK\n", fails);
  return fails ? 1 : 0;
}
