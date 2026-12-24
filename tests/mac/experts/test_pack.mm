// test_pack: the packed copy on a synthetic two-layer checkpoint laid out like the real one: pack, check, read through
// PackedSource and the cache (one aligned read, no move), CRC checks catching corruption, a broken file refused.
#import <Metal/Metal.h>

#include "../../../stbl/mac/experts/cache.h"
#include "../../../stbl/mac/experts/pack.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace stbl::mac::experts;
static int fails = 0;
#define CHECK(c)                                                                          \
  do {                                                                                    \
    if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; }    \
  } while (0)

// layers 0 and 1, 3 experts each, in one shard: all scales first, then all weights (the checkpoint's order).
static void write_shard(const std::string& path) {
  struct T { std::string name, shape; uint64_t n; };
  std::vector<T> ts;
  ts.push_back({"layers.0.ffn.gate.bias", "[384]", 1540});  // odd size: the data after it is misaligned
  for (int kind = 0; kind < 2; ++kind)
    for (int l = 0; l < 2; ++l)
      for (int e = 0; e < 3; ++e)
        for (int w : {1, 2, 3}) {
          std::string base = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".w" + std::to_string(w);
          if (kind == 0) ts.push_back({base + ".scale", w == 2 ? "[5120,72]" : "[2304,160]", w == 2 ? kS2Bytes : kS13Bytes});
          else ts.push_back({base + ".weight", w == 2 ? "[5120,1152]" : "[2304,2560]", w == 2 ? kW2Bytes : kW13Bytes});
        }
  std::string h = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    h += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" +
         (ts[i].name.find("scale") != std::string::npos ? "F8_E8M0" : ts[i].name.find("bias") != std::string::npos ? "F32" : "I8") +
         "\",\"shape\":" + ts[i].shape + ",\"data_offsets\":[" + std::to_string(off) + "," +
         std::to_string(off + ts[i].n) + "]}";
    off += ts[i].n;
  }
  h += "}";
  FILE* f = fopen(path.c_str(), "wb");
  uint64_t n = h.size();
  fwrite(&n, 8, 1, f);
  fwrite(h.data(), 1, n, f);
  for (size_t i = 0; i < ts.size(); ++i) {
    std::vector<uint8_t> b(ts[i].n);
    for (size_t j = 0; j < b.size(); ++j) b[j] = (uint8_t)(i * 37 + j * 11 + (j >> 7));
    fwrite(b.data(), 1, b.size(), f);
  }
  fclose(f);
}

// The expected slot for (layer, expert): each named tensor at its SlotOffsets place, zeros elsewhere.
static std::vector<uint8_t> expected_slot(const std::string& shard, int l, int e) {
  std::vector<StTensor> ts;
  uint64_t end;
  std::string err;
  read_safetensors_header(shard, &ts, &end, &err);
  std::vector<uint8_t> slot(kSlotBytes, 0);
  const char* names[6] = {"w1.weight", "w2.weight", "w3.weight", "w1.scale", "w2.scale", "w3.scale"};
  const uint64_t off[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                           SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  int fd = open(shard.c_str(), O_RDONLY);
  std::string pre = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
  for (int k = 0; k < 6; ++k)
    for (auto& t : ts)
      if (t.name == pre + names[k]) pread(fd, slot.data() + off[k], t.end - t.begin, t.begin);
  close(fd);
  return slot;
}

int main() {
  @autoreleasepool {
    std::string tmp = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/test_pack";
    system(("rm -rf " + tmp + " && mkdir -p " + tmp + "/ckpt").c_str());
    std::string shard = tmp + "/ckpt/model-00001-of-00001.safetensors";
    write_shard(shard);
    CheckpointMap m = scan_checkpoint(tmp + "/ckpt");
    CHECK(m.n_two_extent == 6 && m.problems.empty());
    // The extents are misaligned (so the packer's aligned read + move is exercised).
    CHECK(m.find(0, 0)->ext[0].off % kDirectAlign != 0);

    std::string out = default_pack_dir(tmp + "/ckpt");
    CHECK(out == tmp + "/ckpt.mac-experts");
    PackStats st;
    std::string err;
    CHECK(pack_checkpoint(m, out, "test-rev", 0, 2, 3, &st, &err));
    CHECK(st.experts == 6 && st.mismatches == 0 && st.bytes_written == 6 * kSlotBytes);
    PackHeader h;
    CHECK(read_pack_header(pack_file(out, 0), &h, true, &err));
    CHECK(h.group == 0 && h.n_experts == 3 && std::string(h.source_rev) == "test-rev");
    CHECK(access((pack_file(out, 0) + ".tmp").c_str(), F_OK) != 0);

    // The packed bytes are the slot the cache would build: tensors at SlotOffsets, zero gaps.
    int fd = open(pack_file(out, 1).c_str(), O_RDONLY);
    std::vector<uint8_t> b(kSlotBytes);
    for (int e = 0; e < 3; ++e) {
      pread(fd, b.data(), kSlotBytes, kPackHeaderBytes + e * kSlotBytes);
      CHECK(b == expected_slot(shard, 1, e));
    }
    close(fd);

    // Through PackedSource and the cache: one aligned extent per expert, no moves, contents right, CRC checked.
    PackedSource ps;
    CHECK(ps.open(out, {3, 3}, true, &err));
    auto ex = ps.extents(1, 2);
    CHECK(ex.size() == 1 && ex[0].off % kDirectAlign == 0 && ex[0].len == kSlotBytes && ex[0].dst == 0);
    CHECK(ps.extents(2, 0).empty() && ps.extents(0, 3).empty());
    CacheConfig cfg;
    cfg.slots = 6;
    cfg.max_layers = 2;
    cfg.max_experts = 384;
    cfg.verify_crc = true;
    auto c = ExpertCache::create(cfg, &ps, &err);
    int ids[3] = {0, 1, 2};
    for (int l = 0; l < 2; ++l) {
      Lease le = c->acquire(l, ids, 3);
      CHECK(c->wait(le));
      for (int i = 0; i < 3; ++i)
        CHECK(memcmp(c->slot_data(le.slots[i]), expected_slot(shard, l, i).data(), kSlotBytes) == 0);
      c->release(le);
    }
    auto s = c->stats();
    CHECK(s.bytes_read == 6 * kSlotBytes && s.crc_errors == 0 && s.read_errors == 0);
    // Without the CRC check the reader threads do nothing after the read: no move.
    cfg.verify_crc = false;
    auto c0 = ExpertCache::create(cfg, &ps, &err);
    Lease l0 = c0->acquire(0, ids, 3);
    CHECK(c0->wait(l0) && c0->stats().move_seconds == 0);
    CHECK(memcmp(c0->slot_data(l0.slots[2]), expected_slot(shard, 0, 2).data(), kSlotBytes) == 0);
    c0->release(l0);
    cfg.verify_crc = true;
    printf("packed: 6 experts packed, read back, and served by the cache with one aligned read each (%s)\n",
           s.str().c_str());

    // A flipped byte in an expert: the header check passes, the deep check and the cache's CRC check do not.
    {
      int wfd = open(pack_file(out, 1).c_str(), O_RDWR);
      uint8_t x;
      pread(wfd, &x, 1, kPackHeaderBytes + kSlotBytes + 12345);
      x ^= 0x40;
      pwrite(wfd, &x, 1, kPackHeaderBytes + kSlotBytes + 12345);
      close(wfd);
    }
    CHECK(read_pack_header(pack_file(out, 1), &h, false, &err));
    CHECK(!read_pack_header(pack_file(out, 1), &h, true, &err));
    PackedSource ps2;
    CHECK(ps2.open(out, {3, 3}, true, &err));
    auto c2 = ExpertCache::create(cfg, &ps2, &err);
    Lease bad = c2->acquire(1, ids + 1, 1);
    CHECK(!c2->wait(bad) && c2->stats().crc_errors == 1 && !c2->cached(1, 1));
    c2->release(bad);
    printf("corruption: a flipped byte fails the deep check and the cache's CRC check\n");

    // A damaged header, a short file, a wrong expert count, a missing group: refused.
    {
      int wfd = open(pack_file(out, 0).c_str(), O_RDWR);
      uint8_t x = 0xff;
      pwrite(wfd, &x, 1, 300);  // inside the source path
      close(wfd);
    }
    CHECK(!read_pack_header(pack_file(out, 0), &h, false, &err));
    CHECK(err.find("header CRC") != std::string::npos);
    truncate(pack_file(out, 1).c_str(), kPackHeaderBytes + 2 * kSlotBytes);
    CHECK(!read_pack_header(pack_file(out, 1), &h, false, &err));
    PackedSource ps3;
    CHECK(!ps3.open(out, {3, 3}, true, &err));
    // Repack group 0 and 1, then ask for 3 groups: the third is missing.
    CHECK(pack_checkpoint(m, out, "test-rev", 0, 2, 2, &st, &err));
    PackedSource ps4;
    CHECK(!ps4.open(out, {3, 3, 3}, true, &err));
    PackedSource ps5;
    CHECK(!ps5.open(out, {3, 4}, true, &err));
    PackedSource ps6;
    CHECK(ps6.open(out, {3, 3}, true, &err));
    printf("refused: damaged header, short file, missing group, wrong expert count\n");
    system(("rm -rf " + tmp).c_str());
  }
  printf(fails ? "test_pack: FAILED (%d)\n" : "test_pack: OK\n", fails);
  return fails ? 1 : 0;
}
