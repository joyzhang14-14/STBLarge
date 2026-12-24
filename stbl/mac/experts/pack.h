// The packed copy of the routed experts: one file per expert group (main layers 0..39, drafter mtp.0..2 = groups
// 40..42) in a directory next to the checkpoint (default `<checkpoint>.mac-experts/`), each expert stored exactly as a
// cache slot (layout.h: w1 | w2 | w3 | gap | s1 | s2 | s3 | gap, kSlotBytes = 18,825,216 bytes, 16 KiB-aligned), so the
// cache fills a slot with one aligned F_NOCACHE pread and no move.
//
// group-GG.bin:
//   [0, 16384)            PackHeader (below), zero-padded
//   [16384 + e * slot)    expert e, kSlotBytes bytes (the gaps are zeros)
// The header is written last (the data first, under a .tmp name, then the header, fsync, rename), so a file with a
// valid header is complete. Every expert's CRC32C (over its kSlotBytes) is in the header; `pack` checks each written
// expert by reading it back and comparing with the bytes it read from the shards.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "cache.h"
#include "layout.h"

namespace stbl::mac::experts {

constexpr char kPackMagic[8] = {'S', 'T', 'B', 'L', 'M', 'X', 'P', '1'};
constexpr uint32_t kPackVersion = 1;
constexpr uint64_t kPackHeaderBytes = 16384;
constexpr int kPackMaxExperts = 384;

struct PackEntry {
  uint64_t offset;  // byte offset of the expert in the file
  uint32_t bytes;   // kSlotBytes
  uint32_t crc;     // CRC32C of those bytes
};

struct PackHeader {
  char magic[8];
  uint32_t version;
  uint32_t group;           // 0..39 layers.G, 40.. mtp.(G-40)
  uint32_t n_experts;
  uint32_t header_bytes;    // kPackHeaderBytes
  uint64_t slot_bytes;      // kSlotBytes
  uint64_t expert_bytes;    // kExpertBytes (payload without gaps)
  uint64_t tensor_off[6];   // SlotOffsets w1 w2 w3 s1 s2 s3
  uint64_t tensor_bytes[6]; // kW13Bytes kW2Bytes kW13Bytes kS13Bytes kS2Bytes kS13Bytes
  char source[256];         // the checkpoint directory it was packed from
  char source_rev[64];      // its revision (config / HF snapshot id, if known)
  PackEntry entry[kPackMaxExperts];
  uint32_t header_crc;      // CRC32C of this struct with header_crc = 0
};
static_assert(sizeof(PackHeader) <= kPackHeaderBytes, "header fits its page");

std::string default_pack_dir(const std::string& checkpoint_dir);  // checkpoint_dir + ".mac-experts"
std::string pack_file(const std::string& pack_dir, int group);    // pack_dir/group-GG.bin

// Reads and checks a group file's header (magic, version, sizes, slot layout, header CRC, file size). With `deep`, also
// reads every expert and checks its CRC (a full read of the file).
bool read_pack_header(const std::string& path, PackHeader* h, bool deep, std::string* err);

// Packs the groups [g0, g1) of `map` into `pack_dir`. threads workers; each expert is read from the shards (aligned
// reads + move, as the cache does), written with F_NOCACHE, read back and compared byte for byte. Progress to stderr.
struct PackStats {
  uint64_t experts = 0, bytes_written = 0, mismatches = 0;
  double seconds = 0;
};
bool pack_checkpoint(const CheckpointMap& map, const std::string& pack_dir, const std::string& source_rev, int g0,
                     int g1, int threads, PackStats* st, std::string* err);

// Reads one expert from the shards into a slot-shaped buffer (kSlotBytes, page-aligned), with 4 KiB-aligned F_NOCACHE
// reads and moves; gaps zeroed. fds: per file of the map, opened with F_NOCACHE.
bool read_expert_from_shards(const std::vector<Extent>& ext, const std::vector<int>& fds, uint8_t* slot,
                             std::string* err);

// The packed copy as an ExpertSource: one aligned extent of kSlotBytes per expert. open() checks every group file's
// header; groups / experts: the counts it must hold (e.g. 43 groups, 384 or 128 experts).
class PackedSource : public ExpertSource {
 public:
  bool open(const std::string& pack_dir, const std::vector<int>& experts_per_group, bool nocache, std::string* err);
  ~PackedSource() override;
  std::vector<Extent> extents(int layer, int expert) const override;
  int fd(int file) const override { return fds_[file]; }
  uint32_t crc(int layer, int expert) const override;

 private:
  std::vector<int> fds_;
  std::vector<PackHeader> hdr_;
};

}  // namespace stbl::mac::experts
