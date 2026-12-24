// pack: writes the packed copy of the routed experts (pack.h) from the checkpoint's shards, or checks one.
//
//   pack [--dir CHECKPOINT] [--out DIR] [--groups A-B] [--threads N] [--rev R]   write groups A..B-1 (default all 43)
//   pack --check [--out DIR] [--deep]                                   check every group file's header (deep: CRCs)
//
// The checkpoint is only read. Output: DIR/group-GG.bin (default CHECKPOINT.mac-experts), 7.23 GB per main layer.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>

#include "pack.h"

using namespace stbl::mac::experts;

static std::string source_rev(const std::string& dir) {
  // The Hugging Face snapshot id the download recorded (.cache/huggingface/trees/<rev>.json), if any.
  std::string t = dir + "/.cache/huggingface/trees";
  std::string rev;
  if (DIR* d = opendir(t.c_str())) {
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0) rev = n.substr(0, n.size() - 5);
    }
    closedir(d);
  }
  return rev;
}

int main(int argc, char** argv) {
  std::string dir = std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214", out, rev;
  int g0 = 0, g1 = -1, threads = 6;
  bool check = false, deep = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
    else if (a == "--groups" && i + 1 < argc) { sscanf(argv[++i], "%d-%d", &g0, &g1); }
    else if (a == "--rev" && i + 1 < argc) rev = argv[++i];
    else if (a == "--check") check = true;
    else if (a == "--deep") deep = true;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (out.empty()) out = default_pack_dir(dir);
  std::string err;
  if (check) {
    int bad = 0, n = 0;
    for (int g = 0; g < 64; ++g) {
      PackHeader h;
      std::string p = pack_file(out, g);
      if (access(p.c_str(), F_OK) != 0) continue;
      ++n;
      if (!read_pack_header(p, &h, deep, &err)) { fprintf(stderr, "BAD %s\n", err.c_str()); ++bad; }
      else printf("ok %s: group %u, %u experts, rev %s%s\n", p.c_str(), h.group, h.n_experts, h.source_rev,
                  deep ? ", all CRCs match" : "");
    }
    printf("%d group files, %d bad\n", n, bad);
    return bad || !n ? 1 : 0;
  }
  if (rev.empty()) rev = source_rev(dir);
  CheckpointMap m = scan_checkpoint(dir);
  if (g1 < 0) g1 = m.layer.empty() ? 0 : m.layer.rbegin()->first + 1;
  printf("pack: %s -> %s, groups %d..%d, %d threads, rev %s\n", dir.c_str(), out.c_str(), g0, g1 - 1, threads, rev.c_str());
  PackStats st;
  if (!pack_checkpoint(m, out, rev, g0, g1, threads, &st, &err)) {
    fprintf(stderr, "pack failed: %s\n", err.c_str());
    return 1;
  }
  printf("pack: %llu experts, %.1f GB written and read back in %.1f s (%.2f GB/s), %llu mismatches\n",
         (unsigned long long)st.experts, st.bytes_written / 1e9, st.seconds, st.bytes_written / 1e9 / st.seconds,
         (unsigned long long)st.mismatches);
  return 0;
}
