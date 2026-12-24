// ssd_bench: pread throughput and latency of this Mac's SSD at the sizes the routed experts of
// DeepSeek-V4.1-Flash-1214 have, into page-aligned memory of one shared MTLBuffer.
//
//   ssd_bench make  <file> <GiB>             write a test file (F_NOCACHE, random bytes)
//   ssd_bench run   <file> [--quick]          the matrix: size x threads x pattern x cache mode
//   ssd_bench one   <file> <bytes> <threads> <seq|rand|randu> <nocache 0|1> <rdahead 0|1> <seconds>
//
// Patterns: seq   each thread reads consecutive blocks of `bytes` in its own region of the file;
//           rand  random block-aligned offsets (block = `bytes` rounded up to 16 KiB);
//           randu random offsets with the misalignment the checkpoint's expert extents have
//                 (offset = 16 KiB-aligned + 8 + 8*k, like a safetensors data region).
// Each read lands in its own page-aligned slot of a shared MTLBuffer (slot = round_up(bytes, 16 KiB)),
// rotating over 64 slots, like the expert cache will do.
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int make_file(const char* path, double gib) {
  int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) { perror("open"); return 1; }
  fcntl(fd, F_NOCACHE, 1);
  const size_t chunk = 64ull << 20;
  std::vector<uint64_t> buf(chunk / 8);
  std::mt19937_64 rng(42);
  for (auto& x : buf) x = rng();
  size_t total = (size_t)(gib * (1ull << 30));
  double t0 = now_s();
  for (size_t off = 0; off < total; off += chunk) {
    buf[0] ^= off;  // make chunks differ
    if (pwrite(fd, buf.data(), chunk, off) != (ssize_t)chunk) { perror("pwrite"); return 1; }
  }
  fsync(fd);
  double dt = now_s() - t0;
  printf("wrote %.1f GiB in %.1f s: %.2f GB/s\n", gib, dt, total / dt / 1e9);
  close(fd);
  return 0;
}

// Fraction of 4096 random pages of the file that are in the unified buffer cache (mincore on a read-only mapping).
// A cached page would be served from memory, so a run is only an SSD measurement when this is near 0.
static double cached_fraction(const char* path) {
  int fd = open(path, O_RDONLY);
  struct stat st;
  fstat(fd, &st);
  void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return -1;
  const size_t pg = getpagesize(), npg = st.st_size / pg;
  std::mt19937_64 rng(7);
  int hit = 0, n = 4096;
  for (int i = 0; i < n; ++i) {
    char v = 0;
    mincore((char*)p + (rng() % npg) * pg, pg, &v);
    hit += (v & MINCORE_INCORE) != 0;
  }
  munmap(p, st.st_size);
  return (double)hit / n;
}

struct Result {
  double gbps, p50_ms, p99_ms, max_ms;
  long reads;
};

static Result run_one(id<MTLBuffer> mbuf, const char* path, size_t bytes, int threads, const std::string& pattern,
                      bool nocache, bool rdahead, double seconds) {
  struct stat st;
  stat(path, &st);
  const size_t fsize = st.st_size;
  const size_t kAlign = 16384;
  const size_t slot = (bytes + kAlign - 1) / kAlign * kAlign;
  const size_t nslots = std::min<size_t>(64, mbuf.length / slot);
  uint8_t* base = (uint8_t*)mbuf.contents;
  std::vector<std::vector<double>> lat(threads);
  std::atomic<long> total_bytes{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  double t0 = now_s();
  for (int t = 0; t < threads; ++t) {
    th.emplace_back([&, t] {
      int fd = open(path, O_RDONLY);
      fcntl(fd, F_NOCACHE, nocache ? 1 : 0);
      fcntl(fd, F_RDAHEAD, rdahead ? 1 : 0);
      std::mt19937_64 rng(1234 + t * 7919 + (uint64_t)(t0 * 1e6));
      const size_t nblocks = (fsize - slot - kAlign) / slot;
      const size_t region = nblocks / threads;
      size_t seq_i = (size_t)t * region + (rng() % std::max<size_t>(1, region / 2));
      long i = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        size_t off;
        if (pattern == "seq") {
          off = seq_i * slot;
          if (++seq_i >= (size_t)(t + 1) * region) seq_i = (size_t)t * region;
        } else if (pattern == "rand") {
          off = (rng() % nblocks) * slot;
        } else {  // randu: safetensors-like misalignment (8-byte header length + 8*k)
          off = (rng() % nblocks) * slot + 8 + 8 * (rng() % 64);
        }
        uint8_t* dst = base + ((size_t)(t + threads * i) % nslots) * slot;
        double a = now_s();
        size_t got = 0;
        while (got < bytes) {
          ssize_t r = pread(fd, dst + got, bytes - got, off + got);
          if (r <= 0) { perror("pread"); exit(1); }
          got += r;
        }
        lat[t].push_back((now_s() - a) * 1e3);
        total_bytes += bytes;
        ++i;
      }
      close(fd);
    });
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
  stop = true;
  for (auto& x : th) x.join();
  double dt = now_s() - t0;
  std::vector<double> all;
  for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
  std::sort(all.begin(), all.end());
  Result r{};
  r.reads = all.size();
  r.gbps = total_bytes.load() / dt / 1e9;
  if (!all.empty()) {
    r.p50_ms = all[all.size() / 2];
    r.p99_ms = all[std::min(all.size() - 1, all.size() * 99 / 100)];
    r.max_ms = all.back();
  }
  return r;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) {
      fprintf(stderr, "usage: see header of ssd_bench.mm\n");
      return 2;
    }
    std::string cmd = argv[1];
    const char* path = argv[2];
    if (cmd == "make") return make_file(path, argc > 3 ? atof(argv[3]) : 64);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    // 64 slots of the largest size (18.8 MB -> 18.83 MB slot) = 1.2 GB of shared memory.
    id<MTLBuffer> mbuf = [dev newBufferWithLength:(size_t)64 * 18825216 options:MTLResourceStorageModeShared];
    if (!mbuf) { fprintf(stderr, "no MTLBuffer\n"); return 1; }
    memset(mbuf.contents, 0, mbuf.length);  // fault the pages in first so we time the SSD, not page faults
    printf("%-9s %10s %3s %-5s %2s %2s %8s %8s %8s %8s %7s %7s\n", "size", "bytes", "thr", "pat", "nc", "ra", "GB/s",
           "p50 ms", "p99 ms", "max ms", "reads", "cached");
    auto show = [&](size_t bytes, int thr, const std::string& pat, bool nc, bool ra, double secs, const char* name) {
      double cached = cached_fraction(path);
      Result r = run_one(mbuf, path, bytes, thr, pat, nc, ra, secs);
      printf("%-9s %10zu %3d %-5s %2d %2d %8.2f %8.2f %8.2f %8.2f %7ld %6.1f%%\n", name, bytes, thr, pat.c_str(), nc, ra,
             r.gbps, r.p50_ms, r.p99_ms, r.max_ms, r.reads, cached * 100);
      fflush(stdout);
    };
    if (cmd == "one") {
      show(strtoull(argv[3], 0, 10), atoi(argv[4]), argv[5], atoi(argv[6]), atoi(argv[7]), atof(argv[8]), "one");
      return 0;
    }
    bool quick = argc > 3 && std::string(argv[3]) == "--quick";
    double secs = quick ? 1.5 : 4.0;
    struct Size { const char* name; size_t bytes; };
    // The checkpoint's extents for one routed expert: w1|w2|w3 weights contiguous (17,694,720 B), and
    // w1|w2|w3 scales contiguous (1,105,920 B); one FP4 tensor 5,898,240 B; one scale tensor 368,640 B;
    // a packed expert 18,800,640 B; and the pieces the cache may split reads into (2 and 4 MiB).
    std::vector<Size> sizes = {{"expert", 18800640}, {"weights3", 17694720}, {"tensor", 5898240},
                               {"scales3", 1105920}, {"scale", 368640},     {"4MiB", 4194304}, {"2MiB", 2097152}};
    // Order matters: only F_NOCACHE reads at 4 KiB-aligned offsets into aligned memory bypass the buffer cache.
    // Misaligned (randu) and buffered reads leave the file's pages cached, and later runs would read memory; so
    // the aligned uncached runs come first, then randu, then buffered. The `cached` column checks it.
    for (int phase = 0; phase < 3; ++phase)
      for (auto& s : sizes)
        for (int thr : {1, 2, 4, 8, 16})
          for (const char* pat : {"rand", "seq", "randu"}) {
            std::string ps = pat;
            if (phase == 0 && ps == "randu") continue;
            if (phase == 1 && ps != "randu") continue;
            if (phase == 2 && (ps != "rand" || (s.bytes != 18800640 && s.bytes != 4194304))) continue;
            if (ps == "seq" && thr != 1 && thr != 8) continue;
            if (phase == 1 && thr != 1 && thr != 8) continue;
            show(s.bytes, thr, pat, phase != 2, ps == "seq", secs, s.name);
          }
  }
  return 0;
}
