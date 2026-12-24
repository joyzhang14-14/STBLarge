// This Mac's SSD at Engram sizes, on the real tables (shards 47 and 48, ~200 GB together):
//   1. random preads of 8 B (a scale row), 256 B (a value row), 4 KiB and 16 KiB with F_NOCACHE, 1..128 threads:
//      reads/s, MB/s, latency per read (p50, p99); the share of sampled pages already in the page cache (mincore)
//   2. a decode as the engine issues it (RowReader: one prepare per token, both Engram layers, 24 rows each):
//      time from prepare to the first Engram layer's rows in (L1 p50) and to all rows in (p50 / p90 / p99), per
//      thread count, scales read or resident; and a verify batch of 6 positions
//   3. with TOKENS (a file of int32 token ids of real text): the row cache's hit rate over a decode of that text
//   bench_ssd META MODEL_DIR [TOKENS]
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

#include "engram/engram.h"

using namespace stbl::mac;
using namespace stbl::mac::engram;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static double pct(std::vector<float> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5))];
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: bench_ssd META MODEL_DIR [TOKENS]\n");
        return 2;
    }
    const std::string dir = argv[2];
    const Layout L = load_layout(argv[1], dir + "/config.json");
    st::Model model;
    std::string err;
    if (!model.open(dir, &err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::vector<TableSrc> tables;
    for (int id : L.layer_ids) tables.push_back(find_table(model, id));

    // ---- 1. raw random preads ----
    {
        int fds[2];
        for (int i = 0; i < 2; i++) {
            fds[i] = open(tables[i].values_path.c_str(), O_RDONLY);
            fcntl(fds[i], F_NOCACHE, 1), fcntl(fds[i], F_RDAHEAD, 0);
        }
        const uint64_t span = tables[0].rows * kRowBytes;  // the value tables
        // page cache residency of sampled 16 KiB pages (mincore on a mapping of each table)
        {
            std::mt19937_64 g(5);
            size_t resident = 0, sampled = 0;
            for (int i = 0; i < 2; i++) {
                void *m = mmap(nullptr, span, PROT_READ, MAP_SHARED, fds[i], 0);
                if (m == MAP_FAILED) continue;
                for (int k = 0; k < 20000; k++) {
                    const uint64_t off = (g() % span) & ~(uint64_t)16383;
                    char v = 0;
                    if (mincore((char *)m + off, 16384, &v) == 0) sampled++, resident += (v & 1) != 0;
                }
                munmap(m, span);
            }
            printf("page cache: %zu of %zu sampled table pages resident (%.2f%%)\n", resident, sampled, 100.0 * resident / std::max<size_t>(sampled, 1));
        }
        printf("random preads, F_NOCACHE, over the two value tables (2 x %.0f GB)\n", span / 1e9);
        printf("%8s %8s %12s %10s %10s %10s\n", "size", "threads", "reads/s", "MB/s", "p50 us", "p99 us");
        for (int size : {8, 256, 4096, 16384})
            for (int th : {1, 4, 8, 16, 32, 64, 128}) {
                const int per = std::max(200, 4000 / th);
                std::vector<std::vector<float>> lat(th);
                std::atomic<bool> bad{false};
                const auto t0 = Clock::now();
                std::vector<std::thread> pool;
                for (int t = 0; t < th; t++)
                    pool.emplace_back([&, t] {
                        std::mt19937_64 g(1000 + t * 7 + size);
                        std::vector<uint8_t> buf(size);
                        for (int k = 0; k < per; k++) {
                            const uint64_t row = g() % (span / size);
                            const auto a = Clock::now();
                            if (pread(fds[k & 1], buf.data(), size, (off_t)(row * size)) != size) bad = true;
                            lat[t].push_back((float)(ms_since(a) * 1000));
                        }
                    });
                for (auto &p : pool) p.join();
                const double s = ms_since(t0) / 1000;
                std::vector<float> all;
                for (auto &l : lat) all.insert(all.end(), l.begin(), l.end());
                const double n = (double)all.size();
                printf("%8d %8d %12.0f %10.1f %10.0f %10.0f%s\n", size, th, n / s, n * size / s / 1e6, pct(all, .5), pct(all, .99),
                       bad ? " (read errors)" : "");
            }
        for (int i = 0; i < 2; i++) close(fds[i]);
    }

    // ---- 2. decode steps through the reader ----
    std::mt19937 g(9);
    const int V = (int)L.token_map.size();
    printf("decode reads per step (both Engram layers, cold rows: random tokens, no cache), ms from prepare to all in\n");
    printf("%8s %10s %6s %8s %8s %8s %8s %8s %10s\n", "threads", "scales", "pos", "L1 p50", "p50", "p90", "p99", "max", "preads/step");
    for (int resident = 0; resident < 2; resident++)
        for (int th : {8, 16, 32, 48, 64, 96}) {
            if (resident && th != 32 && th != 64) continue;
            IoOptions o;
            o.threads = th, o.cache_rows = 0, o.resident_scales = resident;
            const auto topen = Clock::now();
            RowReader r(L, tables, o);
            if (resident && th == 32) printf("(resident scales: %.1f s to read 2 x %.1f GB at open)\n", ms_since(topen) / 1000,
                                             tables[0].rows * kScaleBytes / 1e9);
            for (int npos : {1, 6}) {
                std::vector<int32_t> toks;
                int64_t pos = 0;
                std::vector<float> lat, lat1;
                for (int step = 0; step < (npos == 1 ? 300 : 100); step++) {
                    toks.assign(npos, 0);
                    for (auto &t : toks) t = (int32_t)(g() % V);
                    const auto t0 = Clock::now();
                    const int s = r.prepare(toks.data(), pos, npos);
                    r.wait(s, 0);
                    lat1.push_back((float)ms_since(t0));  // the first Engram layer's rows (layer 1)
                    for (int li = 1; li < L.layers(); li++) r.wait(s, li);
                    lat.push_back((float)ms_since(t0));
                    r.release(s);
                    pos += npos;
                    usleep(2000);  // the rest of a step: the drive idles between the steps' bursts
                }
                const IoStats st = r.stats();
                printf("%8d %10s %6d %8.2f %8.2f %8.2f %8.2f %8.2f %10.0f\n", th, resident ? "resident" : "read", npos, pct(lat1, .5), pct(lat, .5),
                       pct(lat, .9), pct(lat, .99), pct(lat, 1), (double)st.reads / lat.size());
                r.reset_stats();
            }
        }

    // ---- 3. the cache on real text ----
    if (argc > 3) {
        std::ifstream f(argv[3], std::ios::binary);
        std::vector<int32_t> toks;
        for (int32_t t; f.read((char *)&t, 4);) toks.push_back(t);
        printf("row cache over a decode of %zu tokens of real text (%s)\n", toks.size(), argv[3]);
        printf("%12s %10s %10s %12s\n", "cache rows", "MB", "hit rate", "preads/tok");
        for (size_t cr : {(size_t)0, (size_t)1 << 14, (size_t)1 << 16, (size_t)1 << 18, (size_t)1 << 20}) {
            IoOptions o;
            o.threads = 64, o.cache_rows = cr;
            RowReader r(L, tables, o);
            std::vector<float> lat, call;
            for (size_t p = 0; p < toks.size(); p++) {
                const auto t0 = Clock::now();
                const int s = r.prepare(&toks[p], (int64_t)p, 1);
                call.push_back((float)(ms_since(t0) * 1000));
                for (int li = 0; li < L.layers(); li++) r.wait(s, li);
                lat.push_back((float)ms_since(t0));
                r.release(s);
            }
            const IoStats st = r.stats();
            printf("%12zu %10.0f %9.1f%% %12.1f   (p50 %.2f ms, p99 %.2f ms a token; the prepare call %.0f us p50)\n", cr,
                   2.0 * cr * kStageRow / 1e6, 100.0 * st.hits / st.rows, (double)st.reads / toks.size(), pct(lat, .5), pct(lat, .99),
                   pct(call, .5));
        }
    }
    return 0;
}
