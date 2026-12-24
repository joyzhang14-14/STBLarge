// The Engram rows reader on synthetic tables: sparse files the size of the real ones (384 M rows) holding a pattern
// that names each row at the rows the test's tokens hash to. Checks every staged row (values and scales) against the
// pattern, the cache, repeats within a batch, rollback of the history, image (dead) positions, prefetch, resident
// scales, several slots in flight, and that a failed read is reported.
//   test_io META CONFIG
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <random>
#include <set>
#include <stdexcept>
#include <string>

#include "engram/engram.h"

using namespace stbl::mac::engram;

static int fails = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                        \
            printf("\n");                               \
            fails++;                                    \
        }                                               \
    } while (0)

static void pattern(int li, uint64_t row, uint8_t *out) {  // 264 bytes naming (layer, row)
    uint64_t x = row * 0x9E3779B97F4A7C15ull + (uint64_t)li * 0xD1B54A32D192ED03ull + 1;
    for (int i = 0; i < kStageRow; i++) {
        x ^= x >> 29, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 32;
        out[i] = (uint8_t)x;
    }
}

struct Tables {
    std::string dir;
    std::vector<TableSrc> src;
    std::vector<int> vfd, sfd;
    std::vector<std::set<uint64_t>> written;
    Tables(const Layout &L, const std::string &d) : dir(d) {
        for (int li = 0; li < L.layers(); li++) {
            TableSrc t;
            t.values_path = dir + "/values" + std::to_string(li), t.scales_path = dir + "/scales" + std::to_string(li);
            t.values_off = 4096 + 17, t.scales_off = 123;  // unaligned, as tensors in a shard are
            t.rows = L.num_embeddings[li];
            const int v = open(t.values_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            const int s = open(t.scales_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (v < 0 || s < 0 || ftruncate(v, (off_t)(t.values_off + t.rows * kRowBytes)) ||
                ftruncate(s, (off_t)(t.scales_off + t.rows * kScaleBytes)))
                throw std::runtime_error("cannot make the sparse tables in " + dir);
            src.push_back(t), vfd.push_back(v), sfd.push_back(s);
        }
        written.resize(L.layers());
    }
    ~Tables() {
        for (size_t i = 0; i < src.size(); i++) {
            close(vfd[i]), close(sfd[i]);
            unlink(src[i].values_path.c_str()), unlink(src[i].scales_path.c_str());
        }
        rmdir(dir.c_str());
    }
    void write_rows(const Layout &L, const std::vector<int64_t> &hist) {  // the rows of every position of hist
        for (int li = 0; li < L.layers(); li++)
            for (int64_t p = 0; p < (int64_t)hist.size(); p++) {
                uint64_t rows[64];
                hash_rows(L, li, hist.data(), p, rows);
                for (int r = 0; r < L.rows_per_layer(); r++) {
                    if (!written[li].insert(rows[r]).second) continue;
                    uint8_t b[kStageRow];
                    pattern(li, rows[r], b);
                    if (pwrite(vfd[li], b, kRowBytes, (off_t)(src[li].values_off + rows[r] * kRowBytes)) != kRowBytes ||
                        pwrite(sfd[li], b + kRowBytes, kScaleBytes, (off_t)(src[li].scales_off + rows[r] * kScaleBytes)) != kScaleBytes)
                        throw std::runtime_error("pwrite");
                }
            }
        for (size_t i = 0; i < src.size(); i++) fsync(vfd[i]), fsync(sfd[i]);
    }
};

static std::vector<int64_t> compress(const Layout &L, const std::vector<int32_t> &t, const std::vector<uint8_t> *dead = nullptr) {
    std::vector<int64_t> h;
    for (size_t i = 0; i < t.size(); i++) h.push_back(dead && (*dead)[i] ? kDead : (int64_t)L.token_map[t[i]]);
    return h;
}

// staged rows of slot (n positions from pos0 of hist) equal the pattern; dead positions zero
static void check_slot(RowReader &r, const Layout &L, int slot, const std::vector<int64_t> &hist, int64_t pos0, int n,
                       const char *what) {
    for (int li = 0; li < L.layers(); li++) {
        r.wait(slot, li);
        for (int j = 0; j < n; j++) {
            const uint8_t *st = r.staged(slot, li, j);
            if (hist[pos0 + j] == kDead) {
                bool zero = true;
                for (int i = 0; i < L.rows_per_layer() * kStageRow; i++) zero &= st[i] == 0;
                CHECK(zero, "%s: dead position %lld not zero", what, (long long)(pos0 + j));
                continue;
            }
            uint64_t rows[64];
            hash_rows(L, li, hist.data(), pos0 + j, rows);
            for (int k = 0; k < L.rows_per_layer(); k++) {
                uint8_t b[kStageRow];
                pattern(li, rows[k], b);
                if (memcmp(b, st + (size_t)k * kStageRow, kStageRow)) {
                    CHECK(false, "%s: layer %d pos %lld row %d (%llu) differs", what, li, (long long)(pos0 + j), k,
                          (unsigned long long)rows[k]);
                    return;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: test_io META CONFIG\n");
        return 2;
    }
    const Layout L = load_layout(argv[1], argv[2]);
    char tmpl[] = "/tmp/engram_io_XXXXXX";
    const char *tmp = getenv("TMPDIR");
    std::string dir = mkdtemp(tmp ? strdup((std::string(tmp) + "/engram_io_XXXXXX").c_str()) : tmpl);
    Tables T(L, dir);
    std::mt19937 rng(7);
    const int V = (int)L.token_map.size();

    // a token stream: random ids, a repeated phrase, an image span, and the guesses / rollback tokens
    std::vector<int32_t> toks;
    for (int i = 0; i < 64; i++) toks.push_back((int32_t)(rng() % V));
    for (int rep = 0; rep < 4; rep++)
        for (int i = 0; i < 8; i++) toks.push_back(1000 + i);  // repeats: the cache's and the batch's
    std::vector<uint8_t> dead(toks.size(), 0);
    for (int i = 0; i < 6; i++) toks.push_back(5), dead.push_back(1);
    for (int i = 0; i < 40; i++) toks.push_back((int32_t)(rng() % V)), dead.push_back(0);
    const std::vector<int64_t> hist = compress(L, toks, &dead);
    T.write_rows(L, hist);
    // the alternative continuation after position 100 (rollback) and the guesses (prefetch)
    std::vector<int32_t> alt(toks.begin(), toks.begin() + 100);
    std::vector<uint8_t> alt_dead(dead.begin(), dead.begin() + 100);
    for (int i = 0; i < 10; i++) alt.push_back((int32_t)(rng() % V)), alt_dead.push_back(0);
    const std::vector<int64_t> alt_hist = compress(L, alt, &alt_dead);
    T.write_rows(L, alt_hist);

    for (int mode = 0; mode < 2; mode++) {
        IoOptions o;
        o.threads = 16, o.cache_rows = 4096, o.max_pos = 16, o.slots = 3, o.resident_scales = mode == 1;
        RowReader r(L, T.src, o);
        const char *mname = mode ? "resident scales" : "scales read";
        // decode: one position a prepare, up to the batch part
        int64_t p = 0;
        for (; p < 76; p++) {
            const int s = r.prepare(&toks[p], p, 1, &dead[p]);
            check_slot(r, L, s, hist, p, 1, mname);
            r.release(s);
        }
        IoStats a = r.stats();
        CHECK(a.rows == 76ull * L.layers() * L.rows_per_layer(), "%s: rows asked %llu", mname, (unsigned long long)a.rows);
        // batches of 16 and 8 (verify-sized), two slots in flight at once
        const int s1 = r.prepare(&toks[p], p, 16, &dead[p]);
        const int s2 = r.prepare(&toks[p + 16], p + 16, 8, &dead[p + 16]);
        CHECK(s1 != s2, "two slots in flight share one");
        check_slot(r, L, s1, hist, p, 16, mname);
        check_slot(r, L, s2, hist, p + 16, 8, mname);
        r.release(s1), r.release(s2);
        p += 24;
        IoStats b = r.stats();
        CHECK(b.hits > a.hits, "%s: the repeated phrase hit no cached row", mname);
        CHECK(b.dups > 0, "%s: no repeat within a batch found", mname);
        // the image span and what follows it, in batches of 5
        for (; p + 5 <= (int64_t)toks.size(); p += 5) {
            const int s = r.prepare(&toks[p], p, 5, &dead[p]);
            check_slot(r, L, s, hist, p, 5, mname);
            r.release(s);
        }
        // rollback: the history cut at 100, the alternative continuation; prefetch of it first, then the prepare hits
        r.prefetch(&alt[100], 100, 10);
        usleep(200000);
        const IoStats c0 = r.stats();
        const int s3 = r.prepare(&alt[100], 100, 10, &alt_dead[100]);
        check_slot(r, L, s3, alt_hist, 100, 10, mname);
        r.release(s3);
        const IoStats c1 = r.stats();
        CHECK(c1.hits - c0.hits == c1.rows - c0.rows - (c1.dups - c0.dups), "%s: prefetched rows missed the cache (%llu of %llu)", mname,
              (unsigned long long)(c1.hits - c0.hits), (unsigned long long)(c1.rows - c0.rows));
        CHECK(r.history().size() == 110 && r.history()[105] == alt_hist[105], "%s: history after rollback", mname);
        printf("io %s: %llu rows asked, %llu from the cache, %llu repeated in a batch, %llu preads, %llu bytes\n", mname,
               (unsigned long long)c1.rows, (unsigned long long)c1.hits, (unsigned long long)c1.dups,
               (unsigned long long)c1.reads, (unsigned long long)c1.bytes);
    }

    // a failed read: a table whose values file ends before its rows
    {
        std::vector<TableSrc> bad = T.src;
        bad[1].values_off = (uint64_t)1 << 50;
        IoOptions o;
        o.threads = 4, o.cache_rows = 0;
        RowReader r(L, bad, o);
        const int s = r.prepare(&toks[0], 0, 1);
        bool threw = false;
        try {
            r.wait(s, 1);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "a failed read was not reported by wait");
        threw = false;
        try {
            r.release(s);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "a failed read was not reported by release");
    }
    printf(fails ? "test_io FAILED\n" : "test_io passed\n");
    return fails ? 1 : 0;
}
