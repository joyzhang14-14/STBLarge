// The Engram hashing against the official implementation (golden_hash.bin from make_golden.py, which runs the
// checkpoint's inference/engram.py NgramHashState over random sequences in prefill/decode chunks, with image spans):
// every row id bit for bit, and the layout's primes / multipliers / pad id equal to the official functions'.
//   test_hash META CONFIG GOLDEN
#include <stdio.h>
#include <string.h>

#include <fstream>
#include <vector>

#include "engram/engram.h"

using namespace stbl::mac::engram;

template <typename T>
static T rd(std::ifstream &f) {
    T v;
    f.read((char *)&v, sizeof v);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: test_hash META CONFIG GOLDEN\n");
        return 2;
    }
    const Layout L = load_layout(argv[1], argv[2]);
    std::ifstream f(argv[3], std::ios::binary);
    char magic[4];
    f.read(magic, 4);
    if (!f || memcmp(magic, "ENGH", 4)) {
        fprintf(stderr, "bad golden file\n");
        return 2;
    }
    const uint32_t ver = rd<uint32_t>(f), nl = rd<uint32_t>(f), cols = rd<uint32_t>(f), nseq = rd<uint32_t>(f);
    const uint32_t np = rd<uint32_t>(f), nm = rd<uint32_t>(f);
    int fails = 0;
    if (ver != 1 || nl != (uint32_t)L.layers() || cols != (uint32_t)L.rows_per_layer()) {
        fprintf(stderr, "golden shape differs\n");
        return 1;
    }
    std::vector<uint64_t> primes(np), mult(nm);
    f.read((char *)primes.data(), np * 8);
    f.read((char *)mult.data(), nm * 8);
    const uint64_t pad = rd<uint64_t>(f);
    if (primes != L.primes) printf("FAIL primes differ from the official EngramLayout\n"), fails++;
    if (mult != L.mult) printf("FAIL multipliers differ from the official compute_hash_multipliers\n"), fails++;
    if (pad != L.pad) printf("FAIL pad id differs\n"), fails++;
    size_t positions = 0, compared = 0, bad = 0;
    for (uint32_t s = 0; s < nseq; s++) {
        const uint32_t n = rd<uint32_t>(f), nc = rd<uint32_t>(f);
        std::vector<uint32_t> chunks(nc);
        f.read((char *)chunks.data(), nc * 4);
        std::vector<int64_t> ids(n);
        f.read((char *)ids.data(), n * 8);
        std::vector<uint64_t> want((size_t)n * nl * cols);
        f.read((char *)want.data(), want.size() * 8);
        // the history as the engine keeps it: compressed ids, appended chunk by chunk
        std::vector<int64_t> hist;
        uint32_t p = 0;
        for (uint32_t c : chunks) {
            for (uint32_t j = 0; j < c; j++) hist.push_back(ids[p + j] < 0 ? kDead : (int64_t)L.token_map[ids[p + j]]);
            for (uint32_t j = 0; j < c; j++, p++)
                for (uint32_t li = 0; li < nl; li++) {
                    uint64_t rows[64];
                    hash_rows(L, (int)li, hist.data(), p, rows);
                    for (uint32_t k = 0; k < cols; k++) {
                        compared++;
                        const uint64_t w = want[((size_t)p * nl + li) * cols + k];
                        if (rows[k] != w || rows[k] >= L.num_embeddings[li]) {
                            if (bad++ < 10)
                                printf("FAIL seq %u pos %u layer %u col %u: %llu, official %llu\n", s, p, li, k,
                                       (unsigned long long)rows[k], (unsigned long long)w);
                        }
                    }
                }
        }
        positions += n;
    }
    if (!f) printf("FAIL golden file short\n"), fails++;
    printf("hash: %u sequences, %zu positions, %zu row ids compared, %zu differ\n", nseq, positions, compared, bad);
    fails += bad != 0;
    printf(fails ? "test_hash FAILED\n" : "test_hash passed\n");
    return fails ? 1 : 0;
}
