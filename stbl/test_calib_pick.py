"""calib_disk's pieces (core/calib_pick.h, the load's read-speed measurement in core/calib.cu) on the host: no GPU, no engine library,
no model. A C++ driver built against the header draws pieces from two stand-in segment tables, as a load would hand them over:
  - f11: a BF16 checkpoint whose experts are read from F11 layer files (Qwen4-35B-A3B's shape: 33 checkpoint shards, then one
    read descriptor per layer file; each expert gate_up 2,899,968 bytes then down 1,474,560, the last segment shorter than a
    2 MiB piece; a layer file = 256 experts x 4,374,528 bytes), with a layer kept resident and one without routed experts;
  - plain: experts read from the checkpoint's own shards (no derived copy).
Checks: every piece is inside its file and its descriptor inside the table; on f11 every piece is in an F11 layer file; on both
tables the pieces are, one by one, those of the function before it moved into the header (kept here verbatim). Counter-example:
with file sizes that are not the files' (the bound core/calib.cu had before it took them from fstat) pieces run past a layer
file's end, and the check says so.
usage: python3 stbl/test_calib_pick.py   (exit 0 when all hold; c++ builds the driver: CXX overrides it)"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CXX = os.environ.get("CXX", "c++")

DRIVER = r'''
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>
#include "core/calib_pick.h"

constexpr int kSegs = KSEGS;  // core/expert_store.h kExpSegs
constexpr uint64_t kPiece = 2ull << 20, kSmall = 4096;
struct Group {
    const void *xs;
    int experts;
    bool resident;
};
struct Table {
    int layers, experts, shards;
    std::vector<Group> xg;
    std::vector<uint64_t> seg, src, fsz;
};

// core/calib.cu's pick before it moved into core/calib_pick.h, verbatim but for the names it reached through the model
std::pair<int, uint64_t> ref_pick(std::mt19937_64 &rng, uint64_t len, const Table &t) {
    for (;;) {
        const int il = (int)(rng() % t.layers);
        const Group &g = t.xg[il];
        const uint64_t *sl = &t.seg[(size_t)il * (kSegs + 1)];  // the segments' count, then their code bytes
        if (!g.xs || !sl[0] || g.resident) continue;
        const int p = (int)(rng() % sl[0]), e = (int)(rng() % g.experts);
        const uint64_t x = t.src[((size_t)il * kSegs + p) * t.experts + e], bytes = sl[1 + p];
        const int shard = (int)(x >> 48);
        const uint64_t off = ((x & ((1ull << 48) - 1)) + (bytes > len ? rng() % (bytes - len) : 0)) / 4096 * 4096;
        if (shard < (int)t.fsz.size() && off + len <= t.fsz[shard]) return std::make_pair(shard, off);
    }
}

Table table(int layers, int experts, int shards, int nseg) {
    Table t{layers, experts, shards};
    t.xg.assign(layers, Group{&t, experts, false});
    t.seg.assign((size_t)layers * (kSegs + 1), 0);
    t.src.assign((size_t)layers * kSegs * experts, 0);
    for (int il = 0; il < layers; il++) t.seg[(size_t)il * (kSegs + 1)] = nseg;
    return t;
}
void put(Table &t, int il, int p, int e, int file, uint64_t off) { t.src[((size_t)il * kSegs + p) * t.experts + e] = (uint64_t)file << 48 | off; }

// Qwen4-35B-A3B with F11 copies: the descriptors of the 33 shards, then one per layer file (Lxx.f11)
Table f11() {
    const uint64_t gu = 2899968, down = 1474560, expert = gu + down;
    Table t = table(40, 256, 33, 2);
    for (int s = 0; s < 33; s++) t.fsz.push_back(3840087968ull - 4096 * s);
    for (int il = 0; il < 40; il++) {
        t.seg[(size_t)il * (kSegs + 1) + 1] = gu, t.seg[(size_t)il * (kSegs + 1) + 2] = down;
        for (int e = 0; e < 256; e++) put(t, il, 0, e, 33 + il, e * expert), put(t, il, 1, e, 33 + il, e * expert + gu);
        t.fsz.push_back(256 * expert);
    }
    t.xg[3].resident = true, t.xg[5].xs = nullptr;
    return t;
}

// experts in the checkpoint's shards: three segments each, one of them shorter than a piece
Table plain() {
    const uint64_t a = 2359296, b = 1179648, expert = 2 * a + b, head = 1 << 20;
    Table t = table(43, 256, 43, 3);
    for (int il = 0; il < 43; il++) {
        t.seg[(size_t)il * (kSegs + 1) + 1] = a, t.seg[(size_t)il * (kSegs + 1) + 2] = a, t.seg[(size_t)il * (kSegs + 1) + 3] = b;
        for (int e = 0; e < 256; e++)
            for (int p = 0; p < 3; p++) put(t, il, p, e, il, head + e * expert + (p ? a : 0) + (p == 2 ? a : 0));
        t.fsz.push_back(head + 256 * expert + (il % 3) * 4096);
    }
    t.xg[0].xs = nullptr;
    return t;
}

int fails = 0;
void say(bool ok, const char *name, const char *what) {
    printf("%s %s: %s\n", ok ? "ok" : "FAIL", name, what);
    fails += !ok;
}

// calib_disk's order of draws: a pass not counted and up to 10 passes of 512 pieces, then 64 small reads; twice over
std::vector<uint64_t> lens() {
    std::vector<uint64_t> v;
    for (int r = 0; r < 2; r++) {
        v.insert(v.end(), 11 * 512, kPiece);
        v.insert(v.end(), 64, kSmall);
    }
    return v;
}

int main() {
    char line[256];
    for (int which = 0; which < 2; which++) {
        const Table t = which ? plain() : f11();
        const char *name = which ? "plain" : "f11";
        std::mt19937_64 rng(0x5eed), rr(0x5eed);
        long outside = 0, bad_index = 0, unaligned = 0, in_shards = 0, differ = 0, n = 0;
        for (uint64_t len : lens()) {
            const auto [sh, off] = calib_pick<kSegs>(rng, len, t.layers, t.experts, t.xg, t.seg, t.src, t.fsz);
            const auto ref = ref_pick(rr, len, t);
            n++;
            differ += ref.first != sh || ref.second != off;
            if (sh < 0 || sh >= (int)t.fsz.size()) {
                bad_index++;
                continue;
            }
            outside += off + len > t.fsz[sh];
            unaligned += off % 4096 != 0;
            in_shards += sh < t.shards;
        }
        snprintf(line, sizeof line, "%ld pieces, %ld outside their file, %ld descriptors outside the table, %ld unaligned", n, outside,
                 bad_index, unaligned);
        say(outside == 0 && bad_index == 0 && unaligned == 0, name, line);
        snprintf(line, sizeof line, "%ld of %ld pieces differ from the function before the move", differ, n);
        say(differ == 0, name, line);
        if (!which) {
            snprintf(line, sizeof line, "%ld pieces in checkpoint shards (the experts are in the F11 layer files)", in_shards);
            say(in_shards == 0, name, line);
        }
    }
    // counter-example: the layer files' sizes not the files' (large, as memory beyond the shards' sizes could hold)
    Table t = f11();
    std::vector<uint64_t> real = t.fsz;
    for (size_t i = 33; i < t.fsz.size(); i++) t.fsz[i] = 1ull << 40;
    std::mt19937_64 rng(0x5eed);
    long past = 0;
    for (uint64_t len : lens()) {
        const auto [sh, off] = calib_pick<kSegs>(rng, len, t.layers, t.experts, t.xg, t.seg, t.src, t.fsz);
        past += off + len > real[sh];
    }
    snprintf(line, sizeof line, "with sizes that are not the files', %ld pieces run past a layer file's end", past);
    say(past > 0, "counter-example", line);
    return fails ? 1 : 0;
}
'''


def main():
    m = re.search(r"constexpr int kExpSegs = (\d+);", open(os.path.join(HERE, "core", "expert_store.h")).read())
    if not m:
        sys.exit("core/expert_store.h: no kExpSegs")
    root = tempfile.mkdtemp(prefix="stbl-calib-pick-")
    src, exe = os.path.join(root, "driver.cpp"), os.path.join(root, "driver")
    open(src, "w").write(DRIVER)
    r = subprocess.run([CXX, "-O1", "-std=c++17", f"-DKSEGS={m.group(1)}", "-I", HERE, src, "-o", exe], capture_output=True, text=True,
                       timeout=600)
    if r.returncode:
        sys.exit(f"the driver does not build: {(r.stdout + r.stderr)[-1500:]}")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    print(r.stdout + r.stderr, end="")
    print(f"work: {root}")
    if r.returncode or sum(ln.startswith("ok ") for ln in r.stdout.splitlines()) != 6:
        sys.exit(f"test_calib_pick: failed (driver exit {r.returncode})")
    print("test_calib_pick: all hold")


if __name__ == "__main__":
    main()
