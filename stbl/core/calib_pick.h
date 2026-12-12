// Where calib_disk (core/calib.cu) reads: its random pieces of the main layers' routed experts, without CUDA so a host test
// runs it (stbl/test_calib_pick.py). Not a compile unit: core/calib.cu includes it inside stbl/model.cu's anonymous namespace;
// the includer brings <cstdint>, <random>, <utility> and <vector>.
//
// One piece of len bytes as (read descriptor, offset rounded down to 4096): a layer, one of its segments and an expert from rng;
// the segment's place from ckpt_src (descriptor << 48 | offset) and its code bytes from ckpt_seg (per layer: the segments'
// count, then their code bytes, kSegs + 1 entries); a random start inside the segment when it is longer than len. Kept only
// when the descriptor has an entry in fsz (each read descriptor's file size) and the piece ends inside its file, else drawn
// again. xg: the expert groups (xs, experts, resident; a layer without routed experts or kept resident is skipped).
template <int kSegs, class XG>
std::pair<int, uint64_t> calib_pick(std::mt19937_64 &rng, uint64_t len, int layers, int experts, const XG &xg,
                                    const std::vector<uint64_t> &ckpt_seg, const std::vector<uint64_t> &ckpt_src,
                                    const std::vector<uint64_t> &fsz) {
    for (;;) {
        const int il = (int)(rng() % layers);
        const auto &g = xg[il];
        const uint64_t *sl = &ckpt_seg[(size_t)il * (kSegs + 1)];  // the segments' count, then their code bytes
        if (!g.xs || !sl[0] || g.resident) continue;
        const int p = (int)(rng() % sl[0]), e = (int)(rng() % g.experts);
        const uint64_t x = ckpt_src[((size_t)il * kSegs + p) * experts + e], bytes = sl[1 + p];
        const int shard = (int)(x >> 48);
        const uint64_t off = ((x & ((1ull << 48) - 1)) + (bytes > len ? rng() % (bytes - len) : 0)) / 4096 * 4096;
        if (shard < (int)fsz.size() && off + len <= fsz[shard]) return std::make_pair(shard, off);
    }
}
