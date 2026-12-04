// STBL_BW_PROBE (default off; a measurement at the end of the load, nothing else changes; ops/bw_probe.cu reads a buffer cold,
// right after an L2 flush, and the launch's own cost, a 4 KiB read's time, is taken out of each rate):
//   =1 every resident tensor upload / upload_f32 put on the device, in allocation order, and STBL_BW_PROBE_SLOTS (default 64)
//      expert cache slots picked at random (fixed seed), each the median of 5: one line per buffer to stderr, "stbl: bw probe
//      dense|slot ORDER BYTES US GB/s", then a summary (about 1 s);
//   =2 the machine's state in one line (scripts/bench_suite.py sets it, and puts it in each sample's results through
//      stbl_bw_state): /proc/buddyinfo's free memory by block size, the resident tensors (>= 1 MiB) and 8 random cache slots,
//      each read twice and the second read timed (a buffer's first GPU read since allocation is slower; about 0.6 s).
// The GPU reads faster from memory carved out of large free physical blocks (measured on a DGX Spark, 2026-11-19: 8% on the
// resident tensors after a reboot). Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

// /proc/buddyinfo's Normal zones (4 KiB pages: order 12 = 16 MiB, 13 = 32 MiB): GiB free in blocks below 16 MiB, of 16 MiB,
// of 32 MiB and more; all 0 when it cannot be read.
void buddy_gib(double out[3]) {
    out[0] = out[1] = out[2] = 0;
    FILE *f = fopen("/proc/buddyinfo", "r");
    char l[512];
    while (f && fgets(l, sizeof l, f)) {
        const char *z = strstr(l, "Normal");
        if (!z) continue;
        z += 6;
        long n;
        int k = 0, used;
        while (sscanf(z, "%ld%n", &n, &used) == 1) {
            const double gib = n * (4096.0 * (1ull << k)) / (1ull << 30);
            out[k < 12 ? 0 : k == 12 ? 1 : 2] += gib;
            z += used, k++;
        }
    }
    if (f) fclose(f);
}

void bw_probe(stbl_model *m) {
    const char *v = getenv("STBL_BW_PROBE");
    const int mode = v && v[0] ? atoi(v) : 0;
    if (mode != 1 && mode != 2) return;
    const int blocks = 0, reps = 5;  // blocks 0: four per SM (ops/bw_probe.cu)
    const size_t fb = (size_t)96 << 20;  // flush: four times the L2
    void *flush;
    CK(cudaMalloc(&flush, fb + 4096));
    const double base = stbl_bw_read_us((uint8_t *)flush + fb, 4096, flush, fb, blocks, reps, m->st);  // the launch's own cost
    struct Row {
        size_t bytes;
        double us, gbps;
    };
    auto one = [&](const void *p, size_t bytes) {
        const double us = stbl_bw_read_us(p, bytes, flush, fb, blocks, reps, m->st);
        return Row{bytes, us, us - base > 0 ? bytes / (us - base) / 1e3 : 0.0};
    };
    auto summary = [&](const char *what, const std::vector<Row> &rows, size_t min_bytes) {
        std::vector<double> g;
        double b = 0, t = 0;
        for (const Row &r : rows)
            if (r.bytes >= min_bytes && r.gbps > 0) g.push_back(r.gbps), b += r.bytes, t += r.us - base;
        if (g.empty()) return;
        std::sort(g.begin(), g.end());
        fprintf(stderr, "stbl: bw probe %s summary: %zu buffers >= %zu MiB, %.2f GB, bytes / time %.1f GB/s, min %.1f p10 %.1f "
                "median %.1f p90 %.1f max %.1f GB/s\n", what, g.size(), min_bytes >> 20, b / 1e9, b / t / 1e3, g.front(),
                g[g.size() / 10], g[g.size() / 2], g[g.size() * 9 / 10], g.back());
    };
    if (mode == 2) {  // the light record: each buffer once
        double b = 0, t = 0, sb = 0, st = 0, *o = m->bw_state;
        int nt = 0, nf = 0, nz = 0;  // timed reads; failed (-1); no longer than the launch cost
        auto timed = [&](const void *p, size_t bytes) {
            const double us = stbl_bw_read_us(p, bytes, flush, fb, blocks, 1, m->st);
            nt++, nf += us < 0, nz += us >= 0 && us <= base;
            return us - base;
        };
        buddy_gib(o);
        for (const auto &[p, bytes] : g_up_list)
            if (bytes >= (size_t)1 << 20) {  // a first read, then the timed one: the first GPU touch of fresh memory is slower
                stbl_bw_read_us(p, bytes / 16 * 16, flush, fb, blocks, 1, m->st);
                b += bytes / 16 * 16, t += timed(p, bytes / 16 * 16);
            }
        std::mt19937 rng(1);
        for (int i = 0; i < 8 && m->ec.mem && m->ec.slots; i++) {
            const size_t bytes = m->ec.slot_bytes / 16 * 16;
            const uint8_t *p = m->ec.mem + (size_t)(rng() % (uint32_t)m->ec.slots) * m->ec.slot_bytes;
            stbl_bw_read_us(p, bytes, flush, fb, blocks, 1, m->st);
            sb += bytes, st += timed(p, bytes);
        }
        o[3] = b / 1e9, o[4] = t > 0 ? b / t / 1e3 : 0, o[5] = st > 0 ? sb / st / 1e3 : 0;
        m->bw_measured = true;
        fprintf(stderr, "stbl: bw state: free GiB in blocks < 16 MiB %.1f, 16 MiB %.1f, 32 MiB %.1f; resident %.2f GB read at %.1f GB/s; "
                "8 cache slots %.1f GB/s\n", o[0], o[1], o[2], o[3], o[4], o[5]);
        if (base < 0 || nf || nz)  // a rate of 0 above: the reads failed or the launch cost came out longer than a read
            fprintf(stderr, "stbl: bw probe check: launch cost %.2f us; of %d timed reads %d failed, %d no longer than the launch cost\n", base,
                    nt, nf, nz);
        CK(cudaFree(flush));
        return;
    }
    fprintf(stderr, "stbl: bw probe: 4 blocks per SM x 256 threads, L2 flush %zu MiB, median of %d, launch cost %.2f us\n",
            fb >> 20, reps, base);
    std::vector<Row> dense, slots;
    for (size_t i = 0; i < g_up_list.size(); i++) {
        const size_t bytes = g_up_list[i].second / 16 * 16;
        if (!bytes) continue;
        dense.push_back(one(g_up_list[i].first, bytes));
        fprintf(stderr, "stbl: bw probe dense %zu %zu %.2f %.1f\n", i, bytes, dense.back().us, dense.back().gbps);
    }
    const char *ns = getenv("STBL_BW_PROBE_SLOTS");
    const int n = std::min(m->ec.slots, ns && ns[0] ? atoi(ns) : 64);
    std::mt19937 rng(1);
    for (int i = 0; i < n && m->ec.mem; i++) {
        const int s = (int)(rng() % (uint32_t)m->ec.slots);
        slots.push_back(one(m->ec.mem + (size_t)s * m->ec.slot_bytes, m->ec.slot_bytes / 16 * 16));
        fprintf(stderr, "stbl: bw probe slot %d %zu %.2f %.1f\n", s, slots.back().bytes, slots.back().us, slots.back().gbps);
    }
    summary("dense", dense, (size_t)1 << 20);
    summary("dense", dense, (size_t)16 << 20);
    summary("slot", slots, 0);
    CK(cudaFree(flush));
}
