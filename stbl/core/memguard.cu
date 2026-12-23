// STBL_MEMGUARD: the engine's side of the running memory guard (the policy: core/memguard.h). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/prefill.cu (pf_settle).
//
// With the guard on, STBL_DIRECT_SLOT's host NUMA cache is mapped in bands of STBL_MEMGUARD_BAND_MIB (default 128, rounded
// to the allocation granularity), each its own cuMemCreate, back to back in one reserved range, so the slots' addresses are
// the same as with one mapping. A sampler thread reads /proc every STBL_MEMGUARD_MS (default 250) and judges (mg_judge);
// what it decides waits for a safe point, the start of stbl_step / stbl_step_n / stbl_prefill or stbl_memguard_poll (a
// caller's idle loop): between two forwards, outside any CUDA graph capture. A shrink there first settles the prefetches
// (pf_settle: queued ones cancelled, the ones being read waited for) and waits for the GPU (cudaDeviceSynchronize), so no
// read lands in and no kernel reads a slot it takes away; slots in no list (abandoned prefetches still being read) are never
// taken. Then it evicts the experts of the coldest bands' slots and unmaps the bands (their memory goes back to the system
// with the mapping); a growth maps bands again and gives their slots to the free list. The eviction clock, the decayed use
// counts and the hit / miss counts are left as they are: an evicted expert is a miss when it comes back, as after any eviction.
// STBL_MEMGUARD_LOG=FILE: every sample (t, MemFree, MemAvailable, SwapFree, pswpin, pswpout, PSI some / full, the engine's
// major faults and VmSwap, the cache's mapped bytes, the request) and every action.

struct MemGuard {
    MgCfg cfg;
    MgGeom g;
    std::vector<char> mapped;  // per band (the engine thread's)
    CUdeviceptr base = 0;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc ad[2] = {};
    int64_t full = 0;                 // the load's mapped bytes
    std::atomic<int64_t> live{0};     // mapped bytes now
    int period_ms = 250;
    FILE *log = nullptr;
    std::mutex log_mu;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    // the sampler thread's request (bytes > 0 free, < 0 take back) and reason, done by the engine thread at a safe point
    std::atomic<int64_t> want{0};
    std::atomic<int> why{0};
    std::atomic<int64_t> acted{0};  // actions done (the sampler restarts its window at a new one)
    std::atomic<int64_t> free_at_judge{-1};
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    // counters: shrinks, growths, shrinks that found no band to take, bands unmapped / mapped, experts evicted, the lowest
    // mapped bytes, host ms in the safe point's waits (settle + GPU) and in cuMemUnmap / cuMemCreate + cuMemMap
    uint64_t n_shrink = 0, n_grow = 0, n_blocked = 0, bands_out = 0, bands_in = 0, evicted = 0;
    int64_t low = 0;
    double ms_wait = 0, ms_unmap = 0, ms_map = 0;
    double now() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

// STBL_MEMGUARD at load, before the cache's allocation (dslot_alloc maps it in bands when m->mg is set).
// head_gib: the load's headroom (MemAvailable less it gave the cache; < 0: the turbo default).
#ifndef STBL_HIP  // the band-mapping bodies below use the CUDA driver API; HIP keeps the off stubs
void mg_open(stbl_model *m, double head_gib) {
    const char *v = getenv("STBL_MEMGUARD");
    const int mode = v && v[0] ? atoi(v) : 0;
    if (mode <= 0) return;
    m->mg = new MemGuard();
    MemGuard &mg = *m->mg;
    mg.cfg.mode = std::min(mode, 2);
    if (const char *f = getenv("STBL_MEMGUARD_FREE_GIB"); f && f[0] && atof(f) > 0) {  // the targets move with it
        const double d = atof(f) * (1ull << 30) - mg.cfg.lo_free;
        mg.cfg.lo_free += d, mg.cfg.target_free += d;
    }
    if (head_gib < 0) head_gib = kTurboBaseGiB + (double)m->ctx * kHostPerPos / (1ull << 30);
    mg.cfg.grow_avail = (head_gib + 1) * (1ull << 30);
    if (const char *b = getenv("STBL_MEMGUARD_BAND_MIB"); b && b[0] && atoi(b) > 0) mg.g.band = (uint64_t)atoi(b) << 20;
    else mg.g.band = 128ull << 20;
    if (const char *p = getenv("STBL_MEMGUARD_MS"); p && p[0] && atoi(p) > 0) mg.period_ms = atoi(p);
    if (const char *l = getenv("STBL_MEMGUARD_LOG"); l && l[0] && !(mg.log = fopen(l, "w")))
        throw std::runtime_error("cannot open STBL_MEMGUARD_LOG");
}

// dslot_alloc's banded mapping of sz bytes (a multiple of gran) for `slots` slots of slot_bytes: reserves the range and maps
// band after band. Returns the base, or 0 (everything undone) when a step fails.
CUdeviceptr mg_map_bands(stbl_model *m, size_t sz, size_t gran, int slots, uint64_t slot_bytes, const CUmemAllocationProp &prop,
                         const CUmemAccessDesc *ad) {
    MemGuard &mg = *m->mg;
    mg.g.band = std::max<uint64_t>(gran, mg.g.band / gran * gran);
    mg.g.total = sz, mg.g.slots = slots, mg.g.slot_bytes = slot_bytes;
    mg.prop = prop, mg.ad[0] = ad[0], mg.ad[1] = ad[1];
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, sz, gran, 0, 0) != CUDA_SUCCESS) return 0;
    const int nb = mg.g.nb();
    int b = 0;
    for (; b < nb; b++) {
        const uint64_t at = mg.g.band_at(b), len = mg.g.band_len(b);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, len, &prop, 0) != CUDA_SUCCESS) break;
        const bool ok = cuMemMap(ptr + at, len, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);  // freed with its mapping
        if (!ok) break;
        if (cuMemSetAccess(ptr + at, len, ad, 2) != CUDA_SUCCESS) {
            cuMemUnmap(ptr + at, len);
            break;
        }
    }
    if (b < nb) {
        for (int k = 0; k < b; k++) cuMemUnmap(ptr + mg.g.band_at(k), mg.g.band_len(k));
        cuMemAddressFree(ptr, sz);
        return 0;
    }
    mg.base = ptr;
    mg.mapped.assign(nb, 1);
    mg.full = (int64_t)sz;
    mg.live = mg.full, mg.low = mg.full;
    return ptr;
}

#define mg_log(mg, ...)                                     \
    do {                                                    \
        if ((mg).log) {                                     \
            std::lock_guard<std::mutex> lk_((mg).log_mu);   \
            fprintf((mg).log, __VA_ARGS__);                 \
            fflush((mg).log);                               \
        }                                                   \
    } while (0)

void mg_thread(MemGuard *pmg) {
    MemGuard &mg = *pmg;
    MgJudge j;
    MgVerdict last;
    int64_t seen = 0;
    std::unique_lock<std::mutex> lk(mg.mu);
    while (!mg.stop) {
        mg.cv.wait_for(lk, std::chrono::milliseconds(mg.period_ms));
        if (mg.stop) break;
        lk.unlock();
        const MgSample s = mg_sample(mg.now());
        if (const int64_t a = mg.acted.load(); a != seen) seen = a, mg_acted(j, s.t, last);
        MgVerdict v;
        if (!mg.want.load()) {  // a request not yet done is not judged again
            v = mg_judge(mg.cfg, j, s, mg.live.load(), mg.full, (int64_t)mg.g.band);
            if (v.bytes) {
                last = v;
                mg.why = v.why;
                mg.free_at_judge = s.mem_free;
                mg.want = v.bytes;
            }
        }
        mg_log(mg, "s %.3f %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", s.t, (long long)s.mem_free,
               (long long)s.mem_avail, (long long)s.swap_free, (long long)s.pswpin, (long long)s.pswpout, (long long)s.psi_some,
               (long long)s.psi_full, (long long)s.self_majflt, (long long)s.self_swap, (long long)mg.live.load(), (long long)v.bytes);
        lk.lock();
    }
}

// At the end of load: the sampler starts (load-time swings are not judged).
void mg_start(stbl_model *m) {
    if (!m->mg) return;
    MemGuard &mg = *m->mg;
    mg_log(mg, "# t mem_free mem_avail swap_free pswpin pswpout psi_some_us psi_full_us self_majflt self_swap live want\n");
    fprintf(stderr, "stbl: memguard: mode %d, %d bands of %.0f MiB, MemFree below %.2f GiB with the %s counts as a lack; "
            "growth while MemAvailable stays above %.2f GiB\n", mg.cfg.mode, mg.g.nb(), mg.g.band / 1048576.0,
            mg.cfg.lo_free / (1ull << 30), mg.cfg.mode >= 2 ? "engine's or other processes' swapping" : "engine's own swapping",
            mg.cfg.grow_avail / (1ull << 30));
    mg.th = std::thread(mg_thread, m->mg);
}

// The cache slots that can hold an expert now.
int mg_live_slots(const stbl_model *m) {
    const MemGuard &mg = *m->mg;
    int n = 0;
    for (int s = 0; s < mg.g.slots; s++) n += mg_usable(mg.g, mg.mapped, s);
    return n;
}

// Unmaps at least `bytes` of the coldest bands (whole bands; fewer when the others are busy). At a safe point only.
void mg_shrink(stbl_model *m, uint64_t bytes, int why) {
    MemGuard &mg = *m->mg;
    ExpertCache &ec = m->ec;
    const auto t0 = std::chrono::steady_clock::now();
    pf_settle(m);                  // no read lands in a slot after this, but abandoned ones still being read (in no list)
    CK(cudaDeviceSynchronize());   // no kernel reads a slot after this
    const auto t1 = std::chrono::steady_clock::now();
    mg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
    for (int s = m->next_slot; s < ec.slots; s++) m->free_slots.push_back(s);  // never used slots join the free list
    m->next_slot = ec.slots;
    std::vector<int8_t> st(ec.slots, kSlotBusy);
    std::vector<double> score(ec.slots, -1.0);
    std::vector<uint64_t> key_of(ec.slots, ~0ull);
    for (int s : m->free_slots) st[s] = kSlotFree;
    double rank = (double)ec.lru.size();  // the eviction's own order: decayed use counts (STBL_EVICT_TAIL) or recency
    for (uint64_t key : ec.lru) {
        const int s = ec.where.find(key)->second.first;
        const bool pinned = std::find(m->wave_pin.begin(), m->wave_pin.end(), key) != m->wave_pin.end();
        st[s] = pinned ? kSlotBusy : kSlotHeld;
        key_of[s] = key;
        score[s] = m->ev_tail > 0 ? m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key] : rank;
        rank -= 1;
    }
    const std::vector<float> warm = mg_warmth(score);
    std::vector<char> after = mg.mapped;
    const std::vector<int> bands = mg_pick_shrink(mg.g, after, st, warm, bytes);
    if (bands.empty()) {
        mg.n_blocked++;
        mg_log(mg, "a %.3f blocked %llu\n", mg.now(), (unsigned long long)bytes);
        return;
    }
    // the slots it takes: experts evicted, free ones off the free list
    std::vector<char> gone(ec.slots, 0);
    int lost = 0, ev = 0;
    for (int b : bands)
        for (int s = mg.g.slot_lo(b); s <= mg.g.slot_hi(b); s++) {
            if (gone[s] || !mg_usable(mg.g, mg.mapped, s) || mg_usable(mg.g, after, s)) continue;
            gone[s] = 1, lost++;
            if (st[s] == kSlotHeld) {
                auto w = ec.where.find(key_of[s]);
                trace_ev(m, 'R', (int)(key_of[s] >> 32), (int)(uint32_t)key_of[s]);
                ec.lru.erase(w->second.second);
                ec.where.erase(w);
                if (m->evs) evs_drop(m, key_of[s]);
                ev++;
            }
        }
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int s) { return gone[s] != 0; }),
                        m->free_slots.end());
    uint64_t freed = 0;
    for (int b : bands) {
        if (cuMemUnmap(mg.base + mg.g.band_at(b), mg.g.band_len(b)) != CUDA_SUCCESS) {
            fprintf(stderr, "stbl: memguard: cuMemUnmap of band %d failed; it stays mapped\n", b);
            after[b] = 1;
            continue;
        }
        freed += mg.g.band_len(b);
        mg.bands_out++;
    }
    for (int s = 0; s < ec.slots; s++)  // the slots of a band that stayed mapped come back, empty
        if (gone[s] && mg_usable(mg.g, after, s)) m->free_slots.push_back(s), lost--;
    mg.mapped = after;
    mg.live -= (int64_t)freed;
    mg.low = std::min(mg.low, mg.live.load());
    mg.n_shrink++, mg.evicted += ev;
    mg.ms_unmap += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const int live = mg_live_slots(m);
    fprintf(stderr, "stbl: memguard: %s (MemFree %.2f GiB): unmapped %zu bands (%.2f GiB), %d slots, %d experts evicted; cache %d "
            "slots (%.1f GiB)\n", mg_why_name(why), mg.free_at_judge.load() / (double)(1ull << 30), bands.size(),
            freed / (double)(1ull << 30), lost, ev, live, live * (double)ec.slot_bytes / (1ull << 30));
    mg_log(mg, "a %.3f shrink %d %llu %d %d %d\n", mg.now(), why, (unsigned long long)freed, lost, ev, live);
}

// Maps up to `bytes` of unmapped bands again (whole bands); their slots join the free list.
void mg_grow(stbl_model *m, uint64_t bytes) {
    MemGuard &mg = *m->mg;
    ExpertCache &ec = m->ec;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<char> want = mg.mapped;
    const std::vector<int> bands = mg_pick_grow(mg.g, want, bytes);
    std::vector<char> now = mg.mapped;
    uint64_t got = 0;
    for (int b : bands) {
        const uint64_t at = mg.g.band_at(b), len = mg.g.band_len(b);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, len, &mg.prop, 0) != CUDA_SUCCESS) break;  // no memory after all: the rest stays out
        const bool ok = cuMemMap(mg.base + at, len, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);
        if (!ok) break;
        if (cuMemSetAccess(mg.base + at, len, mg.ad, 2) != CUDA_SUCCESS) {
            cuMemUnmap(mg.base + at, len);
            break;
        }
        now[b] = 1, got += len, mg.bands_in++;
    }
    int back = 0;
    for (int s = 0; s < ec.slots; s++)
        if (!mg_usable(mg.g, mg.mapped, s) && mg_usable(mg.g, now, s)) m->free_slots.push_back(s), back++;
    mg.mapped = now;
    mg.live += (int64_t)got;
    mg.n_grow++;
    mg.ms_map += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int live = mg_live_slots(m);
    fprintf(stderr, "stbl: memguard: memory free again (MemAvailable above the load's headroom; MemFree %.2f GiB): mapped %.2f GiB, %d slots back; cache %d slots (%.1f GiB)\n",
            mg.free_at_judge.load() / (double)(1ull << 30), got / (double)(1ull << 30), back, live,
            live * (double)ec.slot_bytes / (1ull << 30));
    mg_log(mg, "a %.3f grow %llu %d %d\n", mg.now(), (unsigned long long)got, back, live);
}

// The safe point: carries out the sampler's request, if any.
void mg_poll(stbl_model *m) {
    MemGuard &mg = *m->mg;
    const int64_t w = mg.want.load();
    if (!w) return;
    if (w > 0) mg_shrink(m, (uint64_t)w, mg.why.load());
    else mg_grow(m, (uint64_t)-w);
    mg.acted++;
    mg.want = 0;
}

// Frees `bytes` of the cache for the caller's own growth (long-context buffers mapped as the sequence grows, design 1M #5):
// whatever MemFree lacks of bytes + the guard's target. At a safe point; 0 when the guard is off.
uint64_t mg_make_room(stbl_model *m, uint64_t bytes) {
    if (!m->mg) return 0;
    MemGuard &mg = *m->mg;
    MgSample s;
    mg_parse_meminfo(mg_slurp("/proc/meminfo"), s);
    const double lack = (double)bytes + mg.cfg.target_free - (double)s.mem_free;
    if (s.mem_free < 0 || lack <= 0) return 0;
    const int64_t before = mg.live.load();
    mg.free_at_judge = s.mem_free;
    mg_shrink(m, (uint64_t)lack, kMgSelf);
    mg.acted++;
    return (uint64_t)(before - mg.live.load());
}

// At close: the sampler stops, the counters (the guard and its bands stay till mg_free).
void mg_close(stbl_model *m) {
    if (!m->mg) return;
    MemGuard &mg = *m->mg;
    {
        std::lock_guard<std::mutex> lk(mg.mu);
        mg.stop = true;
    }
    mg.cv.notify_all();
    if (mg.th.joinable()) mg.th.join();
    fprintf(stderr, "stbl: memguard: shrinks %llu (blocked %llu), growths %llu, bands out %llu / in %llu, experts evicted %llu; "
            "lowest %.1f GiB of %.1f; host ms: settle + GPU wait %.1f, unmap %.1f, map %.1f\n",
            (unsigned long long)mg.n_shrink, (unsigned long long)mg.n_blocked, (unsigned long long)mg.n_grow,
            (unsigned long long)mg.bands_out, (unsigned long long)mg.bands_in, (unsigned long long)mg.evicted,
            mg.low / (double)(1ull << 30), mg.full / (double)(1ull << 30), mg.ms_wait, mg.ms_unmap, mg.ms_map);
    if (mg.log) fclose(mg.log), mg.log = nullptr;
}

// After mg_close, once nothing reads the cache (stbl_close: the readers stopped, the device synchronized): with unmap, the bands
// still mapped and the reserved range (every band tried even when one fails; the range only when all are out), then the guard.
// Returns false when some of it could not be unmapped (left to the process's end).
bool mg_free(stbl_model *m, bool unmap) {
    if (!m->mg) return true;
    MemGuard &mg = *m->mg;
    bool ok = true;
    if (unmap && mg.base) {
        for (int b = 0; b < (int)mg.mapped.size(); b++)
            if (mg.mapped[b]) {
                const bool out = cuMemUnmap(mg.base + mg.g.band_at(b), mg.g.band_len(b)) == CUDA_SUCCESS;
                if (out) mg.mapped[b] = 0;
                ok = ok && out;
            }
        ok = ok && cuMemAddressFree(mg.base, mg.g.total) == CUDA_SUCCESS;
    }
    delete m->mg;
    m->mg = nullptr;
    return ok;
}

#else  // STBL_HIP: no band mapping on unified memory; the guard stays off (mg_live_slots 0 = no bands)
void mg_open(stbl_model *m, double head_gib) {}
void mg_thread(MemGuard *pmg) {}
void mg_start(stbl_model *m) {}
int mg_live_slots(const stbl_model *m) { return 0; }
void mg_shrink(stbl_model *m, uint64_t bytes, int why) {}
void mg_grow(stbl_model *m, uint64_t bytes) {}
void mg_poll(stbl_model *m) {}
void mg_close(stbl_model *m) {}
bool mg_free(stbl_model *, bool) { return true; }  // mg_open above never opened a guard: nothing to unmap
#endif  // STBL_HIP
