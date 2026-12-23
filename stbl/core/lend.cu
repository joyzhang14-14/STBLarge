// STBL_CACHE_BANDS's leases (stbl_mem_lendable / stbl_mem_borrow / stbl_mem_return / stbl_mem_poll). A caller about to need
// memory the expert cache holds (a large image's decode and resize, a vision tower opened on its first image) borrows whole bands
// of the cache: the coldest bands' experts are evicted and the bands unmapped, so their memory is the system's at once (each
// band's handle went with cuMemRelease at its map) and the caller's own malloc / cudaMalloc gets it. Returning maps fresh bands
// back, each only while MemAvailable stays at or above max(what it was when the lease was made less 64 MiB, 1 GiB); what that
// gate keeps waits for stbl_mem_poll (a caller's idle loop) or the next return. The slots of a band mapped back are empty: their
// experts come back as misses. Only with STBL_CACHE_BANDS's own mapping (m->cb): STBL_MEMGUARD and STBL_PF_DEVTMP map the cache
// their own way. At a safe point only: between two forwards, on the thread that runs them. Not a compile unit: stbl/model.cu
// includes it last in its first anonymous namespace, so that the code before keeps its place.

#ifndef STBL_HIP  // the bands are mapped with the CUDA driver API; HIP keeps the off stubs
struct CbLease {
    int64_t id = 0;
    bool returning = false;
    int64_t avail_before = 0;  // MemAvailable when it was made (bytes)
    int64_t moved_at = 0;      // CacheBands::moved after its own bands went (less its own taken back since)
    std::vector<int> bands;    // unmapped for it (once returning: those still waiting for the gate)
    int lost = 0;              // its bands mapped again but neither usable nor unmappable (CacheBands::stuck)
};

struct CacheBands {
    MgGeom g;
    CUdeviceptr base = 0;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc ad[2] = {};
    int nad = 1;
    std::vector<char> mapped;
    std::vector<CbLease> leases;
    int64_t next = 1;
    int64_t moved = 0;  // bytes the leases have unmapped, less those mapped back: the engine's own change to MemAvailable
    std::vector<char> stuck;  // per band: mapped again but its access could not be set nor the mapping undone (unmapped at close)
    uint64_t pf_bytes = 0;    // the layer-wise prefill's buffers at their largest (the load's count, before the cache was mapped)
    int64_t nleases = 0;                          // the ledger, for the close line: leases made,
    uint64_t lent = 0, back = 0, lost = 0;        // bytes unmapped for them, mapped back, stuck (mapped again, unusable)
};

// cband_map's record (core/io_uring.cu dslot_alloc, core/engine_load.cu): the cache's range in bands, all mapped.
void cb_record(stbl_model *m, CUdeviceptr base, size_t sz, size_t band, int slots, uint64_t slot_bytes, const CUmemAllocationProp &prop,
               const CUmemAccessDesc *ad, int nad) {
    CacheBands *c = new CacheBands();
    c->base = base, c->prop = prop, c->nad = nad;
    for (int i = 0; i < nad; i++) c->ad[i] = ad[i];
    c->g.band = band, c->g.total = sz, c->g.slots = slots, c->g.slot_bytes = slot_bytes;
    c->mapped.assign(c->g.nb(), 1);
    c->stuck.assign(c->g.nb(), 0);
    c->pf_bytes = m->lwp ? m->lwp->bytes : 0;  // pf_alloc's count for STBL_PREFILL_MAX positions (core/engine_load.cu)
    m->cb = c;
}

int64_t cb_avail() {
    MgSample s;
    mg_parse_meminfo(mg_slurp("/proc/meminfo"), s);
    return s.mem_avail;
}

// The fewest usable slots a forward needs (the load's check, core/engine_load.cu) plus what the layer-wise prefill borrows at
// its largest (not with buffers of their own: STBL_DIRECT_SLOT's pf_dev). The cache's lowest slots, this many, are never lent:
// a contiguous run, so the prefill's run of slots (pf_borrow) is always there.
int cb_floor(const stbl_model *m) {
    int n = (m->wave ? 2 : 1) * std::min(kMaxPos * m->c.topk, m->c.experts) + 1;
    if (m->lwp && !m->pf_dev) {
        const uint64_t pb = m->cb ? std::max<uint64_t>(m->cb->pf_bytes, m->lwp->bytes) : m->lwp->bytes;
        n += (int)((pb + m->ec.slot_bytes - 1) / m->ec.slot_bytes) + m->lwp->pool_n;
    }
    return n;
}

// The slots' states and warmth as mg_shrink sees them (a slot in no list is busy: a read may still land in it).
void cb_states(stbl_model *m, std::vector<int8_t> &st, std::vector<float> &warm, std::vector<uint64_t> &key_of) {
    ExpertCache &ec = m->ec;
    st.assign(ec.slots, kSlotBusy);
    key_of.assign(ec.slots, ~0ull);
    std::vector<double> score(ec.slots, -1.0);
    for (int s : m->free_slots) st[s] = kSlotFree;
    for (int s = m->next_slot; s < ec.slots; s++) st[s] = kSlotFree;
    double rank = (double)ec.lru.size();
    for (uint64_t key : ec.lru) {
        const int s = ec.where.find(key)->second.first;
        const bool pinned = std::find(m->wave_pin.begin(), m->wave_pin.end(), key) != m->wave_pin.end();
        st[s] = pinned ? kSlotBusy : kSlotHeld;
        key_of[s] = key;
        score[s] = m->ev_tail > 0 ? m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key] : rank;
        rank -= 1;
    }
    warm = mg_warmth(score);
}

int cb_live(const CacheBands &c, const std::vector<char> &mapped) {
    int n = 0;
    for (int s = 0; s < c.g.slots; s++) n += mg_usable(c.g, mapped, s);
    return n;
}

// The bands a lease of `bytes` takes (coldest first), stopping where the usable slots would fall below the floor.
std::vector<int> cb_pick(stbl_model *m, uint64_t bytes, std::vector<char> &after, const std::vector<int8_t> &st, const std::vector<float> &warm) {
    CacheBands &c = *m->cb;
    after = c.mapped;
    std::vector<char> trial = c.mapped;
    const std::vector<int> all = mg_pick_shrink(c.g, trial, st, warm, ~0ull);
    const int floor = cb_floor(m);
    const uint64_t kept = (uint64_t)floor * c.g.slot_bytes;  // the lowest `floor` slots: never lent
    std::vector<int> got;
    uint64_t sum = 0;
    for (int b : all) {
        if (sum >= bytes) break;
        if (c.g.band_at(b) < kept) continue;
        after[b] = 0;
        if (cb_live(c, after) < floor) {
            after[b] = 1;
            break;
        }
        got.push_back(b), sum += c.g.band_len(b);
    }
    return got;
}

uint64_t cb_lendable(stbl_model *m) {
    if (!m->cb || m->cl) return 0;
    std::vector<int8_t> st;
    std::vector<float> warm;
    std::vector<uint64_t> key_of;
    cb_states(m, st, warm, key_of);
    std::vector<char> after;
    uint64_t sum = 0;
    for (int b : cb_pick(m, ~0ull, after, st, warm)) sum += m->cb->g.band_len(b);
    return sum;
}

size_t cb_take_back(stbl_model *m, CbLease &l);

int64_t cb_borrow(stbl_model *m, uint64_t bytes) {
    if (!m->cb)
        throw std::runtime_error("stbl_mem_borrow: the expert cache is not mapped in bands (STBL_CACHE_BANDS=1; not with STBL_MEMGUARD "
                                 "or STBL_PF_DEVTMP)");
    if (m->cl) throw std::runtime_error("stbl_mem_borrow: not with cluster support (its experts are promised to the head)");
    CacheBands &c = *m->cb;
    ExpertCache &ec = m->ec;
    const int64_t avail0 = cb_avail();
    std::vector<int8_t> st;
    std::vector<float> warm;
    std::vector<uint64_t> key_of;
    std::vector<char> after;
    auto plan = [&]() {  // the bands, from the slots' states now (cb_states counts the never used slots as free)
        cb_states(m, st, warm, key_of);
        const std::vector<int> b = cb_pick(m, bytes, after, st, warm);
        uint64_t sum = 0;
        for (int x : b) sum += c.g.band_len(x);
        if (sum < bytes || !bytes) {
            char why[256];
            snprintf(why, sizeof why, "stbl_mem_borrow: can lend %.1f MiB of %.1f MiB: the rest would take the expert cache below the %d slots "
                     "a forward needs, or its bands are in use", sum / 1048576.0, bytes / 1048576.0, cb_floor(m));
            throw std::runtime_error(why);
        }
        return b;
    };
    plan();  // nothing changes when it cannot lend enough
    pf_settle(m);  // then no read lands in a slot it takes (queued prefetches cancelled), and no kernel reads one
    CK(cudaDeviceSynchronize());
    const std::vector<int> bands = plan();  // again (the settle may change the warmth: a refusal here leaves the cache's experts alone)
    {  // the containers' room before anything changes: no allocation between the first unmap and the lease's record
        size_t add = (size_t)(ec.slots - m->next_slot);
        for (int b : bands) add += (size_t)(c.g.slot_hi(b) - c.g.slot_lo(b) + 1);
        m->free_slots.reserve(m->free_slots.size() + 2 * add);
        c.leases.reserve(c.leases.size() + 1);
    }
    for (int s = m->next_slot; s < ec.slots; s++) m->free_slots.push_back(s);  // never used slots join the free list (mg_shrink)
    m->next_slot = ec.slots;
    std::vector<char> gone(ec.slots, 0);
    for (int b : bands)
        for (int s = c.g.slot_lo(b); s <= c.g.slot_hi(b); s++) {
            if (gone[s] || !mg_usable(c.g, c.mapped, s) || mg_usable(c.g, after, s)) continue;
            gone[s] = 1;
            if (st[s] == kSlotHeld) {  // its expert evicted (as mg_shrink: the eviction clock and the warmth are left alone)
                auto w = ec.where.find(key_of[s]);
                trace_ev(m, 'R', (int)(key_of[s] >> 32), (int)(uint32_t)key_of[s]);
                ec.lru.erase(w->second.second);
                ec.where.erase(w);
                if (m->evs) evs_drop(m, key_of[s]);
            }
        }
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int s) { return gone[s] != 0; }), m->free_slots.end());
    CbLease l;
    l.id = c.next++, l.avail_before = avail0;
    l.bands.reserve(bands.size());
    for (int b : bands) {
        if (cuMemUnmap(c.base + c.g.band_at(b), c.g.band_len(b)) != CUDA_SUCCESS) {
            after[b] = 1;  // stays mapped: its slots come back below
            continue;
        }
        l.bands.push_back(b);
        c.moved += (int64_t)c.g.band_len(b);
        c.lent += c.g.band_len(b);
    }
    c.nleases++;
    l.moved_at = c.moved;
    for (int s = 0; s < ec.slots; s++)
        if (gone[s] && mg_usable(c.g, after, s)) m->free_slots.push_back(s);
    c.mapped = after;
    uint64_t got = 0;
    for (int b : l.bands) got += c.g.band_len(b);
    if (got < bytes) {  // the driver kept some bands mapped: what was unmapped goes back (as a return), the caller gets an error
        l.returning = true;
        c.leases.push_back(l);
        const size_t wait = cb_take_back(m, c.leases.back());
        if (!wait) c.leases.pop_back();
        char why[200];
        snprintf(why, sizeof why, "stbl_mem_borrow: unmapping bands failed: lent %.1f MiB of %.1f MiB, %s", got / 1048576.0,
                 bytes / 1048576.0, wait ? "the rest mapped back by stbl_mem_poll once the memory is free" : "taken back");
        throw std::runtime_error(why);
    }
    c.leases.push_back(l);
    return l.id;
}

// Maps a returning lease's waiting bands while the gate allows; their usable slots join the free list. Returns those still waiting.
// The gate's line: MemAvailable at the lease's making, moved by what the engine itself has unmapped or mapped back since (other
// leases), less 64 MiB, and never under 1 GiB: so a band comes back only once the memory the lease freed is free again (its borrower
// done with it, no other program holding it), not because another lease's bands happen to be out.
size_t cb_take_back(stbl_model *m, CbLease &l) {
    CacheBands &c = *m->cb;
    const int64_t line = std::max<int64_t>(l.avail_before + (c.moved - l.moved_at) - (64ll << 20), 1ll << 30);
    int64_t avail = cb_avail();
    std::vector<char> now = c.mapped;
    std::vector<int> still;
    still.reserve(l.bands.size());
    m->free_slots.reserve(m->free_slots.size() + c.g.slots / std::max(1, c.g.nb()) * (l.bands.size() + 2) + 2);
    bool first = true;
    for (int b : l.bands) {
        const uint64_t at = c.g.band_at(b), len = c.g.band_len(b);
        if (!first) avail = std::min(avail, cb_avail());  // sampled again: mapping a host NUMA band takes up to 27 ms (probe 3)
        first = false;
        bool ok = avail - (int64_t)len >= line;
        CUmemGenericAllocationHandle h;
        if (ok) ok = cuMemCreate(&h, len, &c.prop, 0) == CUDA_SUCCESS;
        if (ok) {
            ok = cuMemMap(c.base + at, len, 0, h, 0) == CUDA_SUCCESS;
            cuMemRelease(h);  // freed with its mapping
            if (ok && cuMemSetAccess(c.base + at, len, c.ad, c.nad) != CUDA_SUCCESS) {
                ok = false;
                if (cuMemUnmap(c.base + at, len) != CUDA_SUCCESS) {  // mapped but unusable: never a slot's, unmapped at close
                    c.stuck[b] = 1, l.lost++, c.lost += len;
                    avail -= (int64_t)len, c.moved -= (int64_t)len, l.moved_at -= (int64_t)len;  // its memory is taken again
                    continue;  // out of the lease (it cannot come back), not waiting
                }
            }
        }
        if (ok) now[b] = 1, avail -= (int64_t)len, c.moved -= (int64_t)len, l.moved_at -= (int64_t)len, c.back += len;  // its own: not a move of others
        else still.push_back(b);
    }
    for (int s = 0; s < c.g.slots; s++)
        if (!mg_usable(c.g, c.mapped, s) && mg_usable(c.g, now, s)) m->free_slots.push_back(s);
    c.mapped = now;
    l.bands = still;
    return still.size();
}

int cb_poll(stbl_model *m);

// 0: all back; 1: some bands wait for the gate (stbl_mem_poll); 2: back, but some bands could be neither used nor unmapped
// (the cache is smaller till the close); -1: no such lease (nothing changes).
int cb_return(stbl_model *m, int64_t id) {
    if (!m->cb) return -1;
    std::vector<CbLease> &L = m->cb->leases;
    if (std::none_of(L.begin(), L.end(), [&](const CbLease &l) { return l.id == id && !l.returning; })) return -1;
    cb_poll(m);  // the earlier returns still waiting first (a caller that never polls still gets them back)
    for (size_t i = 0; i < L.size(); i++) {
        if (L[i].id != id) continue;
        L[i].returning = true;
        if (!cb_take_back(m, L[i])) {
            const int lost = L[i].lost;
            L.erase(L.begin() + i);
            return lost ? 2 : 0;
        }
        return 1;
    }
    return -1;
}

// The bands of returned leases still waiting for the gate.
int cb_poll(stbl_model *m) {
    if (!m->cb) return 0;
    std::vector<CbLease> &L = m->cb->leases;
    int left = 0;
    for (size_t i = 0; i < L.size();) {
        if (L[i].returning && !cb_take_back(m, L[i])) {
            L.erase(L.begin() + i);
            continue;
        }
        if (L[i].returning) left += (int)L[i].bands.size();
        i++;
    }
    return left;
}

// stbl_close: the bands still mapped, then the range (the leases' bands are unmapped already).
bool cb_close(stbl_model *m) {
    CacheBands &c = *m->cb;
    bool ok = true;
    for (int b = 0; b < c.g.nb(); b++)
        if ((c.mapped[b] || c.stuck[b]) && cuMemUnmap(c.base + c.g.band_at(b), c.g.band_len(b)) != CUDA_SUCCESS) ok = false;
    ok = ok && cuMemAddressFree(c.base, c.g.total) == CUDA_SUCCESS;
    fprintf(stderr, "stbl: STBL_CACHE_BANDS ledger: %lld leases, lent %llu bytes, taken back %llu bytes, stuck %llu bytes, out at close %llu bytes\n",
            (long long)c.nleases, (unsigned long long)c.lent, (unsigned long long)c.back, (unsigned long long)c.lost,
            (unsigned long long)(c.lent - c.back - c.lost));
    fprintf(stderr, ok ? "stbl: close: freed the expert cache's bands (%.2f GiB)\n"
                       : "stbl: close: the expert cache's bands (%.2f GiB) could not all be unmapped: kept till the process ends\n",
            c.g.total / (double)(1ull << 30));
    delete m->cb;
    m->cb = nullptr;
    return ok;
}

#else  // STBL_HIP: no cache in bands (cband_on is false): nothing to lend, no lease to return
uint64_t cb_lendable(stbl_model *) { return 0; }
int64_t cb_borrow(stbl_model *, uint64_t) {
    throw std::runtime_error("stbl_mem_borrow: STBL_CACHE_BANDS is not available in the HIP build");
}
int cb_return(stbl_model *, int64_t) { return -1; }
int cb_poll(stbl_model *) { return 0; }
#endif  // STBL_HIP
