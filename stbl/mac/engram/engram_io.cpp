// The Engram rows reader (engram.h RowReader): pread on a pool of threads into the staging, a CLOCK row cache per Engram
// layer, per-layer completion of a prepare. macOS has no io_uring: the threads are the queue depth (the CUDA engine's
// fallback is the same, 32 threads; its io_uring ring is the Linux path).
#include "../engine/fault.h"
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "engram.h"

namespace stbl::mac::engram {
namespace {

using Clock = std::chrono::steady_clock;

// A CLOCK cache of whole staged rows (values then scales) of one table.
struct RowCache {
    size_t cap = 0;
    std::vector<uint8_t> data;
    std::vector<uint64_t> key;  // per entry: row + 1 (0: empty)
    std::vector<uint8_t> ref;
    std::unordered_map<uint64_t, uint32_t> at;
    size_t hand = 0;
    std::mutex mu;

    void init(size_t n) {
        cap = n;
        data.assign(n * kStageRow, 0);
        key.assign(n, 0);
        ref.assign(n, 0);
        at.reserve(n * 2);
    }
    bool get(uint64_t row, uint8_t *dst) {
        if (!cap) return false;
        std::lock_guard<std::mutex> g(mu);
        auto it = at.find(row);
        if (it == at.end()) return false;
        ref[it->second] = 1;
        memcpy(dst, &data[(size_t)it->second * kStageRow], kStageRow);
        return true;
    }
    bool has(uint64_t row) {
        if (!cap) return false;
        std::lock_guard<std::mutex> g(mu);
        return at.count(row) != 0;
    }
    void put(uint64_t row, const uint8_t *src) {
        if (!cap) return;
        std::lock_guard<std::mutex> g(mu);
        if (at.count(row)) return;
        for (;;) {  // CLOCK: the first entry without its reference bit, clearing them on the way
            if (!ref[hand]) break;
            ref[hand] = 0;
            hand = (hand + 1) % cap;
        }
        const size_t e = hand;
        hand = (hand + 1) % cap;
        if (key[e]) at.erase(key[e] - 1);
        key[e] = row + 1, ref[e] = 1;
        at[row] = (uint32_t)e;
        memcpy(&data[e * kStageRow], src, kStageRow);
    }
};

}  // namespace

struct RowReader::Impl {
    Layout L;
    IoOptions o;
    int nl = 0, per = 0;
    std::vector<int> vfd, sfd;                    // per layer
    std::vector<uint64_t> voff, soff, nrows;
    std::vector<std::vector<uint8_t>> scales;     // resident scale tables (o.resident_scales)
    std::vector<uint8_t> own_stage;
    uint8_t *stage = nullptr;
    std::vector<int64_t> history;
    std::vector<RowCache> cache;

    // a row read: its values (part 0) and scales (part 1), into dst; the last of its parts puts it in the cache
    struct Row {
        uint8_t *dst;
        uint64_t row;
        int slot, li;
        std::atomic<int> parts;
        bool prefetch;
        uint8_t buf[kStageRow];  // a prefetch's own bytes
    };
    struct Job {
        Row *r;
        int part;
    };
    struct Slot {
        bool busy = false, filled = false;
        int n = 0;
        std::vector<uint8_t> dead;
        std::unique_ptr<std::atomic<int>[]> left;    // per layer: jobs not done
        std::unique_ptr<std::atomic<bool>[]> done;   // per layer
        std::atomic<int> layers_left{0};
        std::atomic<bool> failed{false};
        std::vector<std::vector<std::pair<uint8_t *, const uint8_t *>>> dups;  // per layer: (dst, src) copies at the end
        std::unique_ptr<Row[]> rows;  // max_pos x layers x rows_per_layer, reused
        Clock::time_point t0;
    };
    std::vector<Slot> slots;

    std::mutex qm;
    std::condition_variable qcv, dcv;
    std::deque<Job> q, pq;  // the prepares' jobs, the prefetches'
    std::deque<Job> q2;     // layer_major: the prepares' jobs of the later Engram layers (after q)
    std::deque<Row> prows;  // prefetch rows alive (trimmed when done)
    std::atomic<int> prefetch_live{0};
    bool stop = false;
    int idle = 0;  // workers waiting (under qm)
    std::vector<std::thread> pool;
    std::function<void(int, int)> ready_cb;

    std::mutex sm;  // stats: batch_ms
    IoStats st;
    std::atomic<uint64_t> n_reads{0}, n_bytes{0};
    // prepare's scratch, reused: the batch's first staging of each row (open addressing), its jobs
    std::vector<uint64_t> seen_key;
    std::vector<uint8_t *> seen_dst;
    std::vector<uint32_t> seen_used;
    std::vector<Job> jobs;
    uint8_t **seen(uint64_t row) {  // the slot for row: *slot == nullptr if new
        const size_t mask = seen_key.size() - 1;
        for (size_t i = (row * 0x9E3779B97F4A7C15ull >> 40) & mask;; i = (i + 1) & mask) {
            if (seen_dst[i] && seen_key[i] == row) return &seen_dst[i];
            if (!seen_dst[i]) {
                seen_key[i] = row, seen_used.push_back((uint32_t)i);
                return &seen_dst[i];
            }
        }
    }
    void seen_clear() {
        for (uint32_t i : seen_used) seen_dst[i] = nullptr;
        seen_used.clear();
    }
    // wakes up to k sleeping workers; each woken worker wakes one more while jobs are left (a doubling chain), so
    // the caller makes a few wake-up calls instead of one per worker (notify_all of 64 cost ~85 us on its thread)
    void wake(int k) {
        for (int i = 0; i < k; i++) qcv.notify_one();
    }

    uint8_t *stage_at(int slot, int li, int j, int r) const {
        return stage + ((((size_t)slot * o.max_pos + j) * nl + li) * per + r) * kStageRow;
    }

    void layer_done(Slot &s, int slot, int li) {
        for (auto &d : s.dups[li]) memcpy(d.first, d.second, kStageRow);
        if (s.layers_left.fetch_sub(1) == 1) {
            const float ms = std::chrono::duration<float, std::milli>(Clock::now() - s.t0).count();
            std::lock_guard<std::mutex> g(sm);
            st.batch_ms.push_back(ms);
        }
        if (ready_cb) ready_cb(slot, li);
        {  // last: once done, release() may hand the slot to the next prepare
            std::lock_guard<std::mutex> g(qm);
            s.done[li].store(true);
        }
        dcv.notify_all();
    }

    void run(Job j) {
        Row &r = *j.r;
        const int li = r.li;
        uint8_t *dst = r.prefetch ? r.buf : r.dst;
        bool ok;
        uint64_t bytes = 0;
        if (j.part == 0) {
            ok = pread(vfd[li], dst, kRowBytes, (off_t)(voff[li] + r.row * kRowBytes)) == kRowBytes;
            bytes = kRowBytes;
        } else {
            ok = pread(sfd[li], dst + kRowBytes, kScaleBytes, (off_t)(soff[li] + r.row * kScaleBytes)) == kScaleBytes;
            bytes = kScaleBytes;
        }
        if (ok && !r.prefetch && stbl::mac::fault::hit(stbl::mac::fault::kEngramRead)) ok = false;  // stbl_mac_fault (tests)
        n_reads++, n_bytes += bytes;
        if (r.prefetch) {
            if (r.parts.fetch_sub(1) == 1) {
                if (ok) cache[li].put(r.row, dst);
                prefetch_live--;
            }
            return;
        }
        Slot &s = slots[r.slot];
        if (!ok) s.failed = true;
        if (r.parts.fetch_sub(1) == 1 && ok && !s.failed) cache[li].put(r.row, dst);
        if (s.left[li].fetch_sub(1) == 1) layer_done(s, r.slot, li);
    }

    void worker() {
        for (;;) {
            Job j;
            bool more;
            {
                std::unique_lock<std::mutex> g(qm);
                idle++;
                qcv.wait(g, [&] { return stop || !q.empty() || !q2.empty() || !pq.empty(); });
                idle--;
                if (stop) return;
                if (!q.empty()) j = q.front(), q.pop_front();
                else if (!q2.empty()) j = q2.front(), q2.pop_front();
                else j = pq.front(), pq.pop_front();
                more = idle > 0 && (!q.empty() || !q2.empty() || !pq.empty());
            }
            if (more) qcv.notify_one();
            run(j);
        }
    }

    // rows of layer li at position p (history must hold p)
    void rows_of(int li, int64_t p, uint64_t *rows) const { hash_rows(L, li, history.data(), p, rows); }

    void push_history(const int32_t *tokens, int64_t pos0, int n, const uint8_t *dead) {
        if (pos0 < 0 || pos0 > (int64_t)history.size()) throw std::runtime_error("engram: positions must follow the history");
        history.resize(pos0);
        for (int j = 0; j < n; j++) {
            if (dead && dead[j]) history.push_back(kDead);
            else {
                if (tokens[j] < 0 || tokens[j] >= (int32_t)L.token_map.size()) throw std::runtime_error("engram: token id out of range");
                history.push_back(L.token_map[tokens[j]]);
            }
        }
    }
};

size_t RowReader::stage_bytes(const Layout &L, const IoOptions &o) {
    return (size_t)o.slots * o.max_pos * L.layers() * L.rows_per_layer() * kStageRow;
}

RowReader::RowReader(const Layout &L, const std::vector<TableSrc> &tables, const IoOptions &o, uint8_t *stage)
    : p_(new Impl) {
    Impl &m = *p_;
    m.L = L, m.o = o, m.nl = L.layers(), m.per = L.rows_per_layer();
    if ((int)tables.size() != m.nl) throw std::runtime_error("engram: one table per Engram layer");
    for (int li = 0; li < m.nl; li++) {
        const TableSrc &t = tables[li];
        if (t.rows != L.num_embeddings[li]) throw std::runtime_error("engram: table rows differ from engram_num_embeddings");
        const int vf = open(t.values_path.c_str(), O_RDONLY), sf = open(t.scales_path.c_str(), O_RDONLY);
        if (vf < 0 || sf < 0) throw std::runtime_error("engram: cannot open " + t.values_path);
        if (o.nocache) fcntl(vf, F_NOCACHE, 1), fcntl(sf, F_NOCACHE, 1);
        fcntl(vf, F_RDAHEAD, 0), fcntl(sf, F_RDAHEAD, 0);
        m.vfd.push_back(vf), m.sfd.push_back(sf);
        m.voff.push_back(t.values_off), m.soff.push_back(t.scales_off), m.nrows.push_back(t.rows);
    }
    if (o.resident_scales) {
        m.scales.resize(m.nl);
        for (int li = 0; li < m.nl; li++) {
            const size_t bytes = m.nrows[li] * kScaleBytes;
            m.scales[li].resize(bytes);
            std::atomic<bool> ok{true};
            std::vector<std::thread> th;
            const size_t chunk = 64u << 20;
            std::atomic<size_t> next{0};
            for (int t = 0; t < 8; t++)
                th.emplace_back([&, li] {
                    for (size_t a; (a = next.fetch_add(chunk)) < bytes;) {
                        const size_t len = std::min(chunk, bytes - a);
                        if (pread(m.sfd[li], m.scales[li].data() + a, len, (off_t)(m.soff[li] + a)) != (ssize_t)len) ok = false;
                    }
                });
            for (auto &t : th) t.join();
            if (!ok) throw std::runtime_error("engram: reading the scale table failed");
        }
    }
    if (stage) m.stage = stage;
    else m.own_stage.assign(stage_bytes(L, o), 0), m.stage = m.own_stage.data();
    if (m.nl > 16) throw std::runtime_error("engram: more than 16 Engram layers");
    size_t cap = 64;
    while (cap < (size_t)4 * o.max_pos * m.per) cap *= 2;
    m.seen_key.assign(cap, 0), m.seen_dst.assign(cap, nullptr);
    m.cache = std::vector<RowCache>(m.nl);
    for (auto &c : m.cache) c.init(o.cache_rows);
    m.slots = std::vector<Impl::Slot>(o.slots);
    for (auto &s : m.slots) {
        s.left.reset(new std::atomic<int>[m.nl]);
        s.done.reset(new std::atomic<bool>[m.nl]);
        for (int li = 0; li < m.nl; li++) s.left[li] = 0, s.done[li] = false;
        s.rows.reset(new Impl::Row[(size_t)o.max_pos * m.nl * m.per]);
        s.dups.resize(m.nl);
        s.dead.assign(o.max_pos, 0);
    }
    for (int t = 0; t < o.threads; t++) m.pool.emplace_back([&m] { m.worker(); });
}

RowReader::~RowReader() {
    Impl &m = *p_;
    {  // the reads not started are dropped (a prefill stopped half way: stbl_cancel, an error), those running end: once
       // the workers are joined, nothing writes into the staging (was: every busy slot's reads waited for, seconds on a
       // long prompt's)
        std::lock_guard<std::mutex> g(m.qm);
        m.stop = true;
        m.q.clear(), m.q2.clear(), m.pq.clear();
    }
    m.qcv.notify_all();
    for (auto &t : m.pool) t.join();
    for (int fd : m.vfd) close(fd);
    for (int fd : m.sfd) close(fd);
}

int RowReader::reserve(int n) {
    Impl &m = *p_;
    if (n < 1 || n > m.o.max_pos) throw std::runtime_error("engram: prepare of more positions than max_pos");
    int slot = -1;
    for (int i = 0; i < (int)m.slots.size(); i++)
        if (!m.slots[i].busy) { slot = i; break; }
    if (slot < 0) throw std::runtime_error("engram: every staging slot in use (release tickets once their GPU work is done)");
    Impl::Slot &s = m.slots[slot];
    s.busy = true, s.filled = false, s.n = n, s.failed = false;
    for (int li = 0; li < m.nl; li++) s.done[li] = false;
    return slot;
}

int RowReader::prepare(const int32_t *tokens, int64_t pos0, int n, const uint8_t *dead) {
    const int slot = reserve(n);
    fill(slot, tokens, pos0, dead);
    return slot;
}

void RowReader::fill(int slot, const int32_t *tokens, int64_t pos0, const uint8_t *dead) {
    Impl &m = *p_;
    Impl::Slot &s = m.slots[slot];
    if (!s.busy || s.filled) throw std::runtime_error("engram: fill of a slot not reserved");
    const int n = s.n;
    m.push_history(tokens, pos0, n, dead);  // (first: when it throws the slot has no reads, release() waits for none)
    s.filled = true, s.t0 = Clock::now();
    int used = 0;
    for (int j = 0; j < m.o.max_pos; j++) s.dead[j] = j < n && dead ? dead[j] : 0;
    std::vector<Impl::Job> &jobs = m.jobs;
    jobs.clear();
    int count[16] = {};
    uint64_t asked = 0, hits = 0, dups = 0;
    for (int li = 0; li < m.nl; li++) {
        s.dups[li].clear();
        m.seen_clear();
        for (int j = 0; j < n; j++) {
            if (s.dead[j]) {
                memset(m.stage_at(slot, li, j, 0), 0, (size_t)m.per * kStageRow);
                continue;
            }
            uint64_t rows[64];
            m.rows_of(li, pos0 + j, rows);
            for (int r = 0; r < m.per; r++) {
                uint8_t *dst = m.stage_at(slot, li, j, r);
                asked++;
                uint8_t **f = m.seen(rows[r]);
                if (*f) {
                    s.dups[li].push_back({dst, *f});
                    dups++;
                    continue;
                }
                *f = dst;
                if (m.cache[li].get(rows[r], dst)) {
                    hits++;
                    continue;
                }
                const bool rs = !m.scales.empty();
                if (rs) memcpy(dst + kRowBytes, &m.scales[li][rows[r] * kScaleBytes], kScaleBytes);
                Impl::Row &row = s.rows[used++];
                row.dst = dst, row.row = rows[r], row.slot = slot, row.li = li, row.parts = rs ? 1 : 2, row.prefetch = false;
                jobs.push_back({&row, 0});
                if (!rs) jobs.push_back({&row, 1});
                count[li] += rs ? 1 : 2;
            }
        }
    }
    {
        std::lock_guard<std::mutex> g(m.sm);
        m.st.rows += asked, m.st.hits += hits, m.st.dups += dups;
    }
    s.layers_left = m.nl;
    for (int li = 0; li < m.nl; li++) s.left[li] = count[li], s.done[li] = false;
    {
        std::lock_guard<std::mutex> g(m.qm);
        for (auto &j : jobs) (m.o.layer_major && j.r->li > 0 ? m.q2 : m.q).push_back(j);  // layer order: the first Engram layer's rows first
    }
    m.wake(std::min<int>((int)jobs.size(), 4));
    for (int li = 0; li < m.nl; li++)
        if (!count[li]) m.layer_done(s, slot, li);
}

void RowReader::prefetch(const int32_t *tokens, int64_t pos0, int n) {
    Impl &m = *p_;
    if (pos0 < 0 || pos0 > (int64_t)m.history.size()) return;
    // the guess's history: the real one up to pos0, then the guessed tokens (the real history is not changed)
    std::vector<int64_t> h(m.history.begin(), m.history.begin() + pos0);
    for (int j = 0; j < n; j++) {
        if (tokens[j] < 0 || tokens[j] >= (int32_t)m.L.token_map.size()) return;
        h.push_back(m.L.token_map[tokens[j]]);
    }
    std::lock_guard<std::mutex> g(m.qm);
    while (!m.prows.empty() && m.prefetch_live.load() == 0) m.prows.pop_front();  // all done: free them
    for (int li = 0; li < m.nl; li++)
        for (int j = 0; j < n; j++) {
            uint64_t rows[64];
            hash_rows(m.L, li, h.data(), pos0 + j, rows);
            for (int r = 0; r < m.per; r++) {
                if (m.cache[li].has(rows[r])) continue;
                m.prows.emplace_back();
                Impl::Row &row = m.prows.back();
                row.dst = nullptr, row.row = rows[r], row.slot = -1, row.li = li, row.prefetch = true;
                memset(row.buf, 0, kStageRow);
                const bool rs = !m.scales.empty();
                if (rs) memcpy(row.buf + kRowBytes, &m.scales[li][rows[r] * kScaleBytes], kScaleBytes);
                row.parts = rs ? 1 : 2;
                m.prefetch_live++;
                m.pq.push_back({&row, 0});
                if (!rs) m.pq.push_back({&row, 1});
            }
        }
    m.qcv.notify_one();  // the chain wakes more
}

bool RowReader::ready(int slot, int li) const { return p_->slots[slot].done[li].load(); }

void RowReader::wait(int slot, int li) {
    Impl &m = *p_;
    Impl::Slot &s = m.slots[slot];
    std::unique_lock<std::mutex> g(m.qm);
    m.dcv.wait(g, [&] { return s.done[li].load(); });
    if (s.failed) throw std::runtime_error("engram: a row read failed");
}

bool RowReader::wait_for(int slot, int li, uint64_t timeout_ns, std::string &err) {
    Impl &m = *p_;
    Impl::Slot &s = m.slots[slot];
    std::unique_lock<std::mutex> g(m.qm);
    if (!m.dcv.wait_for(g, std::chrono::nanoseconds(timeout_ns), [&] { return s.done[li].load(); })) {
        err = "engram: rows not in after the timeout";
        return false;
    }
    if (s.failed) {
        err = "engram: a row read failed";
        return false;
    }
    return true;
}

void RowReader::truncate(int64_t pos) {
    Impl &m = *p_;
    if (pos < (int64_t)m.history.size()) m.history.resize(std::max<int64_t>(pos, 0));
}

void RowReader::set_history(const std::vector<int64_t> &h) { p_->history = h; }

void RowReader::on_ready(std::function<void(int, int)> f) { p_->ready_cb = std::move(f); }

void RowReader::release(int slot) {
    Impl &m = *p_;
    if (!m.slots[slot].filled) {  // reserved, never filled: no reads
        m.slots[slot].busy = false;
        return;
    }
    for (int li = 0; li < m.nl; li++) {  // reads still in flight write into this staging
        std::unique_lock<std::mutex> g(m.qm);
        m.dcv.wait(g, [&] { return m.slots[slot].done[li].load(); });
    }
    m.slots[slot].busy = false;
    if (m.slots[slot].failed) throw std::runtime_error("engram: a row read failed (the GPU read incomplete rows)");
}

const uint8_t *RowReader::staged(int slot, int li, int j) const { return p_->stage_at(slot, li, j, 0); }
int RowReader::n_of(int slot) const { return p_->slots[slot].n; }
const uint8_t *RowReader::dead_of(int slot) const { return p_->slots[slot].dead.data(); }
IoStats RowReader::stats() const {
    std::lock_guard<std::mutex> g(p_->sm);
    IoStats s = p_->st;
    s.reads = p_->n_reads, s.bytes = p_->n_bytes;
    return s;
}
void RowReader::reset_stats() {
    std::lock_guard<std::mutex> g(p_->sm);
    p_->st = IoStats();
    p_->n_reads = 0, p_->n_bytes = 0;
}
const Layout &RowReader::layout() const { return p_->L; }
const std::vector<int64_t> &RowReader::history() const { return p_->history; }

}  // namespace stbl::mac::engram
