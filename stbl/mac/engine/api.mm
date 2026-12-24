// The C interface of stbl/stbl.h on the Mac engine (docs/mac/engine.md, "The C interface"): every entry point the CUDA
// library exports, so that ctypes finds each name run.py, serve.py, serve_conc.py, conc.py and scripts/bench_suite.py
// look up. What the Mac engine does not have answers as stbl.h says a library without it answers (-1 / -2 with
// stbl_error, zero counters), never by crashing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "engine/engine.h"
#include "engine/fault.h"
#include "engine/routed.h"
#include "stbl.h"

using namespace stbl::mac;

namespace {

bool env_on(const char *name, bool dflt) {
    const char *v = getenv(name);
    if (!v || !*v) return dflt;
    return strcmp(v, "0") != 0;
}
long env_int(const char *name, long dflt) {
    const char *v = getenv(name);
    return v && *v ? atol(v) : dflt;
}
double env_f(const char *name, double dflt) {
    const char *v = getenv(name);
    return v && *v ? atof(v) : dflt;
}

constexpr double kGiB = 1024.0 * 1024 * 1024;

id<MTLBuffer> alloc(stbl_model *m, size_t bytes, const char *label) {
    id<MTLBuffer> b = ctx_alloc(m->mods.ctx, bytes, label);
    if (!b) throw std::runtime_error(std::string("buffer ") + label + ": Metal refused " + std::to_string(bytes) + " bytes");
    memset(buf_ptr(b), 0, bytes);
    return b;
}

// The forward's activations and the routes (engine/types.h).
void alloc_acts(stbl_model *m) {
    const ModelCfg &c = m->cfg;
    const size_t P = kMaxPos, D = c.dim, H = (size_t)c.hc * D;
    Acts &a = m->acts;
    a.tokens = alloc(m, P * 4, "acts.tokens");
    a.h = alloc(m, P * H * 4, "acts.h");
    a.res = alloc(m, P * H * 4, "acts.res");
    a.xn = alloc(m, P * D * 4, "acts.xn");
    a.sub = alloc(m, P * D * 4, "acts.sub");
    a.shared = alloc(m, P * D * 4, "acts.shared");
    a.routed = alloc(m, P * kMaxTopk * D * 4, "acts.routed");
    a.logits = alloc(m, P * (size_t)c.vocab * 4, "acts.logits");
    a.top = alloc(m, P * 8, "acts.top");
    m->routes.resize((size_t)c.layers + c.ds_layers);
    for (size_t g = 0; g < m->routes.size(); g++) {
        Route &r = m->routes[g];
        r.group = (int)g;
        r.ids = alloc(m, P * kMaxTopk * 4, "route.ids");
        r.w = alloc(m, P * kMaxTopk * 4, "route.w");
        r.hit = alloc(m, P * kMaxTopk * 4, "route.hit");
        r.slot = alloc(m, P * kMaxTopk * 4, "route.slot");
        r.miss = alloc(m, (1 + P * kMaxTopk) * 4, "route.miss");
        r.guess = alloc(m, (1 + kMaxGuess) * 4, "route.guess");
    }
    if (m->spec_top > 0) {  // the stall-time guess's own activations and route (step.mm)
        Acts &g = m->sacts;
        g.tokens = a.tokens;
        g.h = alloc(m, P * H * 4, "spec.h");
        g.res = alloc(m, P * H * 4, "spec.res");
        g.xn = alloc(m, P * D * 4, "spec.xn");
        g.sub = alloc(m, P * D * 4, "spec.sub");
        g.routed = alloc(m, P * kMaxTopk * D * 4, "spec.routed");
        Route &r = m->sroute;
        r.ids = alloc(m, P * kMaxTopk * 4, "spec.ids");
        r.w = alloc(m, P * kMaxTopk * 4, "spec.w");
        r.hit = alloc(m, P * kMaxTopk * 4, "spec.hit");
        r.slot = alloc(m, P * kMaxTopk * 4, "spec.slot");
        r.miss = alloc(m, (1 + P * kMaxTopk) * 4, "spec.miss");
        r.guess = alloc(m, (1 + kMaxGuess) * 4, "spec.guess");
    }
}

void free_all(stbl_model *m) {
    Modules &md = m->mods;
    if (m->vision) vision::close(m->vision), m->vision = nullptr;
    if (md.prefill) prefill::close(md.prefill);
    if (md.dspark) dspark::close(md.dspark);
    if (md.experts) experts::close(md.experts);
    if (md.engram) engram::close(md.engram);
    if (md.attn) attn::unload(md.attn);
    if (md.block) block::unload(md.block);
    Ctx *ctx = md.ctx;
    st::Model *ckpt = md.ckpt;
    md = Modules();
    m->acts = Acts();
    m->routes.clear();
    m->sacts = Acts();
    m->sroute = Route();
    m->keep_alive.stop_wait();
    m->ev_p = nil, m->spec_q = nil;
    m->ev = nil, m->ev_rows = nil;
    delete ckpt;
    if (ctx) ctx_destroy(ctx);
}

// linear::routed builds its kernels on first use (tens of ms each, a few dozen configurations): each position count once
// at load, both passes, on a route with no pair of pass 0 and every pair of pass 1 in slot 0 at weight 0 (its output is
// overwritten by the first forward), so that no decode compiles (docs/mac/linear.md).
void warm_routed(stbl_model *m) {
    const Modules &md = m->mods;
    if (!md.experts || experts::slots(md.experts) < 1) return;
    Route &r = m->routes[0];
    memset(buf_ptr(r.hit), 0, r.hit.length), memset(buf_ptr(r.slot), 0, r.slot.length), memset(buf_ptr(r.w), 0, r.w.length);
    Step k = step_begin(md.ctx);
    for (int n = 1; n <= kMaxPos; n++)
        for (int pass = 0; pass < 2; pass++)
            routed(k, m->cfg, experts::pool(md.experts), experts::expert_bytes(md.experts, 0), m->cfg.topk, m->acts, n, r, pass);
    step_wait(k);
}

// The expert cache's bytes (docs/mac/engine.md, "Memory"). The engine's whole footprint stays under STBL_MEM_CAP_GIB
// (default 90 GiB of the 128: the rest is macOS's and the apps'): the resident weights, the attention caches, the
// activations, Engram's rows and the drafter (fixed), the engine's host headroom (STBL_CACHE_HEADROOM_GIB, default 4 GiB +
// 4 KiB per position of ctx, which run.py's --reserve raises) and STBL_CACHE_RESERVE_GIB (the sessions' host memory) come
// off it, and the cache takes the rest; never more than the GPU's working set (recommendedMaxWorkingSetSize, which
// sysctl iogpu.wired_limit_mb raises) less the fixed part, nor STBL_CACHE_MAX_GIB. expert_slots > 0: that many slots
// (returned negative: experts::open takes a negative size as a slot count).
int64_t cache_bytes(stbl_model *m, int ctx, int expert_slots) {
    if (expert_slots > 0) return -(int64_t)expert_slots;
    const Modules &md = m->mods;
    const double cap = env_f("STBL_MEM_CAP_GIB", 90.0) * kGiB;
    const double head = env_f("STBL_CACHE_HEADROOM_GIB", 4.0 + ctx * 4096.0 / kGiB) * kGiB + env_f("STBL_CACHE_RESERVE_GIB", 0) * kGiB;
    double acts = 0;
    for (id<MTLBuffer> b : {m->acts.tokens, m->acts.h, m->acts.res, m->acts.xn, m->acts.sub, m->acts.shared, m->acts.routed,
                            m->acts.logits, m->acts.top})
        acts += (double)b.length;
    for (const Route &r : m->routes)
        for (id<MTLBuffer> b : {r.ids, r.w, r.hit, r.slot, r.miss, r.guess}) acts += (double)b.length;
    const double fixed = (double)block::resident_bytes(md.block) + attn::resident_bytes(md.attn) + attn::cache_bytes(md.attn) +
                         (md.engram ? engram::resident_bytes(md.engram) : 0) + (md.dspark ? dspark::resident_bytes(md.dspark) : 0) + acts +
                         (double)m->vis_bytes;  // the vision tower, loaded on the first image: its room kept from the start
    if (m->vis_bytes) fprintf(stderr, "stbl: memory: the vision tower's %.2f GiB (loaded on the first image; STBL_VISION=0: off) "
                              "come off the cap\n", m->vis_bytes / kGiB);
    // the ANE prefill's models (STBL_MAC_ANE=1 only): under the cap too, though outside the GPU's working set
    const double ane = prefill::ane_bytes(m->cfg.layers);
    if (ane > 0) fprintf(stderr, "stbl: memory: the ANE prefill's models %.1f GiB (STBL_MAC_ANE_GIB to override) come off the cap\n", ane / kGiB);
    const double ws = (double)md.ctx->dev.recommendedMaxWorkingSetSize;
    double cache = std::min(cap - fixed - head - ane, ws - fixed - 0.5 * kGiB);
    if (const char *mx = getenv("STBL_CACHE_MAX_GIB"); mx && *mx) cache = std::min(cache, atof(mx) * kGiB);
    cache = std::max(cache, 0.0);
    if (getenv("STBL_MAC_PROFILE"))
        fprintf(stderr, "stbl: memory: fixed = block %.2f + attention %.2f + attention caches %.2f + Engram %.2f + drafter %.2f + "
                "activations %.2f GiB\n", block::resident_bytes(md.block) / kGiB, attn::resident_bytes(md.attn) / kGiB,
                attn::cache_bytes(md.attn) / kGiB, (md.engram ? engram::resident_bytes(md.engram) : 0) / kGiB,
                (md.dspark ? dspark::resident_bytes(md.dspark) : 0) / kGiB, acts / kGiB);
    fprintf(stderr, "stbl: memory: cap %.1f GiB (STBL_MEM_CAP_GIB), fixed %.1f GiB, headroom and reserve %.1f GiB, GPU working set "
            "%.1f GiB: expert cache %.1f GiB\n", cap / kGiB, fixed / kGiB, head / kGiB, ws / kGiB, cache / kGiB);
    if (ws > 0 && ws - fixed - 0.5 * kGiB < cap - fixed - head)
        fprintf(stderr, "stbl: memory: the GPU's working set bounds the cache below the cap (sudo sysctl iogpu.wired_limit_mb=N "
                "raises it)\n");
    return (int64_t)cache;
}

void load(stbl_model *m, const char *path, int ctx, int expert_slots) {
    std::string e;
    if (!path || !*path) throw std::runtime_error("no checkpoint directory");
    if (ctx < 16) throw std::runtime_error("ctx must be at least 16 positions");
    if (!read_config(path, m->cfg, e)) throw std::runtime_error(e);
    const std::string stubs = STBL_MAC_STUBS;
    m->stubs_ok = env_on("STBL_MAC_STUBS", false);
    if (!stubs.empty() && !m->stubs_ok)
        throw std::runtime_error("DeepSeek-V4.1 on Metal is not implemented yet in this build: the modules " + stubs +
                                 " are stubs (stbl/mac/<module>/module.mk missing; make -C stbl/mac modules). STBL_MAC_STUBS=1 "
                                 "opens it anyway, and each call that needs a missing module says which.");
    m->ctx = ctx;
    m->use_dspark = env_on("STBL_DSPARK", false) && m->cfg.ds_layers > 0;
    m->draft_lazy = env_on("STBL_DRAFT_LAZY", true);
    m->draft_ext = env_on("STBL_DRAFT_EXT", false);
    m->rwait.assign((size_t)m->cfg.layers * 4, 0);
    m->guess_top = (int)env_int("STBL_PREFETCH", 5);
    // 6 (was 7, before that 8): the guess is close to the real router, so its 7th per position was nearly never routed
    // (en-story: 195 of 1,059 read) and read 7 to 10 GB per 512 tokens for nothing. Now (lazy guess, 192869a) 6 is 0.0
    // to +1.5% on 5 samples; earlier 6 had lost 6% on short tool calls. 4 and 5 lose on chat.
    m->spec_top = (int)std::max(0L, std::min(16L, env_int("STBL_MAC_SPEC", 6)));
    m->spec_lazy = env_int("STBL_MAC_SPEC_LAZY", 1) != 0;
    m->commit_layers = (int)std::max(1L, env_int("STBL_MAC_COMMIT_LAYERS", 4));
    m->spin_ns = (uint64_t)std::max(0L, env_int("STBL_MAC_SPIN_US", 200)) * 1000;
    Modules &md = m->mods;
    md.cfg = &m->cfg;
    md.acts = &m->acts;
    md.routes = &m->routes;
    md.ctx = ctx_create();  // throws when there is no Metal device
    CtxOptions &co = md.ctx->opt;
    co.include_dirs = {core_dir(), core_dir() + "/.."};  // "x.metal.h" from core, "<module>/x.metal.h" from stbl/mac
    md.ckpt = new st::Model();
    if (!md.ckpt->open(path, &e)) throw std::runtime_error("checkpoint: " + e);
    if (!(md.block = block::load(md.ctx, md.ckpt, m->cfg, e))) throw std::runtime_error("block: " + e);
    if (!(md.attn = attn::load(md.ctx, md.ckpt, m->cfg, ctx, e))) throw std::runtime_error("attention: " + e);
    if (!m->cfg.engram_layers.empty() && !(md.engram = engram::open(md.ctx, md.ckpt, m->cfg, ctx, e)))
        throw std::runtime_error("Engram: " + e);
    // images: the checkpoint's vision tower and every layer's ffn.gate.bias_vl (as the CUDA engine's load.cu)
    {
        const char *ve = getenv("STBL_VISION");
        if (ve && !strcmp(ve, "0")) m->vis_why = "STBL_VISION=0";
        else if (!vision::present(*md.ckpt, m->cfg, m->vis_why)) {
        } else {
            m->vis_on = true;
            for (int il = 0; il < m->cfg.layers && m->vis_on; il++)
                if (!md.ckpt->find("layers." + std::to_string(il) + ".ffn.gate.bias_vl")) {
                    m->vis_on = false;
                    m->vis_why = "layer " + std::to_string(il) + " has no ffn.gate.bias_vl";
                }
        }
        if (m->vis_on) m->vis_bytes = vision::weight_bytes(*md.ckpt, m->cfg);
    }
    if (m->use_dspark && !(md.dspark = dspark::load(md, e))) throw std::runtime_error("draft head: " + e);  // (md: stable, its
    // experts member is set below; the drafter reaches the store through it)
    alloc_acts(m);
    if (!(m->ev = ev::make(md.ctx)) || !(m->ev_rows = ev::make(md.ctx))) throw std::runtime_error("Metal: no shared event");
    if (m->spec_top > 0) {
        if (!(m->ev_p = ev::make(md.ctx))) throw std::runtime_error("Metal: no shared event");
        m->spec_q = [md.ctx->dev newCommandQueue];
        if (!m->spec_q) throw std::runtime_error("Metal: no second command queue");
    }
    const int64_t cache = cache_bytes(m, ctx, expert_slots);
    // STBL_MAC_ANE=1 (helper mode): the ANE models' share of the cache in a buffer of its own, handed back to the system
    // while the helper holds them (prefill::ane_tail_bytes; 0 otherwise)
    const double tail = expert_slots > 0 ? 0 : prefill::ane_tail_bytes(m->cfg.layers);
    if (tail > 0) fprintf(stderr, "stbl: memory: %.1f GiB of the expert cache make room for the ANE prefill's models while they are loaded\n", tail / kGiB);
    if (!(md.experts = experts::open(md.ctx, md.ckpt, m->cfg, cache, e, (int64_t)tail))) throw std::runtime_error("expert cache: " + e);
    // Trial, off by default (STBL_MAC_POOL_RESIDENT_MS=100): the expert pool in a residency set whose residency a thread
    // requests every that many ms. After the GPU has idled (about a second or more), a forward's first use of the pool
    // waits 0.6-0.8 s (the time grows with the pool's size) before the GPU goes on; this keeps the pool wired through
    // idle time, but the same wait seen about 0.03 s into the first decode forward after a short prompt pass still
    // comes, now and then. Not added to the queues: a set on the queues moved the wait to the first command buffer's
    // start and cost each command buffer about 9 ms.
    if (const long ms = env_int("STBL_MAC_POOL_RESIDENT_MS", 0); ms > 0) {
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.label = @"stbl expert pool";
        NSError *err = nil;
        id<MTLResidencySet> rs = [md.ctx->dev newResidencySetWithDescriptor:d error:&err];
        if (!rs) throw std::runtime_error("Metal: no residency set for the expert pool");
        for (int i = 0; i < experts::pool_buffers(md.experts); ++i) [rs addAllocation:experts::pool_buffer(md.experts, i)];
        [rs commit];
        [rs requestResidency];
        m->keep_alive.start(rs, (int)ms);
    }
    warm_routed(m);
    md.prefill = prefill::open(md, ctx, e);  // none: forwards of 8
    if (!md.prefill && !e.empty()) throw std::runtime_error("prefill: " + e);
    prefill::set_cancel(md.prefill, &m->cancel);
    if (m->vis_on && !(md.prefill && prefill::has_bias_vl(md.prefill)))
        m->vis_on = false, m->vis_why = "no layer-wise prefill in this build";
    if (m->vis_on && env_int("STBL_VISION", 0) == 1 && !(m->vision = vision::open(md.ctx, md.ckpt, m->cfg, prefill::kernels(md.prefill), e)))
        throw std::runtime_error(e);
    const long hs = env_int("STBL_HEAD_SCREEN", -1);
    m->head_screen = block::has_screen(md.block) ? (hs < 0 ? 1 : (int)hs) : 0;
}

void seq_ready(const stbl_model *m) {
    if (m->seq_bad) throw std::runtime_error("this sequence was left half written by a forward that failed: stbl_reset or a state load first");
}

void seq_checks(const stbl_model *m, const int *tokens, int n, int most) {
    if (n < 1 || n > most) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->cfg.vocab) throw std::runtime_error("token out of range");
}

template <class F>
void seq_forward(stbl_model *m, F run) {
    try {
        run();
    } catch (...) {
        m->seq_bad = true;
        throw;
    }
}

template <class F>
int guarded(stbl_model *m, int on_error, F f) {
    if (!m) return on_error;
    // the caller's thread (Python's) has no autorelease pool: without one, every autoreleased object of the call (the
    // drafter's command buffers, which retain what they use, the expert pool's buffers included) stayed for good, and
    // the expert cache's tail could not go back to the system for the ANE helper (prefill::ane_release)
    @autoreleasepool {
        try {
            return f();
        } catch (const std::exception &e) {
            m->err = e.what();
            return on_error;
        }
    }
}

int unsupported(stbl_model *m, const char *what, int code = -1) {
    if (m) m->err = std::string(what) + ": not supported by the Mac engine (docs/mac/engine.md)";
    return code;
}

// ---- session state (docs/mac/engine.md, "State"): "STBLMAC1", version, positions, a fingerprint of the model's shape, then
// the attention's, Engram's and the drafter's sections, each its byte count first.
constexpr char kMagic[8] = {'S', 'T', 'B', 'L', 'M', 'A', 'C', '1'};
constexpr uint32_t kStateVersion = 1;
struct StateHead {
    char magic[8];
    uint32_t version, pos;
    uint32_t parts, pad;  // bit 0: Engram's section, bit 1: the drafter's
    uint64_t shape, sections[3];
};

uint64_t shape_of(const ModelCfg &c) {
    uint64_t h = 1469598103934665603ull;
    for (int v : {c.vocab, c.dim, c.layers, c.heads, c.head_dim, c.window, c.experts, c.topk, c.hc, c.ds_layers, c.ds_block}) h = (h ^ (uint64_t)v) * 1099511628211ull;
    for (int v : c.ratio) h = (h ^ (uint64_t)v) * 1099511628211ull;
    return h;
}

}  // namespace

extern "C" {

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    auto *m = new stbl_model();
    @autoreleasepool {  // as guarded: the load's autoreleased objects go with it
        try {
            load(m, path, ctx, expert_slots);
            return m;
        } catch (const std::exception &e) {
            if (err && errlen > 0) snprintf(err, errlen, "%s", e.what());
            fprintf(stderr, "stbl: open failed (%s)\n", e.what());
            try {
                free_all(m);
            } catch (...) {
            }
            delete m;
            return nullptr;
        }
    }
}

int stbl_step(stbl_model *m, int token, float *logits) {
    return guarded(m, -1, [&] {
        seq_ready(m);
        seq_checks(m, &token, 1, 1);
        int next = -1;
        prefill::ane_release(m->mods.prefill);  // the ANE helper's models out, the expert cache whole again
        seq_forward(m, [&] { forward(m, &token, 1, logits, &next); });
        return next;
    });
}

int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    return guarded(m, -1, [&] {
        seq_ready(m);
        seq_checks(m, tokens, n, kMaxPos);
        prefill::ane_release(m->mods.prefill);
        seq_forward(m, [&] { forward(m, tokens, n, logits, next); });
        return 0;
    });
}

int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    return guarded(m, -1, [&] {
        seq_ready(m);
        seq_checks(m, tokens, n, 1 << 30);
        if (m->cancel.load(std::memory_order_relaxed)) throw std::runtime_error("cancelled");  // nothing written yet
        int r = -1;
        seq_forward(m, [&] {
            // the prompt pass keeps the kernels of before row-count independence, layer-wise and in forwards of 8 alike,
            // so a prompt's state is bit for bit f6a1f4a's (docs/mac/linear.md "Row-count independence"); the forwards
            // of stbl_step_n (decode, verify) are each position's decode values whatever their row count
            const linear::Linear::FastScope fast_kernels;
            Modules &md = m->mods;
            if (md.prefill && n >= prefill::min_tokens(md.prefill)) {
                std::string e;
                r = prefill::run(md.prefill, m->pos, tokens, n, logits, e);
                if (r < 0) throw std::runtime_error(e);
                // stbl_top1 after a layer-wise prefill: the last position's top logit (its head ran in full, so the
                // logits are in acts.logits), as the forwards of 8 leave it for a screened caller (stbl.h, bench_suite)
                {
                    const float *lg = buf_as<const float>(md.acts->logits);
                    m->top1[0] = lg[r];
                    m->top1_n = 1;
                }
                m->batch_pos0 = m->pos;  // the prompt's positions are in the caches (prefill.h)
                m->pos += n;
                return;
            }
            // forwards of 8 positions; the last one's logits (as stbl_step_n in chunks of 8 with fast mode's kernels)
            prefill::ane_release(md.prefill);
            std::vector<float> lg(logits ? (size_t)kMaxPos * m->cfg.vocab : 0);
            int nx[kMaxPos];
            for (int p = 0; p < n; p += kMaxPos) {
                if (p > 0 && m->cancel.load(std::memory_order_relaxed)) throw std::runtime_error("cancelled");
                const int k = std::min(kMaxPos, n - p);
                const bool last = p + k == n;
                forward(m, tokens + p, k, last && logits ? lg.data() : nullptr, nx);
                if (last) {
                    if (logits) memcpy(logits, lg.data() + (size_t)(k - 1) * m->cfg.vocab, sizeof(float) * m->cfg.vocab);
                    r = nx[k - 1];
                }
            }
        });
        m->batch_n = 0;  // stbl.h: afterwards stbl_rollback has nothing to drop
        return r;
    });
}

// Any thread (serve.py's watcher of a client that left): on != 0, a stbl_prefill running or called later stops at its next
// layer pass (or forward of 8) with -1 and stbl_error "cancelled"; the sequence is then half written (stbl_reset or a
// state load first, as after any failed forward), every expert pin and borrowed slot given back. on = 0 clears it.
void stbl_cancel(stbl_model *m, int on) {
    if (m) m->cancel.store(on ? std::max<int64_t>(1, std::chrono::steady_clock::now().time_since_epoch().count()) : 0, std::memory_order_relaxed);
}

int stbl_head_screen_mode(const stbl_model *m) { return m ? m->head_screen : 0; }

int stbl_top1(const stbl_model *m, float *out) {
    if (!m) return -1;
    std::copy(m->top1, m->top1 + std::max(m->top1_n, 0), out);
    return m->top1_n;
}

// -2 (cannot, as stbl_sample_gpu's): serve.py asks with count 0 at load and then takes the full logits for the lenient knob
// (with -1 it chose the screened path, and every request with draft_accept_ratio < 1 failed)
int stbl_logit_at(stbl_model *m, int, const int *, const int *, float *) { return unsupported(m, "stbl_logit_at (needs the screened head)", -2); }

int stbl_sample_gpu(stbl_model *m, int n, const int64_t *, uint64_t, uint64_t, double, int, int *, int *, float *, double *, int *) {
    if (n == 0) return -2;  // serve.py: no GPU sampling, it samples from the full logits
    return unsupported(m, "stbl_sample_gpu", -2);
}

int stbl_sample_logits(stbl_model *m, int, float *) { return unsupported(m, "stbl_sample_logits", -2); }

int stbl_rollback(stbl_model *m, int keep) {
    return guarded(m, -1, [&] {
        if (m->round_open) {  // a stbl_draft_auto round ends here: the drafter's online calibration
            if (m->mods.dspark) dspark::round_end(m->mods.dspark, m->round_drafts, keep - 1);
            m->round_open = false;
            m->ext_next = m->mods.dspark && m->round_drafts >= dspark::block(m->mods.dspark) && keep > m->round_drafts;
        }
        rollback(m, keep);
        return 0;
    });
}

void stbl_reset(stbl_model *m) {
    if (!m) return;
    m->seq_bad = false;
    m->pos = 0;
    m->batch_n = 0;
    m->round_open = false;
    m->ext_next = 0;
    Modules &md = m->mods;
    if (md.attn) attn::reset(md.attn);
    if (md.engram) engram::reset(md.engram);
    if (md.dspark) dspark::reset(md.dspark);
}

int stbl_memguard_poll(stbl_model *) { return -1; }  // STBL_MEMGUARD: off on the Mac
int64_t stbl_mem_lendable(stbl_model *) { return 0; }
int64_t stbl_mem_borrow(stbl_model *m, int64_t) { return unsupported(m, "stbl_mem_borrow (STBL_CACHE_BANDS)"); }
int stbl_mem_return(stbl_model *m, int64_t) { return unsupported(m, "stbl_mem_return"); }
int stbl_mem_poll(stbl_model *) { return 0; }

size_t stbl_state_size(stbl_model *m) {
    if (!m) return 0;
    const Modules &md = m->mods;
    size_t s = sizeof(StateHead) + attn::state_bytes(md.attn, m->pos);
    if (md.engram) s += engram::state_bytes(md.engram, m->pos);
    if (md.dspark) s += dspark::state_bytes(md.dspark, m->pos);
    return s;
}

int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    if (!m) return -1;
    try {
        const Modules &md = m->mods;
        StateHead h{};
        memcpy(h.magic, kMagic, 8);
        h.version = kStateVersion, h.pos = (uint32_t)m->pos, h.shape = shape_of(m->cfg);
        h.parts = (md.engram ? 1u : 0u) | (md.dspark ? 2u : 0u);
        h.sections[0] = attn::state_bytes(md.attn, m->pos);
        h.sections[1] = md.engram ? engram::state_bytes(md.engram, m->pos) : 0;
        h.sections[2] = md.dspark ? dspark::state_bytes(md.dspark, m->pos) : 0;
        const size_t total = sizeof h + h.sections[0] + h.sections[1] + h.sections[2];
        if (!dst || cap < total) throw std::runtime_error("state buffer too small: " + std::to_string(total) + " bytes needed");
        uint8_t *p = (uint8_t *)dst;
        memcpy(p, &h, sizeof h);
        p += sizeof h;
        std::string e;
        if (!attn::save(md.attn, m->pos, p, h.sections[0], e)) throw std::runtime_error("attention state: " + e);
        p += h.sections[0];
        if (md.engram && !engram::save(md.engram, m->pos, p, h.sections[1], e)) throw std::runtime_error("Engram state: " + e);
        p += h.sections[1];
        if (md.dspark && !dspark::save(md.dspark, m->pos, p, h.sections[2], e)) throw std::runtime_error("draft state: " + e);
        return (int64_t)total;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    return guarded(m, -1, [&] {
        const Modules &md = m->mods;
        StateHead h;
        if (!src || len < sizeof h) throw std::runtime_error("not a Mac engine state (too short)");
        memcpy(&h, src, sizeof h);
        if (memcmp(h.magic, kMagic, 8) != 0) throw std::runtime_error("not a Mac engine state (STBLMAC1): prefill the sequence again");
        if (h.version != kStateVersion) throw std::runtime_error("a Mac engine state of another version: prefill the sequence again");
        if (h.shape != shape_of(m->cfg)) throw std::runtime_error("the state of another model: prefill the sequence again");
        if ((int)h.pos > m->ctx) throw std::runtime_error("the state is longer than this context");
        if (sizeof h + h.sections[0] + h.sections[1] + h.sections[2] != len) throw std::runtime_error("state size does not match its sections");
        if (((h.parts & 1) != 0) != (md.engram != nullptr) || ((h.parts & 2) && !md.dspark))
            throw std::runtime_error("the state's parts do not match this engine's (Engram / draft head)");
        const uint8_t *p = (const uint8_t *)src + sizeof h;
        std::string e;
        if (!attn::restore(md.attn, (int)h.pos, p, h.sections[0], e)) throw std::runtime_error("attention state: " + e);
        p += h.sections[0];
        if (md.engram && !engram::restore(md.engram, (int)h.pos, p, h.sections[1], e)) throw std::runtime_error("Engram state: " + e);
        p += h.sections[1];
        if (md.dspark && (h.parts & 2) && !dspark::restore(md.dspark, (int)h.pos, p, h.sections[2], e)) throw std::runtime_error("draft state: " + e);
        if (md.dspark && !(h.parts & 2)) dspark::reset(md.dspark);  // a state saved without the drafter: its windows empty
        m->pos = (int)h.pos, m->batch_n = 0, m->seq_bad = false, m->round_open = false;
        return 0;
    });
}

int stbl_pos(const stbl_model *m) { return m ? m->pos : -1; }

// stbl.h, as the CUDA engine: every cached expert counted, at most cap written (serve.py's manifest asks the count with no
// buffer first; the count of those written made it 0, and the manifest empty)
int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap) {
    if (!m || !m->mods.experts) return 0;
    std::vector<uint64_t> all((size_t)experts::slots(m->mods.experts));
    const int n = experts::keys(m->mods.experts, all.data(), (int)all.size());
    if (keys) std::copy(all.begin(), all.begin() + std::min(n, std::max(cap, 0)), keys);
    return n;
}
int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    return guarded(m, -1, [&] { return experts::warm(m->mods.experts, keys, n); });
}
// A debug check of the state between forwards (tests/mac/serve): out = {expert cache slots pinned, slots reading, expert store
// groups holding a lease, Engram tickets held, a draft round open, the sequence half written, pos}; between forwards the
// first and third are 0 and Engram holds at most the last forward's ticket. Returns 7. Not while a forward runs.
int stbl_mac_idle(const stbl_model *m, int64_t *out, int n) {
    int64_t v[7] = {};
    if (m) {
        if (m->mods.experts) experts::idle(m->mods.experts, v);
        v[3] = m->mods.engram ? engram::tickets(m->mods.engram) : 0;
        v[4] = m->round_open, v[5] = m->seq_bad, v[6] = m->pos;
    }
    for (int i = 0; i < n && i < 7; i++) out[i] = v[i];
    return 7;
}

// Tests: every cached expert's bytes against the checkpoint's CRC32C (layer << 32 | expert of those that differ into bad,
// up to cap); returns how many differ, -1 without CRCs. Slow: between forwards only.
int stbl_mac_verify_experts(const stbl_model *m, uint64_t *bad, int cap) {
    return m && m->mods.experts ? experts::verify(m->mods.experts, bad, cap) : -1;
}

// Tests: the n-th expert read (kind 0: a forward's own, not a guess's) or Engram row read (kind 1: not a prefetch's) from
// now fails as a short read would; n 0 disarms. Process-wide. Returns 0, or -1 for an unknown kind.
int stbl_mac_fault(stbl_model *, int kind, int n) {
    if (kind < 0 || kind >= fault::kKinds) return -1;
    fault::arm(kind, n);
    return 0;
}

int stbl_cache_free_slots(const stbl_model *m) { return m && m->mods.experts ? experts::free_slots(m->mods.experts) : 0; }
int stbl_slot_pools(const stbl_model *, int64_t *, int) { return 0; }  // one slot size

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) {
    return guarded(m, -1, [&] {
        if (!m->mods.dspark) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        if (m->pos < 2) throw std::runtime_error("draft needs at least two positions");
        if (token < 0 || token >= m->cfg.vocab) throw std::runtime_error("token out of range");
        std::string e;
        const int r = dspark::draft(m->mods.dspark, token, m->pos, 0, nullptr, ids, conf, e);
        if (r < 0) throw std::runtime_error(e);
        return r;
    });
}

int stbl_draft_lazy(const stbl_model *m) { return m && m->mods.dspark && m->draft_lazy; }

int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s) {
    return guarded(m, -1, [&] {
        if (!m->mods.dspark) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        if (m->pos < 2) throw std::runtime_error("draft needs at least two positions");
        if (token < 0 || token >= m->cfg.vocab) throw std::runtime_error("token out of range");
        const dspark::Rule rule{a, s, draft_s};
        std::string e;
        // STBL_DRAFT_EXT: the long block (7) after a round that kept its whole block, room permitting (core/engine_api.cu)
        const int nb = m->draft_ext && m->ext_next && m->pos + 7 <= m->ctx ? 7 : 0;
        const int r = dspark::draft(m->mods.dspark, token, m->pos, nb, &rule, ids, conf, e);
        if (r < 0) throw std::runtime_error(e);
        m->round_open = true, m->round_drafts = r;
        return r;
    });
}

int stbl_draft_leaf(const stbl_model *, int *, int *) { return 0; }  // no leaf on the Mac
int stbl_rollback_path(stbl_model *m, int keep, int, int, int) { return stbl_rollback(m, keep); }
int stbl_leaf_test(stbl_model *, int, int, int) { return -1; }
int stbl_leaf_stats(const stbl_model *, double *, int) { return 0; }

void stbl_draft_alt(const stbl_model *m, int *alt) {
    if (m && m->mods.dspark) std::fill(alt, alt + dspark::block(m->mods.dspark), -1);
}

void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = *misses = 0;
    if (m && m->mods.dspark) dspark::stats(m->mods.dspark, hits, misses);
}

int stbl_vocab(const stbl_model *m) { return m ? m->cfg.vocab : 0; }
int stbl_dim(const stbl_model *m) { return m ? m->cfg.dim : 0; }
const char *stbl_error(const stbl_model *m) { return m ? m->err.c_str() : "no model"; }

void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = *misses = 0;
    if (m && m->mods.experts) experts::stats(m->mods.experts, hits, misses);
}

int stbl_bw_state(const stbl_model *, double *) { return -1; }
void stbl_lookahead(const stbl_model *, uint64_t *out) { std::fill(out, out + 4, 0); }
void stbl_dsguess(const stbl_model *m, uint64_t *out) { std::fill(out, out + 6 * (m ? m->cfg.layers : 0), 0); }
void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    std::fill(out, out + 4, 0);
    if (m && m->mods.experts) experts::prefetch_stats(m->mods.experts, out);
}
// [0]: the expert store's bytes read (the demand and prefetch classes are not told apart here); the rest 0
int stbl_io_bytes(const stbl_model *m, uint64_t *out, int n) {
    uint64_t v[8] = {};
    if (m && m->mods.experts) {
        double w;
        uint64_t b;
        experts::io_stats(m->mods.experts, &v[0], &w, &b);
    }
    for (int i = 0; i < n && i < 8; i++) out[i] = v[i];
    return 8;
}
int stbl_read_wait(const stbl_model *m, uint64_t *out, int n) {
    if (!m) return 0;
    for (int i = 0; i < n && i < (int)m->rwait.size(); i++) out[i] = m->rwait[i];
    return m->cfg.layers;
}
// {waits that blocked, 0, 0}: misses and promoted prefetches are not told apart here
void stbl_blocking(const stbl_model *m, uint64_t *out) {
    std::fill(out, out + 3, 0);
    if (m && m->mods.experts) {
        uint64_t b;
        double w;
        experts::io_stats(m->mods.experts, &b, &w, &out[0]);
    }
}
int stbl_pf_disposition(const stbl_model *, uint64_t *out, int n) {
    std::fill(out, out + std::max(0, std::min(n, 10)), 0);
    return 10;
}
int stbl_guess_stats(const stbl_model *, uint64_t *out, int n) {
    std::fill(out, out + std::max(0, std::min(n, 209)), 0);
    return 209;
}
int stbl_head_screen_stats(const stbl_model *, uint64_t, uint64_t *out) {
    std::fill(out, out + 9, 0);
    return 9;
}

int stbl_block_test(stbl_model *m, int, int, int, const float *, const float *, float *, float *, int) {
    return unsupported(m, "stbl_block_test (tests/mac/<module> test the layers)");
}

// The host's seconds: forward (whole), waits for the GPU's routing, waits for expert reads; the rest of the 9 sections 0.
int stbl_timing(const stbl_model *m, double *sec, int n) {
    double v[9] = {};
    if (m) v[0] = m->tsum[0], v[3] = m->host_wait_s, v[4] = m->read_wait_s, v[5] = m->spec_s, v[6] = (double)m->spec_runs;
    for (int i = 0; i < n && i < 9; i++) sec[i] = v[i];
    return 9;
}

int stbl_last_route(const stbl_model *m, int *ids) {
    if (!m || m->routes.empty() || m->batch_n < 1) return 0;
    const int *r = buf_as<const int>(m->routes[m->cfg.layers - 1].ids) + (size_t)(m->batch_n - 1) * kMaxTopk;
    std::copy(r, r + m->cfg.topk, ids);
    return m->cfg.topk;
}

int stbl_prefill_fast(stbl_model *m, int mode) {
    if (mode <= 0) return 0;  // the one prompt path here (not bit for bit the decode path: docs/mac/engine.md "Bits")
    return unsupported(m, "STBL_PF_FAST");
}

int stbl_cluster_netload(stbl_model *m, const char *, const uint64_t *, int, int, double *) { return unsupported(m, "cluster support"); }
int stbl_cluster_serve(stbl_model *m, const char *, int) { return unsupported(m, "cluster support"); }

void stbl_close(stbl_model *m) {
    if (!m) return;
    if (getenv("STBL_MAC_PROFILE")) {
        fprintf(stderr, "stbl: profile: rows forwards | ms per forward: all, wait for routing, guess, reads, after the layers, rest\n");
        for (int n = 1; n <= 16; n++) {
            const double *p = m->prof[n];
            if (p[0] < 1) continue;
            const double k = 1e3 / p[0];
            fprintf(stderr, "stbl: profile: %2d %6.0f | %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f\n", n, p[0], p[1] * k, p[2] * k, p[3] * k,
                    p[4] * k, p[5] * k, (p[1] - p[2] - p[3] - p[4] - p[5]) * k);
        }
        for (int part = 0; part < 2; part++) {
            if (m->prof_fw[part] < 1) continue;
            fprintf(stderr, "stbl: profile: %s: still-reading experts per forward by layers 0-9 10-19 20-29 30-39:", part ? "later forwards" : "first 20 forwards");
            for (int q = 0; q < 4; q++) {
                double t = 0;
                for (int l = q * 10; l < q * 10 + 10 && l < 64; l++) t += m->prof_layer[l][part];
                fprintf(stderr, " %.1f", t / m->prof_fw[part]);
            }
            fprintf(stderr, " (%.0f forwards)\n", m->prof_fw[part]);
        }
        if (m->mods.experts) {
            uint64_t h = 0, mi = 0, g[4] = {}, by = 0, bl = 0;
            double ws = 0;
            stbl::mac::experts::stats(m->mods.experts, &h, &mi);
            stbl::mac::experts::prefetch_stats(m->mods.experts, g);
            stbl::mac::experts::io_stats(m->mods.experts, &by, &ws, &bl);
            fprintf(stderr, "stbl: profile: lookups hit %llu missed %llu | guesses read %llu, routed and landed %llu, routed but late %llu, "
                    "not routed %llu | %.1f GB read; stall-time guesses %llu runs, %llu experts, %llu dropped (reads first)\n",
                    (unsigned long long)h, (unsigned long long)mi, (unsigned long long)g[0], (unsigned long long)g[1],
                    (unsigned long long)g[2], (unsigned long long)g[3], by / 1e9, (unsigned long long)m->spec_runs,
                    (unsigned long long)m->spec_guesses, (unsigned long long)m->spec_dropped);
        }
    }
    try {
        free_all(m);
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl: close: %s\n", e.what());
    }
    delete m;
}

// ---- concurrency (a batched forward of several sequences): not on the Mac engine
stbl_conc *stbl_conc_open(stbl_model *m, int, int) {
    unsupported(m, "stbl_conc_open (sequence slots)");
    return nullptr;
}
int stbl_conc_bind(stbl_conc *, int) { return -1; }
int stbl_conc_bound(const stbl_conc *) { return -1; }
int stbl_conc_slots(const stbl_conc *) { return 0; }
int stbl_conc_seq_ctx(const stbl_conc *, int) { return -1; }
int stbl_conc_seq_pos(const stbl_conc *, int) { return -1; }
int stbl_conc_draft(stbl_conc *, int, int, int, int *, float *, double, double, double) { return -1; }
int stbl_conc_step(stbl_conc *, int, const int *, const int *, const int *, float *, int *) { return -1; }
int stbl_conc_rollback(stbl_conc *, int, int) { return -1; }
int stbl_conc_top1(stbl_conc *, int, float *) { return -1; }
int stbl_conc_logit_at(stbl_conc *, int, int, const int *, const int *, float *) { return -1; }
int stbl_conc_sample_gpu(stbl_conc *, int, int, const int64_t *, uint64_t, uint64_t, double, int, int *, int *, float *, double *, int *) {
    return -1;
}

// ---- DeepSeek-V4.1 vision (docs/mac/engine.md "Images"): the tower in stbl/mac/vision, the image positions in prefill::run
int stbl_dsv_has_vision(const stbl_model *m) { return m && m->vis_on ? 1 : 0; }

int stbl_dsv_encode(stbl_model *m, const float *patches_f32, int n_vit_h, int n_vit_w, const int *types, int n_span, uint16_t *out_bf16) {
    return guarded(m, -1, [&] {
        if (!m->vis_on) throw std::runtime_error("deepseek_v41 vision: off (" + m->vis_why + ")");
        if (!m->vision) {
            Step s0 = step_begin(m->mods.ctx);  // nothing of a forward in flight
            step_wait(s0);
            std::string e;
            if (!(m->vision = vision::open(m->mods.ctx, m->mods.ckpt, m->cfg, prefill::kernels(m->mods.prefill), e)))
                throw std::runtime_error(e);
        }
        vision::encode(m->vision, patches_f32, n_vit_h, n_vit_w, types, n_span, out_bf16);
        return 0;
    });
}

int stbl_dsv_prefill(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds, const int *img_pos, int n_img, float *logits) {
    if (n_img <= 0) return stbl_prefill(m, tokens, n, logits);
    return guarded(m, -1, [&] {
        if (!m->vis_on)
            throw std::runtime_error("deepseek_v41 vision: off (" + m->vis_why + "); image positions are not taken");
        if (!img_embeds || !img_pos) throw std::runtime_error("vision prefill: null image buffers");
        seq_ready(m);
        seq_checks(m, tokens, n, 1 << 30);
        for (int k = 0; k < n_img; k++) {
            if (img_pos[k] < 0 || img_pos[k] >= n) throw std::runtime_error("vision prefill: img_pos out of range");
            if (k > 0 && img_pos[k] <= img_pos[k - 1]) throw std::runtime_error("vision prefill: img_pos must be strictly ascending");
        }
        if (m->cancel.load(std::memory_order_relaxed)) throw std::runtime_error("cancelled");
        int r = -1;
        seq_forward(m, [&] {
            const linear::Linear::FastScope fast_kernels;  // as stbl_prefill's layer-wise pass
            Modules &md = m->mods;
            const prefill::Images img{img_embeds, img_pos, n_img};
            std::string e;
            // the layer-wise pass whatever n (the forwards of 8 take no image positions)
            r = prefill::run(md.prefill, m->pos, tokens, n, logits, e, &img);
            if (r < 0) throw std::runtime_error(e);
            const float *lg = buf_as<const float>(md.acts->logits);
            m->top1[0] = lg[r];
            m->top1_n = 1;
            m->batch_pos0 = m->pos;
            m->pos += n;
        });
        m->batch_n = 0;
        return r;
    });
}

}  // extern "C"
