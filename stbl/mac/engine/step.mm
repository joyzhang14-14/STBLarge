// One forward of n <= kMaxPos positions on Metal (docs/mac/engine.md, "The step").
//
// The CUDA engine (core/engine_forward.cu, core/moe_sched.cu) waits on the host once per routed layer: the router's scores
// come back, the host takes the top 6, looks the experts up, reads the missing ones and launches the experts. On Metal one
// such commit-and-wait costs about 120 us (docs/metal/phase3-handoff.md), and the GPU idles meanwhile. Here the routing and
// the cache lookup run on the GPU, and the host is told through a shared event:
//
//   per layer il, in one command buffer (several layers per buffer, committed ahead of the GPU):
//     [Engram il: wait for its rows (ev_rows)]  attn_in  attention  attn_out  router  (guess il+1)  lookup
//     signal R(il) -> shared expert, hit experts -> wait S(il) -> missed experts, combine
//   host: wait for R(il); resolve (pin hits, read misses into slots, prefetch guesses); wait for the reads only if there
//     were misses; signal S(il).
//
// With no miss the host's turn (event seen, resolve, signal) overlaps the shared expert and the hit experts, so the GPU
// does not stop; with misses the GPU stops only for the reads. The values R(il) = base + 2 il + 1, S(il) = R(il) + 1 grow
// within a forward and from one forward to the next (m->ev_next), so a wait never sees an older forward's value.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "attn/attn_core.h"
#include "engine/engine.h"
#include "engine/routed.h"

namespace stbl::mac {
namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

// STBL_MAC_PROF_OVERLAP=1 (profiling): for each layer that waits for reads with a stall-time guess, the host polls the
// guess and the reads instead of waiting, and records when each read lands and when the guess ends; printed at exit.
struct OverlapProf {
    bool on = getenv("STBL_MAC_PROF_OVERLAP") && atoi(getenv("STBL_MAC_PROF_OVERLAP"));
    uint64_t layers = 0, guess_late = 0, misses = 0, multi = 0;
    double reads_s = 0, guess_s = 0, excess_s = 0, spread_s = 0, first_s = 0, hist[8] = {};
    double p_s = 0, gpu_s = 0, late_p_s = 0, late_gpu_s = 0, late_land_s = 0, late_spec_s = 0;
    ~OverlapProf() {
        if (!on || !layers) return;
        fprintf(stderr,
                "overlap profile: %llu stalled layers with a guess, %llu misses (%llu layers with 2+); reads %.1f ms "
                "(mean %.3f), guess %.1f ms (mean %.3f); guess ended after the reads in %llu layers, holding them %.1f ms "
                "(mean per layer %.3f ms); first-to-last landing %.1f ms over the 2+ layers; first landing %.1f ms\n",
                (unsigned long long)layers, (unsigned long long)misses, (unsigned long long)multi, reads_s * 1e3,
                reads_s * 1e3 / layers, guess_s * 1e3, guess_s * 1e3 / layers, (unsigned long long)guess_late,
                excess_s * 1e3, excess_s * 1e3 / layers, spread_s * 1e3, first_s * 1e3);
        fprintf(stderr, "overlap profile: P(il) reached after %.3f ms mean, guess GPU %.3f ms mean; in the late layers: P %.3f, "
                "GPU %.3f, reads landed %.3f, guess done %.3f ms mean\n", p_s * 1e3 / layers, gpu_s * 1e3 / layers,
                late_p_s * 1e3 / std::max<uint64_t>(guess_late, 1), late_gpu_s * 1e3 / std::max<uint64_t>(guess_late, 1),
                late_land_s * 1e3 / std::max<uint64_t>(guess_late, 1), late_spec_s * 1e3 / std::max<uint64_t>(guess_late, 1));
        fprintf(stderr, "overlap profile: misses per stalled layer:");
        for (int i = 1; i < 8; i++) fprintf(stderr, " %d:%.0f", i, hist[i]);
        fprintf(stderr, "\n");
    }
};
OverlapProf g_oprof;

struct Forward {
    stbl_model *m;
    int n, pos0;
    uint64_t base, rows;  // ev's values start after base; ev_rows reaches rows when this forward's Engram rows are in
    uint64_t pbase = 0;   // ev_p's values: P(il) = pbase + il + 1 when layer il's cached experts are done (the guess)
    int layers, chunk, chunks;
    std::vector<Step> cmds;  // committed, in order
    bool want_logits;
    // STBL_MAC_STUBS=1: a stub met while encoding stops the encoding there; what was encoded runs (its last layer's
    // routing served by the host if its lookup was encoded), then the forward fails saying how far it got.
    std::string stub;        // the stub's message
    int signaled = -1;       // the last layer whose R was encoded
    std::string trace;       // what ran, for the message

    uint64_t R(int il) const { return base + 2 * (uint64_t)il + 1; }  // the GPU: layer il routed and looked up
    uint64_t S(int il) const { return R(il) + 1; }                    // the host: layer il's slots all there
    uint64_t end() const { return base + 2 * (uint64_t)layers + 1; }
    uint64_t P(int il) const { return pbase + (uint64_t)il + 1; }

    // Layer il into the step k (this file's header).
    void layer(Step &k, int il) {
        const ModelCfg &c = m->cfg;
        Modules &md = m->mods;
        const Acts &a = m->acts;
        Route &r = m->routes[il];
        if (engram::has(md.engram, il)) {
            ev::wait_for(k, m->ev_rows, rows);  // its rows: a second event, so that no GPU signal of ev can pass for it
            engram::apply(md.engram, k, il, a, n);
        }
        block::attn_in(md.block, k, il, a, n);
        if (md.dspark && dspark::is_target(md.dspark, il)) dspark::capture(md.dspark, k, il, a, n);
        attn::forward(md.attn, k, il, pos0, n, a);
        block::attn_out(md.block, k, il, a, n);
        block::router(md.block, k, il, a, n, r);
        if (m->guess_top > 0 && il + 1 < layers) block::guess(md.block, k, il + 1, a, n, r, m->guess_top);
        // experts' lookahead (docs/mac/experts.md): layers il + 2 .. il + D guessed from this layer's FFN input, so their
        // reads start D layers before their routers (resolve(il) issues them).
        for (int d = 2, D = experts::lookahead(md.experts); d <= D && il + d < layers; d++) {
            Route ra = r;
            ra.guess = experts::ahead_guess(md.experts, il, d);
            if (ra.guess) block::guess(md.block, k, il + d, a, n, ra, experts::ahead_top(md.experts));
        }
        experts::lookup(md.experts, k, n, r);
        ev::signal(k, m->ev, R(il));
        signaled = il;
        block::shared(md.block, k, il, a, n);
        id<MTLBuffer> pool = experts::pool(md.experts);
        const size_t eb = experts::expert_bytes(md.experts, il);
        routed(k, c, pool, eb, c.topk, a, n, r, 0);
        if (m->spec_top > 0) ev::signal(k, m->ev_p, P(il));  // the guess may read the cached experts' rows now
        ev::wait_for(k, m->ev, S(il));
        routed(k, c, pool, eb, c.topk, a, n, r, 1);
        block::combine(md.block, k, il, a, n, r);
    }

    // Layers [c * chunk, (c + 1) * chunk) as one command buffer, committed; the embedding before the first, the head after
    // the last.
    void encode(int ci) {
        Step k = step_begin(m->mods.ctx);
        k.cb.label = @"stbl forward";
        try {
            if (ci == 0) block::embed(m->mods.block, k, m->acts, n);
            const int l0 = ci * chunk, l1 = std::min(layers, l0 + chunk);
            for (int il = l0; il < l1; il++) layer(k, il);
            if (l1 == layers) {
                block::final_norm(m->mods.block, k, m->acts, n);
                block::head(m->mods.block, k, m->acts, n, want_logits || m->head_screen != 1);
            }
        } catch (const NotImplemented &e) {
            if (!m->stubs_ok) {
                step_cmdbuf(k);
                throw;
            }
            stub = e.what();  // run what was encoded, then stop (forward())
            step_commit(k);
            cmds.push_back(k);
            return;
        } catch (...) {
            step_cmdbuf(k);  // never committed: its encoder ended, the buffer dropped
            throw;
        }
        step_commit(k);
        cmds.push_back(k);
    }

    // A forward that fails part way: the GPU's waits all satisfied, so that what was committed runs out; then the
    // command buffers are waited for and freed.
    // The stall-time guess of layer il + 1 (the CUDA engine's spec_launch, core/moe_guess.cu): on the second queue, after
    // layer il's cached experts (P(il)), layer il's output with the missing experts' rows zeroed, then layer il + 1's front
    // half (Engram, hc, attention, hc, FFN norm) on it with block's second set of state, then layer il + 1's router's top
    // spec_top experts per position into sroute.guess. It writes nothing the forward reads after S(il) except attention
    // cache rows at this forward's positions of layer il + 1, which that layer's real attention writes again before
    // reading them (attn_core.h: every cache is addressed by absolute position). The host waits for it before S(il).
    // commit false: encoded only; the caller commits it (step_commit) or drops it (step_cmdbuf, never committed).
    Step spec(int il, bool commit = true) {
        Modules &md = m->mods;
        const ModelCfg &c = m->cfg;
        const Acts &a = m->acts, &g = m->sacts;
        const Route &r = m->routes[il];
        const int t = il + 1;
        Step k = step_begin(md.ctx, true, m->spec_q);
        k.cb.label = @"stbl stall-time guess";
        try {
            ev::wait_for(k, m->ev_p, P(il));
            // the routed rows, the missing experts' rows zeroed (hit: 1 when the slot was valid at lookup)
            const size_t row = (size_t)c.dim * 4;
            const int *hit = buf_as<const int>(r.hit);
            id<MTLBlitCommandEncoder> be = [step_cmdbuf(k) blitCommandEncoder];
            [be copyFromBuffer:a.routed sourceOffset:0 toBuffer:g.routed destinationOffset:0 size:(size_t)n * kMaxTopk * row];
            for (int j = 0; j < n; j++)
                for (int kk = 0; kk < c.topk; kk++)
                    if (!hit[j * kMaxTopk + kk]) [be fillBuffer:g.routed range:NSMakeRange(((size_t)j * kMaxTopk + kk) * row, row) value:0];
            [be endEncoding];
            block::spec_combine(md.block, k, il, a, g, n, r);
            block::use_spec(md.block, true);
            static const int skip = getenv("STBL_MAC_SPEC_SKIP") ? atoi(getenv("STBL_MAC_SPEC_SKIP")) : 0;  // debugging: 1 Engram, 2 attention
            if (!(skip & 1) && engram::has(md.engram, t)) engram::apply(md.engram, k, t, g, n);
            block::attn_in(md.block, k, t, g, n);
            if (!(skip & 2)) {
                attn_set_skip(attn::core(md.attn), (skip >> 2) & 3);  // debugging: 4 the compressor, 8 the candidate blocks
                attn_encode(attn::core(md.attn), step_encoder(k), t, pos0, n, g.xn, 0, g.sub, 0, block::spec_fp8_input(md.block), 0);
                attn_set_skip(attn::core(md.attn), 0);
            }
            block::attn_out(md.block, k, t, g, n);
            block::guess(md.block, k, t, g, n, m->sroute, m->spec_top);
            block::use_spec(md.block, false);
        } catch (...) {
            block::use_spec(md.block, false);
            step_cmdbuf(k);
            throw;
        }
        if (commit) step_commit(k);
        else step_cmdbuf(k);
        return k;
    }

    void drain() {
        ev::set(m->ev, end());
        ev::set(m->ev_rows, rows);
        if (m->ev_p) ev::set(m->ev_p, pbase + (uint64_t)layers + 1);
        for (Step &k : cmds) {
            try {
                step_wait(k);
            } catch (...) {
            }
        }
        cmds.clear();
    }
};

int argmax(const float *row, int v) { return (int)(std::max_element(row, row + v) - row); }

}  // namespace

// STBL_MAC_DUMP=DIR (a debugging aid): the forward stage by stage, each stage's command buffer waited for, its output
// written to DIR/<pos0>.<key>.f32 (or .i32) with the golden files' keys (~/mk-ref/dsv41-1214/README.md), so that
// tests/mac/engine/golden_stages.py finds the first stage that differs. The routing is served synchronously.
namespace {
void dump_buf(const std::string &dir, int pos0, const std::string &key, id<MTLBuffer> b, size_t bytes, bool ints = false) {
    const std::string path = dir + "/" + std::to_string(pos0) + "." + key + (ints ? ".i32" : ".f32");
    if (FILE *f = fopen(path.c_str(), "wb")) {
        fwrite(buf_ptr(b), 1, bytes, f);
        fclose(f);
    }
}
}  // namespace

void forward_dump(stbl_model *m, const char *dir, const int *tokens, int n) {
    const ModelCfg &c = m->cfg;
    Modules &md = m->mods;
    const Acts &a = m->acts;
    const size_t D = (size_t)c.dim * 4, H = (size_t)c.hc * D;
    const int pos0 = m->pos;
    auto run = [&](auto &&f) {
        Step k = step_begin(md.ctx);
        f(k);
        step_wait(k);
    };
    char key[64];
    auto K = [&](int il, const char *what) {
        snprintf(key, sizeof key, "L%02d.%s", il, what);
        return std::string(key);
    };
    if (!c.engram_layers.empty()) {
        engram::begin(md.engram, tokens, n, pos0);
        std::string e;
        if (!engram::rows_ready(md.engram, m->timeout_ns, e)) throw std::runtime_error("Engram rows: " + e);
    }
    run([&](Step &k) { block::embed(md.block, k, a, n); });
    dump_buf(dir, pos0, "embed.out", a.h, n * H);
    for (int il = 0; il < c.layers; il++) {
        Route &r = m->routes[il];
        if (engram::has(md.engram, il)) {
            dump_buf(dir, pos0, K(il, "engram.x_in"), a.h, n * H);
            run([&](Step &k) { engram::apply(md.engram, k, il, a, n); });
            dump_buf(dir, pos0, K(il, "engram.out"), a.h, n * H);
        }
        dump_buf(dir, pos0, K(il, "block.x_in"), a.h, n * H);
        run([&](Step &k) { block::attn_in(md.block, k, il, a, n); });
        dump_buf(dir, pos0, K(il, "attn.x_in"), a.xn, n * D);
        run([&](Step &k) {
            if (md.dspark && dspark::is_target(md.dspark, il)) dspark::capture(md.dspark, k, il, a, n);
            attn::forward(md.attn, k, il, pos0, n, a);
        });
        dump_buf(dir, pos0, K(il, "attn.out"), a.sub, n * D);
        run([&](Step &k) { block::attn_out(md.block, k, il, a, n); });
        dump_buf(dir, pos0, K(il, "attn.stream_out"), a.res, n * H);
        dump_buf(dir, pos0, K(il, "ffn.x_in"), a.xn, n * D);
        run([&](Step &k) {
            block::router(md.block, k, il, a, n, r);
            experts::lookup(md.experts, k, n, r);
            block::shared(md.block, k, il, a, n);
        });
        dump_buf(dir, pos0, K(il, "gate.indices"), r.ids, (size_t)kMaxPos * kMaxTopk * 4, true);
        dump_buf(dir, pos0, K(il, "gate.weights"), r.w, (size_t)kMaxPos * kMaxTopk * 4);
        dump_buf(dir, pos0, K(il, "shared.out"), a.shared, n * D);
        if (experts::resolve(md.experts, n, r) > 0) {
            std::string e;
            if (!experts::wait(md.experts, il, m->timeout_ns, e)) throw std::runtime_error(e);
        }
        run([&](Step &k) {
            routed(k, c, experts::pool(md.experts), experts::expert_bytes(md.experts, il), c.topk, a, n, r, 0);
            routed(k, c, experts::pool(md.experts), experts::expert_bytes(md.experts, il), c.topk, a, n, r, 1);
        });
        dump_buf(dir, pos0, K(il, "routed"), a.routed, n * (size_t)kMaxTopk * D);
        run([&](Step &k) { block::combine(md.block, k, il, a, n, r); });
        experts::release(md.experts, il);
        dump_buf(dir, pos0, K(il, "block.x_out"), a.h, n * H);
    }
    run([&](Step &k) {
        block::final_norm(md.block, k, a, n);
        block::head(md.block, k, a, n, true);
    });
    dump_buf(dir, pos0, "final.norm_out", a.xn, n * D);
    dump_buf(dir, pos0, "final.logits", a.logits, n * (size_t)c.vocab * 4);
}

void forward(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    const ModelCfg &c = m->cfg;
    Modules &md = m->mods;
    if (n < 1 || n > kMaxPos) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    const auto t0 = clk::now();
    const double p_hw = m->host_wait_s, p_sp = m->spec_s, p_rw = m->read_wait_s;
    clk::time_point t_loop_end;
    if (const char *dd = getenv("STBL_MAC_DUMP"); dd && *dd) {  // the debugging path: stage by stage, then the head as below
        m->batch_pos0 = m->pos, m->batch_n = n;
        memcpy(buf_ptr(m->acts.tokens), tokens, sizeof(int) * n);
        forward_dump(m, dd, tokens, n);
        const float *lg = buf_as<const float>(m->acts.logits);
        if (logits) memcpy(logits, lg, sizeof(float) * (size_t)n * c.vocab);
        for (int j = 0; j < n; j++) next[j] = argmax(lg + (size_t)j * c.vocab, c.vocab);
        m->top1_n = -1;
        if (md.dspark) dspark::forwarded(md.dspark, m->pos, n);
        m->pos += n;
        return;
    }
    Forward f{m, n, m->pos};
    f.layers = c.layers;
    f.chunk = std::max(1, std::min(m->commit_layers, c.layers));
    f.chunks = (c.layers + f.chunk - 1) / f.chunk;
    f.want_logits = logits != nullptr;
    // the values of this forward: R / S of each layer after base; the rows' value
    f.base = m->ev_next;
    m->ev_next = f.end() + 1;
    f.rows = ++m->rows_next;
    f.pbase = m->p_next;
    m->p_next += (uint64_t)c.layers + 1;
    m->batch_pos0 = m->pos, m->batch_n = n;
    memcpy(buf_ptr(m->acts.tokens), tokens, sizeof(int) * n);
    const bool has_engram = !c.engram_layers.empty();
    if (has_engram) {  // its row reads start before anything is encoded, ahead of the expert reads (experts::hold)
        experts::hold(md.experts, true);
        engram::begin(md.engram, tokens, n, m->pos);
    }
    try {
        f.encode(0);
        if (f.chunks > 1 && f.stub.empty()) f.encode(1);
        if (has_engram) {  // the rows, before layer 1 waits for them
            std::string e;
            const bool ok = engram::rows_ready(md.engram, m->timeout_ns, e);
            experts::hold(md.experts, false);
            if (!ok) throw std::runtime_error("Engram rows: " + e);
            ev::set(m->ev_rows, f.rows);
        }
        for (int il = 0; il < c.layers; il++) {
            if (!f.stub.empty() && il > f.signaled) break;
            const auto tw = clk::now();
            if (!ev::wait_value(m->ev, f.R(il), m->spin_ns, m->timeout_ns))
                throw std::runtime_error("layer " + std::to_string(il) + ": the GPU did not reach its routing (timeout)");
            m->host_wait_s += since(tw);
            m->layer_waits++;
            const int misses = experts::resolve(md.experts, n, m->routes[il]);
            if (il < 64 && misses > 0) m->prof_layer[il][m->forwards < 20 ? 0 : 1] += misses;
            double waited = 0;
            // the stall-time guess of layer il + 1, beside this layer's reads (they were started by resolve). Lazy
            // (STBL_MAC_SPEC_LAZY, default on): encoded now, committed only if the reads are still going when the GPU
            // reaches P(il) (the guess's start: the shared and cached experts done); if they land first, the guess is
            // dropped and the layer goes on at once. In a verify forward the cached experts take long, the reads (often
            // guessed and started a layer before) land first, and a committed guess held the layer about 0.5 ms more.
            // The guess only chooses reads, so this changes no value.
            bool spec_go = misses > 0 && m->spec_top > 0 && il + 1 < c.layers && f.stub.empty();
            Step sk;
            const auto ts = clk::now();
            double polled = 0;  // a dropped guess: the seconds polled for the reads (read wait)
            if (spec_go) {
                sk = f.spec(il, !m->spec_lazy);
                if (m->spec_lazy) {
                    for (int spin = 0;; spin++) {
                        if (experts::pending(md.experts, il) == 0) {
                            spec_go = false;  // dropped: never committed
                            m->spec_dropped++;
                            polled = since(ts);
                            break;
                        }
                        if ([m->ev_p signaledValue] >= f.P(il)) {
                            step_commit(sk);
                            break;
                        }
                        if (spin > 64) std::this_thread::sleep_for(std::chrono::microseconds(10));
                    }
                }
            }
            if (spec_go) {
                if (g_oprof.on) {  // poll: the reads' landings and the guess's end
                    double t_land = -1, t_first = -1, t_spec = -1, t_p = -1;
                    int left = misses;
                    for (;;) {
                        const int p = experts::pending(md.experts, il);
                        if (p < left) {
                            if (t_first < 0) t_first = since(ts);
                            left = p;
                            if (p == 0) t_land = since(ts);
                        }
                        if (t_p < 0 && [m->ev_p signaledValue] >= f.P(il)) t_p = since(ts);
                        if (t_spec < 0 && sk.cb.status >= MTLCommandBufferStatusCompleted) t_spec = since(ts);
                        if (t_spec >= 0 && t_land >= 0) break;
                        std::this_thread::sleep_for(std::chrono::microseconds(5));
                    }
                    g_oprof.layers++, g_oprof.misses += misses, g_oprof.hist[std::min(misses, 7)]++;
                    g_oprof.reads_s += t_land, g_oprof.guess_s += t_spec, g_oprof.first_s += t_first;
                    if (misses > 1) g_oprof.multi++, g_oprof.spread_s += t_land - t_first;
                    if (t_p < 0) t_p = t_spec;
                    const double gpu = sk.cb.GPUEndTime - sk.cb.GPUStartTime;
                    g_oprof.p_s += t_p, g_oprof.gpu_s += gpu;
                    if (t_spec > t_land) {
                        g_oprof.guess_late++, g_oprof.excess_s += t_spec - t_land;
                        g_oprof.late_p_s += t_p, g_oprof.late_gpu_s += gpu, g_oprof.late_land_s += t_land, g_oprof.late_spec_s += t_spec;
                    }
                }
                step_wait(sk);
                const int32_t *gs = buf_as<const int32_t>(m->sroute.guess);
                const int ng = std::min<int>(gs[0], kMaxGuess);
                experts::prefetch(md.experts, il + 1, gs + 1, ng);
                m->spec_runs++, m->spec_guesses += (uint64_t)std::max(ng, 0), m->spec_s += since(ts);
            }
            if (misses > 0) {
                const auto tr = clk::now();
                std::string e;
                if (!experts::wait(md.experts, il, m->timeout_ns, e)) throw std::runtime_error("layer " + std::to_string(il) + " experts: " + e);
                waited = since(tr) + polled;
                m->read_wait_s += waited;
                m->miss_layers++;
                uint64_t *w = &m->rwait[(size_t)il * 4];  // stbl_read_wait: waits, stalls (> 50 us), their nanoseconds
                w[0]++, w[2] += (uint64_t)(waited * 1e9);
                if (waited > 50e-6) w[1]++, w[3] += (uint64_t)(waited * 1e9);
            }
            if (!f.stub.empty()) {  // the layer the partial forward reached: what its routing asked for
                const int *ids = buf_as<const int>(m->routes[il].ids), *hit = buf_as<const int>(m->routes[il].hit);
                std::string t = "layer " + std::to_string(il) + " routed position 0 to experts";
                for (int k2 = 0; k2 < c.topk; k2++) t += " " + std::to_string(ids[k2]) + (hit[k2] ? "" : "*");
                char b[160];
                snprintf(b, sizeof b, " (* missing at lookup); %d read in %.2f ms", misses, waited * 1e3);
                f.trace = t + b;
            }
            ev::set(m->ev, f.S(il));
            if (il > 0) experts::release(md.experts, il - 1);  // the GPU is past layer il - 1's experts (R(il) came after them)
            // keep two command buffers ahead of the layer the host serves
            if ((il + 1) % f.chunk == 0) {
                const int ci = (il + 1) / f.chunk + 1;
                if (ci < f.chunks) f.encode(ci);
            }
        }
        t_loop_end = clk::now();
        for (Step &k : f.cmds) step_wait(k);  // throws with the command buffer's error
        if (!f.stub.empty()) {
            if (f.signaled >= 0) experts::release(md.experts, f.signaled);
            double gpu = 0;
            for (Step &k : f.cmds) gpu += step_gpu_ms(k);
            f.cmds.clear();
            m->batch_n = 0;
            char b[200];
            snprintf(b, sizeof b, "; the partial forward ran %.2f ms on the GPU%s%s", gpu, f.trace.empty() ? "" : "; ", f.trace.c_str());
            fprintf(stderr, "stbl: partial forward at position %d: %s%s\n", m->pos, f.stub.c_str(), b);
            throw NotImplemented((f.stub.substr(f.stub.find(':') + 2) + b).c_str());
        }
        experts::release(md.experts, c.layers - 1);
        f.cmds.clear();
    } catch (...) {
        if (has_engram) experts::hold(md.experts, false);
        f.drain();
        // the GPU is done with this forward: its experts' pins and its Engram slot go now, not at the next forward
        for (int il = 0; il < c.layers; il++) experts::release(md.experts, il);
        if (has_engram) engram::abandon(md.engram);
        throw;
    }
    // the head: the full logits, or the screened greedy tokens (with a full pass when the screen could not decide)
    bool full = logits != nullptr || m->head_screen != 1;
    if (!full && !block::screened_ok(md.block, n)) {
        Step k = step_begin(md.ctx);
        block::head(md.block, k, m->acts, n, true);
        step_wait(k);
        full = true;
    }
    const float *lg = buf_as<const float>(m->acts.logits);
    if (full) {
        if (logits) memcpy(logits, lg, sizeof(float) * (size_t)n * c.vocab);
        for (int j = 0; j < n; j++) next[j] = argmax(lg + (size_t)j * c.vocab, c.vocab);
        m->top1_n = -1;
    } else {
        const int *ids = buf_as<const int>(m->acts.top);
        const float *val = (const float *)(ids + kMaxPos);
        for (int j = 0; j < n; j++) next[j] = ids[j], m->top1[j] = val[j];
        m->top1_n = n;
    }
    if (md.dspark) dspark::forwarded(md.dspark, m->pos, n);
    m->pos += n;
    m->prof_fw[m->forwards < 20 ? 0 : 1] += 1;
    m->forwards++;
    m->tsum[0] += since(t0);
    if (n >= 1 && n <= 16) {
        double *p = m->prof[n];
        p[0] += 1, p[1] += since(t0), p[2] += m->host_wait_s - p_hw, p[3] += m->spec_s - p_sp, p[4] += m->read_wait_s - p_rw;
        p[5] += since(t_loop_end);
    }
}

void rollback(stbl_model *m, int keep) {
    if (keep < 0 || keep > m->batch_n) throw std::runtime_error("bad rollback");
    Modules &md = m->mods;
    if (keep < m->batch_n && m->batch_n > 1) {
        Step k = step_begin(md.ctx);
        attn::rollback(md.attn, k, keep);
        step_wait(k);
    }
    m->pos = m->batch_pos0 + keep;
    if (md.engram) engram::rollback(md.engram, m->pos);
    if (md.dspark) dspark::rollback(md.dspark, keep);
    m->batch_n = keep;
}

}  // namespace stbl::mac
