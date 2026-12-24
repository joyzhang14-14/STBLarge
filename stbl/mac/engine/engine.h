// The Mac engine's model (struct stbl_model of stbl/stbl.h) and its step (docs/mac/engine.md).
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "attn/attn.h"
#include "block/block.h"
#include "dspark/dspark.h"
#include "engine/events.h"
#include "engine/types.h"
#include "engram/engram.h"
#include "experts/experts.h"
#include "linear/linear.h"
#include "prefill/prefill.h"
#include "vision/vision.h"

// The modules this build has as stubs (stbl/mac/Makefile): "" when every module is in.
#ifndef STBL_MAC_STUBS
#define STBL_MAC_STUBS ""
#endif

struct stbl_model {
    stbl::mac::ModelCfg cfg;
    stbl::mac::Modules mods;
    stbl::mac::Acts acts;
    std::vector<stbl::mac::Route> routes;  // one per routed layer: main layers, then the drafter's
    id<MTLSharedEvent> ev = nil;           // the step's handshake (engine/step.mm)
    uint64_t ev_next = 1;                  // the next value the step uses (values only grow)
    id<MTLSharedEvent> ev_rows = nil;      // a forward's Engram rows are in (its own event: see step.mm)
    uint64_t rows_next = 0;

    int ctx = 0;
    int pos = 0;                   // the next position
    int batch_pos0 = 0, batch_n = 0;  // the last forward's first position and positions (rollback)
    bool stubs_ok = false;         // STBL_MAC_STUBS=1: a build with stubs opens, and a forward runs up to the first stub
    std::vector<uint64_t> rwait;   // stbl_read_wait: per layer, waits for reads, of them stalls (> 50 us), their ns
    int ext_next = 0;              // STBL_DRAFT_EXT: the last rule round kept its whole block (the next drafts the long block)
    bool draft_ext = false;
    bool seq_bad = false;          // a forward failed half way: the sequence needs stbl_reset or a state load
    std::atomic<int64_t> cancel{0};  // stbl_cancel (any thread): its steady-clock ns, 0 off; stbl_prefill stops at its next pass
    std::string err;

    // images (stbl_dsv_*; docs/mac/engine.md "Images"): the checkpoint's vision tower, loaded on the first image (STBL_VISION=1:
    // at stbl_open; STBL_VISION=0: off). vis_bytes: its weights, counted in the fixed memory whether loaded or not.
    bool vis_on = false;
    size_t vis_bytes = 0;
    std::string vis_why;  // why vision is off
    stbl::mac::vision::Vision *vision = nullptr;

    // switches read at open (docs/mac/engine.md, "Switches")
    bool use_dspark = false;   // STBL_DSPARK
    bool draft_lazy = true;    // STBL_DRAFT_LAZY
    int head_screen = 0;       // STBL_HEAD_SCREEN: 1 when the block module has the screening copy and it is not off
    int guess_top = 0;         // STBL_PREFETCH: the next layer's guesses per position (0: none)
    int commit_layers = 4;     // STBL_MAC_COMMIT_LAYERS: layers per command buffer
    uint64_t spin_ns = 200000;      // STBL_MAC_SPIN_US: the host spins this long on an event before it sleeps
    uint64_t timeout_ns = 60000000000ull;  // a layer's wait for the GPU or for its reads

    // after a screened forward (stbl_top1): its positions' top logits, -1 when the last forward was not screened
    int top1_n = -1;
    float top1[stbl::mac::kMaxPos] = {};

    // a stbl_draft_auto round in progress (its verify ends at the next stbl_rollback)
    bool round_open = false;
    int round_drafts = 0;

    // the stall-time guess (step.mm, the CUDA engine's STBL_SPEC_PF): when layer il waits for missing experts, layer il + 1's
    // front half runs on a second queue on layer il's output without them, and its router's top experts are read ahead
    int spec_top = 0;                    // STBL_MAC_SPEC: guesses per position (0: off)
    stbl::mac::Acts sacts;               // its activations: h, res, xn, sub, routed (tokens: the forward's)
    stbl::mac::Route sroute;             // its guesses (Route::guess)
    id<MTLSharedEvent> ev_p = nil;       // layer il's cached experts are done (the guess reads their rows)
    uint64_t p_next = 0;
    id<MTLCommandQueue> spec_q = nil;
    struct KeepAlive {  // api.mm load: the expert pool's residency set, its residency requested every period_ms
        std::thread t;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        void start(id<MTLResidencySet> rs, int period_ms) {
            stop = false;
            t = std::thread([this, rs, period_ms] {
                std::unique_lock<std::mutex> lk(mu);
                while (!cv.wait_for(lk, std::chrono::milliseconds(period_ms), [this] { return stop; })) [rs requestResidency];
            });
        }
        void stop_wait() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            if (t.joinable()) t.join();
        }
        ~KeepAlive() { stop_wait(); }
    } keep_alive;
    uint64_t spec_runs = 0, spec_guesses = 0, spec_dropped = 0;  // spec_dropped: lazy guesses not committed (step.mm)
    bool spec_lazy = true;                                        // STBL_MAC_SPEC_LAZY
    double spec_s = 0;                   // host seconds from the guess's commit to its prefetches

    // STBL_TIMING-like counters (stbl_timing): host seconds by section
    double tsum[9] = {};
    uint64_t forwards = 0, layer_waits = 0, miss_layers = 0;
    double host_wait_s = 0, read_wait_s = 0;
    // STBL_MAC_PROFILE: per row count n (1..16), forwards, seconds in all, waiting for R, the guess, reads, after the layers
    double prof[17][6] = {};
    double prof_layer[64][2] = {}, prof_fw[2] = {};  // STBL_MAC_PROFILE: misses by layer, the first 20 decode forwards / later
};

namespace stbl::mac {
// One forward of n <= kMaxPos positions at m->pos (engine/step.mm): logits [n][vocab] when not null, next[j] the greedy
// token after position j. Throws on error (the caller marks the sequence bad).
void forward(stbl_model *m, const int *tokens, int n, float *logits, int *next);
// Keeps the first keep positions of the last forward.
void rollback(stbl_model *m, int keep);
}  // namespace stbl::mac
