// The prompt pass's ANE path (STBL_MAC_ANE=1, docs/mac/ane.md): each layer's dense projections run on the Apple Neural
// Engine through Core AI models (scripts/ane/convert_dsv41.py), beside the GPU's attention and routed experts.
//
//   attn_in   x [S,5120] -> qa [S,1280], kv [S,512], q [S,32768]   (wq_a, wkv, q_norm, wq_b)
//   attn_out  o [S,32768] -> y [S,5120]                            (wo_a grouped, wo_b)
//   shared    x [S,5120] -> y [S,5120]                             (the shared expert)
// FP16 in and out, S rows a call (the models' fixed row count). One worker thread runs the calls in the order they are
// submitted; the pass waits on its counters.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#import <Metal/Metal.h>

#include "ane/ane.h"
#include "attn/attn_core.h"

namespace stbl::mac::prefill {

struct PfAne {
    int S = 512;  // rows of one call
    int layers = 0;
    std::vector<ane::Fn *> in, out, sh;  // per layer
    bool wob_gpu = false;                // STBL_MAC_ANE_WOB=gpu: attn_oa (wo_a) on the ANE, wo_b on the GPU (pf_gemm)
    AttnTensor wob_w{}, wob_sc{};        // the layer's wo_b, captured by the hook
    bool wob_round = true;
    id<MTLBuffer> LOWB = nil;            // wo_a's output of the pass in BF16, the GPU wo_b's input
    std::vector<int> in_order;           // attn_in's outputs: index of qa, kv, q in the function's output order
    // the pass's FP16 rows, one buffer of S rows per chunk (Core AI's call costs grow with the size of the buffer a view is
    // in, not with the view's): attention input, qa, kv, q, o, attention output, FFN input, shared expert output
    struct Chunk {
        id<MTLBuffer> XH = nil, QA = nil, KV = nil, Q = nil, OH = nil, YH = nil, FH = nil, SH = nil, LOW = nil;
    };
    std::vector<Chunk> ch;
    int rows_cap = 0;
    // the worker
    std::thread th;
    std::mutex mu;
    std::condition_variable cv, done;
    std::deque<std::function<void()>> q;
    bool stop = false, running = false;
    std::string err;
    std::atomic<int> n_in{0}, n_out{0}, n_sh{0};
    // the helper process (pf_ane_open_helper; ane_proc.h): the models live there, the chunks in a shared region
    bool helper = false;
    std::string dir;           // the models
    int max_chunks = 0;        // chunks in the shared region
    int shm = -1, sock = -1;   // the region's descriptor, the engine's end of the socket
    void *shm_base = nullptr;
    size_t shm_len = 0;
    int pid = -1;              // the running helper, -1 none
    double load_s = 0;         // the last start's model load seconds (in the helper)
    double t_busy = 0;  // seconds the worker spent in Core AI calls (the last run)
    double g_att = 0;   // GPU seconds of the attention chunks (summed on the worker)
    double busy[3] = {0, 0, 0};  // seconds in Core AI calls by kind (attn_in, attn_out, shared), the last run
    double w_front = 0, w_att = 0, w_ffn = 0, w_shwait = 0;  // the pass's wall seconds: mHC front, attention chunks, FFN front, waits for shared
    int ocap = 0;       // rows of the pass whose o the hook captured (a prefix)
    int row0 = 0;       // the attention call's first row in the pass (for the hook)

    ~PfAne();
    void submit(std::function<void()> f);
    // waits until c >= v (throws the worker's error)
    void wait(const std::atomic<int> &c, int v);
    // waits until the worker has nothing queued or running, then clears its error and counters: at the start of a run, so
    // that a run stopped by an error or a cancel leaves nothing behind for the next
    void drain();
};

// Loads the 3 x layers models from dir (L<il>_{attn_in,attn_out,shared}.aimodel). nullptr with err.
PfAne *pf_ane_open(const std::string &dir, int layers, int rows, bool wob_gpu, std::string &err);
// The helper mode: no model loaded here; the chunks for up to max_rows rows in a shared region. pf_ane_start runs the
// helper (loads the models there: 0.4-2.3 s once compiled), pf_ane_stop ends it (its exit frees the models' memory).
PfAne *pf_ane_open_helper(const std::string &dir, int layers, int rows, int max_rows, id<MTLDevice> dev, std::string &err);
bool pf_ane_start(PfAne *a, std::string &err);
void pf_ane_stop(PfAne *a);  // waits for the helper's exit
inline bool pf_ane_running(const PfAne *a) { return a && a->pid > 0; }
// The pass's buffers for up to P rows.
void pf_ane_bufs(PfAne *a, id<MTLDevice> dev, int P);

// One call each (blocking, on the worker): chunk c of the pass (rows c * S ..).
void pf_ane_attn_in(PfAne *a, int il, int c);
void pf_ane_attn_out(PfAne *a, int il, int c);
void pf_ane_shared(PfAne *a, int il, int c);

}  // namespace stbl::mac::prefill
