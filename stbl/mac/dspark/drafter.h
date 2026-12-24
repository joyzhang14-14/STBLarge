// The DSpark drafter of DeepSeek-V4.1-Flash on Metal (stbl/mac/dspark): its 3 blocks (mHC, DSpark attention over a 128-slot
// window of the target's features, its own MoE of 128 FP4 experts top 3 plus a shared expert), the Markov head, the
// confidence head, the draft output head (the CUDA engine's FP8 copy of the target's output head), and the draft round
// (core/spec.cu draft(): stbl_draft and stbl_draft_auto). The protocol around it (verify chain, accept, rollback, rule):
// protocol.h. Notes: docs/mac/dspark.md.
//
// The engine's calls, in a decode loop:
//   forward of rows pos0 .. pos0 + n - 1 (n <= 8; a prefill: any n, the last 128 rows captured):
//       encode_capture(enc, t, h, off, row, n) at the attention input of each target layer t (37, 38, 39: t = 0, 1, 2),
//       forward_done(pos0, n) once the forward is encoded (before the next draft is asked for).
//   draft_auto(token, ids, conf, rule) -> nv; verify [token, ids[0..nv)]; accept (protocol.h); rollback(pos0 + keep).
// The drafter's state is the window ring of each block (positions < pos, written lazily at the next draft from the kept
// rows' features: positions a rollback drops never enter it), so rollback is only a position.
#pragma once
#include <functional>
#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "protocol.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace stbl::mac::dspark {

// The drafter's shape (config.json text_config: hidden_size .. dspark_*; the attention's from the main model's).
struct Config {
    int dim = 5120, hc = 4, vocab = 129280, heads = 64, head_dim = 512, rope = 64, q_rank = 1280, o_rank = 1024, o_groups = 8;
    int window = 128, inter = 2304, experts = 128, topk = 3, blocks = 3, block = 5, noise = 128799, rank = 256;
    std::vector<int> targets{37, 38, 39};
    float eps = 1e-20f, hc_eps = 1e-6f, swiglu_limit = 10.f, route_scale = 1.5f;
    int sinkhorn = 20;
    double rope_theta = 10000;  // the draft blocks' compress ratio is 0: plain RoPE, no YaRN
    static Config from_json(const std::string &config_json);  // throws on a missing key
    int T() const { return (int)targets.size(); }
};

// A checkpoint's tensors as the drafter reads them at load: core's st::Model in the engine (dspark.mm), the local reader
// (st_reader.h) in the tests.
struct SrcTensor {
    std::string dtype;  // safetensors spelling: "F8_E4M3", "F8_E8M0", "BF16", "F32", "I8"
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
    const void *handle = nullptr;  // the source's own
};
class TensorSource {
   public:
    virtual ~TensorSource() = default;
    virtual bool find(const std::string &name, SrcTensor &out) const = 0;  // false: missing, or its shard not complete
    virtual void read(const SrcTensor &t, uint64_t off, uint64_t n, void *dst) const = 0;  // throws on error
};

// Times of the last draft call (microseconds; wall clock on the host around the GPU waits).
struct DraftTiming {
    double flush_us = 0, blocks_us = 0, head_us = 0, steps_us = 0, total_us = 0;
    double blocks_gpu_us = 0, encode_us = 0, picks_gpu_us = 0;  // the blocks pass: its GPU time, and the host's encoding of it
    int steps = 0, flushed = 0;
};

#ifdef __OBJC__
// The routed experts served from a shared expert cache instead of resident copies (DSPARK_STREAM=1 when the drafter is
// opened; the engine's expert store, groups layers .. layers + 2). Per block, once its routing is done, serve() gets the
// block's expert ids (n x topk, row-major) and writes each one's slot in pool() (slot s at s * stride()); it returns once
// they have landed. release() follows the draft's GPU work.
struct ExpertServer {
    virtual ~ExpertServer() = default;
    virtual void serve(int block, const int *ids, int n, int topk, int *slots) = 0;
    virtual void release() = 0;
    virtual id<MTLBuffer> pool() = 0;
    virtual size_t stride() = 0;
};
#endif

class Drafter {
   public:
    ~Drafter();
    // The checkpoint's mtp.* (with embed.weight and head.weight) from the complete shards of dir; ctx: the longest sequence.
    // Throws when a tensor is missing.
    static std::unique_ptr<Drafter> open(const std::string &dir, int ctx);
    // Random weights at the real shapes (seeded), the same formats: for tests while the shards download.
    static std::unique_ptr<Drafter> synthetic(uint64_t seed, int ctx, const Config &c = Config());
#ifdef __OBJC__
    // From any tensor source, on the engine's device and queue (nil: the system default device, a queue of its own);
    // metal: the kernels' source text (empty: dspark.metal read from DSPARK_METAL or the path compiled in).
    // embed: the main model's BF16 embedding table [vocab][dim] at byte offset embed_off, shared (the block module's), in
    // place of a copy of embed.weight of its own (1.32 GB); nil: its own copy.
    static std::unique_ptr<Drafter> open(const TensorSource &src, const Config &c, int ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                                         const std::string &metal, id<MTLBuffer> embed = nil, size_t embed_off = 0,
                                         bool stream = false,  // stream: no resident routed experts (set_server; DSPARK_STREAM overrides)
                                         bool embed_rows = false);  // no table: set_embed_rows
    static std::unique_ptr<Drafter> synthetic(uint64_t seed, int ctx, const Config &c, id<MTLDevice> dev, id<MTLCommandQueue> q,
                                              const std::string &metal);
    // The target side: the BF16 mean of the hc copies of the stream h (rows [n][hc][dim] at byte offset off) for target layer
    // t (0 .. T - 1), positions pos0 .. pos0 + n - 1 (n <= window + 8; a longer prefill captures its last `window`
    // positions). Encoded on the engine's encoder; forward_done follows.
    void encode_capture(id<MTLComputeCommandEncoder> enc, int t, id<MTLBuffer> h, size_t off, int pos0, int n);
    id<MTLDevice> device() const;
    void set_server(ExpertServer *s);  // required before the first draft when streams()
#ifdef __OBJC__
    // The embedding rows of tokens[0 .. n - 1] in a buffer at byte offset *off (the block module's embed_rows), in place of
    // a table: open with embed nil and embed_rows true, then this before the first draft.
    using EmbedRows = std::function<id<MTLBuffer>(const int *tokens, int n, size_t *off)>;
    void set_embed_rows(EmbedRows f);
#endif
#endif
    bool streams() const;  // opened with DSPARK_STREAM=1: no resident routed experts
    const Config &config() const;
    DraftCalib &calib();
    RuleState &rule_state();
    RuleSwitches &switches();

    // Host features (tests, or an engine that has them on the host): rows [n][T][dim] for the forward at pos0.
    void set_features(int pos0, int n, const float *mh);
    // The target forward of n rows from pos0 is encoded (its features captured); its kept rows enter the windows at the next
    // draft (the features are kept in a ring by position, so forwards may follow each other with no draft between).
    void forward_done(int pos0, int n);
    // Writes the windows of the kept positions not yet in them now (waits); a draft and a state save do it themselves.
    void flush();
    // The target kept positions < pos (a verify's rollback: pos = pos0 + keep).
    void rollback(int pos);
    // After a state load or reset: the windows stand for positions < pos (nothing to write).
    void sync(int pos);
    int pos() const;

    // stbl_draft: the block's n drafts (0: the drafter's block) after `token` (the greedy token following the last position).
    // ids[k]: the guess k + 1 positions after token; conf[k]: its confidence logit. Returns n.
    int draft(int token, int *ids, float *conf, int n = 0);
    // stbl_draft_auto: the rule round (protocol.h run_rule) inside: returns nv (0 .. n), the drafts worth verifying.
    int draft_auto(int token, int *ids, float *conf, const DraftRule &rule, int n = 0);
    // The rule's round bookkeeping at the verify's rollback (stbl_rollback's round end). Call with the keep of the verify.
    void round_end(int keep);
    // stbl_reset: the rule's prices back to the priors, position 0.
    void reset();
    const DraftTiming &timing() const;

    // For tests: the last draft's per-position outputs: features (the blocks' output before the norm, [n][dim]), the head
    // input ([n][dim]), logits ([n][vocab], with the head run), and the Markov context of draft k ([rank]).
    std::vector<float> last_features() const;
    std::vector<float> last_head_input() const;
    std::vector<float> last_logits(int rows) const;  // with the screen on: the MXFP4 copy's scores
    std::vector<float> exact_logits(int rows);        // the FP8 copy's (the head computed again, without the screen)
    std::vector<int> screen_counts() const;           // the screen's candidates of each pick of the last draft
    std::vector<float> last_top2() const;  // [n][2]
    // The bias the Markov head gives after token (vocab floats) and its embedding (rank floats).
    std::vector<float> markov_bias(int token);
    std::vector<float> markov_embed(int token) const;
    // an internal buffer's floats after the last call (tests): qa qr kvs q o low sub h scores ids wts mid eo shout xq
    std::vector<float> debug(const std::string &buf, size_t count) const;
    // GPU microseconds of each piece of a draft at n positions (each encoded `reps` times in a command buffer of its own):
    // for tuning; run after a draft (it reuses that draft's buffers)
    std::vector<std::pair<std::string, double>> profile(int n, int reps);
    // the window ring of block b (window x head_dim), and its rows replaced (a state load; sync follows)
    std::vector<float> window(int b) const;
    void set_window(int b, const float *rows);

    // Weight access for the reference (tests): a tensor's bytes and its format as stored on the device.
    struct Tensor {
        const void *data = nullptr, *scale = nullptr;
        int rows = 0, cols = 0;
        int type = 0;  // 0 F32, 1 BF16, 2 FP8 E4M3 (+ 32x32 UE8M0 scale), 3 FP4 experts (slot layout)
    };
    Tensor tensor(const std::string &name) const;  // names as the checkpoint's under mtp.<b>. / embed / head8
    size_t resident_bytes() const;
    bool shares_embedding() const;
    uint64_t expert_slot_bytes() const;
    struct ExpertOffsets {
        uint64_t w1, w1s, w3, w3s, w2, w2s, bytes;  // byte offsets of a slot's codes and scales (the checkpoint's order)
    };
    ExpertOffsets expert_offsets() const;
    const float *confidence_weights() const;  // [dim + rank]

    struct Impl;

   private:
    Drafter();
    std::unique_ptr<Impl> p_;
};

}  // namespace stbl::mac::dspark
