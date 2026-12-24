// Engram of DeepSeek-V4.1-Flash-1214 on Metal (docs/mac/engram.md): the n-gram hashing, the reads of the SSD-resident
// tables (pread of the rows a token needs, a row cache, reads started as soon as the token ids are known) and the
// gating of the looked-up value into the hc copies of the residual stream, as the CUDA engine
// (stbl/models/deepseek_v41/engram.cu, kernels_engram.cu) and the official inference/engram.py + model.py Engram do it.
//
// Per position p and Engram layer l (layers 1 and 14):
//   rows    = 24 table rows: n-gram orders 2..4 x 8 heads, hashed from the compressed ids of tokens p-3..p (engram_rows)
//   e       = the 24 rows, each 256 E4M3 bytes x its 8 E8M0 scales (one per 32), rounded to BF16      [6144]
//   kv      = bf16(wkv(e)), wkv FP8 E4M3 [25600][6144] with 32x32 UE8M0 scales, e quantized to FP8 per 32 first
//   key[c]  = kv[c*5120 ..], c < 4;  value = kv[4*5120 ..]
//   gate[c] = sigmoid(signed_sqrt(sum(h[c]*q[c]*k[c]*key[c]) * rstd(h[c]) * rstd(key[c]) / sqrt(5120)))
//   h[c]    = bf16(h[c] + gate[c] * value)
//
// Not thread-safe: one thread calls prepare / encode / release (the reads run on the module's own threads).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/safetensors.h"  // the core module's reader

#ifdef __OBJC__
#include "core/mac_ctx.h"  // the core module's Metal context
#include "engine/types.h"  // the engine's Acts, ModelCfg
#endif

namespace stbl::mac::engram {

#ifdef __OBJC__
using stbl::mac::Ctx;
using stbl::mac::Step;
#endif

// The hash layout (stbl/meta/<tokenizer sha>.engram, made by stbl/ckpt_meta.py from the checkpoint's engram.py),
// checked against config.json and recomputed where it can be (the primes).
struct Layout {
    std::vector<int> layer_ids;            // [1, 14]
    std::vector<uint64_t> num_embeddings;  // table rows per Engram layer
    int ngram = 0, heads = 0, head_dim = 0;
    std::vector<uint64_t> primes;          // [layer][ngram-1][heads]
    std::vector<uint64_t> offsets;         // same shape: each bucket range's first row in its layer's table
    std::vector<uint64_t> mult;            // [layer][ngram], odd
    std::vector<uint32_t> token_map;       // token id -> compressed id
    uint64_t pad = 0;                      // compressed id of engram_pad_token_id
    uint64_t compressed_vocab = 0;
    int rows_per_layer() const { return (ngram - 1) * heads; }
    int layers() const { return (int)layer_ids.size(); }
};

// Reads the meta file and checks it against config.json (either the checkpoint's or one with a text_config).
// Throws std::runtime_error with the reason.
Layout load_layout(const std::string &meta_path, const std::string &config_json_path);

// The marker of a position that takes no part in an n-gram (image spans; official NgramHashState.DEAD).
constexpr int64_t kDead = -1;

// The 24 rows (in [0, num_embeddings[li])) of Engram layer li for position p, from history[0..p] (compressed ids or
// kDead), bit for bit the official NgramHashState.forward: order i = 2..ngram, head h -> rows[(i-2)*heads + h].
void hash_rows(const Layout &L, int li, const int64_t *history, int64_t p, uint64_t *rows);

// ---- the tables on the drive ----

// One Engram table: values [rows][256] E4M3 and scales [rows][8] E8M0, at byte offsets of their shard files
// (tensors layers.<id>.engram.embed.weight / .scale).
struct TableSrc {
    std::string values_path, scales_path;
    uint64_t values_off = 0, scales_off = 0;
    uint64_t rows = 0;
};
constexpr int kRowBytes = 256, kScaleBytes = 8, kStageRow = kRowBytes + kScaleBytes;  // a staged row: values then scales

struct IoOptions {
    int threads = 64;                  // reader threads (pread is synchronous on macOS; the threads are the queue depth;
                                       // 48-64 measured best for a step's 96 reads, docs/mac/engram.md)
    size_t cache_rows = 1 << 16;       // row cache per Engram layer (rows of 264 bytes; 0: none)
    bool nocache = true;               // F_NOCACHE on the table descriptors: the reads do not pile up in the page cache
    bool resident_scales = false;      // read every layer's scale table (8 B a row, ~3 GB a layer) into memory at open
    int max_pos = 16;                  // positions a prepare may carry (decode 1, verify of a draft up to 16)
    int slots = 4;                     // prepares in flight (each holds its staging until released)
    bool layer_major = false;          // the first Engram layer's rows of every prepare before any later layer's rows (a
                                       // layer-wise prompt pass needs a layer's rows of all its positions at once)
};

struct IoStats {
    uint64_t rows = 0, hits = 0, dups = 0, reads = 0, bytes = 0;  // rows asked, from the cache, repeated in a batch, preads, bytes
    std::vector<float> batch_ms;                                   // per prepare: from prepare to its last layer's rows in
};

// The rows reader: a pool of threads doing pread into staging, a CLOCK cache per layer, and a ticket per prepare
// whose rows are counted per Engram layer, so a layer waits only for its own.
class RowReader {
public:
    // stage: slots x max_pos x layers x rows_per_layer x kStageRow bytes (e.g. an MTLBuffer's contents); nullptr: own
    RowReader(const Layout &L, const std::vector<TableSrc> &tables, const IoOptions &o, uint8_t *stage = nullptr);
    ~RowReader();
    static size_t stage_bytes(const Layout &L, const IoOptions &o);

    // Starts the reads of the rows of positions pos0 .. pos0+n-1 (tokens[j] at pos0+j; dead[j] non-zero: an image
    // position, no rows, zero staging). pos0 <= the history's length: the history is cut at pos0 first (a rollback
    // of rejected draft positions). Returns the slot the rows land in; throws if every slot is in use.
    int prepare(const int32_t *tokens, int64_t pos0, int n, const uint8_t *dead = nullptr);
    // prepare in two: a slot for n positions (so its staging can be named before the ids are known), then its reads
    int reserve(int n);
    void fill(int slot, const int32_t *tokens, int64_t pos0, const uint8_t *dead = nullptr);
    // Cache-only reads of the rows that tokens would need at pos0.. (a guess: draft candidates); no slot, no wait.
    void prefetch(const int32_t *tokens, int64_t pos0, int n);
    bool ready(int slot, int li) const;
    void wait(int slot, int li);  // until layer li's rows of the slot are staged; throws if a read failed
    // the same with a timeout: false with err if not in after timeout_ns or a read failed
    bool wait_for(int slot, int li, uint64_t timeout_ns, std::string &err);
    void truncate(int64_t pos);                      // the history cut to pos positions (rollback, reset)
    void set_history(const std::vector<int64_t> &h); // compressed ids or kDead (a state restored)
    // Called (on a reader thread) when a layer's rows of a slot are all in: e.g. signals an MTLSharedEvent.
    void on_ready(std::function<void(int slot, int li)> f);
    void release(int slot);       // its staging may be reused (after the GPU has read it)
    const uint8_t *staged(int slot, int li, int j) const;  // [rows_per_layer][kStageRow]
    int n_of(int slot) const;
    const uint8_t *dead_of(int slot) const;
    IoStats stats() const;
    void reset_stats();
    const Layout &layout() const;
    const std::vector<int64_t> &history() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// ---- the GPU part ----

constexpr int kDim = 5120, kHc = 4;

#ifdef __OBJC__
// One Engram layer's resident weights.
struct LayerWeights {
    id<MTLBuffer> wkv;        // [25600][6144] E4M3
    id<MTLBuffer> wkv_scale;  // [800][192] E8M0
    id<MTLBuffer> qk;         // [4][5120] float: q_weight * k_weight (the official model uses only their product)
};

// Kernels, compiled at open (engram_metal.h, with the core's formats.metal.h) through the core's context.
class Kernels {
public:
    explicit Kernels(Ctx *c);
    ~Kernels();
    // rows [nrows][264] staged at rows_off -> x [nrows][256]: BF16 dequant, then the FP8 act quant (per 32, UE8M0
    // scale), as floats
    void rows_quant(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> rows, size_t rows_off, id<MTLBuffer> x, size_t x_off,
                    int nrows);
    // y [n][rows] = bf16(W x), W E4M3 [rows][k] with [rows/32][k/32] E8M0 scales; n <= 16
    void gemv_fp8(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, id<MTLBuffer> ws, id<MTLBuffer> x, size_t x_off,
                  id<MTLBuffer> y, size_t y_off, int rows, int k, int n);
    // h [n][4][5120] += gate * value, in place, BF16 rounded; positions with dead[j] != 0 left as they are
    void gate(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h, size_t h_off, id<MTLBuffer> kv, size_t kv_off,
              id<MTLBuffer> qk, id<MTLBuffer> dead, size_t dead_off, int n, float eps);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

struct RunnerOptions {
    IoOptions io;
    float eps = 1e-20f;  // rms_norm_eps
};

// The whole Engram: the reader with its staging in a shared MTLBuffer, the kernels, the per-slot scratch, and per
// slot and Engram layer an MTLSharedEvent the reader signals with the ticket number once those rows are in.
//
// Use per step (decode, or the verify of a draft):
//   t = e.prepare(tokens, pos0, n)          as soon as the ids are known (before the embedding)
//   ... layers before the Engram layer ...
//   e.encode_layer(step, t, li, h, h_off)   ends the open encoder, encodes the GPU wait on the rows, then the kernels
//   ... commit; after the command buffer completes: e.release(t)
class Runner {
public:
    Runner(Ctx *c, const Layout &L, const std::vector<TableSrc> &tables, const std::vector<LayerWeights> &weights,
           const RunnerOptions &o);
    ~Runner();
    uint64_t prepare(const int32_t *tokens, int64_t pos0, int n, const uint8_t *dead = nullptr);  // engram_prepare
    // prepare in two: a ticket for n positions first, so a step's command buffer (encode_layer) can be encoded and
    // even committed before the token ids are known (the GPU waits on the event); then fill starts the reads
    uint64_t reserve(int n);
    void fill(uint64_t ticket, const int32_t *tokens, int64_t pos0, const uint8_t *dead = nullptr);
    void prefetch(const int32_t *tokens, int64_t pos0, int n);
    // A GPU wait (between encoders) on layer li's rows of the ticket: the GPU stalls there only if they are not in yet.
    void encode_wait(id<MTLCommandBuffer> cb, uint64_t ticket, int li);
    void wait(uint64_t ticket, int li);  // the CPU alternative
    bool wait_for(uint64_t ticket, int li, uint64_t timeout_ns, std::string &err);
    // Layer li's kernels for the ticket's n positions on h [n][4][5120] (FP32 holding BF16 values) at h_off, into enc
    // (after encode_wait or wait).
    void encode(id<MTLComputeCommandEncoder> enc, uint64_t ticket, int li, id<MTLBuffer> h, size_t h_off);
    // encode_wait + encode in a core step (engram_encode).
    void encode_layer(Step &s, uint64_t ticket, int li, id<MTLBuffer> h, size_t h_off);
    void release(uint64_t ticket);  // once the command buffer that read the ticket's rows has completed
    int n_of(uint64_t ticket) const;
    int outstanding() const;  // tickets not released
    RowReader &reader();
    Kernels &kernels();
    size_t resident_bytes() const;  // weights + staging + scratch + row caches

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// ---- the engine's interface (docs/mac/engine.md, its expected/engram/engram.h) ----

struct Engram;  // the layout, the history, the reader and its row cache, the weights, the kernels, this forward's ticket

// Opens Engram for the checkpoint: the layout from STBL_ENGRAM_META, else stbl/meta/<sha256 of tokenizer.json, 16 hex
// digits>.engram next to the library or in the source tree; the tables of shards 47/48; the weights uploaded.
// Options from the environment: STBL_ENGRAM_THREADS (64), STBL_ENGRAM_CACHE_ROWS (65536 per layer),
// STBL_ENGRAM_RESIDENT_SCALES (0), STBL_ENGRAM_NOCACHE (1), STBL_ENGRAM_MAX_POS (32: positions of one begin).
// nullptr with err on failure.
Engram *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);
void close(Engram *e);
size_t resident_bytes(const Engram *e);
bool has(const Engram *e, int il);  // layer il has Engram (1 and 14)
// Host, at the start of a forward at pos0: the history cut to pos0 and the tokens appended, the rows hashed and their
// reads started (returns at once, ~20 us). The previous forward's rows are released: call it after that forward's
// command buffers have completed.
void begin(Engram *e, const int *tokens, int n, int pos0);
// Host: until begin's rows of every Engram layer are in their GPU buffer (false with err on a failed read or timeout).
bool rows_ready(Engram *e, uint64_t timeout_ns, std::string &err);
// GPU: layer il's Engram on acts.h [n][4][5120] (the layer's input, before its mHC), from the rows begin read. Encodes
// into s's compute encoder; the caller makes the GPU wait for the rows (rows_ready + its event) before it.
void apply(Engram *e, Step &s, int il, const Acts &acts, int n);
// Host, after a forward failed (its command buffers completed or drained): its rows' slot is given back now, waiting for
// the reads in flight; a failed read is not reported again (the forward already failed on it).
void abandon(Engram *e);
void rollback(Engram *e, int pos);  // the history back to pos positions
int tickets(const Engram *e);  // a debug check: tickets prepared and not released (at most the last forward's between forwards)
void reset(Engram *e);
size_t state_bytes(const Engram *e, int pos);
bool save(const Engram *e, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Engram *e, int pos, const uint8_t *src, size_t len, std::string &err);
Runner *runner(Engram *e);  // the module's own interface underneath (tests, finer use: per-layer events, prefetch)

// Engram layer `layer_id`'s weights (layers.<id>.engram.wkv.weight / .scale, .q_weight, .k_weight) uploaded.
LayerWeights load_layer_weights(Ctx *c, const st::Model &m, int layer_id);
#endif

// The table of Engram layer `layer_id` in the checkpoint (layers.<id>.engram.embed.weight / .scale).
TableSrc find_table(const st::Model &m, int layer_id);

// ---- CPU references (tests) ----
float bf16_round(float x);
float e4m3_value(uint8_t b);
float e4m3_round(float x);  // RNE onto the E4M3 grid, |x| <= 448
float e8m0_value(uint8_t s);

}  // namespace stbl::mac::engram
