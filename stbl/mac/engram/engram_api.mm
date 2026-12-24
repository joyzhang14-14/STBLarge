// The engine's interface to Engram (engram.h "the engine's interface"; docs/mac/engine.md): a thin layer over Runner.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <string.h>

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "engram.h"

#ifndef STBL_ENGRAM_SRC_META
#define STBL_ENGRAM_SRC_META ""
#endif

namespace stbl::mac::engram {

struct Engram {
    Layout L;
    std::unique_ptr<Runner> r;
    uint64_t ticket = 0;  // this forward's (0: none)
    int n = 0;
    std::vector<int> layer_of;  // model layer -> Engram layer index, -1
};

namespace {

std::string sha256_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string d = ss.str();
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(d.data(), (CC_LONG)d.size(), md);
    static const char *hex = "0123456789abcdef";
    std::string out;
    for (unsigned char c : md) out += hex[c >> 4], out += hex[c & 15];
    return out;
}

bool exists(const std::string &p) {
    std::ifstream f(p);
    return (bool)f;
}

// STBL_ENGRAM_META, else meta/<sha16>.engram next to the library (as the CUDA engine's lib_dir()/meta), else in the
// source tree's stbl/meta
std::string meta_path(const std::string &dir) {
    if (const char *e = getenv("STBL_ENGRAM_META"); e && e[0]) return e;
    const std::string name = sha256_file(dir + "/tokenizer.json").substr(0, 16) + ".engram";
    std::vector<std::string> tried;
    Dl_info info;
    if (dladdr((const void *)&meta_path, &info) && info.dli_fname) {
        std::string lib = info.dli_fname;
        tried.push_back(lib.substr(0, lib.rfind('/') + 1) + "meta/" + name);
    }
    if (strlen(STBL_ENGRAM_SRC_META)) tried.push_back(std::string(STBL_ENGRAM_SRC_META) + "/" + name);
    tried.push_back(core_dir() + "/../../meta/" + name);  // stbl/mac/core -> stbl/meta
    for (const std::string &p : tried)
        if (exists(p)) return p;
    throw std::runtime_error("no Engram layout for this checkpoint's tokenizer.json: " + name + " (make it with python stbl/ckpt_meta.py " +
                             dir + " --write, or set STBL_ENGRAM_META)");
}

long env_long(const char *k, long d) {
    const char *e = getenv(k);
    return e && e[0] ? atol(e) : d;
}

}  // namespace

Engram *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err) {
    try {
        auto e = std::make_unique<Engram>();
        e->L = load_layout(meta_path(cfg.dir), cfg.dir + "/config.json");
        const Layout &L = e->L;
        if (cfg.engram_layers != L.layer_ids || (int)cfg.engram_rows.size() != L.layers() || cfg.hc != kHc || cfg.dim != kDim ||
            cfg.engram_head_dim != kRowBytes)
            throw std::runtime_error("engram: config differs from the layout this module was written for");
        for (int li = 0; li < L.layers(); li++)
            if ((uint64_t)cfg.engram_rows[li] != L.num_embeddings[li]) throw std::runtime_error("engram: engram_num_embeddings");
        std::vector<TableSrc> tables;
        std::vector<LayerWeights> w;
        for (int id : L.layer_ids) tables.push_back(find_table(*k, id)), w.push_back(load_layer_weights(c, *k, id));
        RunnerOptions o;
        o.eps = cfg.eps;
        o.io.threads = (int)env_long("STBL_ENGRAM_THREADS", 64);
        o.io.cache_rows = (size_t)env_long("STBL_ENGRAM_CACHE_ROWS", 1 << 16);
        o.io.resident_scales = env_long("STBL_ENGRAM_RESIDENT_SCALES", 0) != 0;
        o.io.nocache = env_long("STBL_ENGRAM_NOCACHE", 1) != 0;
        o.io.max_pos = std::max<int>(kMaxPos, (int)env_long("STBL_ENGRAM_MAX_POS", 32));  // positions of one begin
        o.io.slots = 2;  // one forward's, and the next one's begun before the last is released (begin releases)
        e->r = std::make_unique<Runner>(c, L, tables, w, o);
        e->layer_of.assign(std::max(cfg.layers, 64), -1);
        for (int li = 0; li < L.layers(); li++) e->layer_of.at(L.layer_ids[li]) = li;
        (void)ctx;
        return e.release();
    } catch (const std::exception &x) {
        err = x.what();
        return nullptr;
    }
}

void close(Engram *e) {
    if (!e) return;
    if (e->ticket) {
        try {
            e->r->release(e->ticket);
        } catch (...) {
        }
    }
    delete e;
}

size_t resident_bytes(const Engram *e) { return e->r->resident_bytes(); }

bool has(const Engram *e, int il) { return il >= 0 && il < (int)e->layer_of.size() && e->layer_of[il] >= 0; }

void begin(Engram *e, const int *tokens, int n, int pos0) {
    if (e->ticket) {  // the previous forward's: its command buffers have completed
        const uint64_t t = e->ticket;
        e->ticket = 0;
        e->r->release(t);
    }
    e->ticket = e->r->prepare(tokens, pos0, n);
    e->n = n;
}

bool rows_ready(Engram *e, uint64_t timeout_ns, std::string &err) {
    if (!e->ticket) {
        err = "engram: rows_ready without begin";
        return false;
    }
    for (int li = 0; li < e->L.layers(); li++) {
        try {
            if (!e->r->wait_for(e->ticket, li, timeout_ns, err)) return false;
        } catch (const std::exception &x) {
            err = x.what();
            return false;
        }
    }
    return true;
}

void apply(Engram *e, Step &s, int il, const Acts &acts, int n) {
    if (!has(e, il)) throw std::runtime_error("engram: layer " + std::to_string(il) + " has no Engram");
    if (!e->ticket || n != e->n) throw std::runtime_error("engram: apply without a matching begin");
    e->r->encode(step_encoder(s), e->ticket, e->layer_of[il], acts.h, 0);
}

void abandon(Engram *e) {
    if (!e || !e->ticket) return;
    const uint64_t t = e->ticket;
    e->ticket = 0;
    try {
        e->r->release(t);
    } catch (...) {  // (its failed read: the forward that began it has failed on it)
    }
}

void rollback(Engram *e, int pos) { e->r->reader().truncate(pos); }

void reset(Engram *e) { e->r->reader().truncate(0); }

int tickets(const Engram *e) { return e->r->outstanding(); }

// state: "ENG1", u32 positions, then int32 compressed ids (-1: an image position)
size_t state_bytes(const Engram *, int pos) { return 8 + (size_t)pos * 4; }

bool save(const Engram *e, int pos, uint8_t *dst, size_t cap, std::string &err) {
    const std::vector<int64_t> &h = e->r->reader().history();
    if (pos < 0 || pos > (int)h.size()) {
        err = "engram: save past the history";
        return false;
    }
    if (cap < state_bytes(e, pos)) {
        err = "engram: state buffer too small";
        return false;
    }
    memcpy(dst, "ENG1", 4);
    const uint32_t p = (uint32_t)pos;
    memcpy(dst + 4, &p, 4);
    for (int i = 0; i < pos; i++) {
        const int32_t v = (int32_t)h[i];
        memcpy(dst + 8 + (size_t)i * 4, &v, 4);
    }
    return true;
}

bool restore(Engram *e, int pos, const uint8_t *src, size_t len, std::string &err) {
    uint32_t p = 0;
    if (len < 8 || memcmp(src, "ENG1", 4) || (memcpy(&p, src + 4, 4), (int)p != pos) || len < state_bytes(e, pos)) {
        err = "engram: not an Engram state of " + std::to_string(pos) + " positions";
        return false;
    }
    std::vector<int64_t> h(pos);
    for (int i = 0; i < pos; i++) {
        int32_t v;
        memcpy(&v, src + 8 + (size_t)i * 4, 4);
        if (v != kDead && (v < 0 || (uint64_t)v >= e->L.compressed_vocab)) {
            err = "engram: state holds an id out of range";
            return false;
        }
        h[i] = v;
    }
    e->r->reader().set_history(h);
    return true;
}

Runner *runner(Engram *e) { return e->r.get(); }

}  // namespace stbl::mac::engram
