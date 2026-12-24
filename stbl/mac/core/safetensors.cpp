// stbl/mac/core/safetensors.cpp: see safetensors.h.
#include "safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace stbl::mac::st {

// ---------------------------------------------------------------------------------------------------------------------
// dtypes

static const struct {
    DType t;
    const char *name;
    size_t size;
} kTypes[] = {
    {DType::F64, "F64", 8},     {DType::F32, "F32", 4},         {DType::F16, "F16", 2},
    {DType::BF16, "BF16", 2},   {DType::F8_E4M3, "F8_E4M3", 1}, {DType::F8_E5M2, "F8_E5M2", 1},
    {DType::F8_E8M0, "F8_E8M0", 1}, {DType::I64, "I64", 8},     {DType::I32, "I32", 4},
    {DType::I16, "I16", 2},     {DType::I8, "I8", 1},           {DType::U8, "U8", 1},
    {DType::BOOL, "BOOL", 1},
};

const char *dtype_name(DType t) {
    for (auto &k : kTypes)
        if (k.t == t) return k.name;
    return "?";
}
DType dtype_from_name(const std::string &s) {
    for (auto &k : kTypes)
        if (s == k.name) return k.t;
    return DType::Unknown;
}
size_t dtype_size(DType t) {
    for (auto &k : kTypes)
        if (k.t == t) return k.size;
    return 0;
}

int64_t Tensor::numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// ---------------------------------------------------------------------------------------------------------------------
// A minimal JSON reader: enough for safetensors headers and index.json (objects, arrays, strings, numbers, literals).

namespace {
struct J {
    enum K { Null, Bool, Num, Str, Arr, Obj } k = Null;
    std::string s;  // Str, or the number's text
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    size_t raw_b = 0, raw_e = 0;  // source span (for __metadata__)
};

struct P {
    const std::string &t;
    size_t i = 0;
    explicit P(const std::string &x) : t(x) {}
    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) i++;
    }
    [[noreturn]] void fail(const char *m) { throw std::runtime_error(std::string("json: ") + m + " at " + std::to_string(i)); }
    std::string str() {
        if (t[i] != '"') fail("expected string");
        i++;
        std::string r;
        while (i < t.size() && t[i] != '"') {
            if (t[i] == '\\') {
                i++;
                if (i >= t.size()) fail("bad escape");
                char c = t[i];
                switch (c) {
                case 'n': r += '\n'; break;
                case 't': r += '\t'; break;
                case 'r': r += '\r'; break;
                case 'b': r += '\b'; break;
                case 'f': r += '\f'; break;
                case 'u': {
                    if (i + 4 >= t.size()) fail("bad \\u");
                    unsigned v = std::stoul(t.substr(i + 1, 4), nullptr, 16);
                    i += 4;
                    if (v < 0x80) r += (char)v;
                    else if (v < 0x800) r += (char)(0xC0 | (v >> 6)), r += (char)(0x80 | (v & 63));
                    else r += (char)(0xE0 | (v >> 12)), r += (char)(0x80 | ((v >> 6) & 63)), r += (char)(0x80 | (v & 63));
                    break;
                }
                default: r += c;
                }
                i++;
            } else {
                r += t[i++];
            }
        }
        if (i >= t.size()) fail("unterminated string");
        i++;
        return r;
    }
    J val() {
        ws();
        if (i >= t.size()) fail("unexpected end");
        J v;
        v.raw_b = i;
        char c = t[i];
        if (c == '{') {
            v.k = J::Obj;
            i++;
            ws();
            if (t[i] == '}') {
                i++;
            } else {
                for (;;) {
                    ws();
                    std::string key = str();
                    ws();
                    if (t[i] != ':') fail("expected :");
                    i++;
                    v.o.emplace_back(std::move(key), val());
                    ws();
                    if (t[i] == ',') { i++; continue; }
                    if (t[i] == '}') { i++; break; }
                    fail("expected , or }");
                }
            }
        } else if (c == '[') {
            v.k = J::Arr;
            i++;
            ws();
            if (t[i] == ']') {
                i++;
            } else {
                for (;;) {
                    v.a.push_back(val());
                    ws();
                    if (t[i] == ',') { i++; continue; }
                    if (t[i] == ']') { i++; break; }
                    fail("expected , or ]");
                }
            }
        } else if (c == '"') {
            v.k = J::Str;
            v.s = str();
        } else if (c == 't' || c == 'f' || c == 'n') {
            size_t b = i;
            while (i < t.size() && isalpha((unsigned char)t[i])) i++;
            v.s = t.substr(b, i - b);
            v.k = v.s == "null" ? J::Null : J::Bool;
        } else {
            size_t b = i;
            while (i < t.size() && (isdigit((unsigned char)t[i]) || t[i] == '-' || t[i] == '+' || t[i] == '.' ||
                                    t[i] == 'e' || t[i] == 'E'))
                i++;
            if (b == i) fail("unexpected character");
            v.k = J::Num;
            v.s = t.substr(b, i - b);
        }
        v.raw_e = i;
        return v;
    }
};

const J *get(const J &o, const char *key) {
    for (auto &kv : o.o)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

bool slurp(const std::string &p, std::string &out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

void set_err(std::string *err, const std::string &m) {
    if (err) *err = m;
}
}  // namespace

bool parse_header_json(const std::string &json, uint64_t data_base, int shard, std::vector<Tensor> &tensors,
                       uint64_t *data_end, std::string *metadata, std::string *err) {
    try {
        P p(json);
        J root = p.val();
        if (root.k != J::Obj) throw std::runtime_error("header is not an object");
        uint64_t end = 0;
        for (auto &kv : root.o) {
            if (kv.first == "__metadata__") {
                if (metadata) *metadata = json.substr(kv.second.raw_b, kv.second.raw_e - kv.second.raw_b);
                continue;
            }
            const J *dt = get(kv.second, "dtype"), *sh = get(kv.second, "shape"), *of = get(kv.second, "data_offsets");
            if (!dt || !sh || !of || of->a.size() != 2) throw std::runtime_error("bad entry for " + kv.first);
            Tensor t;
            t.name = kv.first;
            t.dtype = dtype_from_name(dt->s);
            for (auto &d : sh->a) t.shape.push_back(std::stoll(d.s));
            const uint64_t b = std::stoull(of->a[0].s), e = std::stoull(of->a[1].s);
            if (e < b) throw std::runtime_error("bad data_offsets for " + kv.first);
            t.shard = shard;
            t.offset = data_base + b;
            t.nbytes = e - b;
            if (t.dtype != DType::Unknown && (uint64_t)t.numel() * dtype_size(t.dtype) != t.nbytes)
                throw std::runtime_error("size mismatch for " + kv.first);
            end = std::max(end, e);
            tensors.push_back(std::move(t));
        }
        if (data_end) *data_end = end;
        return true;
    } catch (const std::exception &e) {
        set_err(err, e.what());
        return false;
    }
}

bool parse_header_file(const std::string &path, int shard, Shard &s, std::vector<Tensor> &tensors, std::string *err) {
    s.path = path;
    size_t k = path.rfind('/');
    s.file = k == std::string::npos ? path : path.substr(k + 1);
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        set_err(err, path + ": " + strerror(errno));
        return false;
    }
    s.file_size = (uint64_t)st.st_size;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        set_err(err, path + ": " + strerror(errno));
        return false;
    }
    uint64_t hl = 0;
    if (::pread(fd, &hl, 8, 0) != 8) {
        ::close(fd);
        set_err(err, path + ": shorter than 8 bytes");
        return false;
    }
    if (hl > (1ull << 31) || 8 + hl > s.file_size) {
        ::close(fd);
        set_err(err, path + ": header (" + std::to_string(hl) + " bytes) not yet on disk or invalid");
        return false;
    }
    std::string json(hl, '\0');
    uint64_t got = 0;
    while (got < hl) {
        ssize_t r = ::pread(fd, &json[got], hl - got, 8 + got);
        if (r <= 0) {
            ::close(fd);
            set_err(err, path + ": header read failed");
            return false;
        }
        got += (uint64_t)r;
    }
    s.header_len = hl;
    if (!parse_header_json(json, 8 + hl, shard, tensors, &s.data_end, &s.metadata, err)) {
        ::close(fd);
        if (err) *err = path + ": " + *err;
        return false;
    }
    s.fd = fd;
    s.header_ok = true;
    s.complete = 8 + s.header_len + s.data_end == s.file_size;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Model

Model::~Model() {
    for (auto &s : shards_) {
        if (s.map) munmap(s.map, s.map_len);
        if (s.fd >= 0) ::close(s.fd);
    }
}

bool Model::parse_shard(Shard &s, std::string *err) {
    const int idx = (int)shards_.size();
    std::vector<Tensor> ts;
    if (!parse_header_file(s.path, idx, s, ts, err)) return false;
    shards_.push_back(s);
    for (auto &t : ts) tensors_.push_back(std::move(t));
    return true;
}

bool Model::open(const std::string &dir, std::string *err, const OpenOptions &opt) {
    dir_ = dir;
    allow_incomplete_ = opt.allow_incomplete;
    std::map<std::string, std::vector<std::string>> by_file;  // index: file -> names
    std::vector<std::string> files;
    std::string idx;
    if (slurp(dir + "/model.safetensors.index.json", idx)) {
        try {
            P p(idx);
            J root = p.val();
            const J *wm = get(root, "weight_map");
            if (!wm || wm->k != J::Obj) throw std::runtime_error("no weight_map");
            for (auto &kv : wm->o) by_file[kv.second.s].push_back(kv.first);
            has_index_ = true;
            for (auto &kv : by_file) files.push_back(kv.first);
        } catch (const std::exception &e) {
            set_err(err, dir + "/model.safetensors.index.json: " + e.what());
            return false;
        }
    } else {
        DIR *d = opendir(dir.c_str());
        if (!d) {
            set_err(err, dir + ": " + strerror(errno));
            return false;
        }
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
    }
    std::string last_err;
    for (auto &f : files) {
        Shard s;
        s.path = dir + "/" + f;
        struct stat st;
        if (stat(s.path.c_str(), &st) != 0) {
            missing_.push_back(f);
            continue;
        }
        std::string e;
        if (!parse_shard(s, &e)) last_err = e;
    }
    for (auto &p : opt.extra_files) {
        Shard s;
        s.path = p;
        std::string e;
        if (!parse_shard(s, &e)) last_err = e;
    }
    // first definition of a name wins (a name appearing in an extra file that also exists in a shard is ignored)
    std::stable_sort(tensors_.begin(), tensors_.end(), [](const Tensor &a, const Tensor &b) { return a.name < b.name; });
    tensors_.erase(std::unique(tensors_.begin(), tensors_.end(),
                               [](const Tensor &a, const Tensor &b) { return a.name == b.name; }),
                   tensors_.end());
    for (size_t i = 0; i < tensors_.size(); i++) by_name_[tensors_[i].name] = i;
    if (has_index_)
        for (auto &kv : by_file)
            for (auto &n : kv.second)
                if (!by_name_.count(n)) unresolved_.push_back(n);
    std::sort(unresolved_.begin(), unresolved_.end());
    if (tensors_.empty()) {
        set_err(err, dir + ": no readable safetensors header" + (last_err.empty() ? "" : " (" + last_err + ")"));
        return false;
    }
    return true;
}

const Tensor *Model::find(const std::string &name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const Tensor &Model::need(const std::string &name) const {
    const Tensor *t = find(name);
    if (!t) throw std::runtime_error("safetensors: no tensor " + name + " in " + dir_);
    return *t;
}

void Model::refresh() {
    for (auto &s : shards_) {
        struct stat st;
        if (stat(s.path.c_str(), &st) == 0) s.file_size = (uint64_t)st.st_size;
        s.complete = s.header_ok && 8 + s.header_len + s.data_end == s.file_size;
    }
}

bool Model::readable(const Tensor &t) const {
    if (t.shard < 0) return false;
    const Shard &s = shards_[t.shard];
    if (s.complete) return true;
    return allow_incomplete_ && t.offset + t.nbytes <= s.file_size;
}

bool Model::pread_range(int shard, uint64_t off, uint64_t n, void *dst, std::string *err) const {
    if (shard < 0 || shard >= (int)shards_.size()) {
        set_err(err, "bad shard");
        return false;
    }
    const Shard &s = shards_[shard];
    uint8_t *d = (uint8_t *)dst;
    uint64_t got = 0;
    while (got < n) {
        const size_t chunk = (size_t)std::min<uint64_t>(n - got, 1ull << 30);
        ssize_t r = ::pread(s.fd, d + got, chunk, (off_t)(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            set_err(err, s.path + ": pread at " + std::to_string(off + got) + ": " + (r < 0 ? strerror(errno) : "EOF"));
            return false;
        }
        got += (uint64_t)r;
    }
    return true;
}

bool Model::read(const Tensor &t, void *dst, uint64_t off, uint64_t n, std::string *err) const {
    if (n == UINT64_MAX) n = off <= t.nbytes ? t.nbytes - off : 0;
    if (off > t.nbytes || n > t.nbytes - off) {
        set_err(err, t.name + ": read out of range");
        return false;
    }
    if (!readable(t)) {
        set_err(err, t.name + ": shard " + shards_[t.shard].file + " is incomplete");
        return false;
    }
    return pread_range(t.shard, t.offset + off, n, dst, err);
}

const uint8_t *Model::map_shard(int shard) {
    Shard &s = shards_[shard];
    if (s.map) return (const uint8_t *)s.map;
    if (s.fd < 0 || !s.file_size) return nullptr;
    void *m = mmap(nullptr, s.file_size, PROT_READ, MAP_SHARED, s.fd, 0);
    if (m == MAP_FAILED) return nullptr;
    s.map = m;
    s.map_len = s.file_size;
    return (const uint8_t *)m;
}

const uint8_t *Model::map_tensor(const Tensor &t) {
    if (!readable(t)) return nullptr;
    const uint8_t *b = map_shard(t.shard);
    if (!b || t.offset + t.nbytes > shards_[t.shard].map_len) return nullptr;
    return b + t.offset;
}

}  // namespace stbl::mac::st
