#include "st_reader.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>

namespace stbl::mac::dspark {

namespace {

struct Parser {
    const std::string &s;
    size_t i = 0;
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++;
    }
    [[noreturn]] void fail(const char *what) { throw std::runtime_error(std::string("json: ") + what + " at " + std::to_string(i)); }
    std::string string() {
        if (s[i] != '"') fail("string expected");
        i++;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') {
                i++;
                if (i >= s.size()) fail("bad escape");
                const char c = s[i];
                if (c == 'n') out += '\n';
                else if (c == 't') out += '\t';
                else if (c == 'u') {  // kept as is: header and config keys are ASCII
                    out += "\\u";
                } else out += c;
                i++;
            } else out += s[i++];
        }
        if (i >= s.size()) fail("unterminated string");
        i++;
        return out;
    }
    Json value() {
        ws();
        if (i >= s.size()) fail("value expected");
        Json v;
        const char c = s[i];
        if (c == '{') {
            v.kind = Json::kObj;
            i++;
            ws();
            if (s[i] == '}') return i++, v;
            for (;;) {
                ws();
                std::string k = string();
                ws();
                if (s[i] != ':') fail(": expected");
                i++;
                v.obj.emplace_back(std::move(k), value());
                ws();
                if (s[i] == ',') {
                    i++;
                    continue;
                }
                if (s[i] == '}') return i++, v;
                fail(", or } expected");
            }
        }
        if (c == '[') {
            v.kind = Json::kArr;
            i++;
            ws();
            if (s[i] == ']') return i++, v;
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (s[i] == ',') {
                    i++;
                    continue;
                }
                if (s[i] == ']') return i++, v;
                fail(", or ] expected");
            }
        }
        if (c == '"') {
            v.kind = Json::kStr;
            v.str = string();
            return v;
        }
        if (!s.compare(i, 4, "true")) return i += 4, v.kind = Json::kBool, v.b = true, v;
        if (!s.compare(i, 5, "false")) return i += 5, v.kind = Json::kBool, v;
        if (!s.compare(i, 4, "null")) return i += 4, v;
        char *end = nullptr;
        v.num = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) fail("number expected");
        i = end - s.c_str();
        v.kind = Json::kNum;
        return v;
    }
};

}  // namespace

const Json *Json::get(const std::string &k) const {
    for (auto &p : obj)
        if (p.first == k) return &p.second;
    return nullptr;
}

Json Json::parse(const std::string &s) {
    Parser p{s};
    return p.value();
}

std::string read_file(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    std::string out;
    char buf[1 << 16];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r < 0) {
            close(fd);
            throw std::runtime_error("cannot read " + path);
        }
        if (r == 0) break;
        out.append(buf, r);
    }
    close(fd);
    return out;
}

StDir::StDir(const std::string &dir) : dir_(dir) {
    DIR *d = opendir(dir.c_str());
    if (!d) throw std::runtime_error("cannot open checkpoint directory " + dir);
    std::vector<std::string> names;
    while (dirent *e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (const std::string &n : names) {
        const std::string path = dir + "/" + n;
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            skipped.push_back(n);
            continue;
        }
        struct stat sb;
        uint64_t hl = 0;
        if (fstat(fd, &sb) || pread(fd, &hl, 8, 0) != 8 || hl > (1u << 30) || 8 + hl > (uint64_t)sb.st_size) {
            close(fd), skipped.push_back(n);
            continue;
        }
        std::string h(hl, '\0');
        if (pread(fd, &h[0], hl, 8) != (ssize_t)hl) {
            close(fd), skipped.push_back(n);
            continue;
        }
        Json j;
        try {
            j = Json::parse(h);
        } catch (...) {
            close(fd), skipped.push_back(n);
            continue;
        }
        uint64_t last = 0;
        std::vector<StTensor> ts;
        for (auto &p : j.obj) {
            if (p.first == "__metadata__") continue;
            StTensor t;
            t.name = p.first;
            const Json *dt = p.second.get("dtype"), *sh = p.second.get("shape"), *of = p.second.get("data_offsets");
            if (!dt || !sh || !of || of->arr.size() != 2) continue;
            t.dtype = dt->str;
            for (auto &x : sh->arr) t.shape.push_back((int64_t)x.num);
            const uint64_t a = (uint64_t)of->arr[0].num, b = (uint64_t)of->arr[1].num;
            t.offset = 8 + hl + a, t.nbytes = b - a;
            last = std::max(last, b);
            ts.push_back(std::move(t));
        }
        if (last + hl + 8 != (uint64_t)sb.st_size) {  // still downloading
            close(fd), skipped.push_back(n);
            continue;
        }
        const int idx = (int)fds_.size();
        fds_.push_back(fd), shards.push_back(n);
        for (StTensor &t : ts) t.shard = idx, by_name_[t.name] = std::move(t);
    }
}

StDir::~StDir() {
    for (int fd : fds_) close(fd);
}

const StTensor *StDir::find(const std::string &name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &it->second;
}

const StTensor &StDir::need(const std::string &name) const {
    const StTensor *t = find(name);
    if (!t) throw std::runtime_error("tensor " + name + " not in the complete shards of " + dir_);
    return *t;
}

void StDir::read_range(const StTensor &t, uint64_t off, uint64_t n, void *dst) const {
    if (off + n > t.nbytes) throw std::runtime_error("read past " + t.name);
    uint8_t *p = (uint8_t *)dst;
    uint64_t done = 0;
    while (done < n) {
        const size_t chunk = (size_t)std::min<uint64_t>(n - done, 1ull << 30);
        const ssize_t r = pread(fds_[t.shard], p + done, chunk, (off_t)(t.offset + off + done));
        if (r <= 0) throw std::runtime_error("cannot read " + t.name);
        done += (uint64_t)r;
    }
}

void StDir::read(const StTensor &t, void *dst) const { read_range(t, 0, t.nbytes, dst); }

}  // namespace stbl::mac::dspark
