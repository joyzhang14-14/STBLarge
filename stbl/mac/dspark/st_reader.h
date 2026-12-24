// The drafter's local stand-in for core's safetensors reader: every complete shard of a checkpoint directory (a shard is
// complete when its header's last offset + header length + 8 equals the file size), tensor lookup by name, and pread of a
// tensor's bytes. Also a minimal JSON reader for config.json and the shard headers.
#pragma once
#include <stdint.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace stbl::mac::dspark {

// A JSON value (enough for config.json and safetensors headers).
struct Json {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    double num = 0;
    bool b = false;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json *get(const std::string &k) const;
    static Json parse(const std::string &s);  // throws std::runtime_error
};

struct StTensor {
    std::string name, dtype;  // "F8_E4M3", "F8_E8M0", "BF16", "F32", "I8", ...
    std::vector<int64_t> shape;
    int shard = -1;
    uint64_t offset = 0, nbytes = 0;  // absolute file offset
};

class StDir {
   public:
    // Scans dir's *.safetensors; incomplete shards are skipped (listed in `skipped`).
    explicit StDir(const std::string &dir);
    ~StDir();
    const StTensor *find(const std::string &name) const;
    const StTensor &need(const std::string &name) const;  // throws when missing
    // pread of the whole tensor into dst (nbytes)
    void read(const StTensor &t, void *dst) const;
    void read_range(const StTensor &t, uint64_t off, uint64_t n, void *dst) const;
    const std::string &dir() const { return dir_; }
    std::vector<std::string> shards, skipped;
    size_t count() const { return by_name_.size(); }

   private:
    std::string dir_;
    std::vector<int> fds_;
    std::map<std::string, StTensor> by_name_;
};

}  // namespace stbl::mac::dspark
#include "drafter.h"
namespace stbl::mac::dspark {

// StDir as the drafter's TensorSource
class StDirSource : public TensorSource {
   public:
    explicit StDirSource(const StDir &d) : d_(d) {}
    bool find(const std::string &name, SrcTensor &out) const override {
        const StTensor *t = d_.find(name);
        if (!t) return false;
        out.dtype = t->dtype, out.shape = t->shape, out.nbytes = t->nbytes, out.handle = t;
        return true;
    }
    void read(const SrcTensor &t, uint64_t off, uint64_t n, void *dst) const override {
        d_.read_range(*(const StTensor *)t.handle, off, n, dst);
    }

   private:
    const StDir &d_;
};

// The text of a file (throws when it cannot be read).
std::string read_file(const std::string &path);

}  // namespace stbl::mac::dspark
