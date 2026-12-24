// stbl/mac/core/safetensors.h: a reader over a model directory of safetensors shards. Plain C++ (no Metal).
//
// Index: model.safetensors.index.json (weight_map: tensor name -> shard file) when present; the tensors' dtype, shape
// and byte range always come from each shard's own header (8-byte little-endian length + JSON). Without an index (the
// download may not have fetched it yet), every *.safetensors file in the directory whose header is readable is used.
// A shard whose header has arrived but whose data has not is listed with complete = false: its tensors are known (names,
// dtypes, shapes, ranges) but reading them fails unless allow_incomplete is set and the bytes are there.
//
// Completeness of a shard: header's largest data end offset + header length + 8 == file size.
#pragma once

#include <stdint.h>
#include <sys/types.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace stbl::mac::st {

enum class DType : uint8_t { F64, F32, F16, BF16, F8_E4M3, F8_E5M2, F8_E8M0, I64, I32, I16, I8, U8, BOOL, Unknown };
const char *dtype_name(DType t);
DType dtype_from_name(const std::string &s);  // safetensors spelling: "F32", "BF16", "F8_E4M3", "F8_E8M0", "I8", ...
size_t dtype_size(DType t);                   // bytes per element (1 for the 8-bit types)

struct Tensor {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    int shard = -1;        // index into Model::shards
    uint64_t offset = 0;   // absolute byte offset in the shard file (8 + header length + data_offsets[0])
    uint64_t nbytes = 0;   // data_offsets[1] - data_offsets[0]
    int64_t numel() const;
};

struct Shard {
    std::string path;      // absolute
    std::string file;      // file name within the directory
    uint64_t header_len = 0;
    uint64_t data_end = 0;   // largest data_offsets[1] in the header
    uint64_t file_size = 0;  // on disk when opened (or refreshed)
    bool header_ok = false;  // header fully read and parsed
    bool complete = false;   // header_ok && 8 + header_len + data_end == file_size
    std::string metadata;    // raw "__metadata__" JSON object, if any
    int fd = -1;
    void *map = nullptr;     // mmap of the whole file (read-only), on demand
    size_t map_len = 0;
};

struct OpenOptions {
    bool allow_incomplete = false;  // pread/mmap of tensors in incomplete shards (if the bytes are present)
    std::vector<std::string> extra_files;  // more shard files to parse (absolute paths; e.g. partial downloads)
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    // Opens `dir`. Returns false with `err` set when nothing could be indexed. Shards missing from disk that the index
    // names are recorded in missing_files().
    bool open(const std::string &dir, std::string *err = nullptr, const OpenOptions &opt = {});

    const std::string &dir() const { return dir_; }
    bool has_index() const { return has_index_; }
    const std::vector<Shard> &shards() const { return shards_; }
    const std::vector<Tensor> &tensors() const { return tensors_; }  // sorted by name
    const std::vector<std::string> &missing_files() const { return missing_; }
    // index.json names not found in any parsed header (shard missing or header not yet arrived)
    const std::vector<std::string> &unresolved_names() const { return unresolved_; }

    const Tensor *find(const std::string &name) const;
    // Like find, but throws std::runtime_error naming the tensor when absent.
    const Tensor &need(const std::string &name) const;

    // Re-stats shard sizes and recomputes `complete` (the download may finish while the process runs).
    void refresh();
    bool readable(const Tensor &t) const;  // its shard is complete (or allow_incomplete and the bytes are on disk)

    // Reads `n` bytes from byte `off` of tensor `t` into dst (n = UINT64_MAX: to the end). Uses pread in a loop.
    // Returns false (with err) on I/O error, out-of-range, or an unreadable shard.
    bool read(const Tensor &t, void *dst, uint64_t off = 0, uint64_t n = UINT64_MAX, std::string *err = nullptr) const;
    // Raw pread of a byte range of a shard.
    bool pread_range(int shard, uint64_t off, uint64_t n, void *dst, std::string *err = nullptr) const;
    // The file descriptor of a shard (opened O_RDONLY at open time), for modules doing their own pread (experts).
    int fd(int shard) const { return shards_[shard].fd; }

    // mmap of the whole shard (read-only, MAP_SHARED; made once, kept until the Model is destroyed). nullptr on error.
    const uint8_t *map_shard(int shard);
    // Pointer to a tensor's bytes inside the shard's mapping. nullptr if unreadable.
    const uint8_t *map_tensor(const Tensor &t);

private:
    bool parse_shard(Shard &s, std::string *err);
    std::string dir_;
    bool has_index_ = false;
    bool allow_incomplete_ = false;
    std::vector<Shard> shards_;
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, size_t> by_name_;
    std::vector<std::string> missing_, unresolved_;
};

// Parses the 8-byte length + JSON header of one safetensors file into tensors (shard index set to `shard`).
// Returns false if the file is shorter than its header.
bool parse_header_file(const std::string &path, int shard, Shard &out, std::vector<Tensor> &tensors, std::string *err);
// Parses a header JSON text (exposed for tests).
bool parse_header_json(const std::string &json, uint64_t data_base, int shard, std::vector<Tensor> &tensors,
                       uint64_t *data_end, std::string *metadata, std::string *err);

}  // namespace stbl::mac::st
