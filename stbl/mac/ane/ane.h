// stbl/mac/ane: Core AI models (the Apple Neural Engine) from the engine's Objective-C++. docs/mac/ane.md.
//
// The Swift bridge (ane_bridge.swift) is its own dylib, libstbl_ane.dylib, loaded with dlopen on first use: the engine
// does not link Core AI unless the ANE path is asked for (STBL_MAC_ANE=1).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#import <Metal/Metal.h>

namespace stbl::mac::ane {

enum Unit { DEFAULT = 0, NEURAL_ENGINE = 1, GPU = 2, CPU = 3 };
enum DType { F16 = 0, F32 = 1, BF16 = 2, I32 = 3 };

// A view of a Metal buffer (shared storage) as a row-major array.
struct Value {
    int64_t buf = 0;  // (id<MTLBuffer>) unretained
    int64_t off = 0;
    int64_t dtype = F16;
    int64_t rank = 0;
    int64_t shape[4] = {0, 0, 0, 0};
};
static_assert(sizeof(Value) == 64, "the bridge reads 8 int64");

inline Value view(id<MTLBuffer> b, size_t off, DType dt, std::initializer_list<int64_t> shape) {
    Value v;
    v.buf = (int64_t)(__bridge void *)b, v.off = (int64_t)off, v.dtype = dt, v.rank = (int64_t)shape.size();
    int i = 0;
    for (int64_t s : shape) v.shape[i++] = s;
    return v;
}

struct Fn;  // a loaded function of a model
bool available(std::string *err);  // the bridge loads (dlopen) and Core AI is present
Fn *load(const std::string &path, const char *fn_name, Unit unit, std::string *err);
void free_fn(Fn *f);
// in and out in the order of the function's input / output names. Blocks until done; false with err.
bool run(Fn *f, const Value *in, int n_in, const Value *out, int n_out, std::string *err);
std::string io_name(Fn *f, bool output, int i);  // "" past the end

}  // namespace stbl::mac::ane
