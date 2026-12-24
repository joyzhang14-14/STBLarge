// STUB of the attn module (stbl/mac/attn): loads nothing, every call that computes is "not implemented yet".
#include "attn/attn.h"

namespace stbl::mac::attn {
struct Attn {
    int stub = 1;
};
Attn *load(Ctx *, st::Model *, const ModelCfg &, int, std::string &) { return new Attn(); }
void unload(Attn *a) { delete a; }
size_t resident_bytes(const Attn *) { return 0; }
size_t cache_bytes(const Attn *) { return 0; }
void forward(Attn *, Step &, int, int, int, const Acts &) { throw NotImplemented("attn::forward"); }
void rollback(Attn *, Step &, int) { throw NotImplemented("attn::rollback"); }
void reset(Attn *) {}
size_t state_bytes(const Attn *, int) { return 0; }
bool save(const Attn *, int, uint8_t *, size_t, std::string &) { return true; }
bool restore(Attn *, int, const uint8_t *, size_t, std::string &) { return true; }
}  // namespace stbl::mac::attn
