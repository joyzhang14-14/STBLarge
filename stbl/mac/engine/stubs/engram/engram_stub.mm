// STUB of the engram module (stbl/mac/engram): keeps nothing; apply is "not implemented yet".
#include "engram/engram.h"

namespace stbl::mac::engram {
struct Engram {
    const ModelCfg *cfg = nullptr;
};
Engram *open(Ctx *, st::Model *, const ModelCfg &cfg, int, std::string &) {
    auto *e = new Engram();
    e->cfg = &cfg;
    return e;
}
void close(Engram *e) { delete e; }
size_t resident_bytes(const Engram *) { return 0; }
bool has(const Engram *e, int il) {
    for (int l : e->cfg->engram_layers)
        if (l == il) return true;
    return false;
}
void begin(Engram *, const int *, int, int) {}
bool rows_ready(Engram *, uint64_t, std::string &) { throw NotImplemented("engram::rows_ready"); }
void apply(Engram *, Step &, int, const Acts &, int) { throw NotImplemented("engram::apply"); }
void rollback(Engram *, int) {}
void reset(Engram *) {}
size_t state_bytes(const Engram *, int) { return 0; }
bool save(const Engram *, int, uint8_t *, size_t, std::string &) { return true; }
bool restore(Engram *, int, const uint8_t *, size_t, std::string &) { return true; }
}  // namespace stbl::mac::engram
