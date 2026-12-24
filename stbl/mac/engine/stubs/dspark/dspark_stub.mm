// STUB of the dspark module (stbl/mac/dspark): no drafter; drafting is "not implemented yet".
#include "dspark/dspark.h"

namespace stbl::mac::dspark {
struct Dspark {
    const ModelCfg *cfg = nullptr;
};
Dspark *load(const Modules &m, std::string &) {
    auto *d = new Dspark();
    d->cfg = m.cfg;
    return d;
}
void close(Dspark *d) { delete d; }
size_t resident_bytes(const Dspark *) { return 0; }
int block(const Dspark *d) { return d->cfg->ds_block; }
bool is_target(const Dspark *d, int il) {
    for (int l : d->cfg->ds_targets)
        if (l == il) return true;
    return false;
}
void capture(Dspark *, Step &, int, const Acts &, int) { throw NotImplemented("dspark::capture"); }
void forwarded(Dspark *, int, int) {}
void rollback(Dspark *, int) {}
void reset(Dspark *) {}
int draft(Dspark *, int, int, int, const Rule *, int *, float *, std::string &) { throw NotImplemented("dspark::draft"); }
void round_end(Dspark *, int, int) {}
void stats(const Dspark *, uint64_t *hits, uint64_t *misses) { *hits = *misses = 0; }
size_t state_bytes(const Dspark *, int) { return 0; }
bool save(const Dspark *, int, uint8_t *, size_t, std::string &) { return true; }
bool restore(Dspark *, int, const uint8_t *, size_t, std::string &) { return true; }
}  // namespace stbl::mac::dspark
