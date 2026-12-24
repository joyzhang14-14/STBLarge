// STUB of the experts module (stbl/mac/experts): no cache, no reads; every call that computes is "not implemented yet".
#include "experts/experts.h"

namespace stbl::mac::experts {
struct Store {
    id<MTLBuffer> pool = nil;
};
Store *open(Ctx *, st::Model *, const ModelCfg &, int64_t, std::string &) { return new Store(); }
void close(Store *x) { delete x; }
int slots(const Store *) { return 0; }
int free_slots(const Store *) { return 0; }
size_t expert_bytes(const Store *, int) { return 0; }
id<MTLBuffer> pool(const Store *x) { return x->pool; }
void lookup(Store *, Step &, int, const Route &) { throw NotImplemented("experts::lookup"); }
int resolve(Store *, int, const Route &) { throw NotImplemented("experts::resolve"); }
bool wait(Store *, int, uint64_t, std::string &) { throw NotImplemented("experts::wait"); }
void release(Store *, int) {}
void stats(const Store *, uint64_t *hits, uint64_t *misses) { *hits = *misses = 0; }
int keys(const Store *, uint64_t *, int) { return 0; }
int warm(Store *, const uint64_t *, int) { return 0; }
void prefetch_stats(const Store *, uint64_t out[4]) { out[0] = out[1] = out[2] = out[3] = 0; }
}  // namespace stbl::mac::experts
