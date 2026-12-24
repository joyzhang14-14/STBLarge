// STUB of the prefill module (stbl/mac/prefill): no layer-wise prompt path; the engine then feeds forwards of 8 positions.
#include "prefill/prefill.h"

namespace stbl::mac::prefill {
struct Prefill {
    int stub = 1;
};
Prefill *open(const Modules &, int, std::string &) { return nullptr; }  // none: the engine uses its forwards of 8
void close(Prefill *p) { delete p; }
int min_tokens(const Prefill *) { return 1 << 30; }
int run(Prefill *, int, const int *, int, float *, std::string &) { throw NotImplemented("prefill::run"); }
}  // namespace stbl::mac::prefill
