// STUB of the linear module (stbl/mac/linear): the routed experts' kernel is "not implemented yet".
#include "linear/linear.h"

namespace stbl::mac::linear {
void routed(Step &, const ModelCfg &, id<MTLBuffer>, size_t, int, const Acts &, int, const Route &, int) {
    throw NotImplemented("linear::routed");
}
}  // namespace stbl::mac::linear
