// The step's GPU <-> host handshake (engine/step.mm): an MTLSharedEvent the GPU signals between encoders and waits on,
// the host reads by spinning and sets. tests/mac/engine/event_rtt.mm measures its costs.
#pragma once
#import <Metal/Metal.h>

#include <cstdint>

#include "core/mac_ctx.h"

namespace stbl::mac::ev {

id<MTLSharedEvent> make(Ctx *c);
// Into the step's command buffer (its open compute encoder ended first): the GPU sets the event to v once the work
// encoded before is done / the work encoded after waits until the event is >= v.
void signal(Step &s, id<MTLSharedEvent> e, uint64_t v);
void wait_for(Step &s, id<MTLSharedEvent> e, uint64_t v);
// The host sets the event to v unless it is at v or past it already (a value never goes back).
void set(id<MTLSharedEvent> e, uint64_t v);
// The host waits until the event is >= v: spins spin_ns, then sleeps in 20 us steps; false after timeout_ns.
bool wait_value(id<MTLSharedEvent> e, uint64_t v, uint64_t spin_ns, uint64_t timeout_ns);

}  // namespace stbl::mac::ev
