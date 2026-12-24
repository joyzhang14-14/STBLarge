// engine/events.h
#include "engine/events.h"

#include <chrono>
#include <thread>

namespace stbl::mac::ev {

id<MTLSharedEvent> make(Ctx *c) { return [c->dev newSharedEvent]; }

void signal(Step &s, id<MTLSharedEvent> e, uint64_t v) { [step_cmdbuf(s) encodeSignalEvent:e value:v]; }

void wait_for(Step &s, id<MTLSharedEvent> e, uint64_t v) { [step_cmdbuf(s) encodeWaitForEvent:e value:v]; }

void set(id<MTLSharedEvent> e, uint64_t v) {
    if (e.signaledValue < v) e.signaledValue = v;
}

bool wait_value(id<MTLSharedEvent> e, uint64_t v, uint64_t spin_ns, uint64_t timeout_ns) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto ns = [&] { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count(); };
    while (e.signaledValue < v) {
        const uint64_t t = ns();
        if (t > timeout_ns) return false;
        if (t > spin_ns) std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
}

}  // namespace stbl::mac::ev
