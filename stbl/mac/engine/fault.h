// Fault injection for tests (stbl_mac_fault): the n-th read of a kind from the arming on fails as a short read would.
// Header only (an inline variable per kind), so the modules' own test programs link without the engine.
#pragma once

#include <atomic>
#include <cstdint>

namespace stbl::mac::fault {

enum Kind { kExpertRead = 0, kEngramRead = 1, kKinds = 2 };

inline std::atomic<int64_t> armed[kKinds];  // reads left until the failing one (1: the next); 0: off

inline void arm(int kind, int64_t n) {
    if (kind >= 0 && kind < kKinds) armed[kind].store(n > 0 ? n : 0);
}

// Called once per read: true for the read the arming chose (then off again).
inline bool hit(int kind) {
    std::atomic<int64_t> &c = armed[kind];
    int64_t v = c.load(std::memory_order_relaxed);
    while (v > 0)
        if (c.compare_exchange_weak(v, v - 1)) return v == 1;
    return false;
}

}  // namespace stbl::mac::fault
