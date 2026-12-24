// The ANE helper process (STBL_MAC_ANE=1, docs/mac/ane.md "Helper"): the engine's side and the helper's share these.
//
// The ANE driver keeps a model's memory wired until the process that loaded it exits (tests/mac/ane/test_reload.mm), so
// the engine loads the models in a helper process (stbl_ane_helper, ane_helper.mm) for the prompt passes that use them
// and ends it before decoding: its exit gives the memory back. The pass's FP16 rows live in a shared-memory region (the
// helper inherits its descriptor) that both sides wrap as Metal buffers, one per chunk piece; the engine asks for one call
// at a time over a socket.
#pragma once
#include <cstddef>
#include <cstdint>

namespace stbl::mac::ane::proc {

// One chunk of S rows in the shared region: each piece a whole number of 16 KiB pages (Metal's no-copy buffers).
struct Layout {
    size_t XH, QA, KV, Q, OH, YH, FH, SH;  // byte offsets in the chunk
    size_t nXH, nQA, nKV, nQ, nOH, nYH, nFH, nSH;  // bytes
    size_t bytes;                                  // the chunk
};
inline size_t page_up(size_t n) { return (n + 16383) / 16384 * 16384; }
inline Layout layout(int S) {
    Layout l{};
    size_t o = 0;
    auto put = [&](size_t &off, size_t &n, size_t cols) { off = o, n = page_up((size_t)S * cols * 2), o += n; };
    put(l.XH, l.nXH, 5120), put(l.QA, l.nQA, 1280), put(l.KV, l.nKV, 512), put(l.Q, l.nQ, 32768);
    put(l.OH, l.nOH, 32768), put(l.YH, l.nYH, 5120), put(l.FH, l.nFH, 5120), put(l.SH, l.nSH, 5120);
    l.bytes = o;
    return l;
}

enum Kind : int32_t { QUIT = -1, ATTN_IN = 0, ATTN_OUT = 1, SHARED = 2 };
struct Req {
    int32_t kind, layer, chunk, pad;
};
struct Rep {
    int32_t status;  // 0: done
    int32_t pad;
    double secs;     // the call's seconds in Core AI (the ready message: the models' load seconds)
    char err[240];
};
static_assert(sizeof(Rep) == 256, "fixed-size reply");

}  // namespace stbl::mac::ane::proc
