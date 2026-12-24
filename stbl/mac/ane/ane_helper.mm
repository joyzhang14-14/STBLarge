// stbl_ane_helper: the process that holds the ANE prefill's models (ane_proc.h, docs/mac/ane.md "Helper").
//   stbl_ane_helper DIR LAYERS ROWS CHUNKS SHM_FD SOCK_FD
// Loads L<il>_{attn_in,attn_out,shared}.aimodel for every layer, maps the shared region (CHUNKS chunks of ROWS rows),
// says ready (Rep, secs = load seconds; status != 0 and err: it could not), then runs one call per request until QUIT or
// the engine's end of the socket closes.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include "ane.h"
#include "ane_proc.h"

using namespace stbl::mac;
using namespace stbl::mac::ane::proc;

static bool put(int fd, const void *p, size_t n) {
    const char *c = (const char *)p;
    while (n) {
        ssize_t w = write(fd, c, n);
        if (w <= 0) return false;
        c += w, n -= (size_t)w;
    }
    return true;
}
static bool get(int fd, void *p, size_t n) {
    char *c = (char *)p;
    while (n) {
        ssize_t r = read(fd, c, n);
        if (r <= 0) return false;
        c += r, n -= (size_t)r;
    }
    return true;
}
static void fail(int sock, const std::string &e) {
    Rep r{};
    r.status = 1;
    snprintf(r.err, sizeof r.err, "%s", e.c_str());
    put(sock, &r, sizeof r);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: stbl_ane_helper DIR LAYERS ROWS CHUNKS SHM_FD SOCK_FD (the engine starts it)\n");
        return 2;
    }
    const std::string dir = argv[1];
    const int layers = atoi(argv[2]), S = atoi(argv[3]), nch = atoi(argv[4]), shm = atoi(argv[5]), sock = atoi(argv[6]);
    @autoreleasepool {
        const Layout L = layout(S);
        uint8_t *base = (uint8_t *)mmap(nullptr, L.bytes * nch, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
        if (base == MAP_FAILED) return fail(sock, "ane helper: mmap of the shared region failed"), 1;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        struct Ch {
            id<MTLBuffer> XH, QA, KV, Q, OH, YH, FH, SH;
        };
        std::vector<Ch> ch(nch);
        for (int c = 0; c < nch; c++) {
            uint8_t *b = base + (size_t)c * L.bytes;
            auto W = [&](size_t o, size_t n) {
                return [dev newBufferWithBytesNoCopy:b + o length:n options:MTLResourceStorageModeShared deallocator:nil];
            };
            ch[c] = {W(L.XH, L.nXH), W(L.QA, L.nQA), W(L.KV, L.nKV), W(L.Q, L.nQ), W(L.OH, L.nOH), W(L.YH, L.nYH), W(L.FH, L.nFH), W(L.SH, L.nSH)};
            if (!ch[c].XH || !ch[c].SH) return fail(sock, "ane helper: no-copy Metal buffers failed"), 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ane::Fn *> fn[3];
        std::string err;
        for (int il = 0; il < layers; il++)
            for (int k = 0; k < 3; k++) {
                static const char *kind[3] = {"attn_in", "attn_out", "shared"};
                ane::Fn *f = ane::load(dir + "/L" + std::to_string(il) + "_" + kind[k] + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
                if (!f) return fail(sock, err), 1;
                fn[k].push_back(f);
            }
        int ord[3] = {-1, -1, -1};  // attn_in's outputs: the function's index of qa, kv, q
        for (int i = 0; i < 3; i++) {
            const std::string nm = ane::io_name(fn[0][0], true, i);
            const int w = nm == "qa" ? 0 : nm == "kv" ? 1 : nm == "q" ? 2 : -1;
            if (w < 0) return fail(sock, "ane helper: attn_in output " + nm + " unknown"), 1;
            ord[w] = i;
        }
        Rep ready{};
        ready.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!put(sock, &ready, sizeof ready)) return 1;
        Req q;
        while (get(sock, &q, sizeof q) && q.kind != QUIT) {
            Rep r{};
            if (q.layer < 0 || q.layer >= layers || q.chunk < 0 || q.chunk >= nch || q.kind < 0 || q.kind > 2) {
                r.status = 1;
                snprintf(r.err, sizeof r.err, "ane helper: bad request %d %d %d", q.kind, q.layer, q.chunk);
            } else {
                @autoreleasepool {
                    const Ch &c = ch[q.chunk];
                    const auto t = std::chrono::steady_clock::now();
                    bool ok;
                    if (q.kind == ATTN_IN) {
                        const ane::Value x = ane::view(c.XH, 0, ane::F16, {S, 5120});
                        ane::Value o[3];
                        o[ord[0]] = ane::view(c.QA, 0, ane::F16, {S, 1280});
                        o[ord[1]] = ane::view(c.KV, 0, ane::F16, {S, 512});
                        o[ord[2]] = ane::view(c.Q, 0, ane::F16, {S, 32768});
                        ok = ane::run(fn[0][q.layer], &x, 1, o, 3, &err);
                    } else if (q.kind == ATTN_OUT) {
                        const ane::Value x = ane::view(c.OH, 0, ane::F16, {S, 32768}), y = ane::view(c.YH, 0, ane::F16, {S, 5120});
                        ok = ane::run(fn[1][q.layer], &x, 1, &y, 1, &err);
                    } else {
                        const ane::Value x = ane::view(c.FH, 0, ane::F16, {S, 5120}), y = ane::view(c.SH, 0, ane::F16, {S, 5120});
                        ok = ane::run(fn[2][q.layer], &x, 1, &y, 1, &err);
                    }
                    r.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
                    if (!ok) r.status = 2, snprintf(r.err, sizeof r.err, "%s", err.c_str());
                }
            }
            if (!put(sock, &r, sizeof r)) return 1;
        }
    }
    return 0;  // the exit gives the models' memory back
}
