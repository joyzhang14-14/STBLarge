// Memory of the 120 ANE models: load them all, run each once, then report the process footprint (vmmap) and wait.
#include <cstdio>
#include <string>
#include <unistd.h>
#include <chrono>
#include "ane/ane.h"
using namespace stbl::mac;
int main(int argc, char **argv) {
    const std::string dir = argv[1];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    std::string err;
    const int S = 512;
    auto B = [&](size_t n) { return [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> X = B(S * 5120), QA = B(S * 1280), KV = B(S * 512), Q = B(S * 32768), O = B(S * 32768), Y = B(S * 5120);
    auto fp = [&](const char *what) {
        char cmd[256];
        snprintf(cmd, sizeof cmd, "vm_stat | grep -E 'wired'; footprint -p %d 2>/dev/null | grep -E 'phys_footprint:|Footprint' | head -2; vmmap -summary %d 2>/dev/null | grep -E 'Physical footprint|IOKit|IOAccelerator|mapped file' | head -6", getpid(), getpid());
        printf("== %s\n", what); fflush(stdout); system(cmd);
    };
    fp("start");
    for (int il = 0; il < 40; il++) {
        const char *k[3] = {"attn_in", "attn_out", "shared"};
        for (int j = 0; j < 3; j++) {
            ane::Fn *f = ane::load(dir + "/L" + std::to_string(il) + "_" + k[j] + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
            if (!f) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
            ane::Value xi = ane::view(X, 0, ane::F16, {S, 5120});
            ane::Value oi[3] = {ane::view(QA, 0, ane::F16, {S, 1280}), ane::view(KV, 0, ane::F16, {S, 512}), ane::view(Q, 0, ane::F16, {S, 32768})};
            ane::Value xo = ane::view(O, 0, ane::F16, {S, 32768}), yo = ane::view(Y, 0, ane::F16, {S, 5120});
            auto t0 = std::chrono::steady_clock::now();
            bool ok = j == 0 ? ane::run(f, &xi, 1, oi, 3, &err) : j == 1 ? ane::run(f, &xo, 1, &yo, 1, &err) : ane::run(f, &xi, 1, &yo, 1, &err);
            if (!ok) { fprintf(stderr, "L%d %s: %s\n", il, k[j], err.c_str()); }
            auto t1 = std::chrono::steady_clock::now();
            j == 0 ? ane::run(f, &xi, 1, oi, 3, &err) : j == 1 ? ane::run(f, &xo, 1, &yo, 1, &err) : ane::run(f, &xi, 1, &yo, 1, &err);
            const double c1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double c2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            if (il >= 36 || c2 > 12) printf("L%d %s: first call %.1f ms, second %.2f ms\n", il, k[j], c1, c2);
        }
        if (il == 0 || il == 19) fp(("after layer " + std::to_string(il)).c_str());
    }
    fp("all 40 layers loaded and run once");
    return 0;
}
