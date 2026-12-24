// Can the ANE models be loaded for a prefill and freed after it? Loads all 3 x 40 models, runs each once, frees them all, 3
// times over; prints each round's load and first-run seconds and the system's wired memory after load and after free.
//   test_reload DIR [rounds]
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "ane/ane.h"
using namespace stbl::mac;
using clk = std::chrono::steady_clock;
static double s_since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
static double wired_gb() {
    FILE *f = popen("vm_stat | awk '/Pages wired down/ {gsub(\"\\\\.\",\"\",$4); print $4}'", "r");
    double p = 0;
    if (f) { if (fscanf(f, "%lf", &p) != 1) p = 0; pclose(f); }
    return p * 16384 / 1e9;
}
int main(int argc, char **argv) {
    const std::string dir = argv[1];
    const int rounds = argc > 2 ? atoi(argv[2]) : 3;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    const int S = 512;
    auto B = [&](size_t n) { return [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> X = B(S * 5120), QA = B(S * 1280), KV = B(S * 512), Q = B(S * 32768), O = B(S * 32768), Y = B(S * 5120);
    ane::Value xi = ane::view(X, 0, ane::F16, {S, 5120});
    ane::Value oi[3] = {ane::view(QA, 0, ane::F16, {S, 1280}), ane::view(KV, 0, ane::F16, {S, 512}), ane::view(Q, 0, ane::F16, {S, 32768})};
    ane::Value xo = ane::view(O, 0, ane::F16, {S, 32768}), yo = ane::view(Y, 0, ane::F16, {S, 5120});
    std::string err;
    printf("wired before: %.1f GB\n", wired_gb());
    for (int r = 0; r < rounds; r++) {
        std::vector<ane::Fn *> fs;
        auto t = clk::now();
        for (int il = 0; il < 40; il++)
            for (const char *k : {"attn_in", "attn_out", "shared"}) {
                ane::Fn *f = ane::load(dir + "/L" + std::to_string(il) + "_" + k + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
                if (!f) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
                fs.push_back(f);
            }
        const double tl = s_since(t);
        t = clk::now();
        for (size_t i = 0; i < fs.size(); i++) {
            const int j = i % 3;
            bool ok = j == 0 ? ane::run(fs[i], &xi, 1, oi, 3, &err) : j == 1 ? ane::run(fs[i], &xo, 1, &yo, 1, &err) : ane::run(fs[i], &xi, 1, &yo, 1, &err);
            if (!ok) fprintf(stderr, "run %zu: %s\n", i, err.c_str());
        }
        const double tr = s_since(t);
        const double wl = wired_gb();
        t = clk::now();
        for (ane::Fn *f : fs) ane::free_fn(f);
        const double tf = s_since(t);
        printf("round %d: load %.2f s, first runs %.2f s, free %.2f s | wired loaded %.1f GB, after free %.1f GB\n", r, tl, tr, tf, wl, wired_gb());
        fflush(stdout);
    }
    return 0;
}
