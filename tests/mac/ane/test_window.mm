// Loading layers' ANE models on demand: time to load (cached compile) and free one layer's 3 models, and the wired memory
// with a window of W layers loaded at once.   test_window DIR [W]
#include <chrono>
#include <cstdio>
#include <deque>
#include <string>
#include "ane/ane.h"
using namespace stbl::mac;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
int main(int argc, char **argv) {
    const std::string dir = argv[1];
    const int W = argc > 2 ? atoi(argv[2]) : 2;
    std::string err;
    std::deque<std::array<ane::Fn *, 3>> win;
    double tl = 0, tf = 0, mx = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int il = 0; il < 40; il++) {
            auto t = clk::now();
            std::array<ane::Fn *, 3> f;
            const char *k[3] = {"attn_in", "attn_out", "shared"};
            for (int j = 0; j < 3; j++) f[j] = ane::load(dir + "/L" + std::to_string(il) + "_" + k[j] + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
            const double l = ms(t);
            tl += l, mx = std::max(mx, l);
            win.push_back(f);
            if ((int)win.size() > W) {
                t = clk::now();
                for (ane::Fn *g : win.front()) ane::free_fn(g);
                win.pop_front();
                tf += ms(t);
            }
        }
    printf("window %d: load of one layer's 3 models %.1f ms average (max %.1f), free %.1f ms\n", W, tl / 80, mx, tf / (80 - W));
    system("vm_stat | grep 'Pages wired down'");
    return 0;
}
