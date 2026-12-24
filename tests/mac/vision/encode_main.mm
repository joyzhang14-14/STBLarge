// The vision tower alone (no engine): vision_encode CKPT patches.f32 n_h n_w types.i32 out.bf16 [reps]
// Loads stbl/mac/vision on the checkpoint, encodes one image (vision_pre.py's patches and token types) reps times, writes
// the span [n_span][dim] BF16 and prints the encode times. check_tower.py drives it and compares with a NumPy reference.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/mac_ctx.h"
#include "core/safetensors.h"
#include "engine/config.h"
#include "prefill/pf_ctx.h"
#include "vision/vision.h"

using namespace stbl::mac;

template <class T>
std::vector<T> slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<T> v(n / sizeof(T));
    if (fread(v.data(), 1, n, f) != (size_t)n) { perror(path); exit(2); }
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s CKPT patches.f32 n_h n_w types.i32 out.bf16 [reps]\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        std::string e;
        ModelCfg cfg;
        if (!read_config(argv[1], cfg, e)) { fprintf(stderr, "%s\n", e.c_str()); return 1; }
        Ctx *c = ctx_create();
        st::Model k;
        if (!k.open(argv[1], &e)) { fprintf(stderr, "%s\n", e.c_str()); return 1; }
        prefill::PfCtx pk;
        if (!prefill::pf_ctx_init_with(pk, c->dev, c->queue, &e)) { fprintf(stderr, "%s\n", e.c_str()); return 1; }
        vision::Vision *v = vision::open(c, &k, cfg, &pk, e);
        if (!v) { fprintf(stderr, "%s\n", e.c_str()); return 1; }
        const std::vector<float> pt = slurp<float>(argv[2]);
        const std::vector<int> ty = slurp<int>(argv[5]);
        const int nh = atoi(argv[3]), nw = atoi(argv[4]), reps = argc > 7 ? atoi(argv[7]) : 1;
        std::vector<uint16_t> out((size_t)ty.size() * cfg.dim);
        for (int r = 0; r < reps; r++) {
            const auto t0 = std::chrono::steady_clock::now();
            vision::encode(v, pt.data(), nh, nw, ty.data(), (int)ty.size(), out.data());
            printf("encode %d x %d patches, %zu tokens: %.3f s\n", nh, nw, ty.size(),
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        FILE *f = fopen(argv[6], "wb");
        fwrite(out.data(), 2, out.size(), f);
        fclose(f);
        printf("weights %.1f MiB, workspace bound %.1f MiB\n", vision::resident_bytes(v) / 1048576.0, vision::workspace_bytes(cfg) / 1048576.0);
        vision::close(v);
    }
    return 0;
}
