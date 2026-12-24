// The head screen on real decode states: greedy decoding of a few chat prompts through the library (stbl.h), the
// screen's candidate counts logged by block::screened_ok (STBL_MAC_SCREEN_LOG=1, on stderr), the tokens and the time per
// step printed. Run it twice, STBL_HEAD_SCREEN=1 and =0, to compare tokens and step times (stats: screen_stats.py).
// Usage: screen_real <model dir> [steps = 48]. Token ids from tokenizer.json (no tokenizer library needed).
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <vector>

#include "stbl.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : nullptr;
    const int steps = argc > 2 ? atoi(argv[2]) : 48;
    if (!dir) return fprintf(stderr, "usage: screen_real <model dir> [steps]\n"), 2;
    // <bos><User> ... <Assistant></think>
    const std::vector<std::vector<int>> prompts = {
        {0, 128803, 19923, 14, 995, 477, 440, 33, 128804, 128822},                         // Hello, who are you?
        {0, 128803, 3085, 344, 270, 6102, 294, 8760, 33, 128804, 128822},                  // What is the capital of France?
        {0, 128803, 21750, 260, 3107, 17261, 943, 270, 8343, 16, 128804, 128822},          // Write a short poem about the sea.
        {0, 128803, 65106, 1192, 9641, 66700, 1179, 295, 4654, 3999, 16, 128804, 128822},  // Explain how rainbows form in simple terms.
    };
    char err[512];
    stbl_model *m = stbl_open(dir, 4096, 0, err, sizeof err);
    if (!m) return fprintf(stderr, "open: %s\n", err), 1;
    printf("head screen mode %d\n", stbl_head_screen_mode(m));
    double total_ms = 0;
    int total_steps = 0;
    for (size_t pi = 0; pi < prompts.size(); pi++) {
        stbl_reset(m);
        int tok = stbl_prefill(m, prompts[pi].data(), (int)prompts[pi].size(), nullptr);
        printf("prompt %zu tokens:", pi);
        fprintf(stderr, "prompt %zu\n", pi);
        for (int s = 0; s < steps && tok >= 0; s++) {
            printf(" %d", tok);
            if (tok == 1) break;  // eos
            const auto t0 = std::chrono::steady_clock::now();
            tok = stbl_step(m, tok, nullptr);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (s >= 2) total_ms += ms, total_steps++;  // the first steps of a prompt warm caches
        }
        printf("\n");
        if (tok < 0) return fprintf(stderr, "step failed: %s\n", stbl_error(m)), 1;
    }
    printf("mean step %.2f ms over %d steps\n", total_ms / total_steps, total_steps);
    stbl_close(m);
    return 0;
}
