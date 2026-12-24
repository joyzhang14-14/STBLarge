// Can the ANE models live in a helper process that shares the engine's buffers, and does its exit free their memory?
// The parent makes a shared-memory region (shm_open, unlinked at once; the child inherits the fd), wraps pieces of it as
// Metal buffers (no copy), spawns itself as the child, which loads all 3 x 40 models and runs attn_in calls on request
// over a socket. Prints the child's load time, the round trip per call against the same call in-process (and that the
// outputs are the same bits), and the system's wired memory before, while the child lives and after it exits.
//   test_helper DIR [calls=50]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <spawn.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "ane/ane.h"
using namespace stbl::mac;
using clk = std::chrono::steady_clock;
extern char **environ;
static double s_since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
static double wired_gb() {
    vm_statistics64_data_t v;
    mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &c);
    return v.wire_count * 16384.0 / 1e9;
}
static const int S = 512;
static const size_t kX = S * 5120 * 2, kQA = S * 1280 * 2, kKV = S * 512 * 2, kQ = S * 32768 * 2;
static const size_t oX = 0, oQA = kX, oKV = oQA + kQA, oQ = oKV + kKV, kTotal = oQ + kQ;
struct Bufs { id<MTLBuffer> X, QA, KV, Q; };
static Bufs wrap(id<MTLDevice> dev, uint8_t *p) {
    auto W = [&](size_t o, size_t n) { return [dev newBufferWithBytesNoCopy:p + o length:n options:MTLResourceStorageModeShared deallocator:nil]; };
    return {W(oX, kX), W(oQA, kQA), W(oKV, kKV), W(oQ, kQ)};
}
static bool run_in(ane::Fn *f, const std::vector<int> &ord, Bufs &b, std::string *err) {
    ane::Value x = ane::view(b.X, 0, ane::F16, {S, 5120}), o[3];
    o[ord[0]] = ane::view(b.QA, 0, ane::F16, {S, 1280});
    o[ord[1]] = ane::view(b.KV, 0, ane::F16, {S, 512});
    o[ord[2]] = ane::view(b.Q, 0, ane::F16, {S, 32768});
    return ane::run(f, &x, 1, o, 3, err);
}
static std::vector<int> order(ane::Fn *f) {
    std::vector<int> r(3);
    for (int i = 0; i < 3; i++) {
        const std::string nm = ane::io_name(f, true, i);
        r[nm == "qa" ? 0 : nm == "kv" ? 1 : 2] = i;
    }
    return r;
}
static int child(const std::string &dir, int shm, int sock) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    uint8_t *p = (uint8_t *)mmap(nullptr, kTotal, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
    if (p == MAP_FAILED) return 2;
    Bufs b = wrap(dev, p);
    std::string err;
    std::vector<ane::Fn *> fs;
    auto t = clk::now();
    for (int il = 0; il < 40; il++)
        for (const char *k : {"attn_in", "attn_out", "shared"}) {
            ane::Fn *f = ane::load(dir + "/L" + std::to_string(il) + "_" + k + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
            if (!f) { fprintf(stderr, "child: %s\n", err.c_str()); return 1; }
            fs.push_back(f);
        }
    double tl = s_since(t);
    write(sock, &tl, sizeof tl);
    const std::vector<int> ord = order(fs[0]);
    int il;
    while (read(sock, &il, sizeof il) == sizeof il && il >= 0) {
        int r = run_in(fs[3 * il], ord, b, &err) ? 0 : 1;
        write(sock, &r, sizeof r);
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "child")) return child(argv[2], atoi(argv[3]), atoi(argv[4]));
    const std::string dir = argv[1];
    const int calls = argc > 2 ? atoi(argv[2]) : 50;
    char name[64];
    snprintf(name, sizeof name, "/stbl-ane-%d", getpid());
    int shm = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    shm_unlink(name);
    if (shm < 0 || ftruncate(shm, kTotal)) { perror("shm"); return 1; }
    fcntl(shm, F_SETFD, 0);  // shm_open sets FD_CLOEXEC: the child must inherit it
    uint8_t *p = (uint8_t *)mmap(nullptr, kTotal, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    Bufs b = wrap(dev, p);
    if (!b.X || !b.Q) { fprintf(stderr, "no-copy wrap failed\n"); return 1; }
    uint16_t *x = (uint16_t *)(p + oX);
    srand(1);
    for (size_t i = 0; i < kX / 2; i++) { __fp16 h = (__fp16)((rand() / (float)RAND_MAX) * 2 - 1); memcpy(&x[i], &h, 2); }
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    fcntl(sv[0], F_SETFD, FD_CLOEXEC);  // the child keeps only its end (else it never sees the parent leave)
    const double w0 = wired_gb();
    std::string s_shm = std::to_string(shm), s_sock = std::to_string(sv[1]);
    char *cargv[] = {argv[0], (char *)"child", (char *)dir.c_str(), (char *)s_shm.c_str(), (char *)s_sock.c_str(), nullptr};
    pid_t pid;
    auto t = clk::now();
    if (posix_spawn(&pid, argv[0], nullptr, nullptr, cargv, environ)) { perror("spawn"); return 1; }
    close(sv[1]);
    double tl = 0;
    if (read(sv[0], &tl, sizeof tl) != sizeof tl) { fprintf(stderr, "child died\n"); return 1; }
    printf("child ready in %.2f s (its model loads %.2f s); wired %.1f -> %.1f GB\n", s_since(t), tl, w0, wired_gb());
    double rt = 0;
    for (int i = 0; i < calls; i++) {
        int il = i % 40, r = -1;
        auto t1 = clk::now();
        write(sv[0], &il, sizeof il);
        read(sv[0], &r, sizeof r);
        if (i) rt += s_since(t1);
        if (r) { fprintf(stderr, "call %d failed\n", i); return 1; }
    }
    std::vector<uint8_t> got(p + oQA, p + kTotal);
    int il = 0, r;
    write(sv[0], &il, sizeof il), read(sv[0], &r, sizeof r);
    got.assign(p + oQA, p + kTotal);
    // the same call in this process, on ordinary buffers
    std::string err;
    ane::Fn *f = ane::load(dir + "/L0_attn_in.aimodel", nullptr, ane::NEURAL_ENGINE, &err);
    auto A = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    Bufs m = {A(kX), A(kQA), A(kKV), A(kQ)};
    memcpy(m.X.contents, p + oX, kX);
    run_in(f, order(f), m, &err);
    double lt = 0;
    for (int i = 0; i < calls; i++) { auto t1 = clk::now(); run_in(f, order(f), m, &err); if (i) lt += s_since(t1); }
    bool same = !memcmp(got.data(), m.QA.contents, kQA) && !memcmp(got.data() + kQA, m.KV.contents, kKV) &&
                !memcmp(got.data() + kQA + kKV, m.Q.contents, kQ);
    printf("attn_in per call: helper %.3f ms (round trip), in-process %.3f ms; outputs %s\n", rt / (calls - 1) * 1e3,
           lt / (calls - 1) * 1e3, same ? "the same bits" : "DIFFER");
    il = -1;
    write(sv[0], &il, sizeof il);
    t = clk::now();
    int st;
    waitpid(pid, &st, 0);
    const double te = s_since(t);
    double w1 = wired_gb();
    usleep(500000);
    printf("child exit %.3f s; wired after %.1f GB, 0.5 s later %.1f GB\n", te, w1, wired_gb());
    return 0;
}
