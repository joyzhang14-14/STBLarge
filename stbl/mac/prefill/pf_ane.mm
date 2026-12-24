// The prompt pass's ANE path: model loading, buffers, the worker (pf_ane.h, docs/mac/ane.md).
#include "pf_ane.h"

#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>
#include "ane/ane_proc.h"

extern char **environ;

namespace stbl::mac::prefill {

PfAne::~PfAne() {
    {
        std::lock_guard<std::mutex> l(mu);
        stop = true;
    }
    cv.notify_all();
    if (th.joinable()) th.join();
    for (auto *v : {&in, &out, &sh})
        for (ane::Fn *f : *v) ane::free_fn(f);
    pf_ane_stop(this);
    ch.clear();
    if (shm_base) munmap(shm_base, shm_len);
    if (shm >= 0) close(shm);
}

void PfAne::submit(std::function<void()> f) {
    {
        std::lock_guard<std::mutex> l(mu);
        q.push_back(std::move(f));
    }
    cv.notify_one();
}

void PfAne::drain() {
    std::unique_lock<std::mutex> l(mu);
    done.wait(l, [&] { return q.empty() && !running; });
    err.clear();
    n_in = 0, n_out = 0, n_sh = 0;
}

void PfAne::wait(const std::atomic<int> &c, int v) {
    std::unique_lock<std::mutex> l(mu);
    done.wait(l, [&] { return c.load() >= v || !err.empty(); });
    if (!err.empty()) throw std::runtime_error(err);
}

namespace {
void start_worker(PfAne *pa) {
    pa->th = std::thread([pa] {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(pa->mu);
                pa->cv.wait(l, [&] { return pa->stop || !pa->q.empty(); });
                if (pa->stop) return;
                f = std::move(pa->q.front());
                pa->q.pop_front();
                pa->running = true;
            }
            try {
                f();
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> l(pa->mu);
                if (pa->err.empty()) pa->err = e.what();
            }
            {
                std::lock_guard<std::mutex> l(pa->mu);
                pa->running = false;
            }
            pa->done.notify_all();
        }
    });
}

bool put_all(int fd, const void *p, size_t n) {
    const char *c = (const char *)p;
    while (n) {
        const ssize_t w = write(fd, c, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        c += w, n -= (size_t)w;
    }
    return true;
}
bool get_all(int fd, void *p, size_t n) {
    char *c = (char *)p;
    while (n) {
        const ssize_t r = read(fd, c, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        c += r, n -= (size_t)r;
    }
    return true;
}
std::string helper_path() {
    if (const char *e = getenv("STBL_MAC_ANE_HELPER_BIN"); e && *e) return e;
    Dl_info di;
    if (dladdr((void *)&helper_path, &di) && di.dli_fname) {
        std::string p = di.dli_fname;
        return p.substr(0, p.find_last_of('/') + 1) + "stbl_ane_helper";
    }
    return "stbl_ane_helper";
}
}  // namespace

PfAne *pf_ane_open_helper(const std::string &dir, int layers, int rows, int max_rows, id<MTLDevice> dev, std::string &err) {
    auto a = std::make_unique<PfAne>();
    a->S = rows, a->layers = layers, a->helper = true, a->dir = dir;
    a->max_chunks = (max_rows + rows - 1) / rows;
    for (int il = 0; il < layers; il++)
        for (const char *k : {"attn_in", "attn_out", "shared"})
            if (access((dir + "/L" + std::to_string(il) + "_" + k + ".aimodel").c_str(), R_OK) != 0) {
                err = "ane: " + dir + "/L" + std::to_string(il) + "_" + k + ".aimodel missing";
                return nullptr;
            }
    if (access(helper_path().c_str(), X_OK) != 0) {
        err = "ane: no helper at " + helper_path() + " (make -C stbl/mac; STBL_MAC_ANE_HELPER=0: the models in this process)";
        return nullptr;
    }
    const ane::proc::Layout L = ane::proc::layout(rows);
    char name[64];
    snprintf(name, sizeof name, "/stbl-ane-%d-%p", (int)getpid(), (void *)a.get());
    name[31] = 0;  // shm names: 31 characters at most
    a->shm = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (a->shm >= 0) shm_unlink(name);  // the descriptor stays; the helper inherits it
    a->shm_len = L.bytes * (size_t)a->max_chunks;
    if (a->shm < 0 || ftruncate(a->shm, (off_t)a->shm_len) != 0) {
        err = std::string("ane: shared region: ") + strerror(errno);
        return nullptr;
    }
    a->shm_base = mmap(nullptr, a->shm_len, PROT_READ | PROT_WRITE, MAP_SHARED, a->shm, 0);
    if (a->shm_base == MAP_FAILED) {
        a->shm_base = nullptr;
        err = std::string("ane: mmap of the shared region: ") + strerror(errno);
        return nullptr;
    }
    for (int c = 0; c < a->max_chunks; c++) {
        uint8_t *b = (uint8_t *)a->shm_base + (size_t)c * L.bytes;
        auto W = [&](size_t o, size_t n) {
            return [dev newBufferWithBytesNoCopy:b + o length:n options:MTLResourceStorageModeShared deallocator:nil];
        };
        PfAne::Chunk k;
        k.XH = W(L.XH, L.nXH), k.QA = W(L.QA, L.nQA), k.KV = W(L.KV, L.nKV), k.Q = W(L.Q, L.nQ);
        k.OH = W(L.OH, L.nOH), k.YH = W(L.YH, L.nYH), k.FH = W(L.FH, L.nFH), k.SH = W(L.SH, L.nSH);
        if (!k.XH || !k.SH) {
            err = "ane: no-copy Metal buffers on the shared region failed";
            return nullptr;
        }
        a->ch.push_back(k);
    }
    a->rows_cap = a->max_chunks * rows;
    start_worker(a.get());
    return a.release();
}

bool pf_ane_start(PfAne *a, std::string &err) {
    if (!a->helper || a->pid > 0) return true;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        err = std::string("ane: socketpair: ") + strerror(errno);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::string bin = helper_path();
    const std::string sl = std::to_string(a->layers), sr = std::to_string(a->S), sc = std::to_string(a->max_chunks),
                      sf = std::to_string(a->shm), ss = std::to_string(sv[1]);
    char *argv[] = {(char *)bin.c_str(), (char *)a->dir.c_str(), (char *)sl.c_str(), (char *)sr.c_str(), (char *)sc.c_str(),
                    (char *)sf.c_str(), (char *)ss.c_str(), nullptr};
    posix_spawnattr_t at;
    posix_spawn_file_actions_t fa;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_CLOEXEC_DEFAULT);  // only the two descriptors below go to the helper
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addinherit_np(&fa, a->shm);
    posix_spawn_file_actions_addinherit_np(&fa, sv[1]);
    posix_spawn_file_actions_addinherit_np(&fa, 2);  // its stderr: the engine's
    pid_t pid = -1;
    const int r = posix_spawn(&pid, bin.c_str(), &fa, &at, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    close(sv[1]);
    if (r != 0) {
        close(sv[0]);
        err = "ane: starting " + bin + ": " + strerror(r);
        return false;
    }
    a->pid = pid, a->sock = sv[0];
    ane::proc::Rep rep{};
    if (!get_all(a->sock, &rep, sizeof rep) || rep.status != 0) {
        err = rep.status ? std::string(rep.err) : "ane: the helper ended before it was ready";
        pf_ane_stop(a);
        return false;
    }
    a->load_s = rep.secs;
    fprintf(stderr, "stbl: ane: helper %d ready in %.2f s (models %.2f s)\n", (int)pid,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rep.secs);
    return true;
}

void pf_ane_stop(PfAne *a) {
    if (!a || a->pid <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    ane::proc::Req q{ane::proc::QUIT, 0, 0, 0};
    put_all(a->sock, &q, sizeof q);
    close(a->sock);  // EOF ends it too
    a->sock = -1;
    int st = 0;
    for (int i = 0; i < 1000; i++) {  // up to 10 s, then SIGKILL
        const pid_t w = waitpid(a->pid, &st, WNOHANG);
        if (w == a->pid || (w < 0 && errno != EINTR)) break;
        if (i == 999) kill(a->pid, SIGKILL), waitpid(a->pid, &st, 0);
        usleep(10000);
    }
    if (getenv("STBL_MAC_PREFILL_VERBOSE"))
        fprintf(stderr, "stbl: ane: helper %d ended in %.3f s\n", a->pid,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    a->pid = -1;
}

PfAne *pf_ane_open(const std::string &dir, int layers, int rows, bool wob_gpu, std::string &err) {
    auto a = std::make_unique<PfAne>();
    a->S = rows, a->layers = layers, a->wob_gpu = wob_gpu;
    const auto t0 = std::chrono::steady_clock::now();
    for (int il = 0; il < layers; il++) {
        for (int k = 0; k < 3; k++) {
            static const char *kind[3] = {"attn_in", "attn_out", "shared"};
            const std::string path = dir + "/L" + std::to_string(il) + "_" + (k == 1 && wob_gpu ? "attn_oa" : kind[k]) + ".aimodel";
            ane::Fn *f = ane::load(path, nullptr, ane::NEURAL_ENGINE, &err);
            if (!f) return nullptr;
            (k == 0 ? a->in : k == 1 ? a->out : a->sh).push_back(f);
        }
    }
    // attn_in's output order
    a->in_order.assign(3, -1);
    for (int i = 0; i < 3; i++) {
        const std::string nm = ane::io_name(a->in[0], true, i);
        const int which = nm == "qa" ? 0 : nm == "kv" ? 1 : nm == "q" ? 2 : -1;
        if (which < 0) {
            err = "ane: attn_in output " + nm + " unknown";
            return nullptr;
        }
        a->in_order[which] = i;
    }
    fprintf(stderr, "stbl: ane: %d layers' models from %s in %.1f s (%d rows a call)\n", layers, dir.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rows);
    start_worker(a.get());
    return a.release();
}

void pf_ane_bufs(PfAne *a, id<MTLDevice> dev, int P) {
    if (a->helper) {
        if (P > a->rows_cap) throw std::runtime_error("ane: a pass of " + std::to_string(P) + " rows, the shared region holds " + std::to_string(a->rows_cap));
        return;
    }
    const int nc = (P + a->S - 1) / a->S;
    const size_t S = a->S;
    auto A = [&](size_t n) { return [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared]; };
    while ((int)a->ch.size() < nc) {
        PfAne::Chunk c;
        c.XH = A(S * 5120), c.QA = A(S * 1280), c.KV = A(S * 512), c.Q = A(S * 32768);
        c.OH = A(S * 32768), c.YH = A(S * 5120), c.FH = A(S * 5120), c.SH = A(S * 5120);
        if (a->wob_gpu) c.LOW = A(S * 8192);
        a->ch.push_back(c);
    }
    a->rows_cap = (int)(a->ch.size() * S);
    if (a->wob_gpu && (!a->LOWB || a->LOWB.length < (size_t)a->rows_cap * 8192 * 2)) a->LOWB = A((size_t)a->rows_cap * 8192);
}

namespace {
void run1(PfAne *a, int kind, ane::Fn *f, const ane::Value *in, int ni, const ane::Value *out, int no) {
    std::string e;
    const auto t = std::chrono::steady_clock::now();
    if (!ane::run(f, in, ni, out, no, &e)) throw std::runtime_error(e);
    const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    a->t_busy += d, a->busy[kind] += d;
}

void rpc(PfAne *a, int kind, int il, int c) {
    if (a->pid <= 0 || a->sock < 0) throw std::runtime_error("ane: the helper is not running");
    const ane::proc::Req q{kind, il, c, 0};
    ane::proc::Rep r{};
    if (!put_all(a->sock, &q, sizeof q) || !get_all(a->sock, &r, sizeof r))
        throw std::runtime_error("ane: the helper process ended (" + std::to_string(a->pid) + ")");
    if (r.status) throw std::runtime_error(std::string("ane: run: ") + r.err);
    a->t_busy += r.secs, a->busy[kind] += r.secs;
}
}  // namespace

void pf_ane_attn_in(PfAne *a, int il, int c) {
    if (a->helper) return rpc(a, ane::proc::ATTN_IN, il, c);
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.XH, 0, ane::F16, {S, 5120});
    ane::Value o[3];
    o[a->in_order[0]] = ane::view(k.QA, 0, ane::F16, {S, 1280});
    o[a->in_order[1]] = ane::view(k.KV, 0, ane::F16, {S, 512});
    o[a->in_order[2]] = ane::view(k.Q, 0, ane::F16, {S, 32768});
    run1(a, 0, a->in[il], &x, 1, o, 3);
}

void pf_ane_attn_out(PfAne *a, int il, int c) {
    if (a->helper) return rpc(a, ane::proc::ATTN_OUT, il, c);
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.OH, 0, ane::F16, {S, 32768});
    const ane::Value y = a->wob_gpu ? ane::view(k.LOW, 0, ane::F16, {S, 8192}) : ane::view(k.YH, 0, ane::F16, {S, 5120});
    run1(a, 1, a->out[il], &x, 1, &y, 1);
}

void pf_ane_shared(PfAne *a, int il, int c) {
    if (a->helper) return rpc(a, ane::proc::SHARED, il, c);
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.FH, 0, ane::F16, {S, 5120});
    const ane::Value y = ane::view(k.SH, 0, ane::F16, {S, 5120});
    run1(a, 2, a->sh[il], &x, 1, &y, 1);
}

}  // namespace stbl::mac::prefill
