// stbl/mac/ane: the C++ side of the Core AI bridge (ane.h): dlopen of libstbl_ane.dylib, next to libstbl.dylib or at
// STBL_MAC_ANE_LIB.
#include "ane.h"

#include <dlfcn.h>
#include <mutex>

namespace stbl::mac::ane {

namespace {
using load_t = void *(*)(const char *, const char *, int32_t, char *, int32_t);
using free_t = void (*)(void *);
using run_t = int32_t (*)(void *, const void *, int32_t, const void *, int32_t, char *, int32_t);
using name_t = int32_t (*)(void *, int32_t, int32_t, char *, int32_t);
struct Api {
    load_t load = nullptr;
    free_t free = nullptr;
    run_t run = nullptr;
    name_t name = nullptr;
    std::string err;
};
Api &api() {
    static Api a;
    static std::once_flag once;
    std::call_once(once, [] {
        std::string path;
        if (const char *e = getenv("STBL_MAC_ANE_LIB"); e && *e) path = e;
        else {
            Dl_info di;
            if (dladdr((void *)&api, &di) && di.dli_fname) {
                path = di.dli_fname;
                path = path.substr(0, path.find_last_of('/') + 1) + "libstbl_ane.dylib";
            } else path = "libstbl_ane.dylib";
        }
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            a.err = std::string("ane: dlopen ") + path + ": " + dlerror();
            return;
        }
        a.load = (load_t)dlsym(h, "stbl_ane_load");
        a.free = (free_t)dlsym(h, "stbl_ane_free");
        a.run = (run_t)dlsym(h, "stbl_ane_run");
        a.name = (name_t)dlsym(h, "stbl_ane_io_name");
        if (!a.load || !a.free || !a.run || !a.name) a.err = "ane: " + path + " lacks the bridge's symbols";
    });
    return a;
}
}  // namespace

bool available(std::string *err) {
    Api &a = api();
    if (!a.err.empty() && err) *err = a.err;
    return a.err.empty();
}

Fn *load(const std::string &path, const char *fn_name, Unit unit, std::string *err) {
    if (!available(err)) return nullptr;
    char e[2048] = {0};
    void *h = api().load(path.c_str(), fn_name, (int32_t)unit, e, sizeof e);
    if (!h && err) *err = std::string("ane: load ") + path + ": " + e;
    return (Fn *)h;
}

void free_fn(Fn *f) {
    if (f && available(nullptr)) api().free(f);
}

bool run(Fn *f, const Value *in, int n_in, const Value *out, int n_out, std::string *err) {
    char e[2048] = {0};
    const int32_t r = api().run(f, in, n_in, out, n_out, e, sizeof e);
    if (r && err) *err = std::string("ane: run: ") + e;
    return r == 0;
}

std::string io_name(Fn *f, bool output, int i) {
    char b[256] = {0};
    return api().name(f, output ? 1 : 0, i, b, sizeof b) ? std::string(b) : std::string();
}

}  // namespace stbl::mac::ane
