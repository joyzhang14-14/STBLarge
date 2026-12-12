// Optional libraries. The engine links nothing but the CUDA driver; what only some modes need is found at build time by its
// header and opened at run time when the mode is first used, so a machine without it builds, loads and runs as before.
// model.cu includes this among the system headers; core/optlib.cu (file scope) has the loader and the forwarding functions.
//
// Here: cuBLAS, for STBL_PF_FAST (core/pf_fast.cu). STBL_HAVE_CUBLAS is set when <cublas_v2.h> was found (-DSTBL_NO_CUBLAS:
// treat it as absent). The library defines the functions it uses itself, hidden (not exported), as forwarders into
// libcublas once that is open.
#include <dlfcn.h>
#if !defined(STBL_NO_CUBLAS) && defined(__has_include)
#if __has_include(<cublas_v2.h>)
#define STBL_HAVE_CUBLAS 1
#include <cublas_v2.h>
#endif
#endif
