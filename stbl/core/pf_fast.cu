// STBL_PF_FAST, the layer-wise prefill's dense linears through cuBLAS GEMMs on the tensor
// cores. NOT bit for bit the decode path: the terms of each sum are the same values, added in another order.
// prefill.cuh includes it before core/prefill.cu, inside the anonymous namespace.
//
// STBL_PF_FAST=1: the FP8 linears (e4m3 weights with a power-of-two scale per 32 x 32 block; their inputs are FP8-quantized
// by the model's own rule before the product). Both operands are exact in BF16, so the GEMM (BF16 in, FP32 accumulation and
// output) multiplies the same numbers as the exact kernels and differs only in the order of the additions.
// STBL_PF_FAST=2: also the BF16 / F32 linears, as an FP32 GEMM on the weights widened to F32 (exact) and the F32 inputs.
// A layer's converted weights live in an arena (STBL_PF_FAST_GIB, default 2) that is emptied at each layer; a linear that
// does not fit, or a pass of fewer than 32 positions, takes the exact kernels.

#ifdef STBL_HAVE_CUBLAS
struct PfFast {
    int mode = -1;
    cublasHandle_t h = nullptr;
    uint8_t *arena = nullptr;
    size_t cap = 0, used = 0;
    uint16_t *x16 = nullptr;
    size_t x16_cap = 0;
    std::unordered_map<const void *, void *> w;
    uint64_t fast = 0, exact = 0;
};
PfFast g_pff;

__global__ void k_pff_fp8_bf16(__nv_bfloat16 *d, const uint8_t *w, const uint8_t *s, int rows, int k) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const int r = (int)(i / k), c = (int)(i % k);
    const uint8_t x = w[i];
    const int ex = (x >> 3) & 15, man = x & 7;
    float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
    v = ldexpf(x & 0x80 ? -v : v, (int)s[(size_t)(r / 32) * (k / 32) + c / 32] - 127);
    d[i] = __float2bfloat16_rn(v);  // exact: every e4m3 * 2^s is a BF16 value
}
__global__ void k_pff_f32_bf16(__nv_bfloat16 *d, const float *x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2bfloat16_rn(x[i]);
}
__global__ void k_pff_bf16_f32(float *d, const __nv_bfloat16 *w, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __bfloat162float(w[i]);
}
__global__ void k_pff_round(float *y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
}

// A mode other than 0, 1, 2 is refused (STBL_PF_FAST, stbl_prefill_fast, a split prefill's peer).
void pff_valid(int mode) {
    if (mode < 0 || mode > 2)
        throw std::runtime_error("STBL_PF_FAST=" + std::to_string(mode) + ": not a mode (0 exact, 1 the FP8 linears, 2 every dense linear)");
}

// mode: 0 the exact kernels, 1 / 2 as above; sets up cuBLAS and the arena the first time a fast mode is asked for. A fast mode
// that cannot start stops with the reason (the mode stays as it was): it does not fall back to the exact kernels.
void pff_set(int mode) {
    pff_valid(mode);
    if (mode && !g_pff.h) {
        const char *g = getenv("STBL_PF_FAST_GIB");
        const size_t cap = (size_t)((g && g[0] ? atof(g) : 2.0) * (1 << 30));
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS did not start");
        if (cudaMalloc(&g_pff.arena, cap) != cudaSuccess) {
            cudaGetLastError();
            char why[160];
            snprintf(why, sizeof why, "STBL_PF_FAST: no device memory for its %.1f GiB arena (STBL_PF_FAST_GIB)", cap / (double)(1 << 30));
            throw std::runtime_error(why);
        }
        g_pff.h = h, g_pff.cap = cap;
        fprintf(stderr, "stbl: STBL_PF_FAST=%d: the prefill's dense linears through tensor-core GEMMs (not bit for bit the decode "
                "path; arena %.1f GiB)\n", mode, g_pff.cap / (double)(1 << 30));
    }
    g_pff.mode = mode;
}

// What a fast mode asked for at the load (STBL_PF_FAST=1|2) holds besides the expert cache: the arena (STBL_PF_FAST_GIB) and
// 1.75 GiB more for cuBLAS and the input buffer (on a 128 GB DGX Spark with DeepSeek-V4.1-Flash, without it the fast prefill
// took 2.3 GiB of free memory and 0.9 to 1.3 GiB of the engine was swapped out). The load keeps it out of the cache; 0 otherwise.
double pff_load_reserve_gib() {
    const char *e = getenv("STBL_PF_FAST");
    const int mode = e && e[0] ? atoi(e) : 0;
    if (mode != 1 && mode != 2) return 0;
    const char *g = getenv("STBL_PF_FAST_GIB");
    return (g && g[0] ? atof(g) : 2.0) + 1.75;
}

int pff_mode() {
    if (g_pff.mode < 0) {
        const char *e = getenv("STBL_PF_FAST");
        pff_set(e && e[0] ? atoi(e) : 0);
    }
    return g_pff.mode;
}

// A layer begins: its predecessor's converted weights go (once the kernels that read them have run).
void pff_layer(stbl_model *m) {
    if (!pff_mode() || !g_pff.used) return;
    CK(cudaStreamSynchronize(m->st));
    g_pff.used = 0, g_pff.w.clear();
}

void *pff_take(size_t bytes) {
    bytes = (bytes + 255) & ~(size_t)255;
    if (g_pff.used + bytes > g_pff.cap) return nullptr;
    void *p = g_pff.arena + g_pff.used;
    g_pff.used += bytes;
    return p;
}

// y [n][rows] = w [rows][k] x [n][k] (x: FP8-quantized when the linear is FP8); true when it took it.
bool pff_linear(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out) {
    const int mode = pff_mode();
    if (!mode || n < 32) return false;
    const bool fp8 = l.type == DT_F8_E4M3;
    if (!fp8 && mode < 2) return false;
    if (fp8 && (l.rows % 32 || l.k % 32)) return false;
    const size_t wn = (size_t)l.rows * l.k;
    cudaStream_t st = m->st;
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    cublasStatus_t rc;
    if (fp8) {
        void *&w16 = g_pff.w[l.w];
        if (!w16) {
            if (!(w16 = pff_take(wn * 2))) {
                g_pff.w.erase(l.w), g_pff.exact++;
                return false;
            }
            k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)l.w, (const uint8_t *)l.s, l.rows, l.k);
        }
        const size_t xn = (size_t)n * l.k;
        if (xn > g_pff.x16_cap) {
            CK(cudaStreamSynchronize(st));
            if (g_pff.x16) CK(cudaFree(g_pff.x16));
            g_pff.x16_cap = xn * 2;
            CK(cudaMalloc(&g_pff.x16, g_pff.x16_cap * 2));
        }
        k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w16, CUDA_R_16BF, l.k, g_pff.x16, CUDA_R_16BF, l.k, &zero, y,
                          CUDA_R_32F, l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        const void *w32 = l.w;
        if (l.type == DT_BF16) {
            void *&c = g_pff.w[l.w];
            if (!c) {
                if (!(c = pff_take(wn * 4))) {
                    g_pff.w.erase(l.w), g_pff.exact++;
                    return false;
                }
                k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((float *)c, (const __nv_bfloat16 *)l.w, wn);
            }
            w32 = c;
        } else if (l.type != DT_F32) {
            return false;
        }
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w32, CUDA_R_32F, l.k, x, CUDA_R_32F, l.k, &zero, y, CUDA_R_32F,
                          l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * l.rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * l.rows);
    g_pff.fast++;
    return true;
}

// A grouped FP8 linear (stbl_pf_strided with group_rows: DeepSeek's wo_a): rows in groups of group_rows, group g reading
// k inputs at x + g * k of each position's ldx; y [n][rows] at ldy. One GEMM a group. True when it took it.
bool pff_grouped_fp8(stbl_model *m, float *y, const void *w, const void *s, const float *x, int ldx, int ldy, int rows, int k, int n,
                     bool round_out, int group_rows) {
    if (!pff_mode() || n < 32 || group_rows <= 0 || rows % group_rows || rows % 32 || k % 32 || ldy != rows) return false;
    const int G = rows / group_rows;
    if (ldx != G * k) return false;
    const size_t wn = (size_t)rows * k, xn = (size_t)n * ldx;
    cudaStream_t st = m->st;
    void *&w16 = g_pff.w[w];
    if (!w16) {
        if (!(w16 = pff_take(wn * 2))) {
            g_pff.w.erase(w), g_pff.exact++;
            return false;
        }
        k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)w, (const uint8_t *)s, rows, k);
    }
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK(cudaFree(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK(cudaMalloc(&g_pff.x16, g_pff.x16_cap * 2));
    }
    k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    for (int g = 0; g < G; g++) {
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, group_rows, n, k, &one, (const __nv_bfloat16 *)w16 + (size_t)g * group_rows * k,
                                               CUDA_R_16BF, k, g_pff.x16 + (size_t)g * k, CUDA_R_16BF, ldx, &zero, y + (size_t)g * group_rows, CUDA_R_32F, ldy,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    }
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * rows);
    g_pff.fast++;
    return true;
}

// STBL_PF_FAST_CHECK=N: the first N linears also run the fast path into scratch after the exact one, and a line gives the
// largest difference between the two outputs against the largest output (the exact outputs are the ones used).
void pff_check(stbl_model *m, const Linear &l, const float *y, const float *x, int n, bool round_out) {
    static int left = [] { const char *e = getenv("STBL_PF_FAST_CHECK"); return e && e[0] ? atoi(e) : 0; }();
    if (left <= 0 || n < 32) return;
    const int keep = g_pff.mode;
    if (g_pff.mode < 0) pff_mode();
    if (!g_pff.h) {
        g_pff.cap = (size_t)2 << 30;
        if (cublasCreate(&g_pff.h) != CUBLAS_STATUS_SUCCESS || cudaMalloc(&g_pff.arena, g_pff.cap) != cudaSuccess) return;
    }
    g_pff.mode = 2;
    float *t;
    CK(cudaMalloc(&t, (size_t)n * l.rows * 4));
    const bool ok = pff_linear(m, l, t, x, n, round_out);
    g_pff.mode = keep < 0 ? 0 : keep;
    if (ok) {
        std::vector<float> a((size_t)n * l.rows), b(a.size());
        CK(cudaMemcpyAsync(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(b.data(), t, b.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        double md = 0, mx = 0, sd = 0, sa = 0;
        size_t nd = 0;
        for (size_t i = 0; i < a.size(); i++) {
            const double d = fabs((double)a[i] - b[i]);
            md = std::max(md, d), mx = std::max(mx, fabs((double)a[i])), sd += d, sa += fabs((double)a[i]), nd += d != 0;
        }
        fprintf(stderr, "stbl: STBL_PF_FAST_CHECK: %s %d x %d, %d positions%s: largest output %.4g, largest difference %.3g, mean difference / mean "
                "output %.3g, %.1f%% of outputs differ\n", l.type == DT_F8_E4M3 ? "FP8" : l.type == DT_BF16 ? "BF16" : "F32", l.rows, l.k, n,
                round_out ? " (rounded to BF16)" : "", mx, md, sa > 0 ? sd / sa : 0.0, 100.0 * nd / a.size());
        left--;
    } else {
        CK(cudaStreamSynchronize(m->st));
    }
    CK(cudaFree(t));
}
#else  // built without the headers: the mode is refused, everything else runs as before
double pff_load_reserve_gib() { return 0; }  // (a fast mode fails the prefill here)
void pff_valid(int mode) {
    if (mode < 0 || mode > 2)
        throw std::runtime_error("STBL_PF_FAST=" + std::to_string(mode) + ": not a mode (0 exact, 1 the FP8 linears, 2 every dense linear)");
}
void pff_set(int mode) {
    pff_valid(mode);
    if (mode > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
}
int pff_mode() {
    static const int env = [] { const char *e = getenv("STBL_PF_FAST"); return e && e[0] ? atoi(e) : 0; }();
    pff_valid(env);
    if (env > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
    return 0;
}
void pff_layer(stbl_model *) { pff_mode(); }  // (each layer of a pass comes here: a fast mode asked of this build fails the prefill, it is not ignored)
void *pff_take(size_t) { return nullptr; }
bool pff_linear(stbl_model *, const Linear &, float *, const float *, int, bool) { return false; }
bool pff_grouped_fp8(stbl_model *, float *, const void *, const void *, const float *, int, int, int, int, int, bool, int) { return false; }
void pff_check(stbl_model *, const Linear &, const float *, const float *, int, bool) {}
#endif
