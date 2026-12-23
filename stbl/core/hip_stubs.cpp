// HIP stubs (GPU_BACKEND=hip only; linked by the Makefile in place of the excluded PTX tensor units).
// Every entry point the excluded units define lands here with the semantics its callers already
// documented: mode probes return the off value, work entries throw naming the missing instruction,
// and pure helpers (buffer sizes, log strings, no-image vision answers) keep their exact behavior.
// Nothing here computes a model result. The CUDA build never compiles this file.
#include "kernels.h"
#include "core/gdec_gt.h"  // kc14_make_tables below: gdec_build_gt is host-only and portable
#include "ops/common.cuh"  // k_pf_strided below: warp_sum/e8m0/to_f32/bf16r/GRID
#include "core/kc10_api.h"
#include "core/p7c_api.h"
#include "models/glm5_next/vision.h"
#include "models/hy_v4_flash/kernels.h"
#include "models/deepseek_v41/vision_cuda.h"
#include "models/deepseek_v41/vision_attn.h"
#include "models/inkling2/kernels.h"
#include "models/inkling2/vision.h"
#include "models/mistral_large5/kernels.h"
#include "models/mistral_large5/vision.h"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_bf16.h"
#include "models/qwen4_exp/vision.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
void stbl_qv_err_write(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) std::snprintf(err, errlen, "%s", msg);
}
}  // namespace


extern "C" void stbl_pf_tree(const void *mats, int nmats, int max_cols, int fmt, int tr, int rows, int k, int ldx, int ldy, int round_out, int out_bf16, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_tree is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

// PfMat replicated from ops/prefill_tree.cu:14 (six pointers + int): pf_alloc sizes records with this
// count at load even when the tree itself never runs, so it must return the size, not throw.
struct PfMatHip {
    const uint8_t *w, *s;
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};
static_assert(sizeof(PfMatHip) == 56, "PfMat layout drifted from ops/prefill_tree.cu (stbl_pf_mat_bytes)");
extern "C" int stbl_pf_mat_bytes(void) { return (int)sizeof(PfMatHip); }

// k_pf_strided copied from ops/prefill_tree.cu (plain scalar kernel, no PTX): kept callers
// (head_rows unaligned decode, prefill_ops, router gates) need the working kernel on HIP, and it is
// bit-identical to the CUDA one because the code is the same.
// Lane-strided GEMM, the arithmetic of k_gemv_bf16 / k_gemv_f32 / k_gemv_wide_n / k_gemv_fp8w_n / k_hc_dot per column:
// lane l's FMA chain over the values l, l + 32, ... in order, then the warp's xor-butterfly. A warp computes 8 rows x 8
// columns, its lanes the 32 chains of each; the block's 8 warps take 8 row groups of the same 8 columns. Weights: W =
// float, __nv_bfloat16, or uint8_t (e4m3 with an e8m0 scale per 32 x 32 tile, value e4m3 * 2^s, the BF16 copy's value).
// Column c reads x + c * ldx (+ (r / group_rows) * k for row r when group_rows > 0) and writes y + c * ldy + r.
template <typename W, int NC>  // NC columns per warp
__global__ void __launch_bounds__(256) k_pf_strided(float *y, const W *w, const uint8_t *scale, const float *x, int ldx,
                                                    int ldy, int rows, int k, int n, int round_out, int group_rows) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx + (group_rows > 0 ? (size_t)(r0 / group_rows) * k : 0);
    const W *wr[8];
#pragma unroll
    for (int r = 0; r < 8; r++) wr[r] = w + (size_t)min(r0 + r, rows - 1) * k;
    // FP8: the 8 rows share one 32 x 32 scale tile (rows % 8 == 0 within a tile), one scale per 32 values
    const uint8_t *sr = sizeof(W) == 1 ? scale + (size_t)(min(r0, rows - 1) / 32) * (k / 32) : nullptr;
    for (int i = lane; i < k; i += 32) {
        float wv[8], xv[NC];
        float s = 1.f;
        if constexpr (sizeof(W) == 1) s = e8m0(sr[i / 32]);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if constexpr (sizeof(W) == 1) wv[r] = e4m3_value(wr[r][i]) * s;
            else wv[r] = to_f32(wr[r][i]);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) xv[c] = xc[c][i];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = round_out ? bf16r(a) : a;
        }
}

extern "C" void stbl_pf_strided(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                     int n, int round_out, int group_rows, cudaStream_t st) {
    const int sx = stbl_pf_strided_x(y, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    if (sx == 2) return;
    static const int snc = [] {
        const char *e = getenv("STBL_PF_SNC");
        return e && e[0] ? atoi(e) : 0;
    }();
    const int nc = snc == 8 || snc == 16 ? snc : wtype == 2 ? 8 : 16;
    // No L1 carveout here: the CUDA entry sets it for k_pf_tree2's shared use; HIP has no equivalent and
    // this kernel takes no dynamic shared memory.
#define PFS(W, NC) k_pf_strided<W, NC><<<dim3(GRID(n, NC), GRID(rows, 64)), 256, 0, st>>>(y, (const W *)w, (const uint8_t *)scale, x, ldx, ldy, rows, k, n, round_out, group_rows)
    if (nc == 8) {
        if (wtype == 0) PFS(float, 8);
        else if (wtype == 1) PFS(__nv_bfloat16, 8);
        else PFS(uint8_t, 8);
    } else {
        if (wtype == 0) PFS(float, 16);
        else if (wtype == 1) PFS(__nv_bfloat16, 16);
        else PFS(uint8_t, 16);
    }
#undef PFS
    if (sx == 3) stbl_pf_strided_x_check(y, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
}

extern "C" void stbl_act_quant_b128(float *dst, size_t ds, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_act_quant_b128 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_gemv_fp8b_n(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n, int dot, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_gemv_fp8b_n is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_gemv_fp8b_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out, int dot, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_gemv_fp8b_cols is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_mma_blocksum(float *mma, float *tree, const void *a, const void *b, int tiles, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_mma_blocksum is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_rate(float *out, int mma, int blocks, int iters, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_rate is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_bufs(void *base, int N, int S, int pairs, int dim, int inter, const float *g, const float *u) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_bufs is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_in(float *xq, const float *xn, int j0, int sn, int dim, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_in is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_gu(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *xq, int q, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_gu is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_mid(float *mid, int count, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_mid is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_mid_cmp(const float *mid, int count, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_mid_cmp is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_dn(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *mid, const int *yi, int q, void *eo, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_dn is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_items(const int *cnt, int ne) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_items is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_pf_xsum_report(cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_pf_xsum_report is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_gemv_fp8b_cols_kc10(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_gemv_fp8b_cols_kc10 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, int rows, int k, uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_kc11_pack is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_kc11_pack_host(const uint8_t *host, uint8_t *slot, const uint8_t *meta, int rows, int k, uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_kc11_pack_host is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_kc11_back(const uint8_t *slot, uint8_t *host, int rows, int k, uint32_t first, uint32_t bytes) {
    throw std::runtime_error("stbl_hip_stub: stbl_kc11_back is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" uint64_t stbl_kc11_index(const uint8_t *w, int rows, int k, uint8_t *dst) {
    throw std::runtime_error("stbl_hip_stub: stbl_kc11_index is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_kc14_make_tables(const void *tables, int n, uint32_t *out) {
    for (int i = 0; i < n; ++i) gdec_build_gt(static_cast<const ent::Table *>(tables)[i], out + size_t(i) * 2048);
}

extern "C" void stbl_p7c_lay(uint64_t rows, uint64_t k, uint64_t ecap, uint64_t cs, uint64_t *out5) {
    throw std::runtime_error("stbl_hip_stub: stbl_p7c_lay is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

DsVision *ds_vision_create(const StDir &f, const DsVisionCfg &cfg, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: ds_vision_create is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

void ds_vision_encode_span(DsVision *v, const float *patches_f32, int n_vit_h, int n_vit_w, const int *types, int n_span, uint16_t *out_bf16, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: ds_vision_encode_span is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

void ds_vis_attention(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *o, int heads, int n, int hd, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: ds_vis_attention is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_nvfp4_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_nvfp4_gemv is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_nvfp4_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int flags, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_nvfp4_gemv_x is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_nvfp4_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_nvfp4_act2 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_w4a16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_w4a16_gemv is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_w4a16_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int flags, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_w4a16_gemv_x is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_nvfp4_scatter(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_nvfp4_scatter is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_mxfp8_a16(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n, float *ws, int pre, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_a16 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_mxfp8_a16_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs, int k, int n, int epi, const float *sg, int pre, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_a16_multi is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_mxfp8_w8a8(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n, uint8_t *xq, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_w8a8 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_nvfp4_quant_test(uint8_t *codes, uint8_t *scales, const float *x, float gs, int nblk, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_nvfp4_quant_test is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_flush(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int mode, int flags, int rules, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_flush is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_mats(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int flags, int mode, int rules, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_mats is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_xpipe_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_act2 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_test(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_test is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_w4a16_pipe(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int ns, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_w4a16_pipe is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_test2(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf, unsigned long long *stat, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_test2 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

#ifdef XP_ABLATE
extern "C" int stbl_qw_xpipe_test3(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf, int abl, unsigned long long *stat, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_test3 is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}
#endif  // XP_ABLATE (the probe exists only in XP_ABLATE builds, as in kq_nvfp4.h)

extern "C" int stbl_qw_xpipe_occ(int var, int ns) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_occ is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_pftest(const void *slot, const float *const *x, float *const *g, float *const *y, int np, int fc2, int mode, int ns, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_pftest is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_xpipe_vars(int *rt, int *sw, int *sp, int max) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_xpipe_vars is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_mxfp8_a16_pipe(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs, int k, int n, int epi, const float *sg, int ns, int mode, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_a16_pipe is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_mxfp8_a16_pipe_pq(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const uint8_t *xq, const uint8_t *xsc, int k, int n, int epi, const float *sg, int ns, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_a16_pipe_pq is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_mxfp8_quant_act(const float *x, size_t xs, int k, int n, uint8_t *xq, uint8_t *xsc, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_quant_act is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_mxfp8_w8a8_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs, int k, int n, int epi, const float *sg, uint8_t *scratch, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_mxfp8_w8a8_multi is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_qw_shared_pipe(const uint8_t *const *w, const uint8_t *const *s, const void *wg, const float *x, size_t xs, int D, int I, int n, int act, float *mid, float *sg, float *out, int cls, const int *cfg, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_shared_pipe is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_qk_post(float *q, float *gate, float *k, const float *qraw, const float *kraw, const uint16_t *qn_w, const uint16_t *kn_w, const float *cs, int pos0, int n, int qh, int mode, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_qk_post is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_kv_write(void *kc, void *vc, const float *k, const float *v, int pos0, int n, int kv_fp8, int mode, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_kv_write is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_idx_post(float *iq, void *ik, const float *qkraw, const uint16_t *qn_w, const float *cs, int pos0, int n, int mode, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_idx_post is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_idx_pool(float *gk, const void *ik, const uint16_t *norm_w, const float *cs, int g0, int count, int mode, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_idx_pool is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_idx_select(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, int ctx_cap, int form, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_idx_select is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_qsa_attn(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel, int pos0, int n, int qh, int kv_fp8, int mode, int splits, int group, float *ws, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_qsa_attn is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_qsa_sdpa_par(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel, int pos0, int n, int qh, int epi, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_qsa_sdpa_par is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_qsa_sdpa_par_pf(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel, int pos0, int n, int qh, int epi, int pfb, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_qsa_sdpa_par_pf is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qw_qsa_sdpa_par_v(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel, int pos0, int n, int qh, int epi, int form, int pfb, cudaStream_t st, int lc , int lp ) {
    throw std::runtime_error("stbl_hip_stub: stbl_qw_qsa_sdpa_par_v is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_tables(const QvCfg *c, const int *grid, int images, int *taps, float *wts, int *rc, float *cosv, float *sinv) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_tables is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_rope_table(float *cosv, float *sinv, const int *rc, const float *inv, int n, int hd, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_rope_table is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_inv_freq(const QvCfg *c, float *inv) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_inv_freq is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_bf16_in(float *y, const uint16_t *x, size_t count, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_bf16_in is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_bf16_out(uint16_t *y, const float *x, size_t count, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_bf16_out is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, uint8_t *xq, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_linear is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_patch(float *y, const uint16_t *w, const uint16_t *bias, const float *x, int n, int rows, int k, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_patch is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_pos_add(float *h, const uint16_t *pos, const int *taps, const float *wts, int n, int dim, int sum_mode, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_pos_add is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, int fma, int threads, int swap, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_layernorm is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_gelu(float *x, size_t count, int erf_form, int fma, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_gelu is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_rope(float *qkv, const float *cosv, const float *sinv, int n, int heads, int hd, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_rope is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_attention(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_attention is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_attention_tiled(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, int mode, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_attention_tiled is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rot, int lh, int lw, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_mrope_rows is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" void stbl_qv_embed_rows(float *X, const uint16_t *src, int n, int dim, int hc, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_qv_embed_rows is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_hy4xb_gemm(int dec, int tile, int nm, const void *const *w, const int *q0, const int *cnt, const void *rec, const uint16_t *esc, const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_hy4xb_gemm is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_hy4xb_cur(int dec, int nm, const void *const *w, const int *q0, const int *cnt, const int *xi_h, const void *rec, const uint16_t *esc, const float *x, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st) {
    throw std::runtime_error("stbl_hip_stub: stbl_hy4xb_cur is not available in the HIP build (PTX tensor instructions gfx1151 does not have; see docs/strix-halo.md)");
}

extern "C" int stbl_pf_strided_x(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out, int group_rows, cudaStream_t st) {
    return 0;  // the existing kernel path runs (kernels.h contract); the strided cp.async kernel is excluded on HIP
}

extern "C" void stbl_pf_strided_x_check(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out, int group_rows, cudaStream_t st) {}

extern "C" void stbl_pf_strided_mode(int mode) {}

extern "C" int stbl_pf_tree_dec(void) {
    return 0;
}

extern "C" int stbl_pf_xsum_mode(void) {
    return 0;
}

extern "C" int stbl_pf_xsum_order(int set) {
    return 0;
}

extern "C" size_t stbl_pf_xsum_bytes(int N, int S, int pairs, int dim, int inter) {
    return 0;
}

extern "C" int stbl_pf_fp8gemm_mode(void) {
    return 0;
}

extern "C" int stbl_pf_fp8gemm(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_pf_fp8gemm_tile(int v, float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_pf_fp8gemm_tile_shape(int v, int *cols, int *rows) {
    return 0;
}

extern "C" int stbl_p7c_shape(int rows, int k, uint64_t ecap, uint64_t cs) {
    return 0;
}

extern "C" int stbl_p7c_on() {
    return 0;
}

extern "C" int stbl_p7c_ask() {
    return 0;
}

extern "C" int stbl_p7c_want() {
    return 0;
}

extern "C" int stbl_p7c_gdec() {
    return 0;
}

extern "C" int stbl_p7c_xdec() {
    return 0;
}

extern "C" int stbl_gemv_fp8b_cols_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_kc10_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int ro, cudaStream_t st, int variant) {
    return 0;
}

extern "C" int stbl_pf_xbatch_glm(const StblXbGlm *b, cudaStream_t main, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_kc10_xbatch(const void *const *w, const int *q0, const int *cnt, int ne, const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int ro, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_pf_xbatch_hy4x(const StblXbHy4 *a) {
    return 0;
}

extern "C" int stbl_pf_xbatch_wv12(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_pf_xbatch_attn(void) {
    return 0;
}

extern "C" int stbl_pf_xbatch_dense(int dec, float *y, const void *w, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_qw_xpipe_set_tab(int tab) {
    return 0;
}

extern "C" int stbl_qw_qsa_par_on() {
    return 0;
}

extern "C" int stbl_qw_qsa_par_pf() {
    return 0;
}

extern "C" int stbl_qw_bf16_pipe(float *const *y, const void *const *w, const int *rows, int nm, const float *x, size_t xs, int k, int n, int round_out, int cls, const int *cfg, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_qw_pf_xbatch(void) {
    return 0;
}

extern "C" int stbl_qw_xb_gemm(int form, int nm, const void *const *w, const int *q0, const int *cnt, const uint16_t *esc, const float *x, const int *xi, int ldx, int xoff, float *y, int ldy, int yoff, int rows, int k, int round_out, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_qw_q4_pipe(const void *w, const void *s, const float *x, float *y, int rows, int k, const int *cfg, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_qw_q4_take(const void *w, const void *s, const float *x, float *y, int rows, int k, cudaStream_t st) {
    return 0;
}

extern "C" int stbl_qv_mm_count(const void *m) {
    return 0;
}

extern "C" void stbl_pf_tree_mode(int tree2) {}

extern "C" void stbl_fp8b_set_dec(int v) {}

extern "C" void stbl_pf_ds_defaults(void) {}

extern "C" void stbl_p7c_set_on(int on) {}

extern "C" void stbl_p7c_begin() {}

extern "C" void stbl_p7c_decide(int x64) {}

extern "C" void stbl_pf_xbatch_mode(int mode) {}

extern "C" void stbl_pf_xbatch_glm_check(const StblXbGlm *b, cudaStream_t st) {}

extern "C" void stbl_pf_xbatch_hy4x_check(const StblXbHy4 *a) {}

extern "C" void stbl_pf_xbatch_wv12_check(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k, int n, int round_out, cudaStream_t st) {}

extern "C" void stbl_pf_xbatch_attn_declined(void) {}

extern "C" void stbl_pf_hy4_defaults(void) {}

void ds_vision_free(DsVision *v) {}

extern "C" void stbl_qw_qsa_par_default(int on) {}

extern "C" void stbl_qw_bf16_pipe_read(int bits) {}

extern "C" void stbl_qw_pf_xbatch_default(int on) {}

extern "C" void stbl_qw_q4_open(const void *w, const void *s, int rows, int k) {}

extern "C" void stbl_qv_close(QvTower *t) {}

extern "C" void stbl_qv_mm_cut(const void *m, int pos) {}

extern "C" void stbl_qv_mm_done(const void *m, int pos) {}

extern "C" void stbl_qv_mm_drop(const void *m) {}

extern "C" void stbl_qv_mm_embed(QvMm *mm, float *X, int slot0, int n, int dim, int hc, cudaStream_t st) {}

extern "C" size_t stbl_qa128_floats(int k) {
    return (size_t)k / 4 + (size_t)k / 128;  // k bytes of codes + k/128 fp32 scales, as floats (gemv_fp8_b128.cu)
}

extern "C" size_t stbl_qw_mxfp8_xq_bytes(int n, int k) {
    return (size_t)n * k + (size_t)n * (k / 32);  // codes + E8M0 scales (kernels_mxfp8.cu)
}

extern "C" size_t stbl_qv_xq_bytes(int n, int k) {
    return (size_t)n * k + (size_t)n * (k / 32);  // codes + scales (kernels_vision.cu)
}

bool ds_vision_compiled() {
    return false;  // no cuBLAS vision encoder in the HIP build (mirrors vision_cuda.cu's no-cuBLAS branch)
}

extern "C" QvTower *stbl_qv_open(const char *dir, char *err, int errlen) {
    stbl_qv_err_write(err, errlen, "Qwen vision is not available in the HIP build (see docs/strix-halo.md)");
    return nullptr;
}

extern "C" int stbl_qv_encode(QvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    stbl_qv_err_write(err, errlen, "Qwen vision is not available in the HIP build (see docs/strix-halo.md)");
    return -1;
}

extern "C" int stbl_qv_mm_add(const void *m, int dim, int hc, int rot, int lh, int lw, int slot, int t, int h, int w, const uint16_t *emb, char *err, int errlen) {
    stbl_qv_err_write(err, errlen, "Qwen vision images are not available in the HIP build (see docs/strix-halo.md)");
    return -1;
}

extern "C" QvMm *stbl_qv_mm_find(const void *m) {
    return nullptr;  // no image set can exist: mm_add above always fails
}

extern "C" int stbl_qv_mm_stats(const void *m, long long *out) {
    if (out) for (int i = 0; i < 8; i++) out[i] = 0;
    return -1;  // no set (vision.h contract)
}

extern "C" int stbl_qv_mm_pos(const void *m, int slot, int *out) {
    return -1;  // no set (vision.h contract)
}

extern "C" const float *stbl_qv_mm_cs(QvMm *mm, const float *cs, int lo, int hi, int rot, cudaStream_t st) {
    return cs;  // no images registered: the text table is the faithful answer
}

extern "C" int stbl_kc14_fused(const uint8_t *in, const uint32_t *gt, uint8_t *slot, const uint8_t *meta, int rows, int k, int lgk, unsigned first, unsigned bytes, unsigned cap, int max_blocks, cudaStream_t st) {
    return (int)hipErrorInvalidValue;
}

extern "C" int stbl_kc14_resources(int *regs, int *smem, int *blocks, int *max_threads) {
    return (int)hipErrorInvalidValue;
}

extern "C" const char *stbl_p7c_str(int i) {
    static const char *const s[kP7Strs] = {
        "STBL_GDEC_P7",
        "stbl: STBL_GDEC_P7: off (needs STBL_GDEC_P7=1 with STBL_GDEC=1)",  // its "\n" is kP7Nl (see above)
        "STBL_GDEC_P7 needs an x64 directory (STBL_ENT=DIR with entx.manifest)",
        "STBL_NURSERY",
        "STBL_DIRECT_SLOT",
        "STBL_URING",
        "STBL_GDEC_P7 with STBL_NURSERY, STBL_DIRECT_SLOT or STBL_URING=0 is not supported",
        "STBL_GDEC_P7: %d segments, %u streams a sub-block: not supported",
        "STBL_GDEC_P7: no expert group in the cache",
        "STBL_GDEC_P7: segment %d is not one FP8 matrix of whole rows a piece with resident companion scales",
        "STBL_GDEC_P7: cannot count the escapes through %s piece %llu",
        "STBL_GDEC_P7: more than 64 pieces stored as is",
        "STBL_GDEC_P7_THREADS",
        "STBL_GDEC_P7: the scan failed at %s offset %llu",
        "opening the files",
        "STBL_GDEC_P7: segment %d's shape conflicts with another's",
        "STBL_GDEC_P7: %s has no 7-bit form of its experts' arithmetic (stbl_model::p7_xop, from the recipe's load)",
        "stbl: STBL_GDEC_P7: on: a slot %llu bytes (FP8 %llu: %.4f, slots x%.4f); %d matrices scanned in %.2f s, %d pieces stored as is, %.4f escapes a value on average",
        "; segment %d %u x %u at most %llu escapes",
        "\n",
        "stbl: STBL_GDEC_P7: landed gpu %llu transcoded %llu failed %llu as-is %llu of %d (slot %llu bytes, FP8 %llu; scan %.2f s)\n",
        "STBL_GDEC_P7: an expert matrix shape the load did not set",
        "stbl: STBL_GDEC_P7: off (the experts' directory is not an x64 one)",
        "stbl: STBL_GDEC_AUTO: an x64 directory: STBL_GDEC %d, STBL_GDEC_XDEC %d, STBL_GDEC_P7 %s (the ones set as they are)",
        "stbl: STBL_GDEC_P7: off (STBL_GDEC_AUTO: no 7-bit form of the recipe's experts' arithmetic)",
        "stbl: STBL_GDEC_P7: the GPU decode at %d threads a block (%d registers a thread)",
    };
    return i >= 0 && i < kP7Strs ? s[i] : "";
}

// The HIP build excludes the vision towers and owns no per-model image state.
extern "C" void stbl_qv_mm_forget(const void *) {}
extern "C" int stbl_hv_need_bytes(const char *, long, long long *, char *err, int len) {
    stbl_qv_err_write(err, len, "Hy4 vision is not available on HIP");
    return -1;
}
extern "C" int stbl_gv_need_bytes(const char *, long, long long *, char *err, int len) {
    stbl_qv_err_write(err, len, "GLM vision is not available on HIP");
    return -1;
}
extern "C" void stbl_hy_mrope_rows(float *, const float *, const int *, int, int, int, int, cudaStream_t) {
    throw std::runtime_error("stbl_hip_stub: Hy4 vision mRoPE is not available on HIP");
}

// No Qwen PTX scratch was allocated in the HIP build.
extern "C" int stbl_qw_xpipe_forget() { return 0; }
extern "C" int stbl_qw_shpipe_forget() { return 0; }
extern "C" size_t stbl_qw_qsa_par_forget() { return 0; }

// STBL_PF_FAST=4's tensor prefill units (ops/pf_tc.cu, models/deepseek_v41/kernels_pftcx.cu) are PTX
// (mma.sync, cp.async) with no gfx1151 form. The attention and experts entries decline with 0, the
// value their callers already take as "nothing queued" (kernels.h); pff_tc() is false on HIP, so
// the buffer and input entries are never reached.
extern "C" int stbl_pf_tc_attn(float *, const float *, const float *, int, const float *, const float *, const int *, int, int, int, int, int, int, int, const float *, int, int, float, float *, cudaStream_t) { return 0; }
extern "C" size_t stbl_pf_tcx_bytes(int, int, int, int) { return 0; }
extern "C" void stbl_pf_tcx_bufs(void *, int, int, int, int) { throw std::runtime_error("stbl_hip_stub: STBL_PF_FAST=4 prefill is not available on HIP"); }
extern "C" void stbl_pf_tcx_in(const float *, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: STBL_PF_FAST=4 prefill is not available on HIP"); }
extern "C" int stbl_pf_tcx_experts(const uint8_t *const *, const int *, const int *, int, int, int, const uint64_t *, const int *, const int *, const float *, void *, int, int, float, cudaStream_t) { return 0; }

// Inkling 2's PTX units (kernels_attn/dense/vision.cu and the arch-a kernels_mma/xfast.cu) have no
// gfx1151 form. The checkpoint stops at load (core/engine_load.cu), so these throws are a backstop.
// stbl_ik_xs declines with 0 ("nothing queued", models/inkling2/kernels.h) and stbl_ik_attn1_fallback
// counts attention fallbacks that never happened.
extern "C" void stbl_ik_attn(float *, float *, const float *, const float *, const float *, const float *, const float *, int, int, int, int, int, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 attention is not available on HIP"); }
extern "C" long stbl_ik_attn1_fallback() { return 0; }
extern "C" void stbl_ik_softmax_test(float *, const float *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 attention probe is not available on HIP"); }
extern "C" void stbl_ik_pv_tree_test(float *, const float *, const float *, int, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 attention probe is not available on HIP"); }
extern "C" void stbl_ik_pv_gemv_test(float *, const float *, const float *, int, int, int, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 attention probe is not available on HIP"); }
extern "C" void stbl_ik_gate(float *, const float *, const float *, size_t, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 attention gate is not available on HIP"); }
extern "C" void stbl_ik_bar(float *, const float *, const float *, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 block attention is not available on HIP"); }
extern "C" void stbl_ik_bar_tree(float *, const float *, const float *, int, int, int, int, const int *, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 block attention is not available on HIP"); }
extern "C" void stbl_ik_rms(float *, const float *, const float *, int, int, float, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_l2clip(float *, const float *, const float *, int, int, int, float, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_logscale(float *, const float *, int, int, int, float, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_sconv(float *, float *, const float *, const float *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_dconv(float *, float *, const float *, const float *, const float *, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_route(int *, float *, float *, const float *, const float *, int, int, int, float, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 router is not available on HIP"); }
extern "C" void stbl_ik_softcap(float *, const float *, size_t, float, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 kernels are not available on HIP"); }
extern "C" void stbl_ik_relbias(float *, const float *, const float *, int, int, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 bias kernels are not available on HIP"); }
extern "C" void stbl_ik_nvfp4_mm(float *, const uint8_t *, const uint8_t *, float, const uint8_t *, const uint8_t *, const float *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 NVFP4 MMA is not available on HIP"); }
extern "C" void stbl_ik_nvfp4_mm_p(float *, const uint8_t *, const uint8_t *, const float *, const uint8_t *, const uint8_t *, const float *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 NVFP4 MMA is not available on HIP"); }
extern "C" void stbl_ik_mx8_mm(float *, const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 MXFP8 MMA is not available on HIP"); }
extern "C" void stbl_ik_mx8_mm_tree(float *, const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 MXFP8 MMA is not available on HIP"); }
extern "C" int stbl_ik_xs(const void *const *, const int *, const float *const *, float *const *, int, int, int, int, float *, cudaStream_t) { return 0; }
extern "C" void stbl_iv_cells(uint16_t *, const uint16_t *, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 vision is not available on HIP"); }
extern "C" void stbl_iv_embed(float *, const float *, const int *, const int *, const float *, const uint16_t *, const uint16_t *, const uint16_t *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 vision is not available on HIP"); }
extern "C" void stbl_iv_layernorm(float *, uint16_t *, const float *, const uint16_t *, const uint16_t *, int, int, float, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 vision is not available on HIP"); }
extern "C" void stbl_iv_linear(int, float *, uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *, int, int, int, const uint16_t *, const int *, const float *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 vision is not available on HIP"); }
extern "C" void stbl_iv_patch_rows(uint16_t *, const float *, const int *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 vision is not available on HIP"); }

// Inkling 2's tensor-core projections and output head (kernels_proj.cu, ops/head_mma.cuh), and the GLM tower's
// attention its vision tower calls (the tower itself links, as Mistral Large 5's does).
extern "C" void stbl_ik_mma1(float *, const uint16_t *, const uint16_t *, const float *, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 tensor-core projection is not available on HIP"); }
extern "C" void stbl_ik_head_mma(float *, const void *, const float *, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 tensor-core projection is not available on HIP"); }
extern "C" void stbl_ik_proj_tree(float *, const void *, int, const float *, int, int, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 tensor-core projection is not available on HIP"); }
extern "C" void stbl_ik_proj16(float *, const void *, const float *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Inkling 2 tensor-core projection is not available on HIP"); }
extern "C" void stbl_gv_attn_v(int, float *, uint16_t *, const uint16_t *, const int *, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: GLM vision attention is not available on HIP"); }

// The BF16 output head (ops/head_bf16.cu; its order 1 is a tensor-core chain). Only Qwen4Exp and Inkling 2 open one,
// and both stop at load. No head is ever open, so the hooks every model's head calls decline with 0, as they do on CUDA.
extern "C" void stbl_hb_open(const void *, int, int) { throw std::runtime_error("stbl_hip_stub: the BF16 output head is not available on HIP"); }
extern "C" void stbl_hb_open_order(const void *, int, int, int, float) { throw std::runtime_error("stbl_hip_stub: the BF16 output head is not available on HIP"); }
extern "C" void stbl_hb_bound(const void *, const float *) { throw std::runtime_error("stbl_hip_stub: the BF16 output head is not available on HIP"); }
extern "C" void stbl_hb_close(const void *) {}
extern "C" int stbl_hb_owns(const void *) { return 0; }
extern "C" int stbl_hb_order(const void *) { return 0; }
extern "C" int stbl_hb_rows(float *, const void *, const float *, int, const int *, const int *, int, int, cudaStream_t) { return 0; }
extern "C" int stbl_hb_screen(int *, const float *, const float *, const void *, const float *, int, int, int, int, void *, cudaStream_t) { return 0; }
extern "C" int stbl_hb_gemv(float *, const void *, const float *, size_t, int, int, int, int, int, cudaStream_t) { return 0; }

// Mistral Large 5's MXFP8 trunk products (kernels_ml5_mx.cu: the packed fp8x2 conversion has no gfx1151 form).
extern "C" unsigned stbl_ml5_mx_pack(void *, void *, const void *, const float *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 MXFP8 trunk is not available on HIP"); }
extern "C" void stbl_ml5_mx_gemv(float *, const void *, const void *, const float *, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 MXFP8 trunk is not available on HIP"); }
extern "C" void stbl_ml5_mx_gemv_strided(float *, const void *, const void *, const float *, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 MXFP8 trunk is not available on HIP"); }
extern "C" void stbl_ml5_mx_gemm_pf(float *, const void *, const void *, const float *, int, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 MXFP8 trunk is not available on HIP"); }

// Mistral Large 5's PTX units (kernels_ml5_xtc.cu tensor prefill, kernels_vision.cu) have no gfx1151
// form. The checkpoint stops at load (core/engine_load.cu); these throws are a backstop.
extern "C" void stbl_ml5_xtc_limbs(int8_t *, float *, const float *, const int *, int, int, int, unsigned long long *, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 tensor prefill is not available on HIP"); }
extern "C" void stbl_ml5_xtc(const Ml5XpfArgs &, int, int, int, int, const int8_t *, const float *, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 tensor prefill is not available on HIP"); }
extern "C" void stbl_mv_patches(uint16_t *, const uint16_t *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 vision is not available on HIP"); }
extern "C" void stbl_mv_rmsnorm(uint16_t *, const uint16_t *, const uint16_t *, int, int, float, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 vision is not available on HIP"); }
extern "C" void stbl_mv_linear(int, uint16_t *, const uint16_t *, const uint16_t *, int, int, int, const int *, const float *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 vision is not available on HIP"); }
extern "C" void stbl_mv_attention(uint16_t *, const uint16_t *, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 vision is not available on HIP"); }
extern "C" void stbl_mv_merge(uint16_t *, const uint16_t *, int, int, int, int, cudaStream_t) { throw std::runtime_error("stbl_hip_stub: Mistral Large 5 vision is not available on HIP"); }
extern "C" int stbl_mv_attn_check(int, int, uint32_t, long long *, char *err, int errlen) { stbl_qv_err_write(err, errlen, "Mistral Large 5 vision is not available on HIP"); return -1; }
