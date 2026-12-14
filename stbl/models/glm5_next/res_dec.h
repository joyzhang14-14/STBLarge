// STBL_F12_RES's prefill decode (kernels_res.cu): one row's lane of a wv12 block (core/wv12_format.h) back into its BF16 values,
// in the order of wv12::decode_block (stages in order, in a stage the lane's values t = 0..15, an escape the lane's next one).
// Host and device code with no includes of its own (the includer has <stdint.h>), so that scripts/f12/glm_res_dec_test.cpp
// checks it against the encoder on the host. Not a compile unit.
#pragma once
#if defined(__CUDACC__)
#define GLM_RES_HD __host__ __device__ __forceinline__
#elif defined(__HIP__)
#define GLM_RES_HD __host__ __device__ __attribute__((always_inline)) inline
#else
#define GLM_RES_HD inline
#endif

// Row r, lane `lane` of a rows x k block (dense, then rows 48-byte records, then the escapes esc) into out [rows][k].
GLM_RES_HD void glm_res_dec_lane(uint16_t *out, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int k, int r, int lane) {
    const int ns = k / 512;
    const uint8_t *R = rec + (uint64_t)r * 48;  // wv12::Rec: start (4 bytes, little-endian), base, 11 pad, cnt[32]
    uint32_t cur = (uint32_t)R[0] | (uint32_t)R[1] << 8 | (uint32_t)R[2] << 16 | (uint32_t)R[3] << 24;
    for (int l = 0; l < lane; l++) cur += R[16 + l];
    const uint32_t base = R[4];
    for (int s = 0; s < ns; s++) {
        const uint8_t *st = dense + ((uint64_t)r * ns + s) * 768;
        uint16_t *o = out + (uint64_t)r * k + s * 512;
        for (int t = 0; t < 16; t++) {
            const uint32_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15u;
            o[((t / 8) * 32 + lane) * 8 + t % 8] = nib == 15u ? esc[cur++] : (uint16_t)(((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu));
        }
    }
}
