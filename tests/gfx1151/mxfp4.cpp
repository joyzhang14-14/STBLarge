// DeepSeek expert GEMV check, synthetic E2M1 blocks and E8M0 scales. No
// checkpoint needed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;
extern "C" {
void stbl_gemv_mxfp4(float *, const void *, const float *, int, int,
                     hipStream_t);
void stbl_gemv_mxfp4_cols_split(const void *const *, const void *const *,
                                const int *, const float *const *,
                                float *const *, int, int, int, hipStream_t);
}
void ck(hipError_t e) {
  if (e != hipSuccess)
    throw runtime_error(hipGetErrorString(e));
}
float bf(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u = (u + 32767 + ((u >> 16) & 1)) & 0xffff0000u;
  memcpy(&x, &u, 4);
  return x;
}
struct Buf {
  void *p = nullptr;
  Buf(size_t n, void *src = nullptr) {
    ck(hipMalloc(&p, n));
    if (src)
      ck(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
  }
  ~Buf() { (void)hipFree(p); }
};
int main() try {
  hipDeviceProp_t prop{};
  ck(hipGetDeviceProperties(&prop, 0));
  if (prop.warpSize != 32 || strncmp(prop.gcnArchName, "gfx1151", 7))
    return 2;
  mt19937 gen(395);
  int bad = 0;
  for (int k : {5120, 2304}) {
    const int rows = k == 5120 ? 2304 : 5120, blocks = k * rows / 32;
    vector<unsigned char> packed(17 * blocks), scale(blocks),
        codes(16 * blocks + 8);
    vector<float> x(k * 8), ref(rows * 8), out(rows * 8);
    for (auto &f : x)
      f = bf((int(gen() % 8193) - 4096) * 0.00029f);
    const float val[] = {0,    .5,  1,  1.5,  2,  3,  4,  6,
                         -0.f, -.5, -1, -1.5, -2, -3, -4, -6};
    for (int b = 0; b < blocks; b++) {
      auto s = scale[b] = packed[b * 17] = 117 + gen() % 13;
      int id[32];
      for (int &v : id)
        v = gen() % 16;
      for (int z = 0; z < 16; z++) {
        packed[b * 17 + 1 + z] = id[z] | id[z + 16] << 4;
        codes[16 * b + z] = id[2 * z] | id[2 * z + 1] << 4;
      }
      for (int c = 0; c < 8; c++) {
        float v[32];
        for (int j = 0; j < 32; j++)
          v[j] = val[id[j]] * x[c * k + (b * 32) % k + j];
        for (int h = 16; h; h /= 2)
          for (int j = 0; j < h; j++)
            v[j] += v[j + h];
        ref[c * rows + b * 32 / k] += ldexpf(v[0], s - 127);
      }
    }
    for (auto &v : ref)
      v = bf(v);
    Buf dp(packed.size(), packed.data()), ds(scale.size(), scale.data()),
        dc(codes.size()), dx(x.size() * 4, x.data()), dy(out.size() * 4);
    auto verify = [&](int nc, int off) {
      ck(hipGetLastError());
      ck(hipDeviceSynchronize());
      ck(hipMemcpy(out.data(), dy.p, rows * nc * 4, hipMemcpyDeviceToHost));
      int d = 0;
      for (int j = 0; j < rows * nc; j++)
        if (memcmp(&out[j], &ref[j], 4)) {
          if (!d)
            printf("first %d: %a vs %a\n", j, out[j], ref[j]);
          d++;
        }
      printf("K=%d N=%d cols=%d offset=%d mismatches=%d/%d\n", k, rows, nc, off,
             d, nc * rows);
      bad += d;
    };
    stbl_gemv_mxfp4((float *)dy.p, dp.p, (float *)dx.p, rows, k, nullptr);
    verify(1, -1);
    for (int offset : {0, 8}) {
      const void *code = (char *)dc.p + offset;
      const void *sc = ds.p;
      ck(hipMemcpy((char *)dc.p + offset, codes.data(), 16 * blocks,
                   hipMemcpyHostToDevice));
      for (int nc = 1; nc <= 8; nc++) {
        const float *in[8];
        float *dst[8];
        for (int j = 0; j < 8; j++) {
          in[j] = (float *)dx.p + j * k;
          dst[j] = (float *)dy.p + j * rows;
        }
        ck(hipMemset(dy.p, 0xff, out.size() * 4));
        stbl_gemv_mxfp4_cols_split(&code, &sc, &nc, in, dst, 1, rows, k,
                                   nullptr);
        verify(nc, offset);
      }
    }
  }
  return bad ? 1 : 0;
} catch (const exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 2;
}
