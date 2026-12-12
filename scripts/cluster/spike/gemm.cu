// Spike: how fast can this GPU multiply a dense layer's weights by a long prompt's activations with library GEMMs?
// C [rows][n] = W [rows][k] * X [k][n]; shapes of DeepSeek-V4.1-Flash's shared expert (5120 -> 2304 -> 5120) at n positions.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
static double run(cublasHandle_t h, int rows, int k, int n, cudaDataType in, cudaDataType out, cublasComputeType_t ct, int reps) {
    const size_t es = in == CUDA_R_32F ? 4 : 2, os = out == CUDA_R_32F ? 4 : 2;
    void *W, *X, *C;
    cudaMalloc(&W, (size_t)rows * k * es), cudaMalloc(&X, (size_t)k * n * es), cudaMalloc(&C, (size_t)rows * n * os);
    cudaMemset(W, 0x11, (size_t)rows * k * es), cudaMemset(X, 0x11, (size_t)k * n * es);
    const float a = 1, b = 0;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    for (int i = 0; i < 2; i++) st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, rows, n, k, &a, W, in, rows, X, in, k, &b, C, out, rows, ct, CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();
    if (st != CUBLAS_STATUS_SUCCESS) { cudaFree(W), cudaFree(X), cudaFree(C); return -1; }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, rows, n, k, &a, W, in, rows, X, in, k, &b, C, out, rows, ct, CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    cudaFree(W), cudaFree(X), cudaFree(C);
    return s;
}
int main() {
    cublasHandle_t h;
    cublasCreate(&h);
    const int n = 16384;
    struct { const char *name; cudaDataType in, out; cublasComputeType_t ct; } cfg[] = {
        {"fp32 in, fp32 out      ", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F},
        {"fp16 in, fp16 out      ", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F},
        {"fp16 in, fp16 out, 32F ", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F},
        {"bf16 in, bf16 out, 32F ", CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F},
    };
    for (auto &c : cfg) {
        const double up = run(h, 2304, 5120, n, c.in, c.out, c.ct, 5), down = run(h, 5120, 2304, n, c.in, c.out, c.ct, 5);
        if (up < 0 || down < 0) { printf("%s not supported\n", c.name); continue; }
        const double flop = 2.0 * 2304 * 5120 * n;
        printf("%s gate/up %.1f ms, down %.1f ms: %.1f TFLOP/s; one shared expert (3 matrices) for %d positions %.0f ms\n", c.name, up * 1e3, down * 1e3,
               flop / up / 1e12, n, (2 * up + down) * 1e3);
    }
    return 0;
}
