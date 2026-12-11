// Spike 2: y [n][rows] (fp32) = W [rows][k] (bf16, row-major) * x [n][k] (bf16), as OP_T on the column-major view, at the
// prefill's sub-chunk sizes; and the fp32 GEMM for comparison.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
int main() {
    cublasHandle_t h; cublasCreate(&h);
    const int rows = 2304, k = 5120; const float a = 1, b = 0;
    void *W, *X, *C, *W32, *X32;
    const int N = 16384;
    cudaMalloc(&W, (size_t)rows * k * 2), cudaMalloc(&X, (size_t)k * N * 2), cudaMalloc(&C, (size_t)rows * N * 4);
    cudaMalloc(&W32, (size_t)rows * k * 4), cudaMalloc(&X32, (size_t)k * N * 4);
    cudaMemset(W, 0x3e, (size_t)rows * k * 2), cudaMemset(X, 0x3e, (size_t)k * N * 2), cudaMemset(W32, 0x3e, (size_t)rows * k * 4), cudaMemset(X32, 0x3e, (size_t)k * N * 4);
    for (int n : {256, 1024, 4096, 16384}) {
        const int reps = 16384 / n * 2;
        for (int mode = 0; mode < 2; mode++) {
            cublasStatus_t st;
            auto call = [&] { return mode == 0 ? cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &a, W, CUDA_R_16BF, k, X, CUDA_R_16BF, k, &b, C, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                                               : cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &a, W32, CUDA_R_32F, k, X32, CUDA_R_32F, k, &b, C, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); };
            st = call(); st = call(); cudaDeviceSynchronize();
            if (st != CUBLAS_STATUS_SUCCESS) { printf("n %5d %s: not supported (status %d)\n", n, mode ? "fp32" : "bf16 -> fp32", (int)st); continue; }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; i++) call();
            cudaDeviceSynchronize();
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            printf("n %5d %-13s %7.2f ms a call, %5.1f TFLOP/s, %6.1f ms for 16,384 positions\n", n, mode ? "fp32" : "bf16 -> fp32", s * 1e3, 2.0 * rows * k * n / s / 1e12, s * 1e3 * 16384 / n);
        }
    }
}
