#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define N 128

// MLIR memref<128x128xf32> 降级到 LLVM 后的标准 C 调用约定（展开为 7 个参数）
extern void matmul(
    float *A_alloc, float *A_aligned, int64_t A_offset,
    int64_t A_s0, int64_t A_s1, int64_t A_st0, int64_t A_st1,
    float *B_alloc, float *B_aligned, int64_t B_offset,
    int64_t B_s0, int64_t B_s1, int64_t B_st0, int64_t B_st1,
    float *C_alloc, float *C_aligned, int64_t C_offset,
    int64_t C_s0, int64_t C_s1, int64_t C_st0, int64_t C_st1);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(void) {
    float *A = (float *)aligned_alloc(64, N * N * sizeof(float));
    float *B = (float *)aligned_alloc(64, N * N * sizeof(float));
    float *C = (float *)aligned_alloc(64, N * N * sizeof(float));
    float *Ref = (float *)aligned_alloc(64, N * N * sizeof(float));

    for (int i = 0; i < N * N; i++) {
        A[i] = (float)((i % 17) - 8) * 0.1f;
        B[i] = (float)((i % 13) - 6) * 0.1f;
        C[i] = 0.0f;
        Ref[i] = 0.0f;
    }

    // 1. 算一份标准参考答案（验证编译器优化后没算错！）
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++)
            for (int j = 0; j < N; j++)
                Ref[i * N + j] += A[i * N + k] * B[k * N + j];

    // 2. 预热 + 正确性检查
    matmul(A, A, 0, N, N, N, 1,
           B, B, 0, N, N, N, 1,
           C, C, 0, N, N, N, 1);

    float max_err = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float err = fabsf(C[i] - Ref[i]);
        if (err > max_err) max_err = err;
    }

    // 3. 连续跑 50 轮取平均耗时，计算 GFLOPS（2 * N^3 次浮点运算）
    const int ITERS = 50;
    double t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        matmul(A, A, 0, N, N, N, 1,
               B, B, 0, N, N, N, 1,
               C, C, 0, N, N, N, 1);
    }
    double t1 = now_ms();
    double avg_ms = (t1 - t0) / ITERS;
    double gflops = (2.0 * N * N * N) / (avg_ms * 1e6);

    printf("Matrix: %dx%d | MaxErr: %.6f (%s) | Avg: %.3f ms | Perf: %.3f GFLOPS\n",
           N, N, max_err, (max_err < 1e-3f ? "PASS" : "FAIL"), avg_ms, gflops);

    free(A); free(B); free(C); free(Ref);
    return (max_err < 1e-3f) ? 0 : 1;
}
