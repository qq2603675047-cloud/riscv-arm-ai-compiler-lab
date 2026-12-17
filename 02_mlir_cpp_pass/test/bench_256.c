#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define N 256

extern void matmul(
    float *A_a, float *A_al, int64_t A_off, int64_t A_s0, int64_t A_s1, int64_t A_st0, int64_t A_st1,
    float *B_a, float *B_al, int64_t B_off, int64_t B_s0, int64_t B_s1, int64_t B_st0, int64_t B_st1,
    float *C_a, float *C_al, int64_t C_off, int64_t C_s0, int64_t C_s1, int64_t C_st0, int64_t C_st1);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    const char *tag = (argc > 1) ? argv[1] : "matmul";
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

    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++)
            for (int j = 0; j < N; j++)
                Ref[i * N + j] += A[i * N + k] * B[k * N + j];

    matmul(A, A, 0, N, N, N, 1, B, B, 0, N, N, N, 1, C, C, 0, N, N, N, 1);
    float max_err = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float err = fabsf(C[i] - Ref[i]);
        if (err > max_err) max_err = err;
    }

    const int ITERS = 20;
    double t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        matmul(A, A, 0, N, N, N, 1, B, B, 0, N, N, N, 1, C, C, 0, N, N, N, 1);
    }
    double avg_ms = (now_ms() - t0) / ITERS;
    double gflops = (2.0 * N * N * N) / (avg_ms * 1e6);

    printf("%-28s | Err: %.5f (%s) | Avg: %7.2f ms | Perf: %6.3f GFLOPS\n",
           tag, max_err, (max_err < 1e-2f ? "PASS" : "FAIL"), avg_ms, gflops);

    free(A); free(B); free(C); free(Ref);
    return (max_err < 1e-2f) ? 0 : 1;
}
