#include "myblas.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 256;
    int ITERS = (argc > 2) ? atoi(argv[2]) : 20;
    const char *label = (argc > 3) ? argv[3] : "myblas_sgemm";

    float *A = (float *)aligned_alloc(64, (size_t)N * N * sizeof(float));
    float *B = (float *)aligned_alloc(64, (size_t)N * N * sizeof(float));
    float *C = (float *)aligned_alloc(64, (size_t)N * N * sizeof(float));
    float *Ref = (float *)aligned_alloc(64, (size_t)N * N * sizeof(float));

    for (int i = 0; i < N * N; ++i) {
        A[i] = (float)((i % 17) - 8) * 0.1f;
        B[i] = (float)((i % 13) - 6) * 0.1f;
        C[i] = 0.0f;
        Ref[i] = 0.0f;
    }

    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            float a = A[i * N + k];
            for (int j = 0; j < N; ++j)
                Ref[i * N + j] += a * B[k * N + j];
        }

    myblas_sgemm(A, B, C, N, N, N);
    float max_err = 0.0f;
    for (int i = 0; i < N * N; ++i) {
        float err = fabsf(C[i] - Ref[i]);
        if (err > max_err) max_err = err;
    }

    double t0 = now_ms();
    for (int it = 0; it < ITERS; ++it) {
        myblas_sgemm(A, B, C, N, N, N);
    }
    double avg_ms = (now_ms() - t0) / ITERS;
    double gflops = (2.0 * N * N * N) / (avg_ms * 1e6);

    printf("%-34s | %dx%d | Err: %.5f (%s) | Avg: %7.2f ms | Perf: %6.3f GFLOPS\n",
           label, N, N, max_err, (max_err < 1e-2f ? "PASS" : "FAIL"), avg_ms, gflops);

    free(A); free(B); free(C); free(Ref);
    return (max_err < 1e-2f) ? 0 : 1;
}
