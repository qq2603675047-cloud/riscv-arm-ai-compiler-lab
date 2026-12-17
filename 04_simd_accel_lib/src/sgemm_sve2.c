#include "myblas.h"
#include <arm_sve.h>

// 手写 Arm64 SVE/SVE2 4xVL 寄存器分块微内核 (正对此芯 P1 Cortex-A720!)
void myblas_sgemm(const float *A, const float *B, float *C,
                  int64_t M, int64_t N, int64_t K) {
    const int64_t vl = (int64_t)svcntw();

    for (int64_t i = 0; i < M; i += 4) {
        int64_t rows = (i + 4 <= M) ? 4 : (M - i);

        for (int64_t j = 0; j < N; j += vl) {
            svbool_t pg = svwhilelt_b32_s64(j, N);

            if (rows == 4) {
                svfloat32_t c0 = svld1_f32(pg, &C[(i + 0) * N + j]);
                svfloat32_t c1 = svld1_f32(pg, &C[(i + 1) * N + j]);
                svfloat32_t c2 = svld1_f32(pg, &C[(i + 2) * N + j]);
                svfloat32_t c3 = svld1_f32(pg, &C[(i + 3) * N + j]);

                for (int64_t k = 0; k < K; ++k) {
                    svfloat32_t vb = svld1_f32(pg, &B[k * N + j]);
                    c0 = svmla_n_f32_m(pg, c0, vb, A[(i + 0) * K + k]);
                    c1 = svmla_n_f32_m(pg, c1, vb, A[(i + 1) * K + k]);
                    c2 = svmla_n_f32_m(pg, c2, vb, A[(i + 2) * K + k]);
                    c3 = svmla_n_f32_m(pg, c3, vb, A[(i + 3) * K + k]);
                }

                svst1_f32(pg, &C[(i + 0) * N + j], c0);
                svst1_f32(pg, &C[(i + 1) * N + j], c1);
                svst1_f32(pg, &C[(i + 2) * N + j], c2);
                svst1_f32(pg, &C[(i + 3) * N + j], c3);
            } else {
                for (int64_t r = 0; r < rows; ++r) {
                    svfloat32_t cr = svld1_f32(pg, &C[(i + r) * N + j]);
                    for (int64_t k = 0; k < K; ++k) {
                        svfloat32_t vb = svld1_f32(pg, &B[k * N + j]);
                        cr = svmla_n_f32_m(pg, cr, vb, A[(i + r) * K + k]);
                    }
                    svst1_f32(pg, &C[(i + r) * N + j], cr);
                }
            }
        }
    }
}
