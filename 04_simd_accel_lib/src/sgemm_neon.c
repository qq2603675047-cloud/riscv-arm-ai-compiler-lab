#include "myblas.h"
#include <arm_neon.h>

// 手写 Arm64 NEON 4x8 寄存器分块微内核 (固定 128-bit = 4 FP32)
void myblas_sgemm(const float *A, const float *B, float *C,
                  int64_t M, int64_t N, int64_t K) {
    for (int64_t i = 0; i < M; i += 4) {
        int64_t rows = (i + 4 <= M) ? 4 : (M - i);
        int64_t j = 0;

        if (rows == 4) {
            for (; j + 8 <= N; j += 8) {
                float32x4_t c00 = vld1q_f32(&C[(i + 0) * N + j]);
                float32x4_t c01 = vld1q_f32(&C[(i + 0) * N + j + 4]);
                float32x4_t c10 = vld1q_f32(&C[(i + 1) * N + j]);
                float32x4_t c11 = vld1q_f32(&C[(i + 1) * N + j + 4]);
                float32x4_t c20 = vld1q_f32(&C[(i + 2) * N + j]);
                float32x4_t c21 = vld1q_f32(&C[(i + 2) * N + j + 4]);
                float32x4_t c30 = vld1q_f32(&C[(i + 3) * N + j]);
                float32x4_t c31 = vld1q_f32(&C[(i + 3) * N + j + 4]);

                for (int64_t k = 0; k < K; ++k) {
                    float32x4_t b0 = vld1q_f32(&B[k * N + j]);
                    float32x4_t b1 = vld1q_f32(&B[k * N + j + 4]);
                    float a0 = A[(i + 0) * K + k];
                    float a1 = A[(i + 1) * K + k];
                    float a2 = A[(i + 2) * K + k];
                    float a3 = A[(i + 3) * K + k];

                    c00 = vfmaq_n_f32(c00, b0, a0); c01 = vfmaq_n_f32(c01, b1, a0);
                    c10 = vfmaq_n_f32(c10, b0, a1); c11 = vfmaq_n_f32(c11, b1, a1);
                    c20 = vfmaq_n_f32(c20, b0, a2); c21 = vfmaq_n_f32(c21, b1, a2);
                    c30 = vfmaq_n_f32(c30, b0, a3); c31 = vfmaq_n_f32(c31, b1, a3);
                }

                vst1q_f32(&C[(i + 0) * N + j], c00); vst1q_f32(&C[(i + 0) * N + j + 4], c01);
                vst1q_f32(&C[(i + 1) * N + j], c10); vst1q_f32(&C[(i + 1) * N + j + 4], c11);
                vst1q_f32(&C[(i + 2) * N + j], c20); vst1q_f32(&C[(i + 2) * N + j + 4], c21);
                vst1q_f32(&C[(i + 3) * N + j], c30); vst1q_f32(&C[(i + 3) * N + j + 4], c31);
            }
        }

        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t jj = j; jj < N; ++jj) {
                float sum = C[(i + r) * N + jj];
                for (int64_t k = 0; k < K; ++k)
                    sum += A[(i + r) * K + k] * B[k * N + jj];
                C[(i + r) * N + jj] = sum;
            }
        }
    }
}
