#include "myblas.h"
#include <riscv_vector.h>

// 手写 RISC-V RVV 1.0 微内核加速库 (4xVL 寄存器分块 + LMUL=m4 + K分块 + OpenMP 8核!)
void myblas_sgemm(const float *A, const float *B, float *C,
                  int64_t M, int64_t N, int64_t K) {
    const int64_t KC = 64;

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < M; i += 4) {
        int64_t rows = (i + 4 <= M) ? 4 : (M - i);

        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            int64_t k_end = (k0 + KC < K) ? (k0 + KC) : K;

            for (int64_t j = 0; j < N; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(N - j));

                if (rows == 4) {
                    vfloat32m4_t c0 = __riscv_vle32_v_f32m4(&C[(i + 0) * N + j], vl);
                    vfloat32m4_t c1 = __riscv_vle32_v_f32m4(&C[(i + 1) * N + j], vl);
                    vfloat32m4_t c2 = __riscv_vle32_v_f32m4(&C[(i + 2) * N + j], vl);
                    vfloat32m4_t c3 = __riscv_vle32_v_f32m4(&C[(i + 3) * N + j], vl);

                    for (int64_t k = k0; k < k_end; ++k) {
                        vfloat32m4_t vb = __riscv_vle32_v_f32m4(&B[k * N + j], vl);
                        c0 = __riscv_vfmacc_vf_f32m4(c0, A[(i + 0) * K + k], vb, vl);
                        c1 = __riscv_vfmacc_vf_f32m4(c1, A[(i + 1) * K + k], vb, vl);
                        c2 = __riscv_vfmacc_vf_f32m4(c2, A[(i + 2) * K + k], vb, vl);
                        c3 = __riscv_vfmacc_vf_f32m4(c3, A[(i + 3) * K + k], vb, vl);
                    }

                    __riscv_vse32_v_f32m4(&C[(i + 0) * N + j], c0, vl);
                    __riscv_vse32_v_f32m4(&C[(i + 1) * N + j], c1, vl);
                    __riscv_vse32_v_f32m4(&C[(i + 2) * N + j], c2, vl);
                    __riscv_vse32_v_f32m4(&C[(i + 3) * N + j], c3, vl);
                } else {
                    for (int64_t r = 0; r < rows; ++r) {
                        vfloat32m4_t cr = __riscv_vle32_v_f32m4(&C[(i + r) * N + j], vl);
                        for (int64_t k = k0; k < k_end; ++k) {
                            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&B[k * N + j], vl);
                            cr = __riscv_vfmacc_vf_f32m4(cr, A[(i + r) * K + k], vb, vl);
                        }
                        __riscv_vse32_v_f32m4(&C[(i + r) * N + j], cr, vl);
                    }
                }
                j += (int64_t)vl;
            }
        }
    }
}

void my_sgemm_ukernel(
    float *A_alloc, float *A_aligned, int64_t A_off, int64_t A_s0, int64_t A_s1, int64_t A_st0, int64_t A_st1,
    float *B_alloc, float *B_aligned, int64_t B_off, int64_t B_s0, int64_t B_s1, int64_t B_st0, int64_t B_st1,
    float *C_alloc, float *C_aligned, int64_t C_off, int64_t C_s0, int64_t C_s1, int64_t C_st0, int64_t C_st1,
    int64_t M, int64_t N, int64_t K) {
    (void)A_alloc; (void)A_s0; (void)A_s1; (void)A_st0; (void)A_st1;
    (void)B_alloc; (void)B_s0; (void)B_s1; (void)B_st0; (void)B_st1;
    (void)C_alloc; (void)C_s0; (void)C_s1; (void)C_st0; (void)C_st1;
    myblas_sgemm(A_aligned + A_off, B_aligned + B_off, C_aligned + C_off, M, N, K);
}
