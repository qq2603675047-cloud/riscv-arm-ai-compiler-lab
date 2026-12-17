#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void myblas_sgemm(const float *A, const float *B, float *C,
                  int64_t M, int64_t N, int64_t K);

void my_sgemm_ukernel(
    float *A_alloc, float *A_aligned, int64_t A_off, int64_t A_s0, int64_t A_s1, int64_t A_st0, int64_t A_st1,
    float *B_alloc, float *B_aligned, int64_t B_off, int64_t B_s0, int64_t B_s1, int64_t B_st0, int64_t B_st1,
    float *C_alloc, float *C_aligned, int64_t C_off, int64_t C_s0, int64_t C_s1, int64_t C_st0, int64_t C_st1,
    int64_t M, int64_t N, int64_t K);

#ifdef __cplusplus
}
#endif
