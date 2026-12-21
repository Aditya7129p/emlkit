#pragma once

// Internal interface between the CUDA backend host code (cuda_backend.cpp,
// compiled by the host compiler) and the kernels (cuda_kernels.cu, compiled by
// nvcc). Plain C linkage to keep the ABI trivial.

#include <cstdint>

extern "C" {

// All pointers are DEVICE pointers. lda/ldb are row strides (elements per
// row) of the row-major host matrices. Returns 0 on success, a CUDA error
// code otherwise.

int eml_cuda_gemm(int trans_a, int trans_b, double alpha, const double* dA, std::int64_t lda,
                  const double* dB, std::int64_t ldb, double beta, double* dC, std::int64_t M,
                  std::int64_t N, std::int64_t K);

int eml_cuda_gemv(const double* dA, std::int64_t lda, const double* dx, double* dy, double alpha,
                  double beta, std::int64_t M, std::int64_t N);

int eml_cuda_gemv_transpose(const double* dA, std::int64_t lda, const double* dx, double* dy,
                           double alpha, double beta, std::int64_t M, std::int64_t N);

int eml_cuda_dot(const double* da, const double* db, std::int64_t n, double* dresult);

int eml_cuda_axpy(double alpha, const double* dx, double* dy, std::int64_t n);

int eml_cuda_sum(const double* dx, std::int64_t n, double* dresult);

int eml_cuda_pairwise_sq(const double* dA, std::int64_t na, const double* dB, std::int64_t nb,
                        std::int64_t dims, double* dout);

}  // extern "C"
