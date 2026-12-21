#include "eml/backend/cpu/cpu_backend.hpp"

#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {

BackendInfo CpuBackend::info() const {
  BackendInfo info;
  info.type = BackendType::CPU;
  info.name = "cpu";
  info.device_name = cpu::model_name();
  if (cpu::has_avx512f())
    info.isa = "avx512f";
  else if (cpu::has_avx2())
    info.isa = cpu::has_fma() ? "avx2+fma" : "avx2";
  else
    info.isa = "scalar/sse2";
  info.device_count = 1;
  info.available = true;
  return info;
}

void CpuBackend::gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B,
                      Real beta, Mat& C) {
  linalg::detail::gemm_cpu(trans_a, trans_b, alpha, A, B, beta, C);
}

void CpuBackend::gemv(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  linalg::detail::gemv_cpu(A, x, y, alpha, beta);
}

void CpuBackend::gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  linalg::detail::gemv_transpose_cpu(A, x, y, alpha, beta);
}

Real CpuBackend::dot(const Real* a, const Real* b, Size n) { return simd::dot(a, b, n); }

void CpuBackend::axpy(Real alpha, const Real* x, Real* y, Size n) { simd::axpy(alpha, x, y, n); }

Real CpuBackend::sum(const Real* x, Size n) { return simd::sum(x, n); }

void CpuBackend::pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out) {
  distance::detail::pairwise_squared_euclidean_cpu(A, B, out);
}

}  // namespace eml
