#pragma once

#include "eml/backend/backend.hpp"

namespace eml {

/// CPU backend: the reference implementation of every kernel, using the
/// hardware-aware SIMD layer (AVX2/AVX-512 when the CPU supports it) and
/// multithreading.
class CpuBackend : public Backend {
 public:
  BackendType type() const override { return BackendType::CPU; }
  BackendInfo info() const override;
  bool available() const override { return true; }

  void gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B, Real beta,
            Mat& C) override;
  void gemv(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) override;
  void gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) override;
  Real dot(const Real* a, const Real* b, Size n) override;
  void axpy(Real alpha, const Real* x, Real* y, Size n) override;
  Real sum(const Real* x, Size n) override;
  void pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out) override;
};

}  // namespace eml
