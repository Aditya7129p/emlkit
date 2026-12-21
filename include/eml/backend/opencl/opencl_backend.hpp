#pragma once

#include "eml/backend/backend.hpp"

namespace eml {

/// OpenCL backend.
///
/// Built only when EML_ENABLE_OPENCL is set and an OpenCL ICD loader is
/// found. Reports unavailable when no platform/device exists. Kernels would
/// live in src/backend/opencl/ (CL source strings + enqueue helpers).
class OpenClBackend : public Backend {
 public:
  BackendType type() const override { return BackendType::OpenCL; }
  BackendInfo info() const override;
  bool available() const override;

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
