#pragma once

#include <memory>
#include <string>
#include <vector>

#include "eml/core/device.hpp"
#include "eml/core/matrix.hpp"

namespace eml {

/// Execution backend family.
enum class BackendType { CPU, CUDA, OpenCL };

std::string to_string(BackendType type);
BackendType parse_backend(const std::string& name);

/// Static description of a backend and its hardware.
struct BackendInfo {
  BackendType type = BackendType::CPU;
  std::string name;         // "cpu", "cuda", "opencl"
  std::string device_name;  // e.g. "Intel(R) Core(TM) Ultra 5 225H"
  std::string isa;          // cpu: "avx2+fma", gpu: "sm_86" / "OpenCL 3.0"
  int device_count = 0;
  bool available = false;
};

/// Abstract execution backend.
///
/// Every algorithm performs numerical work through this kernel surface
/// (normally via the eml::linalg wrappers), never by calling SIMD intrinsics
/// directly. The CPU backend is always available; the CUDA and OpenCL
/// backends report themselves unavailable when no device/compiler support is
/// present, and can be selected with set_active_backend() when they are.
class Backend {
 public:
  virtual ~Backend() = default;

  virtual BackendType type() const = 0;
  virtual BackendInfo info() const = 0;
  virtual bool available() const = 0;

  // --- kernel surface -------------------------------------------------------

  /// C = alpha * op(A) * op(B) + beta * C.
  virtual void gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B,
                    Real beta, Mat& C) = 0;
  /// y = alpha * A * x + beta * y.
  virtual void gemv(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) = 0;
  /// y = alpha * A^T * x + beta * y.
  virtual void gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) = 0;
  /// Dot product of two contiguous vectors.
  virtual Real dot(const Real* a, const Real* b, Size n) = 0;
  /// y += alpha * x.
  virtual void axpy(Real alpha, const Real* x, Real* y, Size n) = 0;
  /// Sum of a contiguous vector.
  virtual Real sum(const Real* x, Size n) = 0;
  /// out(i, j) = ||A.row(i) - B.row(j)||^2.
  virtual void pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out) = 0;
};

// --- backend instances ------------------------------------------------------

Backend& cpu_backend();
Backend& cuda_backend();
Backend& opencl_backend();

/// All compiled-in backends (available or not), in preference order.
std::vector<Backend*> all_backends();
/// Backends that can actually run on this machine.
std::vector<Backend*> available_backends();

/// Backend used by the numerical layer. Defaults to the best available one
/// (CUDA > OpenCL > CPU) and is process-wide.
Backend& active_backend();
void set_active_backend(BackendType type);
void set_active_backend(Backend& backend);

/// RAII switch that restores the previous backend on destruction.
class BackendGuard {
 public:
  explicit BackendGuard(BackendType type);
  explicit BackendGuard(Backend& backend);
  ~BackendGuard();
  BackendGuard(const BackendGuard&) = delete;
  BackendGuard& operator=(const BackendGuard&) = delete;

 private:
  Backend* previous_;
};

}  // namespace eml
