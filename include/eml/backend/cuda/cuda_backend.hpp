#pragma once

#include <functional>
#include <string>

#include "eml/backend/backend.hpp"

namespace eml {

/// CUDA backend.
///
/// Built only when EML_ENABLE_CUDA is set and the CUDA toolkit is found.
/// Without an NVIDIA device (or toolkit) it reports itself unavailable and
/// every kernel throws NotSupportedError.
///
/// Multi-GPU: every call runs on the CUDA device selected for the calling
/// thread (`CudaDeviceGuard`, or `multi_gpu_parallel` which pins one host
/// thread per GPU). Device memory is managed per call, so concurrent kernels
/// on different devices are safe.
class CudaBackend : public Backend {
 public:
  BackendType type() const override { return BackendType::CUDA; }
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

/// Number of CUDA devices visible to this process (0 when the backend was not
/// compiled in or no device exists).
int cuda_device_count();

/// Name of a CUDA device (throws ValueError for invalid indices).
std::string cuda_device_name(int index);

/// Selects the CUDA device for the calling thread and restores the previous
/// one on destruction. No-op when CUDA is unavailable.
class CudaDeviceGuard {
 public:
  explicit CudaDeviceGuard(int device);
  ~CudaDeviceGuard();
  CudaDeviceGuard(const CudaDeviceGuard&) = delete;
  CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

/// Runs `body(device, begin, end)` on one host thread per CUDA device,
/// splitting [0, n_tasks) across the GPUs. Use it for embarrassingly parallel
/// work (forest trees, KMeans restarts, cross-validation folds).
///
/// `body` runs on different threads and must not throw; exceptions terminate.
/// With a single device (or none) it runs inline on the current thread.
void multi_gpu_parallel(Index n_tasks,
                        const std::function<void(int device, Index begin, Index end)>& body);

}  // namespace eml
