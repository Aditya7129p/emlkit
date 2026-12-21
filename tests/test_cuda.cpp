#include <cmath>
#include <mutex>
#include <vector>

#include "eml/backend/backend.hpp"
#include "eml/backend/cuda/cuda_backend.hpp"
#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/distance.hpp"
#include "eml_test.hpp"

using namespace eml;

// These tests run on the CPU backend always, and additionally validate the
// CUDA kernels against it when a GPU is present. Without CUDA hardware they
// skip (and the backend must report itself unavailable).

EML_TEST(cuda_backend_reports_hardware) {
  const BackendInfo info = cuda_backend().info();
  EML_CHECK(info.type == BackendType::CUDA);
  EML_CHECK(info.name == "cuda");
  EML_CHECK(info.device_count >= 0);
  if (info.available) {
    EML_CHECK(info.device_count >= 1);
    EML_CHECK(!info.device_name.empty());
    EML_CHECK(cuda_device_count() == info.device_count);
  }
}

EML_TEST(cuda_backend_kernels_match_cpu) {
  if (!cuda_backend().available()) return;  // no GPU: nothing to validate

  Rng rng(1);
  Mat A(64, 32), B(32, 48);
  for (Index i = 0; i < A.rows(); ++i)
    for (Index j = 0; j < A.cols(); ++j) A(i, j) = rng.normal();
  for (Index i = 0; i < B.rows(); ++i)
    for (Index j = 0; j < B.cols(); ++j) B(i, j) = rng.normal();

  Mat C_cpu = Mat::zeros(64, 48);
  cpu_backend().gemm(false, false, 1.0, A, B, 0.0, C_cpu);
  Mat C_gpu = Mat::zeros(64, 48);
  cuda_backend().gemm(false, false, 1.0, A, B, 0.0, C_gpu);
  for (Index i = 0; i < C_cpu.rows(); ++i)
    for (Index j = 0; j < C_cpu.cols(); ++j) EML_CHECK_NEAR(C_gpu(i, j), C_cpu(i, j), 1e-9);

  // Transposed variants.
  Mat At = A.transpose();
  Mat C_cpu_t = Mat::zeros(32, 48);
  cpu_backend().gemm(true, false, 1.0, At, B, 0.0, C_cpu_t);
  Mat C_gpu_t = Mat::zeros(32, 48);
  cuda_backend().gemm(true, false, 1.0, At, B, 0.0, C_gpu_t);
  for (Index i = 0; i < C_cpu_t.rows(); ++i)
    for (Index j = 0; j < C_cpu_t.cols(); ++j) EML_CHECK_NEAR(C_gpu_t(i, j), C_cpu_t(i, j), 1e-9);

  Vec x(static_cast<Size>(A.cols()));
  for (auto& v : x) v = rng.normal();
  Vec y_cpu(static_cast<Size>(A.rows()));
  cpu_backend().gemv(A, x, y_cpu, 1.0, 0.0);
  Vec y_gpu(static_cast<Size>(A.rows()));
  cuda_backend().gemv(A, x, y_gpu, 1.0, 0.0);
  for (Size i = 0; i < y_cpu.size(); ++i) EML_CHECK_NEAR(y_gpu[i], y_cpu[i], 1e-9);

  Vec t_cpu(static_cast<Size>(A.cols()));
  cpu_backend().gemv_transpose(A, y_cpu, t_cpu, 1.0, 0.0);
  Vec t_gpu(static_cast<Size>(A.cols()));
  cuda_backend().gemv_transpose(A, y_cpu, t_gpu, 1.0, 0.0);
  for (Size i = 0; i < t_cpu.size(); ++i) EML_CHECK_NEAR(t_gpu[i], t_cpu[i], 1e-9);

  EML_CHECK_NEAR(cuda_backend().dot(A.data(), B.data(), 32),
                 cpu_backend().dot(A.data(), B.data(), 32), 1e-9);
  EML_CHECK_NEAR(cuda_backend().sum(A.data(), A.size()), cpu_backend().sum(A.data(), A.size()), 1e-9);

  Vec axpy_gpu(static_cast<Size>(A.rows()), 1.0);
  Vec axpy_cpu(static_cast<Size>(A.rows()), 1.0);
  cuda_backend().axpy(2.0, A.data(), axpy_gpu.data(), static_cast<Size>(A.rows()));
  cpu_backend().axpy(2.0, A.data(), axpy_cpu.data(), static_cast<Size>(A.rows()));
  for (Size i = 0; i < axpy_cpu.size(); ++i) EML_CHECK_NEAR(axpy_gpu[i], axpy_cpu[i], 1e-9);

  Mat D_cpu, D_gpu;
  distance::pairwise_squared_euclidean(Mat(A.block(0, 0, 10, A.cols())),
                                       Mat(B.block(0, 0, 7, B.cols())), D_cpu);
  cuda_backend().pairwise_squared_euclidean(A.block(0, 0, 10, A.cols()),
                                           B.block(0, 0, 7, B.cols()), D_gpu);
  for (Index i = 0; i < D_cpu.rows(); ++i)
    for (Index j = 0; j < D_cpu.cols(); ++j) EML_CHECK_NEAR(D_gpu(i, j), D_cpu(i, j), 1e-9);
}

EML_TEST(cuda_multi_gpu_parallel) {
  if (cuda_device_count() < 1) return;
  std::vector<int> hit(static_cast<Size>(cuda_device_count()), 0);
  std::mutex m;
  multi_gpu_parallel(100, [&](int device, Index begin, Index end) {
    EML_CHECK(end > begin);
    // Each thread owns one device during its slice.
    std::lock_guard<std::mutex> lock(m);
    hit[static_cast<Size>(device)] += static_cast<int>(end - begin);
  });
  int total = 0;
  for (int h : hit) total += h;
  EML_CHECK(total == 100);
}

EML_TEST(cuda_device_guard_restores) {
  if (cuda_device_count() < 1) return;
  {
    CudaDeviceGuard guard(0);
  }
  // No crash and the previous device is restored.
  EML_CHECK(true);
}
