#include "eml/backend/backend.hpp"
#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"
#include "eml_test.hpp"

using namespace eml;

EML_TEST(backend_cpu_available) {
  Backend& cpu = cpu_backend();
  EML_CHECK(cpu.available());
  EML_CHECK(cpu.type() == BackendType::CPU);
  const auto info = cpu.info();
  EML_CHECK(!info.device_name.empty());
  EML_CHECK(info.device_count >= 1);
  EML_CHECK(!info.isa.empty());
}

EML_TEST(backend_active_default) {
  // Without a GPU the CPU backend must be active.
  EML_CHECK(active_backend().type() == BackendType::CPU);
  for (Backend* b : available_backends()) EML_CHECK(b->available());
}

EML_TEST(backend_guard_restores) {
  const BackendType before = active_backend().type();
  {
    BackendGuard guard(BackendType::CPU);
    EML_CHECK(active_backend().type() == BackendType::CPU);
  }
  EML_CHECK(active_backend().type() == before);
}

EML_TEST(backend_unavailable_throws) {
  if (!cuda_backend().available())
    EML_CHECK_THROWS(BackendGuard(BackendType::CUDA), NotSupportedError);
  if (!opencl_backend().available())
    EML_CHECK_THROWS(BackendGuard(BackendType::OpenCL), NotSupportedError);
}

EML_TEST(backend_kernels_match_reference) {
  Mat A{{1, 2}, {3, 4}};
  Mat B{{5, 6}, {7, 8}};
  Mat C(2, 2, Real(0));
  cpu_backend().gemm(false, false, 1.0, A, B, 0.0, C);
  EML_CHECK_NEAR(C(0, 0), 19, 1e-12);
  EML_CHECK_NEAR(C(0, 1), 22, 1e-12);
  EML_CHECK_NEAR(C(1, 0), 43, 1e-12);
  EML_CHECK_NEAR(C(1, 1), 50, 1e-12);

  Vec x{1, 1};
  Vec y(2);
  cpu_backend().gemv(A, x, y, 1.0, 0.0);
  EML_CHECK_NEAR(y[0], 3, 1e-12);
  EML_CHECK_NEAR(y[1], 7, 1e-12);

  EML_CHECK_NEAR(cpu_backend().dot(A.data(), B.data(), 4), 5 + 12 + 21 + 32, 1e-12);

  Vec t(2, 0);
  cpu_backend().gemv_transpose(A, x, t, 1.0, 0.0);
  EML_CHECK_NEAR(t[0], 4, 1e-12);
  EML_CHECK_NEAR(t[1], 6, 1e-12);
}

EML_TEST(simd_dispatch_tails_correct) {
  // Exercises the runtime-dispatched kernels (AVX-512/AVX2/scalar) on every
  // vector length class, including tails.
  for (Size n : {Size(0), Size(1), Size(2), Size(3), Size(4), Size(5), Size(7), Size(8), Size(9),
                 Size(15), Size(16), Size(17), Size(31), Size(33), Size(100)}) {
    std::vector<Real> a(n), b(n);
    for (Size i = 0; i < n; ++i) {
      a[i] = static_cast<Real>(i % 7) - 3;
      b[i] = static_cast<Real>(i % 5) - 2;
    }
    Real expected = 0;
    for (Size i = 0; i < n; ++i) expected += a[i] * b[i];
    EML_CHECK_NEAR(simd::dot(a.data(), b.data(), n), expected, 1e-9);

    Real expected_sum = 0;
    for (Size i = 0; i < n; ++i) expected_sum += a[i];
    EML_CHECK_NEAR(simd::sum(a.data(), n), expected_sum, 1e-9);

    std::vector<Real> y(n, 1);
    simd::axpy(2.5, a.data(), y.data(), n);
    for (Size i = 0; i < n; ++i) EML_CHECK_NEAR(y[i], 1 + 2.5 * a[i], 1e-12);
  }
}
