#include <atomic>
#include <numeric>
#include <thread>

#include "eml/core/matrix.hpp"
#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/simd.hpp"
#include "eml_test.hpp"

using namespace eml;

EML_TEST(matrix_basic) {
  Mat m(2, 3);
  for (Index i = 0; i < 2; ++i)
    for (Index j = 0; j < 3; ++j) m(i, j) = Real(i * 3 + j);
  EML_CHECK(m.rows() == 2 && m.cols() == 3);
  EML_CHECK(m(1, 2) == 5);
  Mat t = m.transpose();
  EML_CHECK(t.rows() == 3 && t.cols() == 2);
  EML_CHECK(t(2, 1) == 5);
  Mat b = m.block(1, 1, 1, 2);
  EML_CHECK(b(0, 0) == 4 && b(0, 1) == 5);
  EML_CHECK(m.row(0).size() == 3u);
}

EML_TEST(matrix_alignment) {
  Mat m(17, 13);
  EML_CHECK(reinterpret_cast<std::uintptr_t>(m.data()) % 64 == 0);
}

EML_TEST(rng_deterministic) {
  Rng a(123), b(123);
  for (int i = 0; i < 100; ++i) EML_CHECK(a.next_u64() == b.next_u64());
  double s = 0;
  Rng c(7);
  for (int i = 0; i < 10000; ++i) s += c.uniform();
  EML_CHECK_NEAR(s / 10000, 0.5, 0.02);
}

EML_TEST(rng_normal) {
  Rng rng(5);
  double s = 0, s2 = 0;
  const int n = 20000;
  for (int i = 0; i < n; ++i) {
    const double v = rng.normal();
    s += v;
    s2 += v * v;
  }
  EML_CHECK_NEAR(s / n, 0.0, 0.05);
  EML_CHECK_NEAR(s2 / n, 1.0, 0.05);
}

EML_TEST(parallel_for_covers_range) {
  const Index n = 10000;
  std::vector<int> hits(static_cast<Size>(n), 0);
  parallel_for(n, [&](Index b, Index e) {
    for (Index i = b; i < e; ++i) hits[static_cast<Size>(i)] += 1;
  });
  for (int h : hits) EML_CHECK(h == 1);
}

EML_TEST(parallel_for_nested) {
  std::atomic<int> count{0};
  parallel_for(64, [&](Index b, Index e) {
    for (Index i = b; i < e; ++i) {
      parallel_for(64, [&](Index nb, Index ne) {
        for (Index j = nb; j < ne; ++j) count += 1;
      });
    }
  });
  EML_CHECK(count == 64 * 64);
}

EML_TEST(simd_ops) {
  std::vector<Real> a(1000), b(1000);
  for (Size i = 0; i < a.size(); ++i) {
    a[i] = Real(i % 7) - 3;
    b[i] = Real(i % 5) - 2;
  }
  Real expected_dot = 0, expected_sum = 0;
  for (Size i = 0; i < a.size(); ++i) {
    expected_dot += a[i] * b[i];
    expected_sum += a[i];
  }
  EML_CHECK_NEAR(simd::dot(a.data(), b.data(), a.size()), expected_dot, 1e-9);
  EML_CHECK_NEAR(simd::sum(a.data(), a.size()), expected_sum, 1e-9);

  std::vector<Real> y(1000, 1);
  simd::axpy(2.5, a.data(), y.data(), y.size());
  for (Size i = 0; i < a.size(); ++i) EML_CHECK_NEAR(y[i], 1 + 2.5 * a[i], 1e-12);
}
