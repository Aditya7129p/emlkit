// Micro benchmarks for the numerical core and a few estimators.
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

#include "eml/cluster/kmeans.hpp"
#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linear_model/logistic.hpp"

using namespace eml;

namespace {

template <class F>
double time_seconds(F&& f, int repeats = 1) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i) f();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(t1 - t0).count() / repeats;
}

Mat random_matrix(Index r, Index c, std::uint64_t seed) {
  Rng rng(seed);
  Mat m(r, c);
  for (Index i = 0; i < r; ++i)
    for (Index j = 0; j < c; ++j) m(i, j) = rng.normal();
  return m;
}

void bench_gemm(Index n) {
  const Mat A = random_matrix(n, n, 1);
  const Mat B = random_matrix(n, n, 2);
  Mat C;
  const double seconds = time_seconds([&] { linalg::gemm(A, B, C); });
  const double gflops = 2.0 * static_cast<double>(n) * n * n / seconds / 1e9;
  std::cout << "gemm " << n << "x" << n << ": " << seconds * 1000 << " ms  (" << gflops << " GFLOPS)\n";
}

void bench_forest(const Mat& X, const Labels& y) {
  RandomForestClassifier forest;
  forest.set_param("n_estimators", 100);
  forest.set_param("random_state", 0);
  const double seconds = time_seconds([&] { forest.fit(X, y); });
  std::cout << "random_forest (100 trees, " << X.rows() << "x" << X.cols() << "): " << seconds * 1000
            << " ms\n";
  const double predict_s = time_seconds([&] { (void)forest.predict(X); });
  std::cout << "  predict: " << predict_s * 1000 << " ms\n";
}

void bench_kmeans(const Mat& X) {
  KMeans kmeans(10);
  kmeans.set_param("n_init", 5);
  kmeans.set_param("random_state", 0);
  const double seconds = time_seconds([&] { kmeans.fit(X); });
  std::cout << "kmeans (k=10, n_init=5, " << X.rows() << "x" << X.cols() << "): " << seconds * 1000
            << " ms  inertia=" << kmeans.inertia() << "\n";
}

void bench_logistic(const Mat& X, const Labels& y) {
  LogisticRegression model;
  model.set_param("max_iter", 100);
  const double seconds = time_seconds([&] { model.fit(X, y); });
  std::cout << "logistic_regression (" << X.rows() << "x" << X.cols() << "): " << seconds * 1000
            << " ms\n";
}

}  // namespace

int main() {
  std::cout << "cpu threads: " << num_threads() << "\n";
  bench_gemm(256);
  bench_gemm(1024);
  bench_gemm(2048);

  Rng rng(11);
  const int n = 5000, p = 30;
  Mat X(n, p);
  Labels y(n);
  for (int i = 0; i < n; ++i) {
    const int c = i % 4;
    for (int j = 0; j < p; ++j) X(i, j) = rng.normal() + (j % 4 == c ? 1.5 : 0);
    y[i] = c;
  }
  bench_forest(X, y);
  bench_kmeans(X);
  bench_logistic(X, y);
  return 0;
}
