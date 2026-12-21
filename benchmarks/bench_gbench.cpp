// Google Benchmark suite (built when Google Benchmark is available).
#include <benchmark/benchmark.h>

#include "eml/cluster/kmeans.hpp"
#include "eml/core/rng.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linear_model/logistic.hpp"

using namespace eml;

namespace {

Mat random_matrix(Index rows, Index cols, std::uint64_t seed) {
  Rng rng(seed);
  Mat m(rows, cols);
  for (Index i = 0; i < rows; ++i)
    for (Index j = 0; j < cols; ++j) m(i, j) = rng.normal();
  return m;
}

void make_classification(Index n, Index p, Mat& X, Labels& y) {
  Rng rng(7);
  X = Mat(n, p);
  y.resize(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % 4);
    for (Index j = 0; j < p; ++j) X(i, j) = rng.normal() + ((j % 4) == c ? 1.5 : 0);
    y[static_cast<Size>(i)] = c;
  }
}

void BM_Gemm(benchmark::State& state) {
  const auto n = static_cast<Index>(state.range(0));
  const Mat A = random_matrix(n, n, 1);
  const Mat B = random_matrix(n, n, 2);
  Mat C;
  for (auto _ : state) {
    linalg::gemm(A, B, C);
    benchmark::DoNotOptimize(C.data());
  }
  state.counters["GFLOPS"] = benchmark::Counter(
      static_cast<double>(2 * n * n * n), benchmark::Counter::kIsIterationInvariantRate,
      benchmark::Counter::kIs1000);
}

void BM_RandomForest(benchmark::State& state) {
  const auto n = static_cast<Index>(state.range(0));
  Mat X;
  Labels y;
  make_classification(n, 30, X, y);
  for (auto _ : state) {
    RandomForestClassifier forest;
    forest.set_param("n_estimators", 100);
    forest.set_param("random_state", 0);
    forest.fit(X, y);
    benchmark::DoNotOptimize(forest);
  }
}

void BM_KMeans(benchmark::State& state) {
  const auto n = static_cast<Index>(state.range(0));
  Rng rng(3);
  Mat X(n, 16);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < 16; ++j) X(i, j) = rng.normal();
  for (auto _ : state) {
    KMeans kmeans(10);
    kmeans.set_param("n_init", 3);
    kmeans.set_param("random_state", 0);
    kmeans.fit(X);
    benchmark::DoNotOptimize(kmeans.inertia());
  }
}

void BM_Logistic(benchmark::State& state) {
  const auto n = static_cast<Index>(state.range(0));
  Mat X;
  Labels y;
  make_classification(n, 30, X, y);
  for (auto _ : state) {
    LogisticRegression model;
    model.fit(X, y);
    benchmark::DoNotOptimize(model.coef());
  }
}

}  // namespace

BENCHMARK(BM_Gemm)->Arg(128)->Arg(256)->Arg(512)->Arg(1024);
BENCHMARK(BM_RandomForest)->Arg(1000)->Arg(5000);
BENCHMARK(BM_KMeans)->Arg(1000)->Arg(10000);
BENCHMARK(BM_Logistic)->Arg(1000)->Arg(10000);

BENCHMARK_MAIN();
