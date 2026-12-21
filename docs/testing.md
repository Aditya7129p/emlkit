# Testing

The project ships an extensive C++ test suite covering linear algebra, data
handling, every estimator family, model selection, pipelines, backends and
persistence, plus Python binding tests.

## Two test stacks

All test files are written against four macros from `tests/eml_test.hpp`:

| Macro | Meaning |
|---|---|
| `EML_TEST(name)` | declare a test case |
| `EML_CHECK(cond)` | assert a condition |
| `EML_CHECK_NEAR(a, b, tol)` | assert `|a - b| <= tol` |
| `EML_CHECK_THROWS(expr, ExceptionType)` | assert an expression throws |

The header maps them onto GoogleTest when `EML_WITH_GTEST` is defined and onto a
tiny built-in framework otherwise:

| Build | Stack | Notes |
|---|---|---|
| `-DEML_WITH_GTEST=ON` (default) | GoogleTest | fetched automatically (v1.15.2) when not installed; provides `main` |
| `-DEML_WITH_GTEST=OFF` | built-in | no dependencies; `tests/test_main.cpp` provides `main` |

The same test sources compile and run with both, so a test never depends on
which stack is active.

## Running the tests

```bash
# Configure and build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Through ctest (runs eml_tests and, when available, the Python bindings)
ctest --test-dir build --output-on-failure

# Or the test binary directly
./build/eml_tests
```

With GoogleTest you can filter:

```bash
./build/eml_tests --gtest_filter='EmlSuite.pipeline_classifier'
```

With the built-in runner every test runs and the output ends with
`N passed, M failed`; the process exits non-zero on failure.

The Python binding test is registered as `eml_python_bindings` when Python 3 and
`libeml_c` are available:

```bash
ctest --test-dir build -R eml_python_bindings --output-on-failure
```

or directly:

```bash
EML_LIBRARY=$PWD/build/libeml_c.so python3 python/tests/test_eml.py
```

## Writing a test

Create `tests/test_<topic>.cpp` - CMake globs `tests/*.cpp` into the single
`eml_tests` executable, so no build file changes are needed.

```cpp
#include "eml/core/rng.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

EML_TEST(ridge_recovers_a_linear_signal) {
  Rng rng(7);
  Mat X(200, 3);
  Vec y(200);
  for (Index i = 0; i < 200; ++i) {
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
    y[static_cast<Size>(i)] = 2 * X(i, 0) - X(i, 1) + 0.01 * rng.normal();
  }

  Ridge model(1e-6);
  model.fit(X, y);
  EML_CHECK(model.fitted());
  EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.99);

  EML_CHECK_THROWS(model.set_param("not_a_param", 1), ValueError);
  EML_CHECK_THROWS(Ridge().predict(X), NotFittedError);
}
```

Guidelines used throughout the suite:

- Fix every random seed (`Rng rng(seed)`, `random_state=0`) so failures are
  reproducible.
- Test both the happy path and validation errors (`ValueError`, `ShapeError`,
  `NotFittedError`, `NotSupportedError`).
- For persistable models, round-trip through `BinaryWriter`/`BinaryReader` and
  compare predictions.
- For classifiers, check that `predict_proba` rows sum to one and that
  `predict` agrees with the argmax when applicable.
- Keep new tests fast - the whole suite runs on every build.

Tests write scratch artifacts under `/tmp/opencode/` (CSV, Parquet fixtures and
serialized models), so that directory must be writable.

## Sanitizer builds

AddressSanitizer + UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan
ctest --test-dir build-asan --output-on-failure
```

The suite is sanitizer-clean. For leak hunting you can also run a single test
binary with `ASAN_OPTIONS=detect_leaks=1`.

ThreadSanitizer (data races in the parallel code; use a separate build - TSan
cannot be combined with ASan):

```bash
cmake -S . -B build-tsan -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DEML_WITH_GTEST=OFF -DEML_WITH_GBENCH=OFF \
  -DEML_BUILD_BENCHMARKS=OFF -DEML_BUILD_EXAMPLES=OFF -DEML_BUILD_CLI=OFF \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build-tsan
TSAN_OPTIONS="halt_on_error=1" ./build-tsan/eml_tests
```

Note that libgomp can report benign TSan warnings for its own internals; the
project code itself should be race-free (every worker writes disjoint ranges).

## Test layout

| File | Covers |
|---|---|
| `test_core.cpp` | Matrix, alignment, RNG, parallel_for, SIMD |
| `test_linalg.cpp` | GEMM/GEMV, Cholesky, LU, QR, eigen, SVD, distances |
| `test_backend.cpp` | backend selection, kernel parity, SIMD tails |
| `test_cuda.cpp` | CUDA device reporting and CPU/GPU kernel parity (skips without a GPU) |
| `test_estimators.cpp` | linear models, trees, scalers, CSV, dataset encoding, splits |
| `test_model_selection.cpp` | grid/random search, pipelines, feature union |
| `test_kmeans_pca.cpp` | KMeans, PCA |
| `test_ensemble.cpp` | forests, extra trees, gradient boosting |
| `test_adaboost_sgd.cpp` | AdaBoost, isolation forest, SGD |
| `test_svm_mlp.cpp` | LinearSVC, SVC, SVR, MLP |
| `test_generative.cpp` | naive Bayes, discriminant analysis, Gaussian mixture |
| `test_gmm.cpp` | Gaussian mixture: covariance types, recovery, singular data, consistency of score/BIC |
| `test_gp.cpp` | Gaussian process, kernels, marginal likelihood |
| `test_neighbors_fs.cpp` | k-NN, variance threshold, select-k-best |
| `test_cluster_decomp.cpp` | DBSCAN, agglomerative, NMF, truncated SVD |
| `test_stage1_extras.cpp` | mean shift, kernel PCA, one-class SVM |
| `test_encoders.cpp` | label/one-hot/ordinal encoders, KBinsDiscretizer |
| `test_tensor.cpp` | autograd gradient checks, layers, optimizers |
| `test_parquet.cpp` | Parquet reader on hand-crafted fixtures |
| `test_neighbors_fs.cpp` | k-NN, feature selection |
| `test_kmeans_pca.cpp` | k-means, PCA |
| `test_cluster_decomp.cpp` | DBSCAN, agglomerative, NMF, truncated SVD |
| `test_stage1_extras.cpp` | MeanShift, KernelPCA, OneClassSVM |
| `test_encoders.cpp` | LabelEncoder, OneHotEncoder, OrdinalEncoder, KBinsDiscretizer |
| `test_model_selection.cpp` | params parsing, cross validation, grid/random search, pipelines, feature union |
| `test_parquet.cpp` | the hand-built Parquet reader |
| `test_cuda.cpp` | CUDA kernels against the CPU reference (CUDA builds) |
| `test_tensor.cpp` | autograd gradients, layers, optimizers |
| `eml_test.hpp`, `test_main.cpp` | the two test stacks |
