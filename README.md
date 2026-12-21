# EML Kit

**EML Kit** (`eml`) is a from-scratch, dependency-free C++20 machine learning library with a
scikit-learn-style API, a pluggable execution backend (CPU today, CUDA/OpenCL as extension points),
a command line tool, and a deployment-oriented model format.

It is designed around three priorities: **performance**, **modularity**, and **future
expandability**.

## Highlights

- **Zero external dependencies.** Only the C++ standard library, threads and (optionally) OpenMP.
- **Hardware-aware execution.** The CPU backend detects AVX-512 / AVX2+FMA / scalar at runtime and
  dispatches to the best kernels from a single portable binary; `-DEML_NATIVE_OPT=ON` additionally
  tunes for the host at build time.
- **Abstract execution backend.** Algorithms perform their numerical work through the
  `eml::Backend` kernel surface (`gemm`, `gemv`, reductions, pairwise distances), never through raw
  SIMD intrinsics. Backends live under `include/eml/backend/{cpu,cuda,opencl}/`.
- **Parallel by default.** OpenMP when available, otherwise a fork/join `std::thread` pool;
  nested regions degrade to serial to avoid oversubscription.
- **A real numerical core.** Hand-written blocked/packed GEMM with an AVX2+FMA microkernel,
  Cholesky, LU, QR, one-sided Jacobi SVD, symmetric Jacobi eigendecomposition and L-BFGS.
- **Deployment-first.** `SavedModel` bundles a fitted estimator with the exact tabular encoding
  used at training time; `eml predict` is a minimal inference runtime.
- **Python bindings.** A dependency-free C API plus a ctypes/numpy package (`python/eml`) with a
  scikit-learn compatible wrapper class, installable with pip.
- **Tensors, autograd and neural networks.** A reverse-mode autodiff `Tensor`, layers
  (`Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax`, `Sequential`), losses and optimizers
  (`SGD`, `Adam`) for custom deep-learning experiments on the same backend.
- **Built-in profiling.** Fit time, inference latency, throughput, model size, peak RSS and a
  complexity estimate for every model (`eml::ModelProfile`).
- **Broad estimator coverage.** 59 models registered: linear models, trees, forests, boosting,
  SVM, MLP, naive Bayes, discriminant analysis, KNN, clustering, decomposition, preprocessing,
  encoders, feature selection, model selection and pipelines.

## Documentation

Full documentation lives in [`docs/`](docs/README.md):

- [Quickstart](docs/quickstart.md) - build, tests, CLI, first C++ and Python program
- [Estimator reference](docs/estimators.md) - every model, parameter and example
- [Real-data examples](docs/examples.md) - runnable programs on bundled datasets
- [CLI reference](docs/cli.md) - all `eml` subcommands
- [Integration guide](docs/integration.md) - embed it in apps, websites, Docker or other languages
- [Python bindings](docs/python.md) - ctypes API and scikit-learn compatibility
- [Architecture](docs/architecture.md) - layering, data flow, threading, serialization
- [Performance](docs/performance.md) - benchmarks, tuning and the sklearn comparison
- [Data handling](docs/data.md), [Tensors](docs/tensors.md), [Testing](docs/testing.md),
  [Contributing](docs/contributing.md), [Roadmap](docs/roadmap.md)

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure   # or: ./build/eml_tests
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `EML_NATIVE_OPT` | OFF | add `-march=native` |
| `EML_USE_OPENMP` | ON | use OpenMP when the compiler supports it |
| `EML_SINGLE_PRECISION` | OFF | use `float` instead of `double` (half the memory) |
| `EML_ENABLE_CUDA` | OFF | build the CUDA backend (toolkit required) |
| `EML_ENABLE_OPENCL` | OFF | build the OpenCL backend (ICD loader required) |
| `EML_WITH_GTEST` | ON | GoogleTest suite (fetched if not installed) |
| `EML_WITH_GBENCH` | ON | Google Benchmark suite (fetched if not installed) |
| `EML_BUILD_C_API` | ON | shared `libeml_c` library for language bindings |
| `EML_BUILD_CLI / TESTS / BENCHMARKS / EXAMPLES` | ON | component switches |

`EML_NUM_THREADS` overrides the thread count at runtime.

## CLI

```bash
./build/eml list-models
./build/eml backends
./build/eml train --data iris.csv --target species --model random_forest_classifier \
                  --params "n_estimators=200" --output iris.eml
./build/eml predict --model iris.eml --data new.csv --output predictions.csv --proba
./build/eml eval --model iris.eml --data test.csv
./build/eml crossval --data iris.csv --target species --model svc --cv 5
./build/eml gridsearch --data iris.csv --target species --model ridge \
                       --grid "alpha=0.0,0.1,1,10" --cv 5
./build/eml randomsearch --data iris.csv --target species --model random_forest_classifier \
                         --grid "n_estimators=50,100,200;max_depth=3,6,12" --n-iter 8
```

Inputs are `.csv`, `.tsv` or `.parquet` (numeric features are used directly, categorical
features are one-hot encoded, a categorical target is label encoded). `--task classification`
forces integer-looking targets to be treated as classes.

`eml train` prints a profile like:

```
profile: random_forest_classifier  (600 samples, 4 features)
  fit time        : 19.7 ms
  predict time    : 0.8 ms (5.3 us/sample)
  throughput      : 188000 samples/s
  model size      : 76.0 KB
  peak RSS        : 7.46 MB
  complexity      : O(trees * n log n * max_features)
```

## C++ quick start

```cpp
#include <eml/eml.hpp>

int main() {
  eml::Dataset data = eml::load_dataset("iris.csv", "species");

  auto model = std::make_unique<eml::RandomForestClassifier>();
  model->set_param("n_estimators", 200);

  const auto folds = eml::stratified_kfold_indices(data.y_class, 5, 0);
  const auto& fold = folds.front();
  model->fit(eml::take_rows(data.X, fold.train), eml::take_labels(data.y_class, fold.train));

  eml::Labels pred = model->predict(eml::take_rows(data.X, fold.test));
  return 0;
}
```

Every estimator follows the same conventions:

- `fit(X, y)` / `transform(X)` / `predict(X)` / `predict_proba(X)`
- `get_params()` / `set_param(name, value)` (the CLI and grid search use these)
- `clone()` for deep copies, `save(writer)` / `load(reader)` for persistence
- `name()` gives the registry id used by the CLI, pipelines and model files

## Python bindings

The `libeml_c` shared library exposes a plain C API; `python/eml` wraps it with
ctypes and numpy (no compilation needed on the Python side):

```python
import eml, numpy as np

X = np.random.randn(500, 4)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = eml.Model("random_forest_classifier", n_estimators=200, random_state=0)
model.fit(X, y)
print(model.predict(X)[:5])
print(model.predict_proba(X)[:2])
model.save("model.eml")

# scikit-learn interoperability (optional):
from eml.sklearn_compat import EmlClassifier
from sklearn.model_selection import GridSearchCV
search = GridSearchCV(EmlClassifier("gradient_boosting_classifier"), {"max_depth": [2, 3]}, cv=3)
search.fit(X, y)
```

See `python/README.md` for details.

## Deployment

- **Inference runtime**: `SavedModel` (`eml::SavedModel`) loads a trained artifact and predicts
  directly from a `DataFrame` - the CLI's `predict`/`eval` commands are built on it, and any
  application can link the same code path.
- **Model export**: one binary `.eml` format (magic + version + estimator id + table encoding +
  estimator state). Files are portable across machines and validated on load.
- **Quantization / mixed precision**: build with `-DEML_SINGLE_PRECISION=ON` to switch `Real`
  from double to float (half the memory, twice the SIMD throughput), or keep double for training
  and export a float build for the inference runtime. Per-layer quantization is on the roadmap.
- **Minimal footprint**: the runtime needs no third-party libraries; `libeml_c` exposes it to
  Python (or any language with a C FFI).
- **Profiling**: `eml::ModelProfile` reports fit time, inference latency, throughput, model size,
  peak RSS and a complexity estimate; `eml train` prints it automatically.


## Estimators

| Family | Models (registry ids) |
|---|---|
| Linear | `linear_regression`, `ridge`, `lasso`, `elastic_net`, `logistic_regression`, `sgd_classifier`, `sgd_regressor` |
| SVM | `linear_svc`, `svc`, `svr`, `one_class_svm` |
| Trees | `decision_tree_classifier`, `decision_tree_regressor` |
| Ensembles | `random_forest_classifier/regressor`, `extra_trees_classifier/regressor`, `gradient_boosting_classifier/regressor`, `adaboost_classifier/regressor`, `isolation_forest` |
| Neighbors | `kneighbors_classifier/regressor` |
| Anomaly detection | `isolation_forest`, `one_class_svm` |
| Naive Bayes | `gaussian_nb`, `multinomial_nb`, `bernoulli_nb` |
| Discriminant | `lda`, `qda` |
| Neural nets | `mlp_classifier`, `mlp_regressor` |
| Gaussian process | `gaussian_process` |
| Clustering | `kmeans`, `dbscan`, `agglomerative`, `mean_shift`, `gaussian_mixture` |
| Decomposition | `pca`, `kernel_pca`, `nmf`, `truncated_svd` |
| Preprocessing | `standard_scaler`, `minmax_scaler`, `maxabs_scaler`, `robust_scaler`, `normalizer`, `binarizer`, `simple_imputer`, `knn_imputer`, `polynomial_features`, `one_hot_encoder`, `ordinal_encoder`, `label_encoder`, `kbins_discretizer` |
| Feature selection | `variance_threshold`, `select_k_best`, `select_percentile` |
| Meta | `classifier_pipeline`, `regressor_pipeline`, `feature_union` |

## Deep learning

`eml/tensor/` provides a reverse-mode automatic differentiation engine on top of the same
matrix/backend core:

```cpp
#include <eml/tensor/nn.hpp>
using namespace eml;

auto model = Sequential();
model.add<Linear>(2, 16);
model.add<Tanh>();
model.add<Linear>(16, 1);
model.add<Sigmoid>();
SGD optimizer(model.parameters(), /*lr=*/0.1);

for (int epoch = 0; epoch < 500; ++epoch) {
  Tensor input = Tensor::constant(X);
  Tensor target = Tensor::constant(Y);
  Tensor prediction = model.forward(input);
  Tensor loss = mse_loss(prediction, target);
  optimizer.zero_grad();
  loss.backward();
  optimizer.step();
}
```

Every `Tensor` carries a device (`eml::Device`): ops run on the CPU backend today and throw
`NotSupportedError` for GPU devices until a GPU backend is selected, so the same user code will
run on CUDA once those kernels exist.

## Architecture

```
include/eml/
  core/        Matrix, aligned memory, RNG, SIMD dispatch, thread pool, stats
  backend/     Backend interface + cpu/ cuda/ opencl/ implementations
  linalg/      BLAS-like ops, decompositions, distances, L-BFGS
  data/        DataFrame, CSV, Parquet, binary format, dataset encoding, splits
  model/       Configurable / Classifier / Regressor / Transformer, registry
  model_selection/  cross validation + grid search
  pipeline/    transformer chains ending in an estimator
  metrics/     classification / regression / clustering metrics
  profiling/   timers, RSS, model size, complexity notes
  deploy/      SavedModel (model + encoding) inference runtime
  preprocessing/, linear_model/, tree/, ensemble/, cluster/, decomposition/,
  svm/, neural_network/, naive_bayes/, discriminant/, neighbors/,
  gaussian_process/, tensor/, feature_selection/
```

**Execution model.** `eml::active_backend()` returns the best available backend (CUDA > OpenCL >
CPU). The `linalg` functions forward to it; the CPU backend implements the kernels with the
runtime-dispatched SIMD layer and the parallel primitives. GPU backends report themselves
unavailable when no device exists and throw `NotSupportedError` instead of silently falling back.

**Memory model.** Dense row-major `Matrix<T>` with 64-byte aligned storage, contiguous rows and
no hidden allocations in hot loops. Distance computations are blocked and chunked (never
materializing n×n matrices except where an API requires it), trees bin features to `uint16`
histograms, and KMeans evaluates distances in cache-sized row blocks.

**Adding an estimator.** Create `include/eml/<family>/<name>.hpp` and `src/<family>/<name>.cpp`,
implement `Classifier`, `Regressor` or `Transformer` (see `linear_model/linear.*` as the
reference), then register it in `src/model/registry.cpp`. CMake globs the sources.

**Adding a backend.** Implement `eml::Backend` (see `backend/cpu/cpu_backend.hpp`), register the
instance in `src/backend/backend.cpp`, and gate the code with a CMake option. Kernels for CUDA
belong in `src/backend/cuda/*.cu`.

## GPU execution (CUDA)

The CUDA backend is a real `Backend` implementation: tiled shared-memory GEMM, GEMV/GEMVᵀ,
reductions, AXPY and pairwise distances, with device enumeration, per-thread device selection and
multi-GPU task distribution. It is compiled only when the toolkit and a device are available:

```bash
cmake -S . -B build -DEML_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build
```

```cpp
#include <eml/backend/cuda/cuda_backend.hpp>
using namespace eml;

if (cuda_device_count() > 0) {
  BackendGuard on_gpu(BackendType::CUDA);  // every kernel call now runs on the GPU
  model->fit(X, y);                        // estimators are backend agnostic
}

// Multi-GPU: one host thread per device, tasks split across GPUs.
multi_gpu_parallel(500, [&](int device, Index begin, Index end) {
  CudaDeviceGuard guard(device);
  for (Index t = begin; t < end; ++t) train_one(t);
});
```

Notes:
- Every kernel call copies host -> device -> host, so the whole estimator set runs on the GPU
  without per-algorithm changes; a caching allocator and persistent device buffers are the next
  optimization step.
- The CUDA backend currently requires `double` builds (no `EML_SINGLE_PRECISION`).
- `multi_gpu_parallel` gives each GPU its own host thread and device context - ideal for
  embarrassingly parallel work such as forest trees, KMeans restarts or CV folds.
- This machine has no NVIDIA GPU, so the CUDA code path is compiled only on CUDA-enabled builds
  and validated by `tests/test_cuda.cpp` when hardware is present (it compares every kernel
  against the CPU backend).

## Performance

Measured on an Intel Core Ultra 5 225H (14 cores, AVX2+FMA, no AVX-512), Release build:

| Workload | Result |
|---|---|
| GEMM 2048x2048 (double) | 75-125 GFLOPS |
| GEMM 1024x1024 (double) | 40-75 GFLOPS |
| Random forest, 100 trees, 5000x30 | ~0.27 s |
| KMeans, k=10, n_init=5, 5000x30 | ~0.17 s |
| Logistic regression, 5000x30 | ~0.03 s |

Run `./build/eml_benchmarks` (custom) and `./build/eml_gbenchmarks` (Google Benchmark) to reproduce.

## C++ vs scikit-learn

`scripts/generate_datasets.py` writes shared train/test CSVs,
`examples/compare_sklearn.cpp` runs the C++ models and `scripts/compare_sklearn.py` runs the
equivalent scikit-learn models. See `docs/sklearn_comparison.md` for the latest results - in short,
prediction quality matches scikit-learn closely, several training paths are faster, and serialized
models are roughly 2x smaller.

## Testing

- GoogleTest suite (`EML_WITH_GTEST=ON`, fetched automatically if missing) or the built-in
  dependency-free test framework (`-DEML_WITH_GTEST=OFF`).
- 200+ tests covering linear algebra, data handling, every estimator family, model
  selection, pipelines, backends and persistence, plus Python binding tests under ctest.
- Sanitizer-clean: `cmake -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"` passes the suite.

## Roadmap

The backend interface, estimator conventions and registry are the extension points. Natural next
steps: a caching allocator and persistent buffers for the CUDA backend, distributed training,
incremental/online learning (`partial_fit`), per-layer quantization, sparse matrix support, more
estimators (manifold learning, topic models, calibration, stacking/voting), and ONNX export for
the inference runtime.

## License

MIT - see [LICENSE](LICENSE).
