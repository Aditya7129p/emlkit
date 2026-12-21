# Architecture

Easy Mlearning (`eml`) is a from-scratch, dependency-free C++20 machine learning
library: estimators live in `include/eml`, their implementations in `src`, and
the performance-critical kernels funnel through a small execution-backend
interface. This page describes how the pieces fit together and where to extend
them.

## Directory layout

```
EasyMlearning/
├── include/eml/            public headers (the whole API)
│   ├── core/               Matrix, aligned memory, RNG, SIMD dispatch, threads, stats, types
│   ├── backend/            Backend interface + cpu/, cuda/, opencl/
│   ├── linalg/             BLAS-like ops, decompositions, distances, L-BFGS
│   ├── data/               DataFrame/CSV, Parquet, binary dataset format, DataEncoder, splits
│   ├── model/              Configurable / Classifier / Regressor / Transformer, registry
│   ├── metrics/            classification, regression and clustering metrics
│   ├── model_selection/    cross validation, grid/random search
│   ├── pipeline/           transformer chains and feature unions
│   ├── profiling/          timers, RSS, model size, complexity notes
│   ├── deploy/             SavedModel inference runtime
│   ├── preprocessing/      scalers, encoders, imputers, discretizers
│   ├── feature_selection/  variance threshold, select-k-best, select-percentile
│   ├── linear_model/       OLS/ridge/lasso/elastic net, logistic regression, SGD
│   ├── tree/ ensemble/     CART trees, forests, boosting, AdaBoost, isolation forest
│   ├── svm/ neighbors/     linear/kernel SVM, one-class SVM, k-NN
│   ├── naive_bayes/ discriminant/ neural_network/ gaussian_process/
│   ├── cluster/ decomposition/ tensor/
│   ├── c_api.h             plain C ABI used by the Python bindings
│   └── eml.hpp             umbrella header including everything
├── src/                    one .cpp per estimator family (+ registry, C API)
├── cli/main.cpp            the `eml` command line tool
├── tests/                  one executable built from all tests/*.cpp
├── examples/               runnable example programs (built as eml_example_*)
├── benchmarks/             bench_core.cpp (custom) and bench_gbench.cpp (Google Benchmark)
├── python/                 ctypes bindings, sklearn compatibility layer, tests
├── scripts/                dataset generation and sklearn comparison driver
└── docs/                   this documentation
```

CMake globs `src/*.cpp` and `tests/*.cpp`, so new files are picked up without editing
`CMakeLists.txt`.

## Layering

```
 user code / CLI / Python (ctypes -> libeml_c)
        |
        v
 estimators: Classifier / Regressor / Transformer  (include/eml/<family>/)
        |
        v
 linalg wrappers: gemm, gemv, dot, axpy, sum, distances,
                  cholesky, lu, qr, eigh, svd, lbfgs
        |
        v
 eml::Backend  (abstract kernel surface, backend/backend.hpp)
        |
        +-- CPU backend  -> runtime SIMD dispatch (AVX-512 / AVX2+FMA / scalar)
        |                    + OpenMP or std::thread parallel_for
        +-- CUDA backend (extension point; unavailable without a GPU/toolkit)
        +-- OpenCL backend (extension point; unavailable without an ICD/device)
```

The rule is that algorithms never call SIMD intrinsics or `#pragma omp` directly
for their math; they call `eml::linalg` (or `eml::distance`), which forwards to
`eml::active_backend()`. Parallel loops go through `eml::parallel_for`.

## Estimator conventions

Every estimator derives from `eml::Configurable` (`include/eml/model/model.hpp`):

| Method | Purpose |
|---|---|
| `name()` | identifier stored in model files and used by pipelines (usually the registry id) |
| `get_params()` | current hyperparameters as a `ParamMap` |
| `set_param(key, value)` | set one hyperparameter; throws `ValueError` when unknown |
| `clone()` | deep copy (used by cross validation and search) |
| `save(BinaryWriter&)` / `load(BinaryReader&)` | persistence (optional; default throws `NotSupportedError`) |

On top of that, estimators implement one of the three task interfaces:

```cpp
class Classifier : public Configurable {
 public:
  virtual void fit(const Mat& X, const Labels& y) = 0;
  virtual Labels predict(const Mat& X) const = 0;
  virtual Mat predict_proba(const Mat& X) const;  // optional
  virtual bool fitted() const = 0;
};

class Regressor : public Configurable {
 public:
  virtual void fit(const Mat& X, const Vec& y) = 0;
  virtual Vec predict(const Mat& X) const = 0;
  virtual bool fitted() const = 0;
};

class Transformer : public Configurable {
 public:
  virtual void fit(const Mat& X) = 0;
  virtual Mat transform(const Mat& X) const = 0;
  virtual bool fitted() const = 0;
  Mat fit_transform(const Mat& X);  // fit() then transform()
};
```

### Labels

`Labels` is `std::vector<int>` and classifiers accept arbitrary integer labels.
The convention inside a classifier is:

1. `classes_ = unique_labels(y)` - sorted distinct labels.
2. `encode_labels(y, classes_)` maps them to `0..k-1` for training.
3. `predict` maps the internal class index back through `classes_`, so the caller
   always sees the original label values.
4. `predict_proba` columns follow the order of `classes()`.

String labels are the caller's concern: `DataEncoder` maps a categorical target
column to class ids and keeps the original names.

### Registry

`register_builtin_models()` (`src/model/registry.cpp`) registers each estimator under
a snake_case id. `create_model(id)` instantiates one, and `registered_models()`
returns the sorted ids (`std::map` ordering). The CLI, pipelines and
`SavedModel` all go through this registry. Some classes have a `name()` that
differs from their registry id (for example registry id `lda` for
`LinearDiscriminantAnalysis`, whose `name()` is `linear_discriminant_analysis`);
the registry id is what the CLI accepts.

### Inputs and errors

Estimators validate their inputs in `fit` and throw:

| Exception | When |
|---|---|
| `ValueError` | bad hyperparameter or input value |
| `ShapeError` | mismatched rows/columns |
| `NotFittedError` | `predict`/`transform` before `fit` |
| `NotSupportedError` | optional capability missing (`predict_proba`, GPU kernels, ...) |

All derive from `eml::Error`, itself a `std::runtime_error`.

## Data flow

```
CSV / TSV / Parquet
        |
        v
 DataFrame  (column-major std::vector<std::string>)
        |
        v
 DataEncoder::fit_transform
        |
        v
 Dataset { X: Mat,  y: Vec (regression),  y_class: Labels (classification),
           classes, feature_names, target_name }
        |
        v
 Classifier::fit(X, y_class) / Regressor::fit(X, y) / Transformer::fit(X)
        |
        v
 SavedModel { task, DataEncoder, fitted estimator }  --(.eml file)--> inference
```

- `read_csv` / `read_parquet` produce a `DataFrame`; the CLI accepts `.csv`,
  `.tsv`/`.tab` and `.parquet`/`.pq`.
- `DataEncoder` decides per column: numeric columns pass through, categorical
  columns become one-hot blocks. The target becomes `y` when numeric, or
  `classes`/`y_class` when categorical (or when `force_classification` is set).
- `SavedModel` stores the encoder next to the estimator so inference applies
  exactly the same encoding as training.

See [data.md](data.md) for the details.

## Memory model

- **Dense row-major matrices.** `Matrix<T>` stores a flat `std::vector<T>` with a
  64-byte aligned allocator, so rows are contiguous and SIMD loads are aligned.
  `row(i)` returns a `std::span` view with no copy. `Mat` is `Matrix<Real>`.
- **No hidden allocations in hot loops.** Estimators preallocate workspaces and
  write into them (`gemm` with a pre-sized output, blocked distance buffers).
- **Chunking.** Pairwise distance computations work on row blocks and never
  materialize a full n x n matrix except where an API requires it (for example
  agglomerative clustering keeps an O(n^2) matrix by design). k-NN processes
  query blocks of 256 rows; DBSCAN and MeanShift evaluate neighborhoods blockwise.
- **Histogram trees.** Tree splits bin each feature into at most `max_bins`
  (default 256) buckets, so split finding costs O(n · p) per depth instead of
  sorting every candidate threshold.
- **GEMM blocking.** The CPU GEMM uses packed panels (`MC=96`, `KC=256`,
  `NC=1024`) and a 6x8 register-blocked AVX2+FMA microkernel.

## Threading model

`parallel_for(n, body)` in `include/eml/core/parallel.hpp`:

- Thread count: `EML_NUM_THREADS` environment variable, `set_num_threads(n)`, or
  hardware concurrency by default. `num_threads()` reports the value.
- With OpenMP available at build time (`EML_USE_OPENMP=ON`, the default when the
  compiler supports it), the loop runs as an OpenMP parallel for over
  `min(threads * 4, n)` dynamic chunks.
- Without OpenMP, a fork/join `std::thread` pool is created per call.
- `n < 8` or `n_threads <= 1` runs serially.
- Nested calls (inside an OpenMP region or an already-running `parallel_for`)
  execute serially, which avoids oversubscription and deadlocks.
- Worker exceptions are captured and rethrown by the caller.

Estimators that parallelize randomized work (forests, boosting, k-means, ...)
derive independent per-worker seeds from `random_state` via `resolve_seed`, so
results are reproducible for a fixed seed regardless of scheduling.

## Numerical core

| Component | Implementation |
|---|---|
| Vector kernels | `simd::dot/axpy/sum/scale/max/min/squared_distance` with runtime AVX-512 / AVX2+FMA / scalar dispatch |
| GEMM | packed panels + AVX2+FMA 6x8 microkernel, multithreaded over row panels |
| Cholesky / LU / QR | hand-written dense factorizations |
| SVD | one-sided Jacobi |
| Symmetric eigen | cyclic Jacobi |
| Optimizer | L-BFGS with backtracking line search; projected gradient descent |
| Random numbers | xoshiro256++ (`eml::Rng`) |

`eml::cpu::has_avx2()`, `has_fma()`, `has_avx512f()` and `model_name()` report the
runtime CPU. `-DEML_NATIVE_OPT=ON` adds `-march=native` at build time in addition
to the runtime dispatch.

## Serialization formats

All formats use `BinaryWriter`/`BinaryReader` (`include/eml/data/binary.hpp`),
which start every stream with the magic `EML1` and a `uint32` version. Fields are
written length-prefixed and read with bounds checks (`ValueError` on truncation
or corruption).

| Artifact | Contents |
|---|---|
| Estimator state (`model.save(writer)`) | hyperparameters then fitted state via `write_all`/`read_all` |
| `SavedModel` (`.eml`, CLI) | magic string `EasyMlearning model`, version, estimator id, task (`classification`/`regression`), `DataEncoder`, estimator state |
| C API estimator file | magic string `EML_ESTIMATOR`, version, estimator id, estimator state (no table encoding) |
| Dataset binary (`save_dataset`) | `X`, `y`, `y_class`, class names, feature names, target name |

Because `Real` is either `double` or `float` depending on `EML_SINGLE_PRECISION`,
model files are only portable between builds with the same precision setting.

## Tensor / autograd design

`eml::Tensor` (`include/eml/tensor/tensor.hpp`) is a handle to a graph node:

```cpp
struct Tensor::Node {
  Mat value;
  Mat grad;
  bool requires_grad = false;
  std::vector<Tensor> inputs;
  std::function<std::vector<Mat>(const Mat& upstream)> backward;
  std::string op;
  Device device = Device::cpu();
};
```

- Operations build new nodes; `backward()` walks the graph in reverse
  topological order and accumulates gradients into leaves.
- Gradients accumulate across `backward()` calls until `zero_grad()`.
- Tensors are 2D (`Mat`); there is no general n-d tensor. Broadcasting is limited
  to a 1-row operand for `operator+`.
- `detach()` creates a leaf sharing the value but not the graph.
- Layers (`Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax`, `Sequential`) own their
  parameters as leaf tensors; `parameters()` returns handles that share storage,
  so optimizers (`SGD`, `Adam`) update exactly the module's weights.
- Every tensor carries a `Device`. The CPU device is always available; GPU
  devices are an extension point and every op throws `NotSupportedError` for a
  GPU tensor until a GPU kernel surface exists.

See [tensors.md](tensors.md).

## Extension points

### Adding an estimator

1. Add `include/eml/<family>/<name>.hpp` deriving from `Classifier`,
   `Regressor`, `Transformer` or `Configurable`.
2. Implement it in `src/<family>/<name>.cpp` (`clone`, `get_params`, `set_param`,
   `save`, `load`, plus the task methods).
3. Register it in `src/model/registry.cpp`.
4. Add tests in `tests/` and document the parameters in [estimators.md](estimators.md).

A full walkthrough with a skeleton is in [contributing.md](contributing.md).

### Adding a backend

1. Implement `eml::Backend` under `include/eml/backend/<name>/` and
   `src/backend/<name>/`.
2. Return the instance from `all_backends()` in `src/backend/backend.cpp`
   (preference order: CUDA, OpenCL, CPU).
3. Gate compilation with a CMake option (`EML_ENABLE_CUDA`, `EML_ENABLE_OPENCL`)
   and link the vendor library there.
4. Report `available() == false` when no device is present; kernels must throw
   `NotSupportedError` rather than silently falling back.

### Adding a transformer

Implement `Transformer` (or `Configurable` when the input is not a `Mat`), wire
it into `PipelineBase`-based pipelines, register it, and add a test. Nested
pipeline parameters use the `step<N>__<param>` convention (`final__<param>` for
the pipeline's final estimator), which is what `get_params()`/`set_param()`
expose to grid search and the CLI.
