# Roadmap

Easy Mlearning currently covers the full classical supervised/unsupervised
toolkit on CPU with a deployment path, Python bindings and a small autograd
engine. This page separates what works today from what is planned; planned
items have no timeline and no API commitment yet.

## Current coverage

| Area | Status |
|---|---|
| Estimators | 59 registered models: linear models, SGD, trees, forests, boosting, AdaBoost, isolation forest, SVM (linear, kernel, SVR, one-class), k-NN, naive Bayes, LDA/QDA, MLP, k-means, DBSCAN, agglomerative, mean shift, GMM, PCA, kernel PCA, NMF, truncated SVD, scalers, encoders, imputers, discretizer, polynomial features, feature selection, pipelines, feature union |
| Gaussian process | `GaussianProcessRegressor` with RBF, Matern, linear and white kernels (C++ API; not registered with the CLI) |
| CPU backend | AVX-512 / AVX2+FMA / scalar runtime dispatch, packed GEMM, OpenMP or `std::thread` parallelism |
| Linalg | Cholesky, LU, QR, one-sided Jacobi SVD, symmetric Jacobi eigen, L-BFGS, pairwise distances |
| Data | CSV/TSV, a Parquet subset, `DataEncoder`, binary dataset format, train/test and k-fold/stratified splits |
| Persistence | `.eml` `SavedModel` (estimator + encoding), estimator-only C API files |
| Deployment | CLI `train`/`predict`/`eval`/`inspect`, inference runtime `SavedModel`, C ABI |
| Python | ctypes + numpy bindings for supervised models, optional sklearn compatibility |
| Tensors | 2D autograd `Tensor`, layers, losses, SGD/Adam, CPU only |
| Tooling | CLI, profiling, two test stacks, examples, benchmarks, docs |

## Planned / desired

### GPU kernels

**Today:** `Device` and `GpuBackend` are the extension seams. The CUDA backend
has a kernel implementation gated behind `EML_ENABLE_CUDA` (toolkit and device
required) covering GEMM/GEMV, reductions, AXPY and pairwise distances, with
per-thread device selection (`CudaDeviceGuard`) and multi-GPU task distribution
(`multi_gpu_parallel`). Without a device it reports itself unavailable and
throws `NotSupportedError`. OpenCL is still an extension point. Tensor
operations reject GPU tensors.

**Planned:** broader GPU kernel coverage (tensor operations, more estimators)
and OpenCL kernels, so `Device::gpu()` becomes usable across the library
without changing user code. See
[architecture.md](architecture.md#extension-points) for the seam.

### Distributed training

**Today:** one process, shared-memory parallelism only.

**Planned:** multi-node/multi-process training is a longer-term item. No
distributed API exists in the headers.

### Incremental learning

**Today:** every estimator is batch-only; `fit` discards previous state.

**Planned:** `partial_fit`-style updates for models that support them (SGD,
naive Bayes, k-means warm starts, ...). Not implemented.

### Quantization

**Today:** `EML_SINGLE_PRECISION=ON` switches the whole build from `double` to
`float` (half the memory, wider SIMD). There is no per-layer or post-training
quantization.

**Planned:** per-layer quantization for the inference runtime, as noted in the
deployment section of the project README.

### More estimators

**Today:** broad classical coverage (see above).

**Planned:** manifold learning, topic models, probability calibration,
stacking/voting ensembles, and other scikit-learn-style estimators. The
estimator conventions and registry make each addition independent.

### Sparse matrices

**Today:** `Matrix<T>` is dense row-major only. Some models (MultinomialNB,
one-hot encoded data) are natural candidates for sparse input but receive dense
matrices.

**Planned:** a sparse matrix type and sparse-aware kernels.

### ONNX export

**Today:** the deployment format is the native `.eml` file.

**Planned:** ONNX export for the inference runtime, so models can be served by
existing runtimes.

### Smaller items

- Parquet reader: currently a subset (flat schemas, Snappy, v1 data pages);
  more codecs and page versions could be added.
- Agglomerative clustering keeps an O(n^2) distance matrix; a sparser
  implementation would scale further.
- Python bindings cover supervised models only; transformers and unsupervised
  models are not exposed through the C API yet.
- `GaussianProcessRegressor` is not registered in the model registry, so the
  CLI cannot train it.

## Non-goals

- No external dependencies in the core library.
- No silent backend fallback: a kernel either runs on the selected backend or
  throws.
- Numerical results must not depend on threading or SIMD dispatch.
