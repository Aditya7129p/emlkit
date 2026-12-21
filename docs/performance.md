# Performance

Easy Mlearning is built for speed on commodity CPUs: aligned dense storage, a
packed GEMM microkernel, runtime SIMD dispatch, histogram-based trees and
multithreading. This page explains how to measure it, what the current numbers
are, and where the library is still slower than scikit-learn.

## Methodology

All numbers below were measured on:

| | |
|---|---|
| CPU | Intel Core Ultra 5 225H, 14 cores |
| ISA | AVX2 + FMA (no AVX-512) |
| Build | Release (`-O3`), default flags, OpenMP enabled |
| Precision | `double` (`Real = double`) |

The microbenchmarks below are single runs on a shared machine, so treat them as
indicative. The scikit-learn comparison uses repeated runs, medians, pinned CPUs
and controlled thread pools (see its own methodology section).

## Running the benchmarks

Two benchmark programs are built:

```bash
cmake --build build --target eml_benchmarks eml_gbenchmarks

./build/eml_benchmarks        # custom, no dependencies
./build/eml_gbenchmarks       # Google Benchmark
```

- `eml_benchmarks` (`benchmarks/bench_core.cpp`) prints GEMM GFLOPS for 256,
  1024 and 2048 square matrices and fit times for a 100-tree random forest,
  k-means and logistic regression on 5000 x 30 synthetic data.
- `eml_gbenchmarks` (`benchmarks/bench_gbench.cpp`) repeats GEMM at 128, 256,
  512 and 1024, random forest at 1000 and 5000 rows, and k-means and logistic
  regression at 1000 and 10000 rows. It is only built with
  `EML_WITH_GBENCH=ON` (default); Google Benchmark is fetched automatically when
  not installed.

Useful knobs:

```bash
EML_NUM_THREADS=8 ./build/eml_benchmarks
./build/eml_gbenchmarks --benchmark_filter=BM_Gemm
```

## Current numbers

| Workload | Result |
|---|---|
| GEMM 2048x2048 (double) | 75-125 GFLOPS |
| GEMM 1024x1024 (double) | 40-75 GFLOPS |
| Random forest, 100 trees, 5000x30 | ~0.27 s |
| KMeans, k=10, n_init=5, 5000x30 | ~0.17 s |
| Logistic regression, 5000x30 | ~0.03 s |

The gaps come from the CPU itself: the AVX2+FMA 6x8 microkernel is the fastest
GEMM path on this machine, while the vector kernels dispatch to AVX-512 when it
is available. Absolute numbers scale with core count and memory bandwidth.

## Tuning

| Knob | Effect |
|---|---|
| `-DEML_NATIVE_OPT=ON` | adds `-march=native` at build time on top of the runtime dispatch, letting the compiler tune all generic code for the host |
| `-DEML_USE_OPENMP=OFF` | forces the portable `std::thread` fork/join implementation |
| `EML_NUM_THREADS=N` | overrides the thread count at runtime |
| `set_num_threads(n)` | same, from C++ (`0` restores the automatic default) |
| `-DEML_SINGLE_PRECISION=ON` | `Real = float`: half the memory traffic, twice the SIMD lanes, usually faster but less precise |

```bash
cmake -S . -B build-fast -G Ninja -DCMAKE_BUILD_TYPE=Release -DEML_NATIVE_OPT=ON
cmake --build build-fast
EML_NUM_THREADS=8 ./build-fast/eml_benchmarks
```

Nested parallel regions execute serially, so wrapping the library in your own
`parallel_for` will not oversubscribe the machine.

## Precision

`EML_SINGLE_PRECISION=ON` switches `eml::Real` from `double` to `float`
everywhere (`Mat`; labels stay `int`). Because model files store raw `Real`
values, a file written by a double build cannot be read by a float build (and
vice versa): train and deploy with the same precision, or re-export the model in
the target build. Per-layer quantization is on the [roadmap](roadmap.md).

## Profiling

`include/eml/profiling/profiler.hpp` provides wall-clock timers, RSS queries and
an end-to-end model profile:

```cpp
struct ModelProfile {
  std::string model;
  Index n_samples;
  Index n_features;
  double fit_seconds;
  double predict_seconds;
  double predict_us_per_sample;
  double throughput_samples_per_sec;
  std::uint64_t model_bytes;   // serialized size, 0 when not persistable
  std::uint64_t peak_rss;
  std::string complexity;      // rough expected cost
};
```

```cpp
eml::ModelProfile profile;
profile.model = model.name();
profile.n_samples = X.rows();
profile.n_features = X.cols();
profile.fit_seconds = fit_seconds;
profile.predict_seconds = predict_seconds;
profile.model_bytes = eml::model_size_bytes(model);
profile.peak_rss = eml::peak_rss_bytes();
profile.complexity = eml::complexity_note(model.name());
std::cout << eml::format_profile(profile);
```

`eml train` fills and prints exactly this profile after every run. Lower-level
helpers: `current_rss_bytes()`, `peak_rss_bytes()`, and `Profiler` with
`start(stage)` / `stop(stage)` / `elapsed(stage)`.

## Fresh-process memory benchmark

The RSS deltas in the comparison table are approximate. For attributable
numbers the project ships `examples/memory_benchmark.cpp` and
`scripts/run_memory_benchmark.sh`: every (dataset, model) pair is measured in a
brand-new process, so peak RSS (`VmHWM`) belongs to that model alone, and the
RSS after `fit` and after `predict` are recorded separately - which separates
temporary training allocations, persistent model memory and prediction-time
allocations from the serialized model size.

```bash
./scripts/run_memory_benchmark.sh   # writes benchmark_results/memory.csv
```

Measured on the 2400-sample training sets (Release, 14 cores):

| dataset | model | peak RSS (MB) | after fit (MB) | after predict (MB) | model (KB) |
|---|---|---|---|---|---|
| blobs_clf | logistic_regression | 6.9 | 0.5 | 0.0 | 0.3 |
| blobs_clf | decision_tree_classifier | 6.5 | 0.2 | 0.0 | 23.9 |
| blobs_clf | random_forest_classifier | 13.7 | 7.2 | 0.1 | 2356.0 |
| blobs_clf | gradient_boosting_classifier | 8.5 | 2.0 | 0.0 | 239.9 |
| blobs_clf | kneighbors_classifier | 59.7 | 0.2 | 15.6 | 206.3 |
| blobs_clf | svc | 21.6 | 11.8 | 0.0 | 244.0 |
| blobs_clf | mlp_classifier | 10.4 | 4.0 | 0.0 | 13.5 |
| regression | random_forest_regressor | 26.9 | 19.3 | 0.0 | 13058.0 |
| regression | kneighbors_regressor | 75.8 | 0.4 | 2.8 | 393.8 |
| regression | svr | 52.3 | 0.7 | 0.0 | 393.9 |
| regression | mlp_regressor | 10.6 | 3.0 | 0.0 | 19.7 |

Reading it: k-NN has the largest footprint because it keeps the training set and
distance blocks (prediction alone allocates up to ~16 MB), SVR holds a kernel
cache, and everything else is in the single-digit MB range. The peak includes
the CSV loader's temporary allocations, which explains why even tiny models
show ~6.5 MB peaks.

## Easy Mlearning vs scikit-learn



The comparison is a reproducible benchmark harness, not a one-off script. It runs
identical CSVs through both implementations, controls the thread pools on both
sides, pins the process to a CPU set, repeats every model and reports medians.

### Method

- **Datasets** (`scripts/generate_datasets.py`, scikit-learn generators, fixed
  seeds): blobs classification 3000x10 (3 classes), regression 3000x20,
  high-dimensional classification 2000x100. Each is split 80/20 into shared
  train/test CSVs.
- **Thread control**: `taskset` pins the process, `EML_NUM_THREADS` /
  `OMP_NUM_THREADS` set the C++ side, `OPENBLAS_NUM_THREADS` /
  `MKL_NUM_THREADS` plus `threadpoolctl` set the Python side, and sklearn
  forests get `n_jobs=1` in single-thread mode (they default to all cores).
- **Repetition**: a warm-up run plus 3 timed runs per model; medians and
  inter-quartile ranges are reported (raise `repeats` for publication).
- **Score**: test accuracy (classification) or R² (regression) on the same split.
  With a 400-600 sample holdout the binomial standard error is ~1.5-2.5
  accuracy points, so the table also reports |Δ|/SE: values below 2 are within
  holdout noise and should not be read as a real accuracy difference.
- **Model size**: serialized bytes - the `.eml` binary format vs a Python pickle.
- **Memory**: approximate RSS delta per run (best effort, not a precise
  allocator measurement).

Run everything with:

```bash
python3 scripts/generate_datasets.py benchmark_results/data
scripts/run_comparison.sh 14 3 benchmark_results   # threads, repeats, output dir
```

The raw per-model CSVs, environment dump and generated reports are checked in
under `benchmark_results/`.

### Results

Medians over 3 repetitions on the Intel Core Ultra 5 225H (14 cores, AVX2+FMA).
Speedup = sklearn fit time / Easy Mlearning fit time (above 1 means C++ is
faster). Scores are identical across thread modes (same split, deterministic
models). The full table with raw per-run observations lives in
[sklearn_comparison.md](sklearn_comparison.md).

| dataset | model | speedup 1t | speedup 14t | score C++/sklearn |
|---|---|---|---|---|
| blobs | logistic_regression | 2.91x | 1.52x | 0.8650/0.8650 |
| blobs | decision_tree | 2.37x | 1.74x | 0.8550/0.8567 |
| blobs | random_forest | 1.65x | **14.07x** | 0.9133/0.9150 |
| blobs | gradient_boosting | **10.50x** | 3.82x | 0.9217/0.9100 |
| blobs | kneighbors | 41.27x* | 19.67x* | 0.8983/0.8983 |
| blobs | svc | 1.76x | 1.59x | 0.9217/0.9283 |
| blobs | mlp | 0.81x | 0.98x | 0.9550/0.9533 |
| regression | linear_regression | 0.96x | 2.43x | 1.0000/1.0000 |
| regression | ridge | 2.17x | 4.30x | 1.0000/1.0000 |
| regression | random_forest | 0.77x | 0.59x | 0.8575/0.8514 |
| regression | gradient_boosting | 5.22x | **10.48x** | 0.9368/0.9408 |
| regression | kneighbors | 10.85x* | 14.16x* | 0.6453/0.6453 |
| regression | svr | 1.14x | 1.88x | 0.2934/0.2934 |
| regression | mlp | 0.86x | 1.40x | 0.9967/0.9968 |
| highdim | logistic_regression | 2.02x | **7.16x** | 0.7975/0.7975 |
| highdim | decision_tree | 1.46x | 2.97x | 0.6950/0.7200 |
| highdim | random_forest | 1.19x | 3.20x | 0.8350/0.8675 |
| highdim | gradient_boosting | 5.95x | 6.22x | 0.8550/0.8625 |
| highdim | kneighbors | 5.70x* | 5.82x* | 0.9175/0.9175 |
| highdim | svc | 0.80x | 1.25x | 0.9200/0.9200 |
| highdim | mlp | **0.24x** | **0.21x** | 0.9100/0.8800 |

*k-NN fit only stores the data, so its speedup is meaningless; k-NN
*prediction* is still 2-3x slower than scikit-learn's.

What the numbers say:

- **Accuracy is at parity.** Every classification difference is within
  holdout noise (|Δ|/SE < 2 in the raw reports); no systematic gap is
  detectable on these datasets.
- **Easy Mlearning wins most training paths**, often by a wide margin:
  gradient boosting 4-10x, random forest 1.2-14x, logistic regression 2-7x,
  ridge up to 4.3x, decision trees 1.5-3x, SVC 1.3-1.8x in most modes.
- **Remaining losses**: MLP classification on 100 features (0.21-0.24x) and
  random forest regression wall-clock (0.59-0.77x, where sklearn's forests
  already use all cores). MLP regression and high-dimensional SVC are near
  parity.
- **Thread scaling**: the C++ forest gains ~9x from 14 threads while
  scikit-learn's forest barely changes (already parallel), which is why the
  multi-thread RF gap is far larger than the single-thread one. MLP scales
  poorly on both sides at these sizes.

Honest bottom line: accuracy parity, a clear advantage on tree ensembles and
boosting, parity or better on linear models and SVM, and a real gap left for
high-dimensional MLP classification. Rerun the harness on your own hardware
before quoting numbers.

### Microbenchmarks

`eml_benchmarks` and `eml_gbenchmarks` (Google Benchmark) cover the numerical
core: `./build/eml_gbenchmarks --benchmark_filter=BM_Gemm`.
