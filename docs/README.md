# Easy Mlearning documentation

Easy Mlearning (`eml`) is a from-scratch, dependency-free C++20 machine learning
library with a scikit-learn-style API, a pluggable execution backend (CPU by
default, with CUDA/OpenCL extension points), a command line tool, Python
bindings and a deployment-oriented model format. It is built around three
priorities: performance, modularity and future expandability.

## What would I use it for?

- Training and evaluating classical ML models on tabular data (classification,
  regression, clustering, dimensionality reduction) with zero external
  dependencies.
- Embedding a trained model in a C++ application or service: one `.eml` file
  carries the estimator plus the exact table encoding used at training time.
- Experimenting with the numerical core: a hand-written GEMM, dense
  decompositions, an autograd tensor engine and a backend abstraction you can
  extend with GPU kernels.
- Teaching or learning how an ML library is put together - every algorithm is
  readable C++ in this repository.

## Features

- 59 registered estimators covering linear models, trees, forests, boosting,
  SVM, k-NN, naive Bayes, discriminant analysis, MLP, clustering, decomposition,
  preprocessing, encoders, feature selection, pipelines and feature unions.
- Hand-written numerical core: blocked/packed GEMM with an AVX2+FMA microkernel,
  Cholesky, LU, QR, one-sided Jacobi SVD, symmetric Jacobi eigen, L-BFGS.
- Runtime SIMD dispatch (AVX-512 / AVX2+FMA / scalar) and OpenMP or
  `std::thread` parallelism.
- CSV/TSV and a Parquet subset, a stateful `DataEncoder`, binary dataset format,
  train/test and stratified k-fold splits.
- CLI (`train`, `predict`, `eval`, `inspect`, `crossval`, `gridsearch`,
  `randomsearch`), profiling, C API and Python bindings.
- Reverse-mode autograd `Tensor`, layers, losses and SGD/Adam optimizers.
- Two test stacks (GoogleTest or built-in), sanitizer-clean.

## Documentation

| Page | Description |
|---|---|
| [quickstart.md](quickstart.md) | Build options, tests, CLI, a C++ program with CMake, Python setup |
| [architecture.md](architecture.md) | Directory layout, layering, conventions, memory/threading models, serialization, extension points |
| [estimators.md](estimators.md) | Every model: class, registry id, defaults, C++ and CLI examples |
| [examples.md](examples.md) | Real-data example programs: datasets, expected output, CLI walkthrough |
| [data.md](data.md) | DataFrame, CSV/Parquet, DataEncoder, binary datasets, splits, missing values, encoders |
| [cli.md](cli.md) | Every subcommand with options, output format and runnable examples |
| [integration.md](integration.md) | Using it from C++ apps, web services, Docker, Python and other languages |
| [python.md](python.md) | ctypes bindings, Model API, sklearn compatibility, limitations |
| [tensors.md](tensors.md) | Autograd Tensor, ops, layers, losses, optimizers, XOR example, devices |
| [performance.md](performance.md) | Benchmarking, measured numbers, tuning, profiling, sklearn comparison |
| [testing.md](testing.md) | GoogleTest vs built-in, writing tests, sanitizers, Python tests, ctest |
| [contributing.md](contributing.md) | Conventions, estimator checklist, adding estimators/transformers/backends |
| [roadmap.md](roadmap.md) | Current coverage and planned work (GPU kernels, distributed, incremental, quantization, ...) |
| [sklearn_comparison.md](sklearn_comparison.md) | Latest Easy Mlearning vs scikit-learn benchmark table |

## Five-minute quickstart

### Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Run the CLI

```bash
./build/eml backends
./build/eml list-models | head
./build/eml train --data iris.csv --target species --model random_forest_classifier \
  --params "n_estimators=100" --output iris.eml
./build/eml predict --model iris.eml --data iris.csv --output predictions.csv --proba
./build/eml eval --model iris.eml --data iris.csv
```

(`iris.csv` is created in [quickstart.md](quickstart.md) and [cli.md](cli.md).)

### First C++ program

```cpp
#include <eml/eml.hpp>
#include <iostream>

int main() {
  eml::Dataset data = eml::load_dataset("iris.csv", "species");

  eml::RandomForestClassifier forest;
  forest.set_param("n_estimators", 100);
  forest.fit(data.X, data.y_class);

  const eml::Labels prediction = forest.predict(data.X);
  std::cout << "accuracy: "
            << eml::metrics::accuracy_score(data.y_class, prediction) << "\n";
}
```

```bash
# add -fopenmp when the library was built with OpenMP
g++ -std=c++20 -O2 -Iinclude main.cpp build/libeml.a -fopenmp -pthread -o app
./app
```

or with CMake (`target_link_libraries(app PRIVATE eml::eml)`) as shown in
[quickstart.md](quickstart.md).

### First Python call

```bash
cmake --build build --target eml_c
export EML_LIBRARY=$PWD/build/libeml_c.so
export PYTHONPATH=$PWD/python
python3 -c "import eml; print(eml.version(), eml.backend_name())"
```

```python
import numpy as np
import eml

X = np.random.randn(200, 3)
y = X @ np.array([1.0, -2.0, 0.5])

model = eml.Model("ridge", alpha=0.01)
model.fit(X, y)
print(model.predict(X[:3]))
```

## Repository layout

```
include/eml/   public headers (core, backend, linalg, data, model, estimators, tensor, ...)
src/           implementations
cli/           the eml command line tool
tests/         C++ test suite
examples/      runnable examples
benchmarks/    custom and Google Benchmark suites
python/        ctypes bindings and sklearn compatibility layer
scripts/       dataset generation and sklearn comparison
docs/          this documentation
```
