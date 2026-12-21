# Quickstart

This page walks from a fresh checkout to a trained model through the CLI, a C++
program and Python.

## Requirements

- A C++20 compiler (GCC 11+, Clang 14+, MSVC 19.29+)
- CMake 3.20+
- Ninja or Make (optional)
- OpenMP (optional, enabled automatically when found)
- Python 3.9+ with numpy (only for the bindings)

No other third-party libraries are needed. GoogleTest and Google Benchmark are
fetched automatically when enabled and not installed.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Artifacts in `build/`:

| File | What |
|---|---|
| `eml` | the command line tool |
| `libeml_c.so` (`.dylib`/`.dll`) | C API shared library for bindings |
| `eml_tests` | the C++ test suite |
| `eml_benchmarks`, `eml_gbenchmarks` | micro benchmarks |
| `eml_example_*` | the example programs |

### Build options

| Option | Default | Meaning |
|---|---|---|
| `EML_NATIVE_OPT` | `OFF` | add `-march=native` for the host CPU |
| `EML_USE_OPENMP` | `ON` | use OpenMP when the compiler supports it |
| `EML_SINGLE_PRECISION` | `OFF` | `float` instead of `double` (`Real`) |
| `EML_ENABLE_CUDA` | `OFF` | build the CUDA backend (toolkit required) |
| `EML_ENABLE_OPENCL` | `OFF` | build the OpenCL backend (ICD loader required) |
| `EML_WITH_GTEST` | `ON` | GoogleTest suite (fetched if missing) |
| `EML_WITH_GBENCH` | `ON` | Google Benchmark suite (fetched if missing) |
| `EML_BUILD_C_API` | `ON` | build `libeml_c` |
| `EML_BUILD_CLI` | `ON` | build the `eml` CLI |
| `EML_BUILD_TESTS` | `ON` | build `eml_tests` |
| `EML_BUILD_BENCHMARKS` | `ON` | build the benchmark binaries |
| `EML_BUILD_EXAMPLES` | `ON` | build the example programs |
| `EML_WERROR` | `OFF` | treat warnings as errors |

Example: a lean, native-optimized build:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEML_NATIVE_OPT=ON -DEML_BUILD_BENCHMARKS=OFF -DEML_BUILD_EXAMPLES=OFF
cmake --build build
```

## Run the tests

Two interchangeable stacks:

```bash
# Default: GoogleTest (fetched automatically if not installed)
ctest --test-dir build --output-on-failure

# Dependency-free built-in framework
cmake -S . -B build-plain -G Ninja -DEML_WITH_GTEST=OFF
cmake --build build-plain
ctest --test-dir build-plain --output-on-failure
```

Both build the same `tests/*.cpp` sources; `tests/eml_test.hpp` maps the
`EML_TEST` / `EML_CHECK` macros onto whichever stack is active. The Python
binding test is registered as `eml_python_bindings` when Python 3 and
`libeml_c` are available. See [testing.md](testing.md).

## The CLI in five minutes

Create a small CSV:

```bash
cat > iris.csv <<'EOF'
sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,setosa
4.9,3.0,1.4,0.2,setosa
4.7,3.2,1.3,0.2,setosa
5.0,3.6,1.4,0.2,setosa
4.6,3.4,1.4,0.3,setosa
5.4,3.9,1.7,0.4,setosa
5.7,2.8,4.1,1.3,versicolor
5.8,2.7,4.1,1.0,versicolor
5.4,3.0,4.5,1.5,versicolor
5.7,2.9,4.2,1.3,versicolor
5.1,2.5,3.0,1.1,versicolor
5.6,2.8,4.9,2.0,versicolor
6.3,3.3,6.0,2.5,virginica
5.8,2.7,5.1,1.9,virginica
7.1,3.0,5.9,2.1,virginica
6.3,2.9,5.6,1.8,virginica
6.5,3.0,5.8,2.2,virginica
7.6,3.0,6.6,2.1,virginica
EOF
```

```bash
./build/eml backends
./build/eml list-models | head
./build/eml info --model ridge

# Train, evaluate on a holdout split and save iris.eml
./build/eml train --data iris.csv --target species --model random_forest_classifier \
  --params "n_estimators=50,random_state=0" --test-size 0.25 --output iris.eml

# Inspect the artifact
./build/eml inspect --model iris.eml

# Predict on a new table (writes predictions.csv)
./build/eml predict --model iris.eml --data iris.csv --output predictions.csv --proba

# Metrics on a labeled table
./build/eml eval --model iris.eml --data iris.csv

# Cross validation and search
./build/eml crossval --data iris.csv --target species --model logistic_regression --cv 3
./build/eml gridsearch --data iris.csv --target species --model logistic_regression \
  --grid "C=0.1,1,10" --cv 3
```

Full reference: [cli.md](cli.md).

## A C++ program from scratch

Create a project directory next to your Easy Mlearning checkout:

```
my_app/
├── CMakeLists.txt
├── main.cpp
└── iris.csv        (the CSV from above)
```

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_eml_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Only build the library itself, not its tests/tools.
set(EML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(EML_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(EML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(EML_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(EML_BUILD_C_API OFF CACHE BOOL "" FORCE)

add_subdirectory(path/to/mlearning eml_build)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE eml::eml)
```

`main.cpp`:

```cpp
#include <eml/eml.hpp>

#include <iostream>
#include <memory>

int main() {
  eml::Dataset data = eml::load_dataset("iris.csv", "species");
  std::cout << data.n_samples() << " samples, " << data.n_features()
            << " features, " << data.classes.size() << " classes\n";

  auto model = std::make_unique<eml::RandomForestClassifier>();
  model->set_param("n_estimators", 100);
  model->set_param("random_state", 0);

  const auto [train, test] = eml::train_test_split(data, 0.25, true, 42);
  model->fit(train.X, train.y_class);

  const eml::Labels prediction = model->predict(test.X);
  std::cout << "test accuracy: "
            << eml::metrics::accuracy_score(test.y_class, prediction) << "\n";
  return 0;
}
```

Build and run (from `my_app/`, so `iris.csv` is found):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/my_app
```

`#include <eml/eml.hpp>` pulls in every public header. For faster builds include
only what you use, e.g. `eml/data/dataset.hpp`, `eml/ensemble/forest.hpp` and
`eml/metrics/metrics.hpp`.

Every estimator follows the same interface: `fit`, `predict`/`transform`,
`predict_proba`, `get_params`/`set_param`, `clone`, `save`/`load`. See
[estimators.md](estimators.md).

## Python bindings

```bash
# Build the shared C API library
cmake --build build --target eml_c

# Make it discoverable
export EML_LIBRARY=$PWD/build/libeml_c.so

# Use the package in place ...
export PYTHONPATH=$PWD/python
# ... or install it:
# pip install ./python
```

First Python call:

```python
import numpy as np
import eml

print(eml.version(), eml.backend_name())

X = np.random.default_rng(0).normal(size=(200, 3))
y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * np.random.default_rng(1).normal(size=200)

model = eml.Model("ridge", alpha=0.01)
model.fit(X, y)
print(model.predict(X[:3]))
```

scikit-learn interoperability (requires scikit-learn):

```python
from sklearn.model_selection import GridSearchCV
from eml.sklearn_compat import EmlClassifier

X = np.random.default_rng(2).normal(size=(300, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

search = GridSearchCV(EmlClassifier("decision_tree_classifier"),
                      {"max_depth": [2, 5]}, cv=3)
search.fit(X, y)
print(search.best_params_, search.best_score_)
```

Full reference: [python.md](python.md).
