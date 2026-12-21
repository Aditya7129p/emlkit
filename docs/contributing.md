# Contributing

Contributions follow the conventions already enforced by the codebase: a small
public surface in `include/eml`, implementations in `src`, everything numeric
through the backend, and a test for every behaviour.

## Building and testing

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For a sanitizer build see [testing.md](testing.md).

## Code conventions

### Naming

| Thing | Convention | Example |
|---|---|---|
| Classes / structs | PascalCase | `RandomForestClassifier`, `TreeOptions` |
| Public API methods | snake_case (scikit-learn style) | `fit`, `predict_proba`, `get_params`, `set_param` |
| Internal helpers | camelCase | `check_features`, `resolve_max_features` |
| Member variables | trailing underscore | `alpha_`, `fitted_`, `classes_` |
| Registry ids / file names | snake_case | `gradient_boosting_classifier`, `gradient_boosting.hpp` |
| Parameter names | scikit-learn names | `n_estimators`, `max_depth`, `fit_intercept` |

### Namespaces

Everything lives in `namespace eml`. Numeric sub-namespaces are
`eml::linalg`, `eml::distance`, `eml::optim`, `eml::metrics`, `eml::stats`,
`eml::simd` and `eml::cpu`. Implementation detail helpers are in nested
`detail` namespaces or a `<family>_detail` namespace (`tree_detail`).

### Errors

Use the exception hierarchy from `eml/core/types.hpp`:

| Exception | Use |
|---|---|
| `ValueError` | invalid parameter or input value |
| `ShapeError` | mismatched dimensions |
| `NotFittedError` | prediction/transform before `fit` |
| `NotSupportedError` | capability not implemented (`predict_proba`, GPU kernels, unsupported file features) |
| `Error` | everything else (I/O, internal invariants) |

Never return error codes from C++ APIs; never throw raw `std::runtime_error`
when one of the above fits.

### Headers and sources

- One header per estimator in `include/eml/<family>/`, one source in
  `src/<family>/`.
- Include what you use; the umbrella header `eml/eml.hpp` must be updated when
  you add a new header.
- CMake globs `src/*.cpp`, so a new source file needs no build change.

## Estimator checklist

Before a new estimator is ready:

- [ ] Derives from `Classifier`, `Regressor`, `Transformer` or `Configurable`.
- [ ] `name()` returns a unique snake_case id.
- [ ] `get_params()` reports every hyperparameter with its current value.
- [ ] `set_param()` accepts exactly those keys and throws `ValueError` for
      anything else (message: `<name>: unknown parameter '<key>'`).
- [ ] `clone()` is a real deep copy.
- [ ] `fit()` validates shapes and values and throws the right exceptions.
- [ ] `predict()`/`transform()` throw `NotFittedError` before `fit()` and
      `ShapeError` on a feature-count mismatch (`check_features`).
- [ ] Classifiers keep arbitrary integer labels: `unique_labels` +
      `encode_labels` internally, decode in `predict`; `predict_proba` columns
      follow `classes()`.
- [ ] `save()`/`load()` persist hyperparameters and fitted state with
      `write_all`/`read_all`; `load()` restores `fitted_ = true`.
- [ ] Registered in `src/model/registry.cpp`.
- [ ] Tested: fit/predict quality, parameter round-trip, `clone`, save/load,
      error cases.
- [ ] Documented in [estimators.md](estimators.md).

## Parameter plumbing

`ParamMap` holds `bool`, `int`, `double` or `std::string` values. Convert with
the helpers in `model.hpp`:

```cpp
ParamMap MyModel::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("max_iter", max_iter_);
  p.set("mode", mode_);            // std::string
  p.set("shuffle", shuffle_);      // bool
  return p;
}

void MyModel::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") alpha_ = as_real(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "mode") mode_ = as_string(value);
  else if (key == "shuffle") shuffle_ = as_bool(value);
  else throw ValueError("my_model: unknown parameter '" + key + "'");
}
```

Numeric strings convert automatically (`as_int("10")`), but `as_string` only
accepts an actual string value.

Composed estimators prefix nested parameters:

- pipelines: `step0__<param>`, `step1__<param>`, `final__<param>`
- feature unions: `step0__<param>`, ...

`get_params()` must expose the prefixed keys so grid search can tune them.

## Serialization

Follow the existing pattern: write every persisted field in a fixed order and
read it back in the same order.

```cpp
void MyModel::save(BinaryWriter& w) const {
  write_all(w, alpha_, max_iter_, mode_, coef_, intercept_);
}

void MyModel::load(BinaryReader& r) {
  read_all(r, alpha_, max_iter_, mode_, coef_, intercept_);
  fitted_ = true;
}
```

`write_all`/`read_all` handle `bool`, `int`, `std::uint64_t`, `Real`,
`std::string`, `Vec`, `Labels`, `Mat` and `std::vector<T>` of those. Persist
hyperparameters **and** fitted state so a loaded model predicts identically.

## Adding an estimator

### 1. Header

`include/eml/linear_model/centroid.hpp`:

```cpp
#pragma once

#include "eml/model/model.hpp"

namespace eml {

/// Nearest-centroid classifier with optional shrinkage.
class CentroidClassifier : public Classifier {
 public:
  CentroidClassifier() = default;

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "centroid_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<CentroidClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  Real shrink_ = 0.0;
  Mat centroids_;              // n_classes x n_features
  std::vector<int> classes_;   // original labels
  bool fitted_ = false;
};

}  // namespace eml
```

Add `#include "eml/linear_model/centroid.hpp"` to `include/eml/eml.hpp`.

### 2. Source

`src/linear_model/centroid.cpp`:

```cpp
#include "eml/linear_model/centroid.hpp"

#include <algorithm>
#include <limits>

namespace eml {

void CentroidClassifier::fit(const Mat& X, const Labels& y) {
  if (X.rows() == 0) throw ValueError("CentroidClassifier: empty training data");
  if (static_cast<Size>(X.rows()) != y.size())
    throw ShapeError("CentroidClassifier: X/y length mismatch");
  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("CentroidClassifier: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);

  centroids_ = Mat::zeros(static_cast<Index>(classes_.size()), X.cols());
  std::vector<int> counts(classes_.size(), 0);
  for (Index i = 0; i < X.rows(); ++i) {
    const int c = encoded[static_cast<Size>(i)];
    for (Index j = 0; j < X.cols(); ++j) centroids_(c, j) += X(i, j);
    ++counts[static_cast<Size>(c)];
  }
  for (int c = 0; c < static_cast<int>(classes_.size()); ++c)
    for (Index j = 0; j < X.cols(); ++j)
      centroids_(c, j) /= static_cast<Real>(counts[static_cast<Size>(c)]);

  // Optional shrinkage towards the global mean.
  if (shrink_ > 0) {
    Vec global(static_cast<Size>(X.cols()), 0);
    for (Index i = 0; i < X.rows(); ++i)
      for (Index j = 0; j < X.cols(); ++j) global[static_cast<Size>(j)] += X(i, j);
    for (auto& g : global) g /= static_cast<Real>(X.rows());
    for (int c = 0; c < static_cast<int>(classes_.size()); ++c)
      for (Index j = 0; j < X.cols(); ++j)
        centroids_(c, j) = (1 - shrink_) * centroids_(c, j) + shrink_ * global[static_cast<Size>(j)];
  }
  fitted_ = true;
}

Labels CentroidClassifier::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("CentroidClassifier: not fitted");
  check_features(X, centroids_.cols(), "CentroidClassifier");
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    int best = 0;
    Real best_distance = std::numeric_limits<Real>::max();
    for (int c = 0; c < static_cast<int>(classes_.size()); ++c) {
      Real d = 0;
      for (Index j = 0; j < X.cols(); ++j) {
        const Real diff = X(i, j) - centroids_(c, j);
        d += diff * diff;
      }
      if (d < best_distance) { best_distance = d; best = c; }
    }
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

ParamMap CentroidClassifier::get_params() const {
  ParamMap p;
  p.set("shrink", shrink_);
  return p;
}

void CentroidClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (key == "shrink") shrink_ = as_real(value);
  else throw ValueError("centroid_classifier: unknown parameter '" + key + "'");
}

void CentroidClassifier::save(BinaryWriter& w) const {
  write_all(w, shrink_, centroids_, classes_);
}

void CentroidClassifier::load(BinaryReader& r) {
  read_all(r, shrink_, centroids_, classes_);
  fitted_ = true;
}

}  // namespace eml
```

`predict_proba` is optional; if you implement it, return an `n x n_classes`
matrix with columns in `classes_` order and rows summing to one.

### 3. Register

In `src/model/registry.cpp`:

```cpp
#include "eml/linear_model/centroid.hpp"
// ...
register_model("centroid_classifier", &make_model<CentroidClassifier>);
```

### 4. Test

`tests/test_centroid.cpp`:

```cpp
#include "eml/core/rng.hpp"
#include "eml/linear_model/centroid.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

EML_TEST(centroid_classifier_separates_blobs) {
  Rng rng(3);
  Mat X(120, 2);
  Labels y(120);
  for (Index i = 0; i < 120; ++i) {
    const int c = static_cast<int>(i % 3);
    X(i, 0) = 5 * c + rng.normal();
    X(i, 1) = -3 * c + rng.normal();
    y[static_cast<Size>(i)] = c * 10;  // arbitrary labels
  }
  CentroidClassifier model;
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
  EML_CHECK_THROWS(model.set_param("nope", 1), ValueError);
  EML_CHECK_THROWS(CentroidClassifier().predict(X), NotFittedError);
}
```

### 5. Document

Add the model to the family table and a section in
[estimators.md](estimators.md) with defaults, a snippet and a CLI equivalent
when it is a classifier or regressor.

## Adding a transformer

Same steps, but derive from `Transformer`:

```cpp
class MyScaler : public Transformer {
 public:
  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }
  // name(), get_params(), set_param(), clone(), save(), load() ...
};
```

Transformers compose with `ClassifierPipeline`, `RegressorPipeline` and
`FeatureUnion`; nested parameters are addressed as `stepN__param`.

## Adding a backend

1. Create `include/eml/backend/<name>/<name>_backend.hpp` deriving from
   `eml::Backend` (see `backend/cpu/cpu_backend.hpp` for the full kernel
   surface).
2. Implement the kernels in `src/backend/<name>/`. CUDA sources belong in
   `.cu` files; CMake enables the CUDA language when `EML_ENABLE_CUDA=ON`.
3. Return the instance from `all_backends()` in `src/backend/backend.cpp` in
   preference order (CUDA, OpenCL, CPU).
4. `available()` must return `false` when no device is present, and every
   kernel must throw `NotSupportedError` instead of silently falling back.
5. Add a CMake option and link the vendor runtime only when enabled.
6. Add a test that the backend is reported correctly and that its kernels match
   the CPU reference (see `tests/test_backend.cpp`).

## Pull request checklist

- [ ] Builds in Release and with `-DEML_WERROR=ON`.
- [ ] `ctest` passes, including the Python test when `libeml_c` is built.
- [ ] No new external dependencies.
- [ ] Public API documented (header comments + docs).
- [ ] New registry entries appear in `eml list-models`.
- [ ] Formatting matches the surrounding code (2-space indent, lines usually
      kept near 100 columns).
