# Python bindings

The `python/eml` package is a dependency-free `ctypes` wrapper around the C API
shared library (`libeml_c`). It needs only `numpy`; the optional
`eml.sklearn_compat` module additionally integrates with scikit-learn.

## Installation

1. Build the C API library (enabled by default with `EML_BUILD_C_API=ON`):

   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target eml_c
   ```

   This produces `build/libeml_c.so` (Linux), `libeml_c.dylib` (macOS) or
   `eml_c.dll` (Windows).

2. Install the Python package:

   ```bash
   pip install ./python            # numpy only
   pip install './python[sklearn]'  # + scikit-learn for eml.sklearn_compat
   ```

   or use it in place without installing:

   ```bash
   export PYTHONPATH=$PWD/python
   ```

3. Make the shared library discoverable. Either put it where the loader looks
   (see below) or set `EML_LIBRARY` explicitly:

   ```bash
   export EML_LIBRARY=$PWD/build/libeml_c.so
   ```

   `eml.library()` searches `EML_LIBRARY` first, then the `eml` package
   directory, its parent and grandparent, and the current working directory,
   each with the subdirectories `""`, `build`, `build/release`, `lib` and
   `Release`, for `libeml_c.so`, `libeml_c.dylib` and `eml_c.dll`.

Check the setup:

```python
import eml
print(eml.version())
print(eml.backend_name())
print(eml.backends())
```

## Model API

`eml.Model` wraps one estimator handle:

```python
import numpy as np
import eml

X = np.random.default_rng(0).normal(size=(300, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = eml.Model("random_forest_classifier", n_estimators=100, random_state=0)
model.fit(X, y)
pred = model.predict(X)             # float64 array of class labels
proba = model.predict_proba(X)      # (n, n_classes) float64 array
model.save("model.eml")
loaded = eml.Model.load("model.eml")
assert np.array_equal(pred, loaded.predict(X))
```

| Member | Description |
|---|---|
| `Model(name, **params)` | create a registered estimator and set parameters |
| `set_params(**params)` | set hyperparameters; returns `self` |
| `get_params()` | parameters you set from Python (not the C++ defaults) |
| `name()` | registry name of the estimator |
| `is_classifier()` / `is_regressor()` | task of the estimator |
| `fit(X, y)` | train; `X` is `(n, p)`, `y` labels or targets |
| `predict(X)` | predictions as a `float64` array |
| `predict_proba(X)` | class probabilities (classifiers that support it) |
| `save(path)` | write the estimator-only binary file |
| `Model.load(path)` | restore a file written by `save` |

Module-level helpers:

| Function | Description |
|---|---|
| `eml.library()` | ctypes handle of the loaded shared library |
| `eml.backend_name()` | active backend name (`"cpu"`, ...) |
| `eml.backends()` | list of dicts `{name, device, isa, available}` |
| `eml.num_threads()` / `eml.set_num_threads(n)` | thread control |
| `eml.version()` | library version string |

Errors from the C API surface as Python `RuntimeError` with the original
message (for example `"...: not fitted"`). Unknown model names raise at
construction.

## scikit-learn interoperability

`eml.sklearn_compat` provides `EmlClassifier` and `EmlRegressor` as
`BaseEstimator` + `ClassifierMixin`/`RegressorMixin`, so they work with
`GridSearchCV`, `Pipeline`, `cross_val_score`, and so on.

```python
from sklearn.model_selection import GridSearchCV
from eml.sklearn_compat import EmlClassifier

X = np.random.default_rng(1).normal(size=(300, 6))
y = (X[:, 0] - X[:, 2] > 0).astype(int)

search = GridSearchCV(
    EmlClassifier("gradient_boosting_classifier", n_estimators=50),
    {"max_depth": [2, 3]},
    cv=3,
)
search.fit(X, y)
print(search.best_params_, search.best_score_)
```

The wrapper forwards `model_name` plus arbitrary keyword parameters to
`eml.Model`, and `get_params()` exposes them so scikit-learn can clone and
reconfigure it. `EmlClassifier` records `classes_ = np.unique(y)` and returns
integer predictions; `EmlRegressor` returns real predictions.

## Limitations

- Only supervised classifiers and regressors can be trained through the C API.
  Transformers and unsupervised models (clustering, decomposition, ...) are not
  exposed to Python yet.
- Classifier labels must be integers. Encode strings first, for example with
  `sklearn.preprocessing.LabelEncoder`.
- `predict` returns `float64`; cast with `.astype(int)` for class labels.
- `get_params()` only reports parameters set from Python; the C++ defaults are
  not queried back.
- `save` writes an estimator-only file (magic `EML_ESTIMATOR`). It is not the
  `SavedModel` format produced by `eml train`, so `eml predict` cannot read it,
  and `Model.load` cannot read a CLI model file.
- `predict_proba` raises for classifiers that do not implement it (for example
  `linear_svc`).
- Files are tied to the precision (`float`/`double`) and version of the library
  that wrote them.

The C ABI itself (`include/eml/c_api.h`) is plain C and can be used from any
language with an FFI: matrices are row-major `double` arrays, labels are integers
stored as doubles, functions return `0` on success and `-1` on error with the
message in `eml_last_error()`.
