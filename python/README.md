# Easy Mlearning Python bindings

Thin `ctypes` wrapper over the C API (`libeml_c`). Only `numpy` is required;
`eml.sklearn_compat` additionally integrates with scikit-learn
(`BaseEstimator`/`ClassifierMixin`/`RegressorMixin`, so estimators work inside
`GridSearchCV`, `Pipeline`, etc.).

## Quick start

```bash
cmake -S . -B build && cmake --build build --target eml_c
python3 -c "import sys; sys.path.insert(0, 'python'); import eml"
```

```python
import numpy as np
import eml

X = np.random.randn(500, 4)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

model = eml.Model("random_forest_classifier", n_estimators=200, random_state=0)
model.fit(X, y)
print(model.predict(X)[:5])
print(model.predict_proba(X)[:2])
model.save("model.eml")
loaded = eml.Model.load("model.eml")
```

`eml.backends()` reports the available execution backends and
`eml.set_num_threads(n)` controls threading.

## scikit-learn interoperability

```python
from sklearn.model_selection import GridSearchCV
from eml.sklearn_compat import EmlClassifier

search = GridSearchCV(EmlClassifier("gradient_boosting_classifier", n_estimators=50),
                      {"max_depth": [2, 3]}, cv=3)
search.fit(X, y)
print(search.best_params_, search.best_score_)
```

## Notes

- The shared library is located via `EML_LIBRARY`, or automatically from the
  repository build directory.
- Classifiers receive integer labels; string labels can be encoded with
  `sklearn.preprocessing.LabelEncoder` (or `eml.LabelEncoder` once exposed).
- Install with `pip install ./python` (add the `sklearn` extra for the compat
  module).
