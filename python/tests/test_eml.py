#!/usr/bin/env python3
"""Tests for the eml Python bindings (run: python3 python/tests/test_eml.py)."""
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("numpy is not installed - skipping Python binding tests")
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eml  # noqa: E402


def make_classification(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X[y == 1] += 1.0
    return X, y


def test_metadata():
    assert eml.version()
    names = [b["name"] for b in eml.backends()]
    assert "cpu" in names
    assert eml.backend_name() == "cpu"
    assert eml.num_threads() >= 1


def test_classifier():
    X, y = make_classification()
    model = eml.Model("random_forest_classifier", n_estimators=50, random_state=0)
    assert model.is_classifier()
    model.fit(X, y)
    pred = model.predict(X).astype(int)
    accuracy = (pred == y).mean()
    assert accuracy > 0.9, accuracy
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-9)


def test_regressor():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
    model = eml.Model("ridge", alpha=0.001)
    assert model.is_regressor()
    model.fit(X, y)
    pred = model.predict(X)
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    assert 1 - ss_res / ss_tot > 0.99


def test_save_load(tmp_path=None):
    X, y = make_classification(seed=2)
    model = eml.Model("logistic_regression", max_iter=200)
    model.fit(X, y)
    path = "/tmp/opencode/python_model.eml"
    model.save(path)
    loaded = eml.Model.load(path)
    assert loaded.name() == "logistic_regression"
    assert np.array_equal(model.predict(X), loaded.predict(X))


def test_errors():
    model = eml.Model("ridge")
    try:
        model.predict(np.zeros((3, 2)))
    except RuntimeError as exc:
        assert "not fitted" in str(exc).lower()
    else:
        raise AssertionError("expected an error from an unfitted model")
    try:
        eml.Model("does_not_exist")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected unknown model error")


def test_sklearn_compat():
    try:
        from sklearn.model_selection import GridSearchCV

        from eml.sklearn_compat import EmlClassifier, EmlRegressor
    except ImportError as exc:
        print(f"skipping sklearn compat tests: {exc}")
        return
    X, y = make_classification(seed=3)
    search = GridSearchCV(EmlClassifier("decision_tree_classifier"),
                          {"max_depth": [2, 5]}, cv=3)
    search.fit(X, y)
    assert search.best_score_ > 0.85

    rng = np.random.default_rng(4)
    Xr = rng.normal(size=(150, 3))
    yr = Xr[:, 0] * 3 + 1
    reg = EmlRegressor("ridge", alpha=0.01).fit(Xr, yr)
    assert reg.score(Xr, yr) > 0.99


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ OK ] {name}")
    print("all python binding tests passed")
