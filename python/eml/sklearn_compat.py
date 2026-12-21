"""scikit-learn compatible wrappers around the Easy Mlearning C API.

    from eml.sklearn_compat import EmlClassifier
    from sklearn.model_selection import GridSearchCV

    clf = EmlClassifier("random_forest_classifier")
    GridSearchCV(clf, {"n_estimators": [50, 100]}, cv=3).fit(X, y)

Requires scikit-learn (only for this module; eml itself needs just numpy).
"""

from __future__ import annotations

import numpy as np

from . import Model

try:  # pragma: no cover - depends on the environment
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
except ImportError as exc:  # pragma: no cover
    raise ImportError("eml.sklearn_compat requires scikit-learn") from exc


class _EmlEstimator(BaseEstimator):
    """BaseEstimator glue; parameters are forwarded to the C++ model."""

    _default_model = ""

    def __init__(self, model_name=None, **params):
        self.model_name = model_name or self._default_model
        self.params = params

    # sklearn inspects __init__ signatures; expose params via get_params.
    def get_params(self, deep=True):
        out = {"model_name": self.model_name}
        out.update(self.params)
        return out

    def set_params(self, **params):
        if "model_name" in params:
            self.model_name = params.pop("model_name")
        self.params.update(params)
        return self

    def _make_model(self) -> Model:
        model = Model(self.model_name)
        if self.params:
            model.set_params(**self.params)
        return model

    def __repr__(self):
        return f"{type(self).__name__}({self.model_name}, {self.params})"


class EmlClassifier(_EmlEstimator, ClassifierMixin):
    """scikit-learn compatible classifier backed by Easy Mlearning."""

    _default_model = "random_forest_classifier"

    def fit(self, X, y):
        self.model_ = self._make_model()
        self.classes_ = np.unique(np.asarray(y))
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X).astype(int)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class EmlRegressor(_EmlEstimator, RegressorMixin):
    """scikit-learn compatible regressor backed by Easy Mlearning."""

    _default_model = "random_forest_regressor"

    def fit(self, X, y):
        self.model_ = self._make_model()
        self.model_.fit(X, np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X):
        return self.model_.predict(X)
