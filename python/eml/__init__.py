"""Easy Mlearning Python bindings.

Thin ctypes wrapper over the C API (libeml_c). Requires only numpy; the
optional eml.sklearn_compat module additionally interoperates with
scikit-learn estimators and pipelines.

Example:
    >>> import eml
    >>> m = eml.Model("random_forest_classifier", n_estimators=100)
    >>> m.fit(X, y)          # X: (n, p) float array, y: integer labels
    >>> m.predict(X)
    >>> m.save("model.eml")
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

__all__ = ["Model", "library", "backend_name", "backends", "set_num_threads", "num_threads", "version"]
__version__ = "0.1.0"

_LIB_NAMES = ("libeml_c.so", "libeml_c.dylib", "eml_c.dll")


def _candidate_paths():
    env = os.environ.get("EML_LIBRARY")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    for base in (here, here.parent, here.parent.parent, Path.cwd()):
        for sub in ("", "build", "build/release", "lib", "Release"):
            for name in _LIB_NAMES:
                yield base / sub / name


def _load_library():
    for path in _candidate_paths():
        if path.is_file():
            return ctypes.CDLL(str(path))
    raise OSError(
        "libeml_c not found: build the project (cmake --build build) or set EML_LIBRARY")


_lib = None


def library():
    """Loads (once) and returns the ctypes shared library handle."""
    global _lib
    if _lib is None:
        lib = _load_library()
        lib.eml_last_error.restype = ctypes.c_char_p
        lib.eml_backend_name.restype = ctypes.c_char_p
        lib.eml_backend_info.restype = ctypes.c_char_p
        lib.eml_version.restype = ctypes.c_char_p
        lib.eml_model_name.restype = ctypes.c_char_p
        lib.eml_model_create.restype = ctypes.c_void_p
        lib.eml_model_create.argtypes = [ctypes.c_char_p]
        lib.eml_model_free.argtypes = [ctypes.c_void_p]
        lib.eml_model_set_param.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.eml_model_set_param.restype = ctypes.c_int
        lib.eml_model_is_classifier.argtypes = [ctypes.c_void_p]
        lib.eml_model_is_classifier.restype = ctypes.c_int
        lib.eml_model_is_regressor.argtypes = [ctypes.c_void_p]
        lib.eml_model_is_regressor.restype = ctypes.c_int
        lib.eml_model_name.argtypes = [ctypes.c_void_p]
        lib.eml_model_fit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                     ctypes.c_int64, ctypes.c_void_p]
        lib.eml_model_fit.restype = ctypes.c_int
        lib.eml_model_predict.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_void_p]
        lib.eml_model_predict.restype = ctypes.c_int
        lib.eml_model_predict_proba.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                               ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p),
                                               ctypes.POINTER(ctypes.c_int64)]
        lib.eml_model_predict_proba.restype = ctypes.c_int
        lib.eml_free.argtypes = [ctypes.c_void_p]
        lib.eml_model_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.eml_model_save.restype = ctypes.c_int
        lib.eml_model_load.argtypes = [ctypes.c_char_p]
        lib.eml_model_load.restype = ctypes.c_void_p
        lib.eml_num_threads.restype = ctypes.c_int
        lib.eml_set_num_threads.argtypes = [ctypes.c_int]
        lib.eml_backend_count.restype = ctypes.c_int
        lib.eml_backend_info.argtypes = [ctypes.c_int]
        lib.eml_version.restype = ctypes.c_char_p
        _lib = lib
    return _lib


def _check(status: int):
    if status != 0:
        message = library().eml_last_error()
        raise RuntimeError(message.decode() if message else "unknown eml error")


def _double_matrix(X) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if array.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {array.shape}")
    return array


def backend_name() -> str:
    return library().eml_backend_name().decode()


def backends():
    """List of dicts describing every compiled-in backend."""
    lib = library()
    result = []
    for i in range(lib.eml_backend_count()):
        raw = lib.eml_backend_info(i)
        if not raw:
            continue
        name, device, isa, available = raw.decode().split("|")
        result.append({"name": name, "device": device, "isa": isa, "available": available == "1"})
    return result


def num_threads() -> int:
    return library().eml_num_threads()


def set_num_threads(n: int) -> None:
    library().eml_set_num_threads(int(n))


def version() -> str:
    return library().eml_version().decode()


class Model:
    """A supervised Easy Mlearning estimator (classifier or regressor)."""

    def __init__(self, name: str, **params):
        self._name = name
        lib = library()
        self._handle = lib.eml_model_create(name.encode())
        if not self._handle:
            _check(-1)
        for key, value in params.items():
            self.set_params(**{key: value})

    def __del__(self):
        if getattr(self, "_handle", None):
            library().eml_model_free(self._handle)
            self._handle = None

    def set_params(self, **params) -> "Model":
        store = self._params
        for key, value in params.items():
            if isinstance(value, bool):
                text = "true" if value else "false"
            else:
                text = str(value)
            _check(library().eml_model_set_param(self._handle, key.encode(), text.encode()))
            store[key] = value
        return self

    def get_params(self) -> dict:
        # Hyperparameters live on the C++ side; the Python wrapper keeps the
        # ones the user set (enough for sklearn-compatible cloning).
        return dict(self._params)

    @property
    def _params(self):
        if not hasattr(self, "_param_store"):
            self._param_store = {}
        return self._param_store

    def name(self) -> str:
        return library().eml_model_name(self._handle).decode()

    def is_classifier(self) -> bool:
        return library().eml_model_is_classifier(self._handle) == 1

    def is_regressor(self) -> bool:
        return library().eml_model_is_regressor(self._handle) == 1

    def fit(self, X, y) -> "Model":
        X = _double_matrix(X)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float64)).ravel()
        if y.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        _check(library().eml_model_fit(self._handle, X.ctypes.data, X.shape[0], X.shape[1],
                                      y.ctypes.data))
        return self

    def predict(self, X) -> np.ndarray:
        X = _double_matrix(X)
        out = np.empty(X.shape[0], dtype=np.float64)
        _check(library().eml_model_predict(self._handle, X.ctypes.data, X.shape[0], X.shape[1],
                                          out.ctypes.data))
        return out

    def predict_proba(self, X) -> np.ndarray:
        X = _double_matrix(X)
        ptr = ctypes.c_void_p()
        cols = ctypes.c_int64()
        _check(library().eml_model_predict_proba(self._handle, X.ctypes.data, X.shape[0],
                                                 X.shape[1], ctypes.byref(ptr), ctypes.byref(cols)))
        try:
            buffer = (ctypes.c_double * (X.shape[0] * cols.value)).from_address(ptr.value)
            return np.ctypeslib.as_array(buffer).reshape(X.shape[0], cols.value).copy()
        finally:
            library().eml_free(ptr)

    def save(self, path) -> None:
        _check(library().eml_model_save(self._handle, str(path).encode()))

    @classmethod
    def load(cls, path) -> "Model":
        handle = library().eml_model_load(str(path).encode())
        if not handle:
            _check(-1)
        model = cls.__new__(cls)
        model._handle = handle
        model._name = library().eml_model_name(handle).decode()
        return model
