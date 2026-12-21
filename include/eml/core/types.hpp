#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace eml {

/// Signed index type used for matrix dimensions and loop indices.
using Index = std::int64_t;
/// Unsigned size type.
using Size = std::size_t;

#ifdef EML_SINGLE_PRECISION
/// Floating point scalar used across the library (float when
/// EML_SINGLE_PRECISION is defined, double otherwise).
using Real = float;
#else
using Real = double;
#endif

/// Integer class label.
using Label = int;

/// Base exception type for all Easy Mlearning errors.
class Error : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Thrown when matrix/vector shapes are incompatible.
class ShapeError : public Error {
public:
  using Error::Error;
};

/// Thrown when an estimator is used before being fitted.
class NotFittedError : public Error {
public:
  using Error::Error;
};

/// Thrown when an input value cannot be parsed or is out of range.
class ValueError : public Error {
public:
  using Error::Error;
};

/// Thrown for unsupported operations.
class NotSupportedError : public Error {
public:
  using Error::Error;
};

constexpr Real kNaN = __builtin_nan("");

inline bool is_finite(Real v) {
  return __builtin_isfinite(v);
}

inline bool is_nan(Real v) {
  return __builtin_isnan(v);
}

}  // namespace eml
