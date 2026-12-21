#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "eml/core/matrix.hpp"
#include "eml/core/types.hpp"

namespace eml {
namespace stats {

template <class T>
T mean(const std::vector<T>& v) {
  if (v.empty()) return T(0);
  return std::accumulate(v.begin(), v.end(), T(0)) / static_cast<T>(v.size());
}

inline Real variance(const Vec& v, int ddof = 0) {
  if (v.size() <= static_cast<Size>(ddof)) return 0;
  const Real m = mean(v);
  Real s = 0;
  for (Real x : v) s += (x - m) * (x - m);
  return s / static_cast<Real>(v.size() - static_cast<Size>(ddof));
}

/// Median of a copy (does not modify the input).
inline Real median(Vec v) {
  if (v.empty()) return 0;
  const Size mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  const Real hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid - 1), v.end());
  return (v[mid - 1] + hi) / 2;
}

/// Linear-interpolation quantile (same convention as numpy's default).
inline Real quantile(Vec v, Real q) {
  if (v.empty()) return 0;
  if (q <= 0) return *std::min_element(v.begin(), v.end());
  if (q >= 1) return *std::max_element(v.begin(), v.end());
  std::sort(v.begin(), v.end());
  const Real pos = q * static_cast<Real>(v.size() - 1);
  const auto lo = static_cast<Size>(std::floor(pos));
  const auto hi = static_cast<Size>(std::ceil(pos));
  const Real frac = pos - static_cast<Real>(lo);
  return v[lo] * (1 - frac) + v[hi] * frac;
}

inline int argmax(const Vec& v) {
  if (v.empty()) throw ValueError("argmax: empty vector");
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

inline int argmin(const Vec& v) {
  if (v.empty()) throw ValueError("argmin: empty vector");
  return static_cast<int>(std::min_element(v.begin(), v.end()) - v.begin());
}

inline Real max(const Vec& v) { return v.empty() ? 0 : *std::max_element(v.begin(), v.end()); }
inline Real min(const Vec& v) { return v.empty() ? 0 : *std::min_element(v.begin(), v.end()); }

}  // namespace stats
}  // namespace eml
