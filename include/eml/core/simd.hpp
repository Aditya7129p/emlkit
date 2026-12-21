#pragma once

#include <string>

#include "eml/core/types.hpp"

namespace eml {
namespace simd {

/// Dot product of two contiguous vectors.
Real dot(const Real* a, const Real* b, Size n);

/// y += alpha * x (contiguous vectors of length n).
void axpy(Real alpha, const Real* x, Real* y, Size n);

/// Sum of a contiguous vector.
Real sum(const Real* x, Size n);

/// x *= alpha.
void scale(Real alpha, Real* x, Size n);

/// Maximum / minimum element (n must be > 0).
Real max(const Real* x, Size n);
Real min(const Real* x, Size n);

/// Squared euclidean distance between two contiguous vectors.
Real squared_distance(const Real* a, const Real* b, Size n);

}  // namespace simd

namespace cpu {

/// Runtime CPU capabilities (always correct, independent of compiler flags).
bool has_avx2();
bool has_fma();
bool has_avx512f();

/// Short description of the CPU, e.g. "Intel(R) Core(TM) Ultra 5 225H".
std::string model_name();

}  // namespace cpu
}  // namespace eml
