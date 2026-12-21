#pragma once

#include "eml/core/matrix.hpp"

namespace eml {
namespace distance {

enum class Metric { Euclidean, SquaredEuclidean, Manhattan, Cosine, Chebyshev };

Real squared_euclidean(const Real* a, const Real* b, Index d);
Real euclidean(const Real* a, const Real* b, Index d);
Real manhattan(const Real* a, const Real* b, Index d);
Real cosine(const Real* a, const Real* b, Index d);
Real chebyshev(const Real* a, const Real* b, Index d);

/// out(i, j) = distance(A.row(i), B.row(j)). Uses the gemm trick for the
/// euclidean family (O(n*m*d) with a fast matrix multiply).
void pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out);
void pairwise_distances(const Mat& A, const Mat& B, Mat& out, Metric metric);

namespace detail {
// CPU reference kernel (invoked by the CPU backend).
void pairwise_squared_euclidean_cpu(const Mat& A, const Mat& B, Mat& out);
}  // namespace detail

}  // namespace distance
}  // namespace eml
