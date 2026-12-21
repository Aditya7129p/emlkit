#include "eml/linalg/distance.hpp"

#include <algorithm>
#include <cmath>

#include "eml/backend/backend.hpp"
#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"

namespace eml {
namespace distance {

Real squared_euclidean(const Real* a, const Real* b, Index d) {
  return simd::squared_distance(a, b, static_cast<Size>(d));
}

Real euclidean(const Real* a, const Real* b, Index d) {
  return std::sqrt(squared_euclidean(a, b, d));
}

Real manhattan(const Real* a, const Real* b, Index d) {
  Real s = 0;
  for (Index i = 0; i < d; ++i) s += std::abs(a[i] - b[i]);
  return s;
}

Real cosine(const Real* a, const Real* b, Index d) {
  const Real dot = simd::dot(a, b, static_cast<Size>(d));
  const Real na = std::sqrt(simd::dot(a, a, static_cast<Size>(d)));
  const Real nb = std::sqrt(simd::dot(b, b, static_cast<Size>(d)));
  if (na == 0 || nb == 0) return 1;
  return 1 - dot / (na * nb);
}

Real chebyshev(const Real* a, const Real* b, Index d) {
  Real m = 0;
  for (Index i = 0; i < d; ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

void pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out) {
  active_backend().pairwise_squared_euclidean(A, B, out);
}

namespace detail {

void pairwise_squared_euclidean_cpu(const Mat& A, const Mat& B, Mat& out) {
  if (A.cols() != B.cols()) throw ShapeError("pairwise_squared_euclidean: dimension mismatch");
  out = Mat(A.rows(), B.rows());
  Mat bt = B.transpose();
  linalg::detail::gemm_cpu(false, false, 1.0, A, bt, 0.0, out);
  Vec norm_a(static_cast<Size>(A.rows()));
  for (Index i = 0; i < A.rows(); ++i) {
    const Real* row = A.data() + i * A.cols();
    norm_a[static_cast<Size>(i)] = simd::dot(row, row, static_cast<Size>(A.cols()));
  }
  Vec norm_b(static_cast<Size>(B.rows()));
  for (Index j = 0; j < B.rows(); ++j) {
    const Real* row = B.data() + j * B.cols();
    norm_b[static_cast<Size>(j)] = simd::dot(row, row, static_cast<Size>(B.cols()));
  }
  for (Index i = 0; i < out.rows(); ++i) {
    Real* row = out.data() + i * out.cols();
    const Real na = norm_a[static_cast<Size>(i)];
    for (Index j = 0; j < out.cols(); ++j)
      row[j] = std::max<Real>(0, na + norm_b[static_cast<Size>(j)] - 2 * row[j]);
  }
}

}  // namespace detail

void pairwise_distances(const Mat& A, const Mat& B, Mat& out, Metric metric) {
  switch (metric) {
    case Metric::Euclidean:
      pairwise_squared_euclidean(A, B, out);
      for (Index i = 0; i < out.size(); ++i) out[i] = std::sqrt(out[i]);
      break;
    case Metric::SquaredEuclidean:
      pairwise_squared_euclidean(A, B, out);
      break;
    default: {
      if (A.cols() != B.cols()) throw ShapeError("pairwise_distances: dimension mismatch");
      out = Mat(A.rows(), B.rows());
      for (Index i = 0; i < A.rows(); ++i) {
        const Real* a = A.data() + i * A.cols();
        for (Index j = 0; j < B.rows(); ++j) {
          const Real* b = B.data() + j * B.cols();
          switch (metric) {
            case Metric::Manhattan:
              out(i, j) = manhattan(a, b, A.cols());
              break;
            case Metric::Cosine:
              out(i, j) = cosine(a, b, A.cols());
              break;
            case Metric::Chebyshev:
              out(i, j) = chebyshev(a, b, A.cols());
              break;
            default:
              break;
          }
        }
      }
      break;
    }
  }
}

}  // namespace distance
}  // namespace eml
