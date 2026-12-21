#pragma once

#include "eml/core/matrix.hpp"

namespace eml {
namespace linalg {

/// C = A * B  (shape checked).
void gemm(const Mat& A, const Mat& B, Mat& C);

/// C = alpha * op(A) * op(B) + beta * C, with op(X) = X or X^T.
/// C must already have the correct shape (m x n).
void gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B, Real beta, Mat& C);

/// y = A * x.
Vec gemv(const Mat& A, const Vec& x);

/// y = alpha * A * x + beta * y.
void gemv(const Mat& A, const Vec& x, Vec& y, Real alpha = 1, Real beta = 0);

/// y = alpha * A^T * x + beta * y (A is m x n, x is m, y is n).
void gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha = 1, Real beta = 0);

Real dot(const Vec& a, const Vec& b);
void axpy(Real alpha, const Vec& x, Vec& y);
void scale(Real alpha, Vec& x);
Real norm(const Vec& v);
Real norm1(const Vec& v);
Real norm_inf(const Vec& v);

/// Outer product a * b^T.
Mat outer(const Vec& a, const Vec& b);

/// Elementwise operations.
Vec add(const Vec& a, const Vec& b);
Vec sub(const Vec& a, const Vec& b);
Vec mul(const Vec& a, const Vec& b);
Real sum(const Vec& a);
Real mean(const Vec& a);

namespace detail {
// CPU reference kernels (invoked by the CPU backend).
void gemm_cpu(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B, Real beta,
              Mat& C);
void gemv_cpu(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta);
void gemv_transpose_cpu(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta);
}  // namespace detail

}  // namespace linalg
}  // namespace eml
