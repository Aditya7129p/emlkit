#pragma once

#include "eml/core/matrix.hpp"

namespace eml {
namespace linalg {

/// Computes the lower triangular Cholesky factor L with A = L * L^T.
/// Returns false when A is not positive definite.
bool cholesky(const Mat& A, Mat& L);

/// Solves L * L^T * x = b from a Cholesky factor.
Vec cholesky_solve(const Mat& L, const Vec& b);

/// Solves L y = b for a lower triangular L (one triangular solve instead of
/// the two needed for a full Cholesky solve).
Vec forward_substitution(const Mat& L, const Vec& b);

/// Solves L^T y = b for a lower triangular L.
Vec forward_substitution_transpose(const Mat& L, const Vec& b);

/// LU factorization with partial pivoting, in place. Pivots[i] is the row
/// swapped with row i. Returns false when the matrix is singular.
bool lu_factor(Mat& LU, std::vector<Index>& pivots);

/// Solves using a prior lu_factor() result.
Vec lu_solve_factorized(const Mat& LU, const std::vector<Index>& pivots, const Vec& b);

/// Solves A x = b via LU (throws when singular).
Vec solve(const Mat& A, const Vec& b);

/// Reduced QR factorization A = Q R (Householder).
void qr(const Mat& A, Mat& Q, Mat& R);

/// Least squares solution via QR.
Vec lstsq(const Mat& A, const Vec& b);

/// Symmetric eigendecomposition via cyclic Jacobi.
/// Eigenvalues are returned in ascending order, eigenvectors as columns.
void eigh(const Mat& A, Vec& eigenvalues, Mat& eigenvectors);

/// Thin SVD A = U * diag(S) * Vt via one-sided Jacobi.
/// S is sorted descending.
void svd(const Mat& A, Mat& U, Vec& S, Mat& Vt);

Vec svd_solve(const Mat& A, const Vec& b, Real rcond = 1e-12);

Mat inverse(const Mat& A);

Real determinant(const Mat& A);

}  // namespace linalg
}  // namespace eml
