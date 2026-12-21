#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"
#include "eml/linalg/distance.hpp"
#include "eml_test.hpp"

using namespace eml;
using namespace eml::linalg;

namespace {

Mat random_mat(Index r, Index c, std::uint64_t seed) {
  Rng rng(seed);
  Mat m(r, c);
  for (Index i = 0; i < r; ++i)
    for (Index j = 0; j < c; ++j) m(i, j) = rng.normal();
  return m;
}

}  // namespace

EML_TEST(gemm_matches_naive) {
  Mat A = random_mat(37, 23, 1);
  Mat B = random_mat(23, 19, 2);
  Mat C;
  gemm(A, B, C);
  EML_CHECK(C.rows() == 37 && C.cols() == 19);
  for (Index i = 0; i < 37; ++i)
    for (Index j = 0; j < 19; ++j) {
      Real expected = 0;
      for (Index k = 0; k < 23; ++k) expected += A(i, k) * B(k, j);
      EML_CHECK_NEAR(C(i, j), expected, 1e-10);
    }
}

EML_TEST(gemm_transposed) {
  Mat A = random_mat(23, 37, 3);
  Mat B = random_mat(23, 11, 4);
  Mat C(37, 11, Real(0));
  gemm(true, false, 1.0, A, B, 0.0, C);
  for (Index i = 0; i < 5; ++i)
    for (Index j = 0; j < 5; ++j) {
      Real expected = 0;
      for (Index k = 0; k < 23; ++k) expected += A(k, i) * B(k, j);
      EML_CHECK_NEAR(C(i, j), expected, 1e-10);
    }
}

EML_TEST(gemv_and_dot) {
  Mat A = random_mat(10, 4, 5);
  Vec x{1, 2, 3, 4};
  Vec y = gemv(A, x);
  for (Index i = 0; i < 10; ++i) {
    Real expected = 0;
    for (Index k = 0; k < 4; ++k) expected += A(i, k) * x[static_cast<Size>(k)];
    EML_CHECK_NEAR(y[static_cast<Size>(i)], expected, 1e-12);
  }
}

EML_TEST(cholesky_solve) {
  Mat A = random_mat(6, 6, 6);
  A = A.transpose();  // symmetric
  Mat B;
  gemm(A, A.transpose(), B);
  for (Index i = 0; i < 6; ++i) B(i, i) += 0.5;  // positive definite
  Mat L;
  EML_CHECK(cholesky(B, L));
  Vec x0 = {1, -2, 3, 0.5, 4, -1};
  Vec b = gemv(B, x0);
  Vec x = cholesky_solve(L, b);
  for (Size i = 0; i < x.size(); ++i) EML_CHECK_NEAR(x[i], x0[i], 1e-9);
}

EML_TEST(lu_solve) {
  Mat A = random_mat(8, 8, 8);
  for (Index i = 0; i < 8; ++i) A(i, i) += 5;
  Vec x0 = {1, 2, 3, 4, 5, 6, 7, 8};
  Vec b = gemv(A, x0);
  Vec x = solve(A, b);
  for (Size i = 0; i < x.size(); ++i) EML_CHECK_NEAR(x[i], x0[i], 1e-9);
}

EML_TEST(qr_and_lstsq) {
  Mat A = random_mat(20, 5, 9);
  Mat Q, R;
  qr(A, Q, R);
  EML_CHECK(Q.rows() == 20 && Q.cols() == 5);
  EML_CHECK(R.rows() == 5 && R.cols() == 5);
  Mat QR;
  gemm(Q, R, QR);
  for (Index i = 0; i < 20; ++i)
    for (Index j = 0; j < 5; ++j) EML_CHECK_NEAR(QR(i, j), A(i, j), 1e-10);

  Vec b = gemv(A, Vec{1, 2, 3, 4, 5});
  Vec x = lstsq(A, b);
  EML_CHECK_NEAR(x[0], 1, 1e-9);
  EML_CHECK_NEAR(x[4], 5, 1e-9);
}

EML_TEST(eigh_reconstruction) {
  Mat A = random_mat(9, 9, 11);
  Mat S;
  gemm(A, A.transpose(), S);
  Vec evals;
  Mat evecs;
  eigh(S, evals, evecs);
  // Ascending order.
  for (Size i = 1; i < evals.size(); ++i) EML_CHECK(evals[i] >= evals[i - 1]);
  // Reconstruct S = V diag(e) V^T.
  Mat D = Mat::zeros(9, 9);
  for (Index i = 0; i < 9; ++i) D(i, i) = evals[static_cast<Size>(i)];
  Mat VD, recon;
  gemm(evecs, D, VD);
  gemm(VD, evecs.transpose(), recon);
  for (Index i = 0; i < 9; ++i)
    for (Index j = 0; j < 9; ++j) EML_CHECK_NEAR(recon(i, j), S(i, j), 1e-8);
}

EML_TEST(svd_reconstruction) {
  Mat A = random_mat(13, 7, 13);
  Mat U, Vt;
  Vec S;
  svd(A, U, S, Vt);
  EML_CHECK(U.rows() == 13 && U.cols() == 7);
  EML_CHECK(Vt.rows() == 7 && Vt.cols() == 7);
  EML_CHECK(S.size() == 7u);
  for (Size i = 1; i < S.size(); ++i) EML_CHECK(S[i] <= S[i - 1]);
  Mat SD = Mat::zeros(7, 7);
  for (Index i = 0; i < 7; ++i) SD(i, i) = S[static_cast<Size>(i)];
  Mat US, recon;
  gemm(U, SD, US);
  gemm(US, Vt, recon);
  for (Index i = 0; i < 13; ++i)
    for (Index j = 0; j < 7; ++j) EML_CHECK_NEAR(recon(i, j), A(i, j), 1e-9);
}

EML_TEST(inverse_and_det) {
  Mat A = random_mat(5, 5, 17);
  for (Index i = 0; i < 5; ++i) A(i, i) += 3;
  Mat inv = inverse(A);
  Mat prod;
  gemm(A, inv, prod);
  for (Index i = 0; i < 5; ++i)
    for (Index j = 0; j < 5; ++j) EML_CHECK_NEAR(prod(i, j), i == j ? 1 : 0, 1e-9);
  EML_CHECK(std::abs(determinant(A)) > 0);
}

EML_TEST(pairwise_distances) {
  Mat A = random_mat(11, 4, 21);
  Mat B = random_mat(7, 4, 22);
  Mat D;
  distance::pairwise_squared_euclidean(A, B, D);
  for (Index i = 0; i < 11; ++i)
    for (Index j = 0; j < 7; ++j) {
      Real expected = 0;
      for (Index k = 0; k < 4; ++k) {
        const Real d = A(i, k) - B(j, k);
        expected += d * d;
      }
      EML_CHECK_NEAR(D(i, j), expected, 1e-9);
    }
}
