#include "eml/linalg/decomposition.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"

namespace eml {
namespace linalg {

bool cholesky(const Mat& A, Mat& L) {
  const Index n = A.rows();
  if (A.cols() != n) throw ShapeError("cholesky: matrix must be square");
  L = Mat::zeros(n, n);
  for (Index j = 0; j < n; ++j) {
    Real diag = A(j, j);
    for (Index k = 0; k < j; ++k) diag -= L(j, k) * L(j, k);
    if (diag <= 0 || !is_finite(diag)) return false;
    const Real ljj = std::sqrt(diag);
    L(j, j) = ljj;
    for (Index i = j + 1; i < n; ++i) {
      Real s = A(i, j);
      const Real* lj = L.data() + j * n;
      const Real* li = L.data() + i * n;
      s -= simd::dot(li, lj, static_cast<Size>(j));
      L(i, j) = s / ljj;
    }
  }
  return true;
}

Vec cholesky_solve(const Mat& L, const Vec& b) {
  const Index n = L.rows();
  if (static_cast<Index>(b.size()) != n) throw ShapeError("cholesky_solve: size mismatch");
  Vec y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    Real s = b[static_cast<Size>(i)];
    s -= simd::dot(L.data() + i * n, y.data(), static_cast<Size>(i));
    y[static_cast<Size>(i)] = s / L(i, i);
  }
  Vec x(static_cast<Size>(n));
  for (Index i = n - 1; i >= 0; --i) {
    Real s = y[static_cast<Size>(i)];
    for (Index k = i + 1; k < n; ++k) s -= L(k, i) * x[static_cast<Size>(k)];
    x[static_cast<Size>(i)] = s / L(i, i);
  }
  return x;
}

Vec forward_substitution(const Mat& L, const Vec& b) {
  const Index n = L.rows();
  if (L.cols() != n) throw ShapeError("forward_substitution: matrix must be square");
  if (static_cast<Index>(b.size()) != n) throw ShapeError("forward_substitution: size mismatch");
  Vec y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    Real s = b[static_cast<Size>(i)];
    s -= simd::dot(L.data() + i * n, y.data(), static_cast<Size>(i));
    y[static_cast<Size>(i)] = s / L(i, i);
  }
  return y;
}

Vec forward_substitution_transpose(const Mat& L, const Vec& b) {
  const Index n = L.rows();
  if (L.cols() != n) throw ShapeError("forward_substitution_transpose: matrix must be square");
  if (static_cast<Index>(b.size()) != n) throw ShapeError("forward_substitution_transpose: size mismatch");
  Vec y(static_cast<Size>(n));
  for (Index i = n - 1; i >= 0; --i) {
    Real s = b[static_cast<Size>(i)];
    for (Index k = i + 1; k < n; ++k) s -= L(k, i) * y[static_cast<Size>(k)];
    y[static_cast<Size>(i)] = s / L(i, i);
  }
  return y;
}

bool lu_factor(Mat& LU, std::vector<Index>& pivots) {
  const Index n = LU.rows();
  if (LU.cols() != n) throw ShapeError("lu_factor: matrix must be square");
  pivots.resize(static_cast<Size>(n));
  std::iota(pivots.begin(), pivots.end(), 0);
  for (Index k = 0; k < n; ++k) {
    Index p = k;
    Real best = std::abs(LU(k, k));
    for (Index i = k + 1; i < n; ++i) {
      const Real v = std::abs(LU(i, k));
      if (v > best) {
        best = v;
        p = i;
      }
    }
    if (best == 0 || !is_finite(best)) return false;
    if (p != k) {
      for (Index j = 0; j < n; ++j) std::swap(LU(k, j), LU(p, j));
      std::swap(pivots[static_cast<Size>(k)], pivots[static_cast<Size>(p)]);
    }
    const Real inv = 1 / LU(k, k);
    for (Index i = k + 1; i < n; ++i) {
      LU(i, k) *= inv;
      const Real lik = LU(i, k);
      if (lik != 0) {
        Real* row_i = LU.data() + i * n + k + 1;
        const Real* row_k = LU.data() + k * n + k + 1;
        simd::axpy(-lik, row_k, row_i, static_cast<Size>(n - k - 1));
      }
    }
  }
  return true;
}

Vec lu_solve_factorized(const Mat& LU, const std::vector<Index>& pivots, const Vec& b) {
  const Index n = LU.rows();
  Vec x(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) x[static_cast<Size>(i)] = b[static_cast<Size>(pivots[static_cast<Size>(i)])];
  for (Index i = 0; i < n; ++i) {
    Real s = x[static_cast<Size>(i)];
    for (Index k = 0; k < i; ++k) s -= LU(i, k) * x[static_cast<Size>(k)];
    x[static_cast<Size>(i)] = s;
  }
  for (Index i = n - 1; i >= 0; --i) {
    Real s = x[static_cast<Size>(i)];
    for (Index k = i + 1; k < n; ++k) s -= LU(i, k) * x[static_cast<Size>(k)];
    x[static_cast<Size>(i)] = s / LU(i, i);
  }
  return x;
}

Vec solve(const Mat& A, const Vec& b) {
  Mat LU = A;
  std::vector<Index> pivots;
  if (!lu_factor(LU, pivots)) throw ValueError("solve: singular matrix");
  return lu_solve_factorized(LU, pivots, b);
}

void qr(const Mat& A, Mat& Q, Mat& R) {
  const Index m = A.rows();
  const Index n = A.cols();
  const Index k = std::min(m, n);
  Mat W = A;  // working copy; below the diagonal it keeps the Householder vectors
  std::vector<Real> tau(static_cast<Size>(k), 0);
  std::vector<Real> rdiag(static_cast<Size>(k), 0);

  for (Index j = 0; j < k; ++j) {
    Real normx = 0;
    for (Index i = j; i < m; ++i) normx += W(i, j) * W(i, j);
    normx = std::sqrt(normx);
    if (normx == 0) continue;
    const Real alpha = W(j, j) > 0 ? -normx : normx;
    W(j, j) -= alpha;
    Real vnorm2 = 0;
    for (Index i = j; i < m; ++i) vnorm2 += W(i, j) * W(i, j);
    rdiag[static_cast<Size>(j)] = alpha;
    if (vnorm2 == 0) continue;
    tau[static_cast<Size>(j)] = 2 / vnorm2;
    for (Index c = j + 1; c < n; ++c) {
      Real s = 0;
      for (Index i = j; i < m; ++i) s += W(i, j) * W(i, c);
      s *= tau[static_cast<Size>(j)];
      for (Index i = j; i < m; ++i) W(i, c) -= s * W(i, j);
    }
  }

  R = Mat::zeros(k, n);
  for (Index i = 0; i < k; ++i) {
    R(i, i) = rdiag[static_cast<Size>(i)];
    for (Index j = i + 1; j < n; ++j) R(i, j) = W(i, j);
  }

  Q = Mat::zeros(m, k);
  for (Index i = 0; i < k; ++i) Q(i, i) = 1;
  for (Index j = k - 1; j >= 0; --j) {
    if (tau[static_cast<Size>(j)] == 0) continue;
    for (Index c = 0; c < k; ++c) {
      Real s = 0;
      for (Index i = j; i < m; ++i) s += W(i, j) * Q(i, c);
      s *= tau[static_cast<Size>(j)];
      for (Index i = j; i < m; ++i) Q(i, c) -= s * W(i, j);
    }
  }
}

Vec lstsq(const Mat& A, const Vec& b) {
  const Index m = A.rows();
  const Index n = A.cols();
  const Index k = std::min(m, n);
  Mat W = A;
  Vec y = b;
  std::vector<Real> rdiag(static_cast<Size>(k), 0);

  for (Index j = 0; j < k; ++j) {
    Real normx = 0;
    for (Index i = j; i < m; ++i) normx += W(i, j) * W(i, j);
    normx = std::sqrt(normx);
    if (normx == 0) continue;
    const Real alpha = W(j, j) > 0 ? -normx : normx;
    W(j, j) -= alpha;
    Real vnorm2 = 0;
    for (Index i = j; i < m; ++i) vnorm2 += W(i, j) * W(i, j);
    rdiag[static_cast<Size>(j)] = alpha;
    if (vnorm2 == 0) continue;
    const Real tauj = 2 / vnorm2;
    Real s = 0;
    for (Index i = j; i < m; ++i) s += W(i, j) * y[static_cast<Size>(i)];
    s *= tauj;
    for (Index i = j; i < m; ++i) y[static_cast<Size>(i)] -= s * W(i, j);
    for (Index c = j + 1; c < n; ++c) {
      Real t = 0;
      for (Index i = j; i < m; ++i) t += W(i, j) * W(i, c);
      t *= tauj;
      for (Index i = j; i < m; ++i) W(i, c) -= t * W(i, j);
    }
  }
  Vec x(static_cast<Size>(n), 0);
  for (Index i = k - 1; i >= 0; --i) {
    if (rdiag[static_cast<Size>(i)] == 0) continue;
    Real s = y[static_cast<Size>(i)];
    for (Index j = i + 1; j < n; ++j) s -= W(i, j) * x[static_cast<Size>(j)];
    x[static_cast<Size>(i)] = s / rdiag[static_cast<Size>(i)];
  }
  return x;
}

void eigh(const Mat& A, Vec& eigenvalues, Mat& eigenvectors) {
  const Index n = A.rows();
  if (A.cols() != n) throw ShapeError("eigh: matrix must be square");
  Mat V = Mat::eye(n);
  Mat D = A;
  // Symmetrize to be safe.
  for (Index i = 0; i < n; ++i)
    for (Index j = i + 1; j < n; ++j) D(i, j) = D(j, i) = (D(i, j) + D(j, i)) / 2;

  const Real eps = std::numeric_limits<Real>::epsilon();
  for (int sweep = 0; sweep < 100; ++sweep) {
    Real off = 0;
    for (Index p = 0; p < n; ++p)
      for (Index q = p + 1; q < n; ++q) off += D(p, q) * D(p, q);
    if (std::sqrt(off) <= eps * (1 + std::abs(D(0, 0))) * std::sqrt(Real(n))) break;
    for (Index p = 0; p < n - 1; ++p) {
      for (Index q = p + 1; q < n; ++q) {
        const Real apq = D(p, q);
        if (std::abs(apq) < 1e-300) continue;
        const Real theta = (D(q, q) - D(p, p)) / (2 * apq);
        const Real t = (theta >= 0 ? 1 : -1) / (std::abs(theta) + std::sqrt(theta * theta + 1));
        const Real c = 1 / std::sqrt(t * t + 1);
        const Real s = t * c;
        for (Index k = 0; k < n; ++k) {
          const Real dkp = D(k, p);
          const Real dkq = D(k, q);
          D(k, p) = c * dkp - s * dkq;
          D(k, q) = s * dkp + c * dkq;
        }
        for (Index k = 0; k < n; ++k) {
          const Real dpk = D(p, k);
          const Real dqk = D(q, k);
          D(p, k) = c * dpk - s * dqk;
          D(q, k) = s * dpk + c * dqk;
        }
        for (Index k = 0; k < n; ++k) {
          const Real vkp = V(k, p);
          const Real vkq = V(k, q);
          V(k, p) = c * vkp - s * vkq;
          V(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }

  std::vector<Index> order(static_cast<Size>(n));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](Index a, Index b) { return D(a, a) < D(b, b); });

  eigenvalues.resize(static_cast<Size>(n));
  eigenvectors = Mat(n, n);
  for (Index i = 0; i < n; ++i) {
    eigenvalues[static_cast<Size>(i)] = D(order[static_cast<Size>(i)], order[static_cast<Size>(i)]);
    for (Index r = 0; r < n; ++r) eigenvectors(r, i) = V(r, order[static_cast<Size>(i)]);
  }
}

void svd(const Mat& A, Mat& U, Vec& S, Mat& Vt) {
  Index m = A.rows();
  Index n = A.cols();
  bool transposed = false;
  Mat W = A;
  if (m < n) {
    W = A.transpose();
    std::swap(m, n);
    transposed = true;
  }

  Mat Uw = W;               // m x n, columns orthogonalized
  Mat V = Mat::eye(n);       // n x n
  const Real eps = std::numeric_limits<Real>::epsilon();

  for (int sweep = 0; sweep < 100; ++sweep) {
    bool changed = false;
    for (Index p = 0; p < n - 1; ++p) {
      for (Index q = p + 1; q < n; ++q) {
        Real* up = Uw.data() + p;
        Real* uq = Uw.data() + q;
        Real alpha = 0, beta = 0, gamma = 0;
        for (Index i = 0; i < m; ++i) {
          const Real x = up[i * n];
          const Real y = uq[i * n];
          alpha += x * x;
          beta += y * y;
          gamma += x * y;
        }
        if (std::abs(gamma) <= eps * std::sqrt(alpha * beta) * 10) continue;
        changed = true;
        const Real zeta = (beta - alpha) / (2 * gamma);
        const Real t = (zeta >= 0 ? 1 : -1) / (std::abs(zeta) + std::sqrt(1 + zeta * zeta));
        const Real c = 1 / std::sqrt(1 + t * t);
        const Real s = c * t;
        for (Index i = 0; i < m; ++i) {
          const Real x = up[i * n];
          const Real y = uq[i * n];
          up[i * n] = c * x - s * y;
          uq[i * n] = s * x + c * y;
        }
        for (Index i = 0; i < n; ++i) {
          const Real x = V(i, p);
          const Real y = V(i, q);
          V(i, p) = c * x - s * y;
          V(i, q) = s * x + c * y;
        }
      }
    }
    if (!changed) break;
  }

  S.resize(static_cast<Size>(n));
  for (Index j = 0; j < n; ++j) {
    Real s = 0;
    for (Index i = 0; i < m; ++i) s += Uw(i, j) * Uw(i, j);
    S[static_cast<Size>(j)] = std::sqrt(s);
  }
  std::vector<Index> order(static_cast<Size>(n));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](Index a, Index b) { return S[static_cast<Size>(a)] > S[static_cast<Size>(b)]; });

  Vec Ssorted(static_cast<Size>(n));
  Mat Usorted(m, n);
  Mat Vsorted(n, n);
  for (Index j = 0; j < n; ++j) {
    const Index src = order[static_cast<Size>(j)];
    Ssorted[static_cast<Size>(j)] = S[static_cast<Size>(src)];
    const Real inv = Ssorted[static_cast<Size>(j)] > 0 ? 1 / Ssorted[static_cast<Size>(j)] : 0;
    for (Index i = 0; i < m; ++i) Usorted(i, j) = Uw(i, src) * inv;
    for (Index i = 0; i < n; ++i) Vsorted(i, j) = V(i, src);
  }

  if (!transposed) {
    U = std::move(Usorted);
    Vt = Vsorted.transpose();
  } else {
    U = Vsorted;
    Vt = Usorted.transpose();
  }
  S = std::move(Ssorted);
}

Vec svd_solve(const Mat& A, const Vec& b, Real rcond) {
  Mat U, Vt;
  Vec S;
  svd(A, U, S, Vt);
  const Real cutoff = rcond * (S.empty() ? 0 : S[0]);
  Vec utb(static_cast<Size>(U.cols()));
  for (Index j = 0; j < U.cols(); ++j) {
    Real s = 0;
    for (Index i = 0; i < U.rows(); ++i) s += U(i, j) * b[static_cast<Size>(i)];
    utb[static_cast<Size>(j)] = s;
  }
  for (Index j = 0; j < U.cols(); ++j) {
    if (S[static_cast<Size>(j)] > cutoff) utb[static_cast<Size>(j)] /= S[static_cast<Size>(j)];
    else utb[static_cast<Size>(j)] = 0;
  }
  Vec x(static_cast<Size>(Vt.rows()), 0);
  for (Index j = 0; j < Vt.rows(); ++j)
    for (Index i = 0; i < Vt.cols(); ++i) x[static_cast<Size>(i)] += Vt(j, i) * utb[static_cast<Size>(j)];
  return x;
}

Mat inverse(const Mat& A) {
  const Index n = A.rows();
  if (A.cols() != n) throw ShapeError("inverse: matrix must be square");
  Mat LU = A;
  std::vector<Index> pivots;
  if (!lu_factor(LU, pivots)) throw ValueError("inverse: singular matrix");
  Mat out(n, n);
  Vec e(static_cast<Size>(n));
  for (Index j = 0; j < n; ++j) {
    std::fill(e.begin(), e.end(), Real(0));
    e[static_cast<Size>(j)] = 1;
    const Vec col = lu_solve_factorized(LU, pivots, e);
    for (Index i = 0; i < n; ++i) out(i, j) = col[static_cast<Size>(i)];
  }
  return out;
}

Real determinant(const Mat& A) {
  const Index n = A.rows();
  if (A.cols() != n) throw ShapeError("determinant: matrix must be square");
  Mat LU = A;
  std::vector<Index> pivots;
  if (!lu_factor(LU, pivots)) return 0;
  Real det = 1;
  for (Index i = 0; i < n; ++i) det *= LU(i, i);
  // Count row swaps.
  int swaps = 0;
  for (Index i = 0; i < n; ++i)
    if (pivots[static_cast<Size>(i)] != i) ++swaps;
  if (swaps % 2) det = -det;
  return det;
}

}  // namespace linalg
}  // namespace eml
