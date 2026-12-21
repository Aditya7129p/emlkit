#include "eml/decomposition/nmf.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {
namespace {

constexpr Real kTiny = 1e-15;

Real frobenius_sq(const Mat& A) {
  Real s = 0;
  for (Index i = 0; i < A.size(); ++i) s += A[i] * A[i];
  return s;
}

Real mean_of(const Mat& A) {
  Real s = 0;
  for (Index i = 0; i < A.size(); ++i) s += A[i];
  return A.size() > 0 ? s / static_cast<Real>(A.size()) : 0;
}

/// Regularized Frobenius objective 0.5 ||X - W H||^2 + 0.5 alpha (|W|^2 + |H|^2).
Real nmf_loss(const Mat& X, const Mat& W, const Mat& H, Real alpha) {
  Mat WH;
  linalg::gemm(W, H, WH);
  Real sq = 0;
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j) {
      const Real r = X(i, j) - WH(i, j);
      sq += r * r;
    }
  return 0.5 * sq + 0.5 * alpha * (frobenius_sq(W) + frobenius_sq(H));
}

/// H <- H * (W^T X) / (W^T W H + alpha H).
void update_h(const Mat& X, const Mat& W, Mat& H, Real alpha) {
  const Index k = W.cols();
  const Index p = X.cols();
  Mat WtX(k, p, Real(0));
  Mat WtW(k, k, Real(0));
  Mat WtWH(k, p, Real(0));
  linalg::gemm(true, false, 1.0, W, X, 0.0, WtX);
  linalg::gemm(true, false, 1.0, W, W, 0.0, WtW);
  linalg::gemm(WtW, H, WtWH);
  for (Index i = 0; i < k; ++i)
    for (Index j = 0; j < p; ++j) {
      const Real denom = std::max(WtWH(i, j) + alpha * H(i, j), kTiny);
      H(i, j) *= WtX(i, j) / denom;
    }
}

/// W <- W * (X H^T) / (W H H^T + alpha W).
void update_w(const Mat& X, Mat& W, const Mat& H, Real alpha) {
  const Index n = X.rows();
  const Index k = H.rows();
  Mat XHt(n, k, Real(0));
  Mat HHt(k, k, Real(0));
  Mat WHHt(n, k, Real(0));
  linalg::gemm(false, true, 1.0, X, H, 0.0, XHt);
  linalg::gemm(false, true, 1.0, H, H, 0.0, HHt);
  linalg::gemm(W, HHt, WHHt);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < k; ++j) {
      const Real denom = std::max(WHHt(i, j) + alpha * W(i, j), kTiny);
      W(i, j) *= XHt(i, j) / denom;
    }
}

Mat random_factor(Index r, Index c, Real avg, Rng& rng) {
  Mat m(r, c);
  const Real floor = std::max<Real>(avg * 1e-3, 1e-12);
  for (Index i = 0; i < r; ++i)
    for (Index j = 0; j < c; ++j)
      m(i, j) = std::max<Real>(avg + 0.1 * avg * rng.normal(), floor);
  return m;
}

Real l2(const Vec& v) {
  Real s = 0;
  for (Real x : v) s += x * x;
  return std::sqrt(s);
}

/// SVD-based non-negative initialization (Boutsidis & Gallopoulos, 2008).
void nndsvd_init(const Mat& X, Index k, Mat& W, Mat& H) {
  Mat U, Vt;
  Vec S;
  linalg::svd(X, U, S, Vt);
  const Index n = X.rows();
  const Index p = X.cols();
  W = Mat(n, k, Real(0));
  H = Mat(k, p, Real(0));

  const Real s0 = std::sqrt(std::max<Real>(S.empty() ? 0 : S[0], 0));
  for (Index i = 0; i < n; ++i) W(i, 0) = s0 * std::abs(U(i, 0));
  for (Index j = 0; j < p; ++j) H(0, j) = s0 * std::abs(Vt(0, j));

  for (Index c = 1; c < k; ++c) {
    Vec xp(static_cast<Size>(n), 0), xn(static_cast<Size>(n), 0);
    Vec yp(static_cast<Size>(p), 0), yn(static_cast<Size>(p), 0);
    for (Index i = 0; i < n; ++i) {
      const Real v = U(i, c) * S[static_cast<Size>(c)];
      (v > 0 ? xp : xn)[static_cast<Size>(i)] = std::abs(v);
    }
    for (Index j = 0; j < p; ++j) {
      const Real v = Vt(c, j);
      (v > 0 ? yp : yn)[static_cast<Size>(j)] = std::abs(v);
    }
    const Real xpn = l2(xp), ypn = l2(yp), xnn = l2(xn), ynn = l2(yn);
    const Real mp = xpn * ypn;
    const Real mn = xnn * ynn;
    Real sigma = 0;
    Vec u(static_cast<Size>(n), 0), v(static_cast<Size>(p), 0);
    if (mp >= mn && mp > 0) {
      sigma = mp;
      for (Index i = 0; i < n; ++i) u[static_cast<Size>(i)] = xp[static_cast<Size>(i)] / xpn;
      for (Index j = 0; j < p; ++j) v[static_cast<Size>(j)] = yp[static_cast<Size>(j)] / ypn;
    } else if (mn > 0) {
      sigma = mn;
      for (Index i = 0; i < n; ++i) u[static_cast<Size>(i)] = xn[static_cast<Size>(i)] / xnn;
      for (Index j = 0; j < p; ++j) v[static_cast<Size>(j)] = yn[static_cast<Size>(j)] / ynn;
    }
    const Real root = std::sqrt(sigma);
    for (Index i = 0; i < n; ++i) W(i, c) = root * u[static_cast<Size>(i)];
    for (Index j = 0; j < p; ++j) H(c, j) = root * v[static_cast<Size>(j)];
  }

  // Multiplicative updates cannot leave an exact zero, so nudge zeros.
  auto fill_zeros = [](Mat& M) {
    Real avg = 0;
    int count = 0;
    for (Index i = 0; i < M.size(); ++i)
      if (M[i] > 0) {
        avg += M[i];
        ++count;
      }
    avg = count > 0 ? avg / static_cast<Real>(count) : 1e-3;
    for (Index i = 0; i < M.size(); ++i)
      if (M[i] <= 0) M[i] = avg * 1e-3;
  };
  fill_zeros(W);
  fill_zeros(H);
}

}  // namespace

void NMF::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("NMF: empty input");
  if (max_iter_ < 1) throw ValueError("NMF: max_iter must be >= 1");
  if (tol_ < 0) throw ValueError("NMF: tol must be >= 0");
  if (alpha_ < 0) throw ValueError("NMF: alpha must be >= 0");
  if (init_ != "random" && init_ != "nndsvd")
    throw ValueError("NMF: init must be 'random' or 'nndsvd'");

  const Index max_k = std::min(X.rows(), X.cols());
  const Index k = n_components_ < 0 ? max_k : n_components_;
  if (k < 1 || k > max_k)
    throw ValueError("NMF: n_components must be in [1, min(n_samples, n_features)]");

  Rng rng(resolve_seed(random_state_));
  Mat W, H;
  if (init_ == "nndsvd") {
    nndsvd_init(X, k, W, H);
  } else {
    const Real avg =
        std::sqrt(std::max(mean_of(X), Real(1e-12)) / static_cast<Real>(k));
    W = random_factor(X.rows(), k, avg, rng);
    H = random_factor(k, X.cols(), avg, rng);
  }

  Real prev = nmf_loss(X, W, H, alpha_);
  int it = 0;
  for (; it < max_iter_; ++it) {
    update_h(X, W, H, alpha_);
    update_w(X, W, H, alpha_);
    const Real loss = nmf_loss(X, W, H, alpha_);
    const bool converged = std::abs(prev - loss) <= tol_ * std::max<Real>(prev, 1e-12);
    prev = loss;
    if (converged) {
      ++it;
      break;
    }
  }

  Mat WH;
  linalg::gemm(W, H, WH);
  Real sq = 0;
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j) {
      const Real r = X(i, j) - WH(i, j);
      sq += r * r;
    }
  W_ = std::move(W);
  components_ = std::move(H);
  reconstruction_err_ = std::sqrt(sq);
  n_iter_ = it;
  fitted_ = true;
}

Mat NMF::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("NMF: not fitted");
  check_features(X, components_.cols(), "NMF");
  Rng rng(resolve_seed(random_state_));
  const Index k = components_.rows();
  const Real avg = std::sqrt(std::max(mean_of(X), Real(1e-12)) / static_cast<Real>(k));
  Mat W = random_factor(X.rows(), k, avg, rng);
  Real prev = nmf_loss(X, W, components_, alpha_);
  for (int it = 0; it < max_iter_; ++it) {
    update_w(X, W, components_, alpha_);
    const Real loss = nmf_loss(X, W, components_, alpha_);
    const bool converged = std::abs(prev - loss) <= tol_ * std::max<Real>(prev, 1e-12);
    prev = loss;
    if (converged) break;
  }
  return W;
}

Mat NMF::inverse_transform(const Mat& W) const {
  if (!fitted_) throw NotFittedError("NMF: not fitted");
  if (W.cols() != components_.rows())
    throw ShapeError("NMF::inverse_transform: expected " +
                     std::to_string(components_.rows()) + " columns, got " +
                     std::to_string(W.cols()));
  Mat out;
  linalg::gemm(W, components_, out);
  return out;
}

ParamMap NMF::get_params() const {
  ParamMap p;
  p.set("n_components", n_components_);
  p.set("init", init_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  p.set("alpha", alpha_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void NMF::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_components") n_components_ = as_int(value);
  else if (key == "init") init_ = as_string(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "alpha") alpha_ = as_real(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("nmf: unknown parameter '" + key + "'");
}

void NMF::save(BinaryWriter& w) const {
  write_all(w, n_components_, init_, max_iter_, tol_, alpha_, static_cast<int>(random_state_),
            components_, W_, reconstruction_err_, n_iter_, fitted_);
}

void NMF::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_components_, init_, max_iter_, tol_, alpha_, random_state, components_, W_,
           reconstruction_err_, n_iter_, fitted_);
  random_state_ = random_state;
}

}  // namespace eml
