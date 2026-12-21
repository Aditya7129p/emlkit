#include "eml/discriminant/discriminant.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {
namespace {

constexpr Real kLog2Pi = 1.8378770664093454836;  // log(2 * pi)

void check_xy(const Mat& X, const Labels& y, const char* who) {
  if (X.rows() != static_cast<Index>(y.size()))
    throw ShapeError(std::string(who) + ": X/y length mismatch");
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (X.cols() == 0) throw ValueError(std::string(who) + ": no features");
}

void check_ready(const Mat& X, int n_features, bool fitted, const char* who) {
  if (!fitted) throw NotFittedError(std::string(who) + ": not fitted");
  check_features(X, n_features, who);
}

Mat softmax_rows(const Mat& log_scores) {
  Mat out(log_scores.rows(), log_scores.cols());
  for (Index i = 0; i < log_scores.rows(); ++i) {
    Real max_v = -std::numeric_limits<Real>::infinity();
    for (Index c = 0; c < log_scores.cols(); ++c) max_v = std::max(max_v, log_scores(i, c));
    if (!std::isfinite(max_v)) {
      const Real uniform = 1 / static_cast<Real>(std::max<Index>(1, log_scores.cols()));
      for (Index c = 0; c < log_scores.cols(); ++c) out(i, c) = uniform;
      continue;
    }
    Real denom = 0;
    for (Index c = 0; c < log_scores.cols(); ++c) {
      out(i, c) = std::exp(log_scores(i, c) - max_v);
      denom += out(i, c);
    }
    for (Index c = 0; c < log_scores.cols(); ++c) out(i, c) /= denom;
  }
  return out;
}

Labels argmax_labels(const Mat& scores, const std::vector<int>& classes) {
  Labels out(static_cast<Size>(scores.rows()));
  for (Index i = 0; i < scores.rows(); ++i) {
    int best = 0;
    for (Index c = 1; c < scores.cols(); ++c)
      if (scores(i, c) > scores(i, best)) best = static_cast<int>(c);
    out[static_cast<Size>(i)] = classes[static_cast<Size>(best)];
  }
  return out;
}

/// Cholesky factorization, adding progressively larger jitter on failure.
Mat cholesky_with_jitter(Mat A, const char* who) {
  Mat L;
  if (linalg::cholesky(A, L)) return L;
  Real scale = 0;
  for (Index i = 0; i < A.rows(); ++i) scale += A(i, i);
  scale = std::abs(scale) / static_cast<Real>(std::max<Index>(1, A.rows()));
  if (!(scale > 0)) scale = 1;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const Real jitter = scale * 1e-10 * std::pow(Real(10), attempt);
    for (Index i = 0; i < A.rows(); ++i) A(i, i) += jitter;
    if (linalg::cholesky(A, L)) return L;
  }
  throw ValueError(std::string(who) + ": covariance matrix is not positive definite");
}

/// LDA-style shrinkage: (1 - r) * S + r * (trace(S) / p) * I.
void shrink_covariance(Mat& cov, Real reg_param) {
  if (reg_param <= 0) return;
  Real trace = 0;
  for (Index i = 0; i < cov.rows(); ++i) trace += cov(i, i);
  const Real mu = trace / static_cast<Real>(std::max<Index>(1, cov.rows()));
  for (Index i = 0; i < cov.rows(); ++i)
    for (Index j = 0; j < cov.cols(); ++j) cov(i, j) *= (1 - reg_param);
  for (Index i = 0; i < cov.rows(); ++i) cov(i, i) += reg_param * mu;
}

/// QDA-style regularization: S + r * (trace(S) / p) * I.
void add_diagonal(Mat& cov, Real reg_param) {
  if (reg_param <= 0) return;
  Real trace = 0;
  for (Index i = 0; i < cov.rows(); ++i) trace += cov(i, i);
  const Real mu = trace / static_cast<Real>(std::max<Index>(1, cov.rows()));
  for (Index i = 0; i < cov.rows(); ++i) cov(i, i) += reg_param * mu;
}

}  // namespace

// --- LinearDiscriminantAnalysis --------------------------------------------

void LinearDiscriminantAnalysis::fit(const Mat& X, const Labels& y) {
  check_xy(X, y, "LinearDiscriminantAnalysis");
  if (reg_param_ < 0 || reg_param_ > 1)
    throw ValueError("LinearDiscriminantAnalysis: reg_param must be in [0, 1]");
  if (n_components_ < 0)
    throw ValueError("LinearDiscriminantAnalysis: n_components must be >= 0");

  classes_ = unique_labels(y);
  if (classes_.size() < 2)
    throw ValueError("LinearDiscriminantAnalysis: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();
  n_features_ = static_cast<int>(p);

  means_ = Mat(k, p, Real(0));
  std::vector<Index> counts(static_cast<Size>(k), 0);
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    counts[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j) means_(c, j) += X(i, j);
  }
  priors_.assign(static_cast<Size>(k), 0);
  for (int c = 0; c < k; ++c) {
    const Real inv = 1 / static_cast<Real>(counts[static_cast<Size>(c)]);
    for (Index j = 0; j < p; ++j) means_(c, j) *= inv;
    priors_[static_cast<Size>(c)] = static_cast<Real>(counts[static_cast<Size>(c)]) /
                                    static_cast<Real>(n);
  }

  // Optional reduction onto the subspace spanned by the (whitened) class means.
  Mat Xw = X;
  Mat means_w = means_;
  projection_ = Mat();
  const int max_components = static_cast<int>(std::min<Index>(k - 1, p));
  if (n_components_ > 0 && n_components_ < max_components) {
    Vec overall(static_cast<Size>(p), 0);
    for (int c = 0; c < k; ++c)
      for (Index j = 0; j < p; ++j) overall[static_cast<Size>(j)] += priors_[static_cast<Size>(c)] * means_(c, j);
    Mat scatter(k, p, Real(0));
    for (int c = 0; c < k; ++c)
      for (Index j = 0; j < p; ++j)
        scatter(c, j) = std::sqrt(priors_[static_cast<Size>(c)]) * (means_(c, j) - overall[static_cast<Size>(j)]);
    Mat U, Vt;
    Vec S;
    linalg::svd(scatter, U, S, Vt);
    const int q = std::min<int>(n_components_, static_cast<int>(S.size()));
    projection_ = Mat(p, q);
    for (Index j = 0; j < p; ++j)
      for (int r = 0; r < q; ++r) projection_(j, r) = Vt(r, j);
    linalg::gemm(X, projection_, Xw);
    linalg::gemm(means_, projection_, means_w);
  }

  const Index q = Xw.cols();
  Mat pooled(q, q, Real(0));
  for (int c = 0; c < k; ++c) {
    Mat centered(counts[static_cast<Size>(c)], q);
    Index row = 0;
    for (Index i = 0; i < n; ++i) {
      if (encoded[static_cast<Size>(i)] != c) continue;
      for (Index j = 0; j < q; ++j) centered(row, j) = Xw(i, j) - means_w(c, j);
      ++row;
    }
    linalg::gemm(true, false, 1.0, centered, centered, 1.0, pooled);
  }
  const Real denom = n > k ? static_cast<Real>(n - k) : static_cast<Real>(n);
  for (Index a = 0; a < q; ++a)
    for (Index b = 0; b < q; ++b) pooled(a, b) /= denom;

  shrink_covariance(pooled, reg_param_);
  covariance_ = pooled;
  const Mat L = cholesky_with_jitter(pooled, "LinearDiscriminantAnalysis");

  coef_ = Mat(k, q, Real(0));
  intercept_.assign(static_cast<Size>(k), 0);
  for (int c = 0; c < k; ++c) {
    Vec mean_c(static_cast<Size>(q));
    for (Index j = 0; j < q; ++j) mean_c[static_cast<Size>(j)] = means_w(c, j);
    const Vec solved = linalg::cholesky_solve(L, mean_c);
    for (Index j = 0; j < q; ++j) coef_(c, j) = solved[static_cast<Size>(j)];
    intercept_[static_cast<Size>(c)] =
        -0.5 * linalg::dot(mean_c, solved) + std::log(priors_[static_cast<Size>(c)]);
  }
  fitted_ = true;
}

Mat LinearDiscriminantAnalysis::decision_function(const Mat& X) const {
  check_ready(X, n_features_, fitted_, "LinearDiscriminantAnalysis");
  Mat Xw = X;
  if (!projection_.empty()) linalg::gemm(X, projection_, Xw);
  Mat scores;
  linalg::gemm(Xw, coef_.transpose(), scores);
  for (Index i = 0; i < scores.rows(); ++i)
    for (Index c = 0; c < scores.cols(); ++c) scores(i, c) += intercept_[static_cast<Size>(c)];
  return scores;
}

Labels LinearDiscriminantAnalysis::predict(const Mat& X) const {
  return argmax_labels(decision_function(X), classes_);
}

Mat LinearDiscriminantAnalysis::predict_proba(const Mat& X) const {
  return softmax_rows(decision_function(X));
}

ParamMap LinearDiscriminantAnalysis::get_params() const {
  ParamMap p;
  p.set("reg_param", reg_param_);
  p.set("n_components", n_components_);
  return p;
}

void LinearDiscriminantAnalysis::set_param(const std::string& key, const ParamValue& value) {
  if (key == "reg_param") reg_param_ = as_real(value);
  else if (key == "n_components") n_components_ = as_int(value);
  else throw ValueError("linear_discriminant_analysis: unknown parameter '" + key + "'");
}

void LinearDiscriminantAnalysis::save(BinaryWriter& w) const {
  write_all(w, reg_param_, n_components_, means_, priors_, covariance_, coef_, intercept_,
            projection_, classes_, n_features_, fitted_);
}

void LinearDiscriminantAnalysis::load(BinaryReader& r) {
  read_all(r, reg_param_, n_components_, means_, priors_, covariance_, coef_, intercept_,
           projection_, classes_, n_features_, fitted_);
}

// --- QuadraticDiscriminantAnalysis -----------------------------------------

void QuadraticDiscriminantAnalysis::fit(const Mat& X, const Labels& y) {
  check_xy(X, y, "QuadraticDiscriminantAnalysis");
  if (reg_param_ < 0)
    throw ValueError("QuadraticDiscriminantAnalysis: reg_param must be >= 0");

  classes_ = unique_labels(y);
  if (classes_.size() < 2)
    throw ValueError("QuadraticDiscriminantAnalysis: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();
  n_features_ = static_cast<int>(p);

  means_ = Mat(k, p, Real(0));
  std::vector<Index> counts(static_cast<Size>(k), 0);
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    counts[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j) means_(c, j) += X(i, j);
  }
  priors_.assign(static_cast<Size>(k), 0);
  for (int c = 0; c < k; ++c) {
    const Real inv = 1 / static_cast<Real>(counts[static_cast<Size>(c)]);
    for (Index j = 0; j < p; ++j) means_(c, j) *= inv;
    priors_[static_cast<Size>(c)] = static_cast<Real>(counts[static_cast<Size>(c)]) /
                                    static_cast<Real>(n);
  }

  // Global covariance used as a fallback for singleton classes.
  Mat global(p, p, Real(0));
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    for (Index a = 0; a < p; ++a) {
      const Real da = X(i, a) - means_(c, a);
      for (Index b = 0; b <= a; ++b) global(a, b) += da * (X(i, b) - means_(c, b));
    }
  }
  const Real gdenom = n > k ? static_cast<Real>(n - k) : static_cast<Real>(n);
  for (Index a = 0; a < p; ++a)
    for (Index b = 0; b <= a; ++b) {
      global(a, b) /= gdenom;
      global(b, a) = global(a, b);
    }
  add_diagonal(global, reg_param_);

  covariances_.assign(static_cast<Size>(k), Mat());
  for (int c = 0; c < k; ++c) {
    Mat cov(p, p, Real(0));
    for (Index i = 0; i < n; ++i) {
      if (encoded[static_cast<Size>(i)] != c) continue;
      for (Index a = 0; a < p; ++a) {
        const Real da = X(i, a) - means_(c, a);
        for (Index b = 0; b <= a; ++b) cov(a, b) += da * (X(i, b) - means_(c, b));
      }
    }
    if (counts[static_cast<Size>(c)] > 1) {
      const Real inv = 1 / static_cast<Real>(counts[static_cast<Size>(c)] - 1);
      for (Index a = 0; a < p; ++a)
        for (Index b = 0; b <= a; ++b) {
          cov(a, b) *= inv;
          cov(b, a) = cov(a, b);
        }
      add_diagonal(cov, reg_param_);
    } else {
      cov = global;
    }
    covariances_[static_cast<Size>(c)] = std::move(cov);
  }
  rebuild_cholesky();
  fitted_ = true;
}

void QuadraticDiscriminantAnalysis::rebuild_cholesky() {
  chols_.assign(covariances_.size(), Mat());
  for (Size c = 0; c < covariances_.size(); ++c)
    chols_[c] = cholesky_with_jitter(covariances_[c], "QuadraticDiscriminantAnalysis");
}

Mat QuadraticDiscriminantAnalysis::decision_function(const Mat& X) const {
  check_ready(X, n_features_, fitted_, "QuadraticDiscriminantAnalysis");
  const int k = static_cast<int>(classes_.size());
  const Index p = X.cols();
  Mat out(X.rows(), k);
  Vec diff(static_cast<Size>(p));
  Vec solved(static_cast<Size>(p));
  for (int c = 0; c < k; ++c) {
    const Mat& L = chols_[static_cast<Size>(c)];
    Real log_det = 0;
    for (Index a = 0; a < p; ++a) log_det += 2 * std::log(L(a, a));
    const Real log_prior = std::log(priors_[static_cast<Size>(c)]);
    for (Index i = 0; i < X.rows(); ++i) {
      for (Index j = 0; j < p; ++j) diff[static_cast<Size>(j)] = X(i, j) - means_(c, j);
      // Only one triangular solve is needed: Sigma = L L^T, so
      // (x-mu)^T Sigma^-1 (x-mu) = || L^-1 (x-mu) ||^2.
      solved = linalg::forward_substitution(L, diff);
      Real maha = 0;
      for (Index j = 0; j < p; ++j) maha += solved[static_cast<Size>(j)] * solved[static_cast<Size>(j)];
      out(i, c) = log_prior - 0.5 * (maha + log_det);
    }
  }
  return out;
}

Labels QuadraticDiscriminantAnalysis::predict(const Mat& X) const {
  return argmax_labels(decision_function(X), classes_);
}

Mat QuadraticDiscriminantAnalysis::predict_proba(const Mat& X) const {
  return softmax_rows(decision_function(X));
}

ParamMap QuadraticDiscriminantAnalysis::get_params() const {
  ParamMap p;
  p.set("reg_param", reg_param_);
  return p;
}

void QuadraticDiscriminantAnalysis::set_param(const std::string& key, const ParamValue& value) {
  if (key == "reg_param") reg_param_ = as_real(value);
  else throw ValueError("quadratic_discriminant_analysis: unknown parameter '" + key + "'");
}

void QuadraticDiscriminantAnalysis::save(BinaryWriter& w) const {
  write_all(w, reg_param_, means_, priors_, covariances_, classes_, n_features_, fitted_);
}

void QuadraticDiscriminantAnalysis::load(BinaryReader& r) {
  read_all(r, reg_param_, means_, priors_, covariances_, classes_, n_features_, fitted_);
  if (fitted_) rebuild_cholesky();
}

}  // namespace eml
