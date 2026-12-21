#include "eml/linear_model/logistic.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/stats.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/optim.hpp"

namespace eml {

void LogisticRegression::fit(const Mat& X, const Labels& y) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("LogisticRegression: X/y length mismatch");
  if (X.rows() == 0) throw ValueError("LogisticRegression: empty training data");
  if (C_ <= 0) throw ValueError("LogisticRegression: C must be > 0");

  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("LogisticRegression: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();

  const bool binary = k == 2;
  const int rows = binary ? 1 : k;
  const Index n_params = rows * p + (fit_intercept_ ? rows : 0);

  auto unpack = [&](const Vec& theta, Mat& W, Vec& b) {
    W = Mat(rows, p);
    for (int r = 0; r < rows; ++r)
      for (Index j = 0; j < p; ++j) W(r, j) = theta[static_cast<Size>(r * p + j)];
    b.assign(static_cast<Size>(rows), 0);
    if (fit_intercept_)
      for (int r = 0; r < rows; ++r) b[static_cast<Size>(r)] = theta[static_cast<Size>(rows * p + r)];
  };

  auto probabilities = [&](const Mat& W, const Vec& b, Mat& proba) {
    // Logits via matrix-vector products (gemv) instead of 1-row gemms: much
    // faster when the number of features is large.
    Mat Z(n, rows);
    for (int r = 0; r < rows; ++r) {
      Vec wr(static_cast<Size>(p));
      for (Index j = 0; j < p; ++j) wr[static_cast<Size>(j)] = W(r, j);
      const Vec zr = linalg::gemv(X, wr);
      for (Index i = 0; i < n; ++i)
        Z(i, r) = zr[static_cast<Size>(i)] + (fit_intercept_ ? b[static_cast<Size>(r)] : 0);
    }
    if (binary) {
      proba = Mat(n, 2);
      for (Index i = 0; i < n; ++i) {
        const Real pi = 1 / (1 + std::exp(-Z(i, 0)));
        proba(i, 0) = 1 - pi;
        proba(i, 1) = pi;
      }
    } else {
      proba = Mat(n, k);
      for (Index i = 0; i < n; ++i) {
        Real max_z = -std::numeric_limits<Real>::infinity();
        for (int c = 0; c < k; ++c) max_z = std::max(max_z, Z(i, c));
        Real denom = 0;
        for (int c = 0; c < k; ++c) {
          proba(i, c) = std::exp(Z(i, c) - max_z);
          denom += proba(i, c);
        }
        for (int c = 0; c < k; ++c) proba(i, c) /= denom;
      }
    }
  };

  auto objective = [&](const Vec& theta, Vec& grad) {
    Mat W;
    Vec b;
    unpack(theta, W, b);
    Mat proba;
    probabilities(W, b, proba);

    Real loss = 0;
    Mat delta(n, rows);
    for (Index i = 0; i < n; ++i) {
      const int yi = encoded[static_cast<Size>(i)];
      if (binary) {
        const Real pi = std::min(std::max(proba(i, 1), Real(1e-15)), 1 - Real(1e-15));
        loss -= yi == 1 ? std::log(pi) : std::log(1 - pi);
        delta(i, 0) = proba(i, 1) - (yi == 1 ? 1 : 0);
      } else {
        loss -= std::log(std::max(proba(i, yi), Real(1e-15)));
        for (int c = 0; c < k; ++c) delta(i, c) = proba(i, c);
        delta(i, yi) -= 1;
      }
    }
    loss /= static_cast<Real>(n);

    // L2 penalty on weights (never on intercept).
    Real reg = 0;
    for (Index r = 0; r < rows; ++r)
      for (Index j = 0; j < p; ++j) reg += W(r, j) * W(r, j);
    // scikit-learn convention: minimize 0.5*||W||^2 + C * sum(loss), i.e. with
    // the mean loss this is 1/(2*C*n) per weight.
    loss += reg / (2 * C_ * static_cast<Real>(n));

    grad.assign(theta.size(), 0);
    for (int r = 0; r < rows; ++r) {
      Vec dr(static_cast<Size>(n));
      for (Index i = 0; i < n; ++i) dr[static_cast<Size>(i)] = delta(i, r);
      Vec gr;
      linalg::gemv_transpose(X, dr, gr);  // p entries
      for (Index j = 0; j < p; ++j)
        grad[static_cast<Size>(r * p + j)] = gr[static_cast<Size>(j)] / static_cast<Real>(n) +
                                            W(r, j) / (C_ * static_cast<Real>(n));
      if (fit_intercept_) {
        Real s = 0;
        for (Real v : dr) s += v;
        grad[static_cast<Size>(rows * p + r)] = s / static_cast<Real>(n);
      }
    }
    return loss;
  };

  optim::LbfgsOptions options;
  options.max_iter = max_iter_;
  options.tol = tol_;
  Vec theta0(static_cast<Size>(n_params), 0);
  const auto result = optim::lbfgs(objective, theta0, options);
  unpack(result.x, coef_, intercept_);
  n_iter_ = result.iterations;
  fitted_ = true;
}

Labels LogisticRegression::predict(const Mat& X) const {
  const Mat proba = predict_proba(X);
  Labels out(static_cast<Size>(proba.rows()));
  for (Index i = 0; i < proba.rows(); ++i) {
    int best = 0;
    for (Index c = 1; c < proba.cols(); ++c)
      if (proba(i, c) > proba(i, best)) best = static_cast<int>(c);
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

Mat LogisticRegression::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("LogisticRegression: not fitted");
  if (X.cols() != coef_.cols()) throw ShapeError("LogisticRegression: feature count mismatch");
  const Index n = X.rows();
  const Index p = X.cols();
  const int k = static_cast<int>(classes_.size());
  const int rows = static_cast<int>(coef_.rows());
  Mat Z(n, rows);
  for (int r = 0; r < rows; ++r) {
    Vec wr(static_cast<Size>(p));
    for (Index j = 0; j < p; ++j) wr[static_cast<Size>(j)] = coef_(r, j);
    const Vec zr = linalg::gemv(X, wr);
    for (Index i = 0; i < n; ++i)
      Z(i, r) = zr[static_cast<Size>(i)] + (fit_intercept_ ? intercept_[static_cast<Size>(r)] : 0);
  }
  Mat proba(n, k);
  if (k == 2) {
    for (Index i = 0; i < n; ++i) {
      const Real pi = 1 / (1 + std::exp(-Z(i, 0)));
      proba(i, 0) = 1 - pi;
      proba(i, 1) = pi;
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      Real max_z = -std::numeric_limits<Real>::infinity();
      for (int c = 0; c < k; ++c) max_z = std::max(max_z, Z(i, c));
      Real denom = 0;
      for (int c = 0; c < k; ++c) {
        proba(i, c) = std::exp(Z(i, c) - max_z);
        denom += proba(i, c);
      }
      for (int c = 0; c < k; ++c) proba(i, c) /= denom;
    }
  }
  return proba;
}

ParamMap LogisticRegression::get_params() const {
  ParamMap p;
  p.set("C", C_);
  p.set("fit_intercept", fit_intercept_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  return p;
}

void LogisticRegression::set_param(const std::string& key, const ParamValue& value) {
  if (key == "C") C_ = as_real(value);
  else if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else throw ValueError("logistic_regression: unknown parameter '" + key + "'");
}

void LogisticRegression::save(BinaryWriter& w) const {
  write_all(w, C_, fit_intercept_, max_iter_, tol_, coef_, intercept_, classes_, n_iter_);
}

void LogisticRegression::load(BinaryReader& r) {
  read_all(r, C_, fit_intercept_, max_iter_, tol_, coef_, intercept_, classes_, n_iter_);
  fitted_ = true;
}

}  // namespace eml
