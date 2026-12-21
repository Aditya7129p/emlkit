#include "eml/linear_model/linear.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/stats.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {
namespace {

struct Centered {
  Mat X;
  Vec y;
  Vec x_mean;
  Real y_mean = 0;
};

Centered center_data(const Mat& X, const Vec& y, bool fit_intercept) {
  Centered c;
  c.X = X;
  c.y = y;
  if (fit_intercept) {
    c.x_mean.assign(static_cast<Size>(X.cols()), 0);
    for (Index i = 0; i < X.rows(); ++i)
      for (Index j = 0; j < X.cols(); ++j) c.x_mean[static_cast<Size>(j)] += X(i, j);
    for (auto& m : c.x_mean) m /= static_cast<Real>(X.rows());
    c.y_mean = stats::mean(y);
    for (Index i = 0; i < X.rows(); ++i) {
      for (Index j = 0; j < X.cols(); ++j) c.X(i, j) -= c.x_mean[static_cast<Size>(j)];
      c.y[static_cast<Size>(i)] -= c.y_mean;
    }
  }
  return c;
}

Real finish_intercept(const Centered& c, const Vec& coef, bool fit_intercept) {
  if (!fit_intercept) return 0;
  Real b = c.y_mean;
  for (Size j = 0; j < coef.size(); ++j) b -= c.x_mean[j] * coef[j];
  return b;
}

void check_xy(const Mat& X, const Vec& y, const char* who) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError(std::string(who) + ": X/y length mismatch");
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
}

Real soft_threshold(Real z, Real gamma) {
  if (z > gamma) return z - gamma;
  if (z < -gamma) return z + gamma;
  return 0;
}

struct CdResult {
  Vec coef;
  Real intercept = 0;
  int n_iter = 0;
};

CdResult coordinate_descent(const Mat& X, const Vec& y, Real alpha, Real l1_ratio,
                            bool fit_intercept, int max_iter, Real tol) {
  const Centered c = center_data(X, y, fit_intercept);
  const Index n = c.X.rows();
  const Index p = c.X.cols();
  Vec coef(static_cast<Size>(p), 0);
  Vec residual = c.y;
  Vec grad(static_cast<Size>(p), 0);
  for (Index j = 0; j < p; ++j) grad[static_cast<Size>(j)] = linalg::dot(Vec(c.X.col(j)), residual);
  Vec x_sq_norm(static_cast<Size>(p));
  for (Index j = 0; j < p; ++j) {
    const Real* xj = c.X.data() + j;
    Real s = 0;
    for (Index i = 0; i < n; ++i) s += xj[i * p] * xj[i * p];
    x_sq_norm[static_cast<Size>(j)] = s;
  }

  CdResult result;
  int iter = 0;
  for (; iter < max_iter; ++iter) {
    Real max_delta = 0;
    for (Index j = 0; j < p; ++j) {
      const Real w_old = coef[static_cast<Size>(j)];
      const Real rho = grad[static_cast<Size>(j)] + x_sq_norm[static_cast<Size>(j)] * w_old;
      Real w_new;
      if (alpha == 0) {
        w_new = rho / x_sq_norm[static_cast<Size>(j)];
      } else {
        w_new = soft_threshold(rho, static_cast<Real>(n) * alpha * l1_ratio) /
                (x_sq_norm[static_cast<Size>(j)] + static_cast<Real>(n) * alpha * (1 - l1_ratio));
      }
      if (w_new != w_old) {
        const Real delta = w_new - w_old;
        coef[static_cast<Size>(j)] = w_new;
        const Real* xj = c.X.data() + j;
        for (Index i = 0; i < n; ++i) residual[static_cast<Size>(i)] -= delta * xj[i * p];
        grad[static_cast<Size>(j)] = linalg::dot(Vec(c.X.col(j)), residual);
        max_delta = std::max(max_delta, std::abs(delta));
      }
    }
    if (max_delta < tol) {
      ++iter;
      break;
    }
  }
  result.coef = std::move(coef);
  result.intercept = finish_intercept(c, result.coef, fit_intercept);
  result.n_iter = iter;
  return result;
}

}  // namespace

// --- LinearRegression -------------------------------------------------------

void LinearRegression::fit(const Mat& X, const Vec& y) {
  check_xy(X, y, "LinearRegression");
  const Centered c = center_data(X, y, fit_intercept_);
  coef_ = linalg::lstsq(c.X, c.y);
  intercept_ = finish_intercept(c, coef_, fit_intercept_);
  fitted_ = true;
}

Vec LinearRegression::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("LinearRegression: not fitted");
  if (X.cols() != static_cast<Index>(coef_.size())) throw ShapeError("LinearRegression: feature count mismatch");
  Vec y = linalg::gemv(X, coef_);
  for (auto& v : y) v += intercept_;
  return y;
}

ParamMap LinearRegression::get_params() const {
  ParamMap p;
  p.set("fit_intercept", fit_intercept_);
  return p;
}

void LinearRegression::set_param(const std::string& key, const ParamValue& value) {
  if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else throw ValueError("linear_regression: unknown parameter '" + key + "'");
}

void LinearRegression::save(BinaryWriter& w) const { write_all(w, fit_intercept_, coef_, intercept_); }

void LinearRegression::load(BinaryReader& r) {
  read_all(r, fit_intercept_, coef_, intercept_);
  fitted_ = true;
}

// --- Ridge ------------------------------------------------------------------

void Ridge::fit(const Mat& X, const Vec& y) {
  check_xy(X, y, "Ridge");
  const Centered c = center_data(X, y, fit_intercept_);
  const Index n = c.X.rows();
  const Index p = c.X.cols();
  if (p <= n) {
    Mat xtx(p, p, Real(0));
    linalg::gemm(true, false, 1.0, c.X, c.X, 0.0, xtx);
    for (Index j = 0; j < p; ++j) xtx(j, j) += alpha_;
    Vec xty;
    linalg::gemv_transpose(c.X, c.y, xty);
    Mat L;
    if (linalg::cholesky(xtx, L)) {
      coef_ = linalg::cholesky_solve(L, xty);
    } else {
      coef_ = linalg::lstsq(xtx, xty);
    }
  } else {
    Mat gram(n, n, Real(0));
    linalg::gemm(false, true, 1.0, c.X, c.X, 0.0, gram);
    for (Index i = 0; i < n; ++i) gram(i, i) += alpha_;
    Vec dual = linalg::solve(gram, c.y);
    linalg::gemv_transpose(c.X, dual, coef_);
  }
  intercept_ = finish_intercept(c, coef_, fit_intercept_);
  fitted_ = true;
}

Vec Ridge::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("Ridge: not fitted");
  if (X.cols() != static_cast<Index>(coef_.size())) throw ShapeError("Ridge: feature count mismatch");
  Vec y = linalg::gemv(X, coef_);
  for (auto& v : y) v += intercept_;
  return y;
}

ParamMap Ridge::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("fit_intercept", fit_intercept_);
  return p;
}

void Ridge::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") alpha_ = as_real(value);
  else if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else throw ValueError("ridge: unknown parameter '" + key + "'");
}

void Ridge::save(BinaryWriter& w) const { write_all(w, alpha_, fit_intercept_, coef_, intercept_); }

void Ridge::load(BinaryReader& r) {
  read_all(r, alpha_, fit_intercept_, coef_, intercept_);
  fitted_ = true;
}

// --- Lasso ------------------------------------------------------------------

void Lasso::fit(const Mat& X, const Vec& y) {
  check_xy(X, y, "Lasso");
  const CdResult result = coordinate_descent(X, y, alpha_, 1.0, fit_intercept_, max_iter_, tol_);
  coef_ = result.coef;
  intercept_ = result.intercept;
  n_iter_ = result.n_iter;
  fitted_ = true;
}

Vec Lasso::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("Lasso: not fitted");
  if (X.cols() != static_cast<Index>(coef_.size())) throw ShapeError("Lasso: feature count mismatch");
  Vec y = linalg::gemv(X, coef_);
  for (auto& v : y) v += intercept_;
  return y;
}

ParamMap Lasso::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("fit_intercept", fit_intercept_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  return p;
}

void Lasso::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") alpha_ = as_real(value);
  else if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else throw ValueError("lasso: unknown parameter '" + key + "'");
}

void Lasso::save(BinaryWriter& w) const {
  write_all(w, alpha_, fit_intercept_, max_iter_, tol_, coef_, intercept_, n_iter_);
}

void Lasso::load(BinaryReader& r) {
  read_all(r, alpha_, fit_intercept_, max_iter_, tol_, coef_, intercept_, n_iter_);
  fitted_ = true;
}

// --- ElasticNet -------------------------------------------------------------

void ElasticNet::fit(const Mat& X, const Vec& y) {
  check_xy(X, y, "ElasticNet");
  const CdResult result = coordinate_descent(X, y, alpha_, l1_ratio_, fit_intercept_, max_iter_, tol_);
  coef_ = result.coef;
  intercept_ = result.intercept;
  fitted_ = true;
}

Vec ElasticNet::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("ElasticNet: not fitted");
  if (X.cols() != static_cast<Index>(coef_.size())) throw ShapeError("ElasticNet: feature count mismatch");
  Vec y = linalg::gemv(X, coef_);
  for (auto& v : y) v += intercept_;
  return y;
}

ParamMap ElasticNet::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("l1_ratio", l1_ratio_);
  p.set("fit_intercept", fit_intercept_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  return p;
}

void ElasticNet::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") alpha_ = as_real(value);
  else if (key == "l1_ratio") l1_ratio_ = as_real(value);
  else if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else throw ValueError("elastic_net: unknown parameter '" + key + "'");
}

void ElasticNet::save(BinaryWriter& w) const {
  write_all(w, alpha_, l1_ratio_, fit_intercept_, max_iter_, tol_, coef_, intercept_);
}

void ElasticNet::load(BinaryReader& r) {
  read_all(r, alpha_, l1_ratio_, fit_intercept_, max_iter_, tol_, coef_, intercept_);
  fitted_ = true;
}

}  // namespace eml
