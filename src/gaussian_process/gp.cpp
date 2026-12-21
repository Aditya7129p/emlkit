#include "eml/gaussian_process/gp.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "eml/core/rng.hpp"
#include "eml/core/stats.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"
#include "eml/linalg/optim.hpp"

namespace eml {
namespace {

constexpr Real kLog2Pi = 1.8378770664093454835606594728112;

void require_positive(Real value, const char* who) {
  if (!(value > 0) || !is_finite(value)) throw ValueError(std::string(who) + " must be positive and finite");
}

void check_same_cols(const Mat& X, const Mat& Y, const char* who) {
  if (X.cols() != Y.cols())
    throw ShapeError(std::string(who) + ": expected " + std::to_string(X.cols()) + " features, got " +
                     std::to_string(Y.cols()));
}

void check_log_params(const Vec& theta, Size expected, const char* who) {
  if (theta.size() != expected)
    throw ValueError(std::string(who) + ": expected " + std::to_string(expected) +
                     " hyperparameters, got " + std::to_string(theta.size()));
}

Real sq_distance(const Mat& X, Index i, const Mat& Y, Index j) {
  Real sum = 0;
  for (Index k = 0; k < X.cols(); ++k) {
    const Real d = X(i, k) - Y(j, k);
    sum += d * d;
  }
  return sum;
}

Real row_dot(const Mat& X, Index i, const Mat& Y, Index j) {
  Real sum = 0;
  for (Index k = 0; k < X.cols(); ++k) sum += X(i, k) * Y(j, k);
  return sum;
}

Real row_sq_norm(const Mat& X, Index i) { return row_dot(X, i, X, i); }

Real matern_value(Real nu, Real r, Real constant) {
  if (nu == Real(1.5)) {
    const Real a = std::sqrt(Real(3));
    const Real ar = a * r;
    return constant * (1 + ar) * std::exp(-ar);
  }
  const Real a = std::sqrt(Real(5));
  const Real ar = a * r;
  return constant * (1 + ar + ar * ar / 3) * std::exp(-ar);
}

// d k / d log(length_scale)
Real matern_dlog_length_scale(Real nu, Real r, Real constant) {
  if (nu == Real(1.5)) {
    const Real a = std::sqrt(Real(3));
    return 3 * constant * r * r * std::exp(-a * r);
  }
  const Real a = std::sqrt(Real(5));
  return (Real(5) / 3) * constant * r * r * (1 + a * r) * std::exp(-a * r);
}

/// Cholesky with diagonal jitter, retrying with a ten times larger jitter up
/// to `max_jitter`. Returns false when the matrix stays indefinite.
bool cholesky_jittered(const Mat& K, Real base, Real max_jitter, Mat& L, Real& used) {
  Real jitter = std::max<Real>(base, 0);
  for (int attempt = 0; attempt < 32; ++attempt) {
    Mat A = K;
    for (Index i = 0; i < A.rows(); ++i) A(i, i) += jitter;
    if (linalg::cholesky(A, L)) {
      used = jitter;
      return true;
    }
    jitter = jitter <= 0 ? Real(1e-12) : jitter * 10;
    if (jitter > max_jitter) break;
  }
  return false;
}

}  // namespace

// --- RbfKernel --------------------------------------------------------------

RbfKernel::RbfKernel(Real length_scale, Real constant) : length_scale_(length_scale), constant_(constant) {
  require_positive(length_scale_, "RbfKernel: length_scale");
  require_positive(constant_, "RbfKernel: constant");
}

Mat RbfKernel::evaluate(const Mat& X) const {
  const Index n = X.rows();
  Mat K(n, n, Real(0));
  const Real inv_two_ls2 = 1 / (2 * length_scale_ * length_scale_);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j <= i; ++j) {
      const Real value = constant_ * std::exp(-sq_distance(X, i, X, j) * inv_two_ls2);
      K(i, j) = value;
      K(j, i) = value;
    }
  }
  return K;
}

Mat RbfKernel::cross(const Mat& X, const Mat& Y) const {
  check_same_cols(X, Y, "RbfKernel::cross");
  Mat K(X.rows(), Y.rows());
  const Real inv_two_ls2 = 1 / (2 * length_scale_ * length_scale_);
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < Y.rows(); ++j) K(i, j) = constant_ * std::exp(-sq_distance(X, i, Y, j) * inv_two_ls2);
  return K;
}

Vec RbfKernel::diag(const Mat& X) const { return Vec(static_cast<Size>(X.rows()), constant_); }

Vec RbfKernel::log_params() const { return {std::log(length_scale_), std::log(constant_)}; }

void RbfKernel::set_log_params(const Vec& theta) {
  check_log_params(theta, 2, "RbfKernel::set_log_params");
  length_scale_ = std::exp(theta[0]);
  constant_ = std::exp(theta[1]);
  require_positive(length_scale_, "RbfKernel: length_scale");
  require_positive(constant_, "RbfKernel: constant");
}

std::vector<Mat> RbfKernel::gradients(const Mat& X) const {
  const Index n = X.rows();
  std::vector<Mat> out(2);
  out[0] = Mat(n, n, Real(0));
  out[1] = evaluate(X);
  const Real inv_ls2 = 1 / (length_scale_ * length_scale_);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) out[0](i, j) = out[1](i, j) * sq_distance(X, i, X, j) * inv_ls2;
  return out;
}

// --- MaternKernel -----------------------------------------------------------

MaternKernel::MaternKernel(Real nu, Real length_scale, Real constant)
    : nu_(nu), length_scale_(length_scale), constant_(constant) {
  if (!(std::abs(nu - Real(1.5)) < 1e-12 || std::abs(nu - Real(2.5)) < 1e-12))
    throw ValueError("MaternKernel: nu must be 1.5 or 2.5");
  require_positive(length_scale_, "MaternKernel: length_scale");
  require_positive(constant_, "MaternKernel: constant");
}

std::string MaternKernel::name() const { return nu_ == Real(1.5) ? "matern32" : "matern52"; }

Mat MaternKernel::evaluate(const Mat& X) const {
  const Index n = X.rows();
  Mat K(n, n, Real(0));
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j <= i; ++j) {
      const Real r = std::sqrt(sq_distance(X, i, X, j)) / length_scale_;
      const Real value = matern_value(nu_, r, constant_);
      K(i, j) = value;
      K(j, i) = value;
    }
  }
  return K;
}

Mat MaternKernel::cross(const Mat& X, const Mat& Y) const {
  check_same_cols(X, Y, "MaternKernel::cross");
  Mat K(X.rows(), Y.rows());
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < Y.rows(); ++j)
      K(i, j) = matern_value(nu_, std::sqrt(sq_distance(X, i, Y, j)) / length_scale_, constant_);
  return K;
}

Vec MaternKernel::diag(const Mat& X) const { return Vec(static_cast<Size>(X.rows()), constant_); }

Vec MaternKernel::log_params() const { return {std::log(length_scale_), std::log(constant_)}; }

void MaternKernel::set_log_params(const Vec& theta) {
  check_log_params(theta, 2, "MaternKernel::set_log_params");
  length_scale_ = std::exp(theta[0]);
  constant_ = std::exp(theta[1]);
  require_positive(length_scale_, "MaternKernel: length_scale");
  require_positive(constant_, "MaternKernel: constant");
}

std::vector<Mat> MaternKernel::gradients(const Mat& X) const {
  const Index n = X.rows();
  std::vector<Mat> out(2);
  out[0] = Mat(n, n, Real(0));
  out[1] = Mat(n, n, Real(0));
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < n; ++j) {
      const Real r = std::sqrt(sq_distance(X, i, X, j)) / length_scale_;
      out[0](i, j) = matern_dlog_length_scale(nu_, r, constant_);
      out[1](i, j) = matern_value(nu_, r, constant_);
    }
  }
  return out;
}

// --- LinearKernel -----------------------------------------------------------

LinearKernel::LinearKernel(Real constant) : constant_(constant) {
  require_positive(constant_, "LinearKernel: constant");
}

Mat LinearKernel::evaluate(const Mat& X) const {
  Mat K(X.rows(), X.rows());
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.rows(); ++j) K(i, j) = constant_ * row_dot(X, i, X, j);
  return K;
}

Mat LinearKernel::cross(const Mat& X, const Mat& Y) const {
  check_same_cols(X, Y, "LinearKernel::cross");
  Mat K(X.rows(), Y.rows());
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < Y.rows(); ++j) K(i, j) = constant_ * row_dot(X, i, Y, j);
  return K;
}

Vec LinearKernel::diag(const Mat& X) const {
  Vec out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) out[static_cast<Size>(i)] = constant_ * row_sq_norm(X, i);
  return out;
}

Vec LinearKernel::log_params() const { return {std::log(constant_)}; }

void LinearKernel::set_log_params(const Vec& theta) {
  check_log_params(theta, 1, "LinearKernel::set_log_params");
  constant_ = std::exp(theta[0]);
  require_positive(constant_, "LinearKernel: constant");
}

std::vector<Mat> LinearKernel::gradients(const Mat& X) const { return {evaluate(X)}; }

// --- WhiteKernel ------------------------------------------------------------

WhiteKernel::WhiteKernel(Real noise_level) : noise_level_(noise_level) {
  require_positive(noise_level_, "WhiteKernel: noise_level");
}

Mat WhiteKernel::evaluate(const Mat& X) const {
  Mat K = Mat::zeros(X.rows(), X.rows());
  for (Index i = 0; i < X.rows(); ++i) K(i, i) = noise_level_;
  return K;
}

Mat WhiteKernel::cross(const Mat& X, const Mat& Y) const {
  check_same_cols(X, Y, "WhiteKernel::cross");
  if (X.rows() == Y.rows() && X.data() == Y.data()) return evaluate(X);
  return Mat::zeros(X.rows(), Y.rows());
}

Vec WhiteKernel::diag(const Mat& X) const { return Vec(static_cast<Size>(X.rows()), noise_level_); }

Vec WhiteKernel::log_params() const { return {std::log(noise_level_)}; }

void WhiteKernel::set_log_params(const Vec& theta) {
  check_log_params(theta, 1, "WhiteKernel::set_log_params");
  noise_level_ = std::exp(theta[0]);
  require_positive(noise_level_, "WhiteKernel: noise_level");
}

std::vector<Mat> WhiteKernel::gradients(const Mat& X) const { return {evaluate(X)}; }

// --- kernel factory ---------------------------------------------------------

std::unique_ptr<Kernel> make_kernel(const std::string& name) {
  if (name == "rbf") return std::make_unique<RbfKernel>();
  if (name == "matern32") return std::make_unique<MaternKernel>(Real(1.5));
  if (name == "matern52") return std::make_unique<MaternKernel>(Real(2.5));
  if (name == "linear") return std::make_unique<LinearKernel>();
  if (name == "white") return std::make_unique<WhiteKernel>();
  throw ValueError("unknown kernel '" + name + "'");
}

// --- GaussianProcessRegressor ----------------------------------------------

GaussianProcessRegressor::GaussianProcessRegressor() : kernel_(make_kernel(kernel_name_)) {}

GaussianProcessRegressor::GaussianProcessRegressor(const GaussianProcessRegressor& other)
    : Regressor(other),
      kernel_name_(other.kernel_name_),
      alpha_(other.alpha_),
      normalize_y_(other.normalize_y_),
      optimizer_(other.optimizer_),
      n_restarts_optimizer_(other.n_restarts_optimizer_),
      random_state_(other.random_state_),
      kernel_(other.kernel_ ? other.kernel_->clone() : make_kernel(other.kernel_name_)),
      X_train_(other.X_train_),
      y_train_(other.y_train_),
      y_mean_(other.y_mean_),
      y_std_(other.y_std_),
      coef_(other.coef_),
      L_(other.L_),
      log_likelihood_(other.log_likelihood_),
      fitted_(other.fitted_) {}

GaussianProcessRegressor& GaussianProcessRegressor::operator=(const GaussianProcessRegressor& other) {
  if (this == &other) return *this;
  kernel_name_ = other.kernel_name_;
  alpha_ = other.alpha_;
  normalize_y_ = other.normalize_y_;
  optimizer_ = other.optimizer_;
  n_restarts_optimizer_ = other.n_restarts_optimizer_;
  random_state_ = other.random_state_;
  kernel_ = other.kernel_ ? other.kernel_->clone() : make_kernel(other.kernel_name_);
  X_train_ = other.X_train_;
  y_train_ = other.y_train_;
  y_mean_ = other.y_mean_;
  y_std_ = other.y_std_;
  coef_ = other.coef_;
  L_ = other.L_;
  log_likelihood_ = other.log_likelihood_;
  fitted_ = other.fitted_;
  return *this;
}

void GaussianProcessRegressor::fit(const Mat& X, const Vec& y) {
  if (X.rows() != static_cast<Index>(y.size()))
    throw ShapeError("GaussianProcessRegressor: X/y length mismatch");
  if (X.rows() == 0) throw ValueError("GaussianProcessRegressor: empty training data");
  if (X.cols() == 0) throw ValueError("GaussianProcessRegressor: X has no features");

  fitted_ = false;
  X_train_ = X;
  y_train_ = y;
  y_mean_ = 0;
  y_std_ = 1;
  Vec ys = y;
  if (normalize_y_) {
    y_mean_ = stats::mean(y);
    const Real sd = std::sqrt(stats::variance(y));
    if (sd > 0) y_std_ = sd;
    for (auto& v : ys) v = (v - y_mean_) / y_std_;
  }

  kernel_ = make_kernel(kernel_name_);
  const Vec theta0 = kernel_->log_params();

  // Negative log marginal likelihood and its gradient with respect to the
  // kernel's log hyperparameters (Rasmussen & Williams, sec. 5.4.1):
  //   d nlml / d theta = 0.5 * trace((K^-1 - a a^T) dK/d theta),  a = K^-1 y.
  auto objective = [&](const Vec& theta, Vec& grad) -> Real {
    kernel_->set_log_params(theta);
    const Mat K = kernel_->evaluate(X_train_);
    Mat L;
    Real jitter = 0;
    if (!cholesky_jittered(K, std::max<Real>(alpha_, 1e-10), std::max<Real>(1e-6, alpha_), L, jitter)) {
      grad.assign(theta.size(), 0);
      return Real(1e25);
    }
    const Vec a = linalg::cholesky_solve(L, ys);
    Real nlml = 0.5 * linalg::dot(ys, a);
    for (Index i = 0; i < L.rows(); ++i) nlml += std::log(L(i, i));
    nlml += 0.5 * static_cast<Real>(X_train_.rows()) * kLog2Pi;

    grad.assign(theta.size(), 0);
    const Index n = X_train_.rows();
    Mat K_inv(n, n);
    Vec unit(static_cast<Size>(n), 0);
    for (Index j = 0; j < n; ++j) {
      unit[static_cast<Size>(j)] = 1;
      const Vec col = linalg::cholesky_solve(L, unit);
      unit[static_cast<Size>(j)] = 0;
      for (Index i = 0; i < n; ++i) K_inv(i, j) = col[static_cast<Size>(i)];
    }
    const std::vector<Mat> dK = kernel_->gradients(X_train_);
    for (Size p = 0; p < dK.size(); ++p) {
      Real trace = 0;
      for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j)
          trace += (K_inv(i, j) - a[static_cast<Size>(i)] * a[static_cast<Size>(j)]) * dK[p](i, j);
      grad[p] = 0.5 * trace;
    }
    return nlml;
  };

  if (optimizer_) {
    Rng rng(resolve_seed(random_state_));
    Vec grad;
    Vec best = theta0;
    Real best_f = objective(best, grad);
    const int restarts = std::max(0, n_restarts_optimizer_);
    for (int restart = 0; restart <= restarts; ++restart) {
      Vec start = theta0;
      if (restart > 0)
        for (auto& v : start) v += 0.5 * rng.normal();
      optim::LbfgsOptions options;
      options.max_iter = 200;
      const optim::LbfgsResult result = optim::lbfgs(objective, start, options);
      if (result.f < best_f) {
        best_f = result.f;
        best = result.x;
      }
    }
    kernel_->set_log_params(best);
  } else {
    kernel_->set_log_params(theta0);
  }

  Mat K = kernel_->evaluate(X_train_);
  Mat L;
  Real jitter = 0;
  if (!cholesky_jittered(K, alpha_, std::max<Real>(1e-6, alpha_), L, jitter))
    throw ValueError("GaussianProcessRegressor: kernel matrix is not positive definite");
  L_ = std::move(L);
  coef_ = linalg::cholesky_solve(L_, ys);

  Real lml = -0.5 * linalg::dot(ys, coef_);
  for (Index i = 0; i < L_.rows(); ++i) lml -= std::log(L_(i, i));
  lml -= 0.5 * static_cast<Real>(X_train_.rows()) * kLog2Pi;
  log_likelihood_ = lml;
  fitted_ = true;
}

Vec GaussianProcessRegressor::predict_raw(const Mat& X, Vec* stddev) const {
  if (!fitted_) throw NotFittedError("GaussianProcessRegressor: not fitted");
  check_features(X, X_train_.cols(), "GaussianProcessRegressor");
  const Mat k_trans = kernel_->cross(X, X_train_);
  Vec mean = linalg::gemv(k_trans, coef_);
  if (stddev) {
    const Vec k_diag = kernel_->diag(X);
    stddev->resize(static_cast<Size>(X.rows()));
    Vec k(static_cast<Size>(X_train_.rows()));
    for (Index i = 0; i < X.rows(); ++i) {
      for (Index j = 0; j < X_train_.rows(); ++j) k[static_cast<Size>(j)] = k_trans(i, j);
      const Vec v = linalg::cholesky_solve(L_, k);
      const Real variance = k_diag[static_cast<Size>(i)] - linalg::dot(k, v);
      (*stddev)[static_cast<Size>(i)] = std::sqrt(std::max<Real>(variance, 0));
    }
    for (auto& v : *stddev) v *= y_std_;
  }
  for (auto& v : mean) v = v * y_std_ + y_mean_;
  return mean;
}

Vec GaussianProcessRegressor::predict(const Mat& X) const { return predict_raw(X, nullptr); }

Vec GaussianProcessRegressor::predict(const Mat& X, Vec& stddev) const { return predict_raw(X, &stddev); }

void GaussianProcessRegressor::predict(const Mat& X, Vec& mean, Vec& stddev) const {
  mean = predict_raw(X, &stddev);
}

Mat GaussianProcessRegressor::sample_y(const Mat& X, int n_samples) const {
  if (!fitted_) throw NotFittedError("GaussianProcessRegressor: not fitted");
  if (n_samples <= 0) throw ValueError("GaussianProcessRegressor::sample_y: n_samples must be positive");
  check_features(X, X_train_.cols(), "GaussianProcessRegressor");
  const Index n_test = X.rows();
  const Index n_train = X_train_.rows();
  const Mat k_trans = kernel_->cross(X, X_train_);
  const Vec mean_raw = linalg::gemv(k_trans, coef_);

  // M = K^-1 k_trans^T, then cov = K(X, X) - k_trans M.
  Mat M(n_train, n_test);
  Vec k(static_cast<Size>(n_train));
  for (Index i = 0; i < n_test; ++i) {
    for (Index j = 0; j < n_train; ++j) k[static_cast<Size>(j)] = k_trans(i, j);
    const Vec v = linalg::cholesky_solve(L_, k);
    for (Index j = 0; j < n_train; ++j) M(j, i) = v[static_cast<Size>(j)];
  }
  Mat cov = kernel_->evaluate(X);
  linalg::gemm(false, false, -1.0, k_trans, M, 1.0, cov);

  Mat Lc;
  Real jitter = 1e-10;
  bool ok = false;
  for (int attempt = 0; attempt < 8 && !ok; ++attempt) {
    Mat A = cov;
    for (Index i = 0; i < n_test; ++i) A(i, i) += jitter;
    ok = linalg::cholesky(A, Lc);
    jitter *= 10;
  }
  if (!ok) throw ValueError("GaussianProcessRegressor::sample_y: predictive covariance is not positive definite");

  Rng rng(resolve_seed(random_state_));
  Mat samples(n_samples, n_test);
  Vec z(static_cast<Size>(n_test));
  for (int s = 0; s < n_samples; ++s) {
    for (auto& v : z) v = rng.normal();
    for (Index i = 0; i < n_test; ++i) {
      Real value = mean_raw[static_cast<Size>(i)];
      for (Index j = 0; j <= i; ++j) value += Lc(i, j) * z[static_cast<Size>(j)];
      samples(s, i) = value * y_std_ + y_mean_;
    }
  }
  return samples;
}

ParamMap GaussianProcessRegressor::get_params() const {
  ParamMap p;
  p.set("kernel", kernel_name_);
  p.set("alpha", alpha_);
  p.set("normalize_y", normalize_y_);
  p.set("optimizer", optimizer_);
  p.set("n_restarts_optimizer", n_restarts_optimizer_);
  p.set("random_state", random_state_);
  return p;
}

void GaussianProcessRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (key == "kernel") {
    const std::string& name = as_string(value);
    if (name != "rbf" && name != "matern32" && name != "matern52" && name != "linear")
      throw ValueError("gaussian_process: unknown kernel '" + name + "'");
    kernel_name_ = name;
    kernel_ = make_kernel(kernel_name_);
  } else if (key == "alpha") {
    const Real alpha = as_real(value);
    if (alpha < 0) throw ValueError("gaussian_process: alpha must be non-negative");
    alpha_ = alpha;
  } else if (key == "normalize_y") {
    normalize_y_ = as_bool(value);
  } else if (key == "optimizer") {
    optimizer_ = as_bool(value);
  } else if (key == "n_restarts_optimizer") {
    const int restarts = as_int(value);
    if (restarts < 0) throw ValueError("gaussian_process: n_restarts_optimizer must be non-negative");
    n_restarts_optimizer_ = restarts;
  } else if (key == "random_state") {
    random_state_ = as_int(value);
  } else {
    throw ValueError("gaussian_process: unknown parameter '" + key + "'");
  }
}

Real GaussianProcessRegressor::log_marginal_likelihood() const {
  if (!fitted_) throw NotFittedError("GaussianProcessRegressor: not fitted");
  return log_likelihood_;
}

void GaussianProcessRegressor::save(BinaryWriter& w) const {
  write_all(w, kernel_name_, alpha_, normalize_y_, optimizer_, n_restarts_optimizer_, random_state_);
  write_field(w, kernel_->log_params());
  write_field(w, fitted_);
  if (fitted_)
    write_all(w, X_train_, y_train_, y_mean_, y_std_, coef_, L_, log_likelihood_);
}

void GaussianProcessRegressor::load(BinaryReader& r) {
  read_all(r, kernel_name_, alpha_, normalize_y_, optimizer_, n_restarts_optimizer_, random_state_);
  Vec theta;
  read_field(r, theta);
  kernel_ = make_kernel(kernel_name_);
  kernel_->set_log_params(theta);
  read_field(r, fitted_);
  if (fitted_) {
    read_all(r, X_train_, y_train_, y_mean_, y_std_, coef_, L_, log_likelihood_);
  } else {
    X_train_ = Mat();
    y_train_.clear();
    y_mean_ = 0;
    y_std_ = 1;
    coef_.clear();
    L_ = Mat();
    log_likelihood_ = 0;
  }
}

}  // namespace eml
