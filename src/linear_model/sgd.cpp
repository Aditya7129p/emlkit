#include "eml/linear_model/sgd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "eml/core/rng.hpp"

namespace eml {
namespace {

constexpr Real kHuberDelta = 1.0;

Real sign_of(Real v) { return v > 0 ? Real(1) : (v < 0 ? Real(-1) : Real(0)); }

Real sigmoid(Real z) {
  if (z >= 0) {
    const Real e = std::exp(-z);
    return 1 / (1 + e);
  }
  const Real e = std::exp(z);
  return e / (1 + e);
}

void validate_optimizer(const std::string& who, const std::string& penalty, Real alpha,
                        Real l1_ratio, int max_iter, Real tol, const std::string& learning_rate,
                        Real eta0) {
  if (penalty != "l2" && penalty != "l1" && penalty != "elasticnet" && penalty != "none")
    throw ValueError(who + ": unknown penalty '" + penalty + "'");
  if (alpha < 0) throw ValueError(who + ": alpha must be >= 0");
  if (l1_ratio < 0 || l1_ratio > 1) throw ValueError(who + ": l1_ratio must be in [0, 1]");
  if (max_iter < 1) throw ValueError(who + ": max_iter must be >= 1");
  if (tol < 0) throw ValueError(who + ": tol must be >= 0");
  if (learning_rate != "optimal" && learning_rate != "constant")
    throw ValueError(who + ": learning_rate must be 'optimal' or 'constant'");
  if (!(eta0 > 0)) throw ValueError(who + ": eta0 must be > 0");
}

Real regularization_grad(Real w, Real alpha, const std::string& penalty, Real l1_ratio) {
  if (penalty == "l2") return alpha * w;
  if (penalty == "l1") return alpha * sign_of(w);
  if (penalty == "elasticnet") return alpha * (l1_ratio * sign_of(w) + (1 - l1_ratio) * w);
  return 0;
}

Real learning_rate_at(const std::string& schedule, Real eta0, Real alpha, std::uint64_t step) {
  if (schedule == "constant" || alpha <= 0) return eta0;
  const Real t0 = 1.0 / (alpha * eta0);
  return 1.0 / (alpha * (static_cast<Real>(step) + t0));
}

void check_regression_input(const Mat& X, const Vec& y, const char* who) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (y.size() != static_cast<Size>(X.rows()))
    throw ShapeError(std::string(who) + ": X/y length mismatch");
  for (Real v : y)
    if (is_nan(v) || !is_finite(v))
      throw ValueError(std::string(who) + ": target contains NaN or infinity");
}

}  // namespace

// --- SGDClassifier ----------------------------------------------------------

void SGDClassifier::fit(const Mat& X, const Labels& y) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("SGDClassifier: empty training data");
  if (y.size() != static_cast<Size>(X.rows()))
    throw ShapeError("SGDClassifier: X/y length mismatch");
  if (loss_ != "hinge" && loss_ != "log_loss" && loss_ != "squared_hinge" && loss_ != "perceptron")
    throw ValueError("SGDClassifier: unknown loss '" + loss_ + "'");
  validate_optimizer("SGDClassifier", penalty_, alpha_, l1_ratio_, max_iter_, tol_,
                     learning_rate_, eta0_);

  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("SGDClassifier: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const Index n = X.rows();
  const Index p = X.cols();
  const int k = static_cast<int>(classes_.size());

  coef_ = Mat::zeros(k, p);
  intercept_.assign(static_cast<Size>(k), 0);
  Rng rng(resolve_seed(random_state_));
  std::vector<int> order(static_cast<Size>(n));
  std::iota(order.begin(), order.end(), 0);
  std::uint64_t step = 0;

  for (int c = 0; c < k; ++c) {
    Vec w(static_cast<Size>(p), 0);
    Real b = 0;
    for (int epoch = 0; epoch < max_iter_; ++epoch) {
      if (shuffle_) rng.shuffle(order);
      Real max_delta = 0;
      for (Index s = 0; s < n; ++s) {
        const Index i = order[static_cast<Size>(s)];
        const Real* xi = X.data() + i * p;
        Real margin = b;
        for (Index j = 0; j < p; ++j) margin += w[static_cast<Size>(j)] * xi[j];
        const Real t = encoded[static_cast<Size>(i)] == c ? Real(1) : Real(-1);

        Real g = 0;  // d(loss)/d(margin)
        if (loss_ == "hinge") {
          if (t * margin < 1) g = -t;
        } else if (loss_ == "log_loss") {
          g = -t * sigmoid(-t * margin);
        } else if (loss_ == "squared_hinge") {
          if (t * margin < 1) g = -2 * t * (1 - t * margin);
        } else {  // perceptron
          if (t * margin <= 0) g = -t;
        }

        const Real eta = learning_rate_at(learning_rate_, eta0_, alpha_, step++);
        for (Index j = 0; j < p; ++j) {
          const Real grad =
              g * xi[j] + regularization_grad(w[static_cast<Size>(j)], alpha_, penalty_, l1_ratio_);
          const Real delta = eta * grad;
          w[static_cast<Size>(j)] -= delta;
          max_delta = std::max(max_delta, std::abs(delta));
        }
        const Real db = eta * g;
        b -= db;
        max_delta = std::max(max_delta, std::abs(db));
      }
      if (max_delta < tol_) break;
    }
    for (Index j = 0; j < p; ++j) coef_(c, j) = w[static_cast<Size>(j)];
    intercept_[static_cast<Size>(c)] = b;
  }
  fitted_ = true;
}

Labels SGDClassifier::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("SGDClassifier: not fitted");
  check_features(X, coef_.cols(), "SGDClassifier");
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    int best = 0;
    Real best_score = -std::numeric_limits<Real>::infinity();
    for (Index c = 0; c < coef_.rows(); ++c) {
      Real score = intercept_[static_cast<Size>(c)];
      for (Index j = 0; j < coef_.cols(); ++j) score += coef_(c, j) * X(i, j);
      if (score > best_score) {
        best_score = score;
        best = static_cast<int>(c);
      }
    }
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

Mat SGDClassifier::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("SGDClassifier: not fitted");
  if (loss_ != "log_loss")
    throw NotSupportedError("SGDClassifier: predict_proba requires loss='log_loss'");
  check_features(X, coef_.cols(), "SGDClassifier");
  Mat out(X.rows(), coef_.rows());
  for (Index i = 0; i < X.rows(); ++i)
    for (Index c = 0; c < coef_.rows(); ++c) {
      Real score = intercept_[static_cast<Size>(c)];
      for (Index j = 0; j < coef_.cols(); ++j) score += coef_(c, j) * X(i, j);
      out(i, c) = sigmoid(score);
    }
  for (Index i = 0; i < out.rows(); ++i) {
    Real total = 0;
    for (Index c = 0; c < out.cols(); ++c) total += out(i, c);
    for (Index c = 0; c < out.cols(); ++c)
      out(i, c) = total > 0 ? out(i, c) / total : 1.0 / static_cast<Real>(out.cols());
  }
  return out;
}

ParamMap SGDClassifier::get_params() const {
  ParamMap p;
  p.set("loss", loss_);
  p.set("penalty", penalty_);
  p.set("alpha", alpha_);
  p.set("l1_ratio", l1_ratio_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  p.set("learning_rate", learning_rate_);
  p.set("eta0", eta0_);
  p.set("shuffle", shuffle_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void SGDClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (key == "loss") {
    const std::string loss = as_string(value);
    if (loss != "hinge" && loss != "log_loss" && loss != "squared_hinge" && loss != "perceptron")
      throw ValueError("SGDClassifier: unknown loss '" + loss + "'");
    loss_ = loss;
  } else if (key == "penalty") {
    const std::string penalty = as_string(value);
    if (penalty != "l2" && penalty != "l1" && penalty != "elasticnet" && penalty != "none")
      throw ValueError("SGDClassifier: unknown penalty '" + penalty + "'");
    penalty_ = penalty;
  } else if (key == "alpha") {
    alpha_ = as_real(value);
  } else if (key == "l1_ratio") {
    l1_ratio_ = as_real(value);
  } else if (key == "max_iter") {
    max_iter_ = as_int(value);
  } else if (key == "tol") {
    tol_ = as_real(value);
  } else if (key == "learning_rate") {
    const std::string schedule = as_string(value);
    if (schedule != "optimal" && schedule != "constant")
      throw ValueError("SGDClassifier: learning_rate must be 'optimal' or 'constant'");
    learning_rate_ = schedule;
  } else if (key == "eta0") {
    eta0_ = as_real(value);
  } else if (key == "shuffle") {
    shuffle_ = as_bool(value);
  } else if (key == "random_state") {
    random_state_ = as_int(value);
  } else {
    throw ValueError("sgd_classifier: unknown parameter '" + key + "'");
  }
}

void SGDClassifier::save(BinaryWriter& w) const {
  write_all(w, loss_, penalty_, alpha_, l1_ratio_, max_iter_, tol_, learning_rate_, eta0_, shuffle_,
            static_cast<int>(random_state_), coef_, intercept_, classes_, fitted_);
}

void SGDClassifier::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, loss_, penalty_, alpha_, l1_ratio_, max_iter_, tol_, learning_rate_, eta0_, shuffle_,
           random_state, coef_, intercept_, classes_, fitted_);
  random_state_ = random_state;
}

// --- SGDRegressor -----------------------------------------------------------

void SGDRegressor::fit(const Mat& X, const Vec& y) {
  check_regression_input(X, y, "SGDRegressor");
  if (loss_ != "squared_error" && loss_ != "huber")
    throw ValueError("SGDRegressor: unknown loss '" + loss_ + "'");
  validate_optimizer("SGDRegressor", penalty_, alpha_, l1_ratio_, max_iter_, tol_,
                     learning_rate_, eta0_);

  const Index n = X.rows();
  const Index p = X.cols();
  coef_.assign(static_cast<Size>(p), 0);
  intercept_ = 0;

  Rng rng(resolve_seed(random_state_));
  std::vector<int> order(static_cast<Size>(n));
  std::iota(order.begin(), order.end(), 0);
  std::uint64_t step = 0;

  for (int epoch = 0; epoch < max_iter_; ++epoch) {
    if (shuffle_) rng.shuffle(order);
    Real max_delta = 0;
    for (Index s = 0; s < n; ++s) {
      const Index i = order[static_cast<Size>(s)];
      const Real* xi = X.data() + i * p;
      Real pred = intercept_;
      for (Index j = 0; j < p; ++j) pred += coef_[static_cast<Size>(j)] * xi[j];
      const Real residual = pred - y[static_cast<Size>(i)];

      Real g;
      if (loss_ == "huber") {
        g = std::abs(residual) <= kHuberDelta ? residual : kHuberDelta * sign_of(residual);
      } else {
        g = residual;
      }

      const Real eta = learning_rate_at(learning_rate_, eta0_, alpha_, step++);
      for (Index j = 0; j < p; ++j) {
        const Real grad =
            g * xi[j] + regularization_grad(coef_[static_cast<Size>(j)], alpha_, penalty_, l1_ratio_);
        const Real delta = eta * grad;
        coef_[static_cast<Size>(j)] -= delta;
        max_delta = std::max(max_delta, std::abs(delta));
      }
      const Real db = eta * g;
      intercept_ -= db;
      max_delta = std::max(max_delta, std::abs(db));
    }
    if (max_delta < tol_) break;
  }
  fitted_ = true;
}

Vec SGDRegressor::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("SGDRegressor: not fitted");
  check_features(X, static_cast<Index>(coef_.size()), "SGDRegressor");
  Vec out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    Real value = intercept_;
    for (Index j = 0; j < X.cols(); ++j) value += coef_[static_cast<Size>(j)] * X(i, j);
    out[static_cast<Size>(i)] = value;
  }
  return out;
}

ParamMap SGDRegressor::get_params() const {
  ParamMap p;
  p.set("loss", loss_);
  p.set("penalty", penalty_);
  p.set("alpha", alpha_);
  p.set("l1_ratio", l1_ratio_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  p.set("learning_rate", learning_rate_);
  p.set("eta0", eta0_);
  p.set("shuffle", shuffle_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void SGDRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (key == "loss") {
    const std::string loss = as_string(value);
    if (loss != "squared_error" && loss != "huber")
      throw ValueError("SGDRegressor: unknown loss '" + loss + "'");
    loss_ = loss;
  } else if (key == "penalty") {
    const std::string penalty = as_string(value);
    if (penalty != "l2" && penalty != "l1" && penalty != "elasticnet" && penalty != "none")
      throw ValueError("SGDRegressor: unknown penalty '" + penalty + "'");
    penalty_ = penalty;
  } else if (key == "alpha") {
    alpha_ = as_real(value);
  } else if (key == "l1_ratio") {
    l1_ratio_ = as_real(value);
  } else if (key == "max_iter") {
    max_iter_ = as_int(value);
  } else if (key == "tol") {
    tol_ = as_real(value);
  } else if (key == "learning_rate") {
    const std::string schedule = as_string(value);
    if (schedule != "optimal" && schedule != "constant")
      throw ValueError("SGDRegressor: learning_rate must be 'optimal' or 'constant'");
    learning_rate_ = schedule;
  } else if (key == "eta0") {
    eta0_ = as_real(value);
  } else if (key == "shuffle") {
    shuffle_ = as_bool(value);
  } else if (key == "random_state") {
    random_state_ = as_int(value);
  } else {
    throw ValueError("sgd_regressor: unknown parameter '" + key + "'");
  }
}

void SGDRegressor::save(BinaryWriter& w) const {
  write_all(w, loss_, penalty_, alpha_, l1_ratio_, max_iter_, tol_, learning_rate_, eta0_, shuffle_,
            static_cast<int>(random_state_), coef_, intercept_, fitted_);
}

void SGDRegressor::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, loss_, penalty_, alpha_, l1_ratio_, max_iter_, tol_, learning_rate_, eta0_, shuffle_,
           random_state, coef_, intercept_, fitted_);
  random_state_ = random_state;
}

}  // namespace eml
