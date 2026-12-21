#include "eml/ensemble/adaboost.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "eml/core/rng.hpp"

namespace eml {
namespace {

void check_fit_input(const Mat& X, Size y_size, const char* who) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (y_size != static_cast<Size>(X.rows()))
    throw ShapeError(std::string(who) + ": X/y length mismatch");
}

}  // namespace

// --- AdaBoostClassifier (SAMME) ---------------------------------------------

void AdaBoostClassifier::fit(const Mat& X, const Labels& y) {
  check_fit_input(X, y.size(), "AdaBoostClassifier");
  if (n_estimators_ < 1) throw ValueError("AdaBoostClassifier: n_estimators must be >= 1");
  if (learning_rate_ <= 0) throw ValueError("AdaBoostClassifier: learning_rate must be > 0");

  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("AdaBoostClassifier: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const Index n = X.rows();
  const int n_classes = static_cast<int>(classes_.size());

  Vec weights(static_cast<Size>(n), 1.0 / static_cast<Real>(n));
  estimators_.clear();
  estimator_weights_.clear();
  estimator_errors_.clear();

  Rng rng(resolve_seed(random_state_));
  for (int t = 0; t < n_estimators_; ++t) {
    DecisionTreeClassifier stump;
    stump.set_param("max_depth", 1);
    stump.set_param("random_state", static_cast<int>(rng.next_u64() & 0x7fffffff));
    stump.fit(X, encoded, weights);

    const Labels pred = stump.predict(X);
    Real err = 0;
    for (Index i = 0; i < n; ++i)
      if (pred[static_cast<Size>(i)] != encoded[static_cast<Size>(i)])
        err += weights[static_cast<Size>(i)];
    err = std::min(std::max(err, Real(0)), Real(1));

    if (err <= 0) {
      // Perfect stump: keep it and stop.
      estimators_.push_back(std::move(stump));
      estimator_errors_.push_back(0);
      estimator_weights_.push_back(1.0);
      break;
    }
    // SAMME: a stump must beat random guessing to get a positive weight.
    if (err >= 1.0 - 1.0 / static_cast<Real>(n_classes)) {
      if (estimators_.empty()) {
        // Degenerate data: keep a single weak stump so predict still works.
        estimators_.push_back(std::move(stump));
        estimator_errors_.push_back(err);
        estimator_weights_.push_back(1.0);
      }
      break;
    }

    const Real alpha = learning_rate_ * (std::log((1 - err) / err) +
                                         std::log(static_cast<Real>(n_classes) - 1.0));
    if (!(alpha > 0)) break;

    estimators_.push_back(std::move(stump));
    estimator_errors_.push_back(err);
    estimator_weights_.push_back(alpha);

    Real total = 0;
    const Real boost = std::exp(alpha);
    for (Index i = 0; i < n; ++i) {
      if (pred[static_cast<Size>(i)] != encoded[static_cast<Size>(i)])
        weights[static_cast<Size>(i)] *= boost;
      total += weights[static_cast<Size>(i)];
    }
    for (auto& w : weights) w /= total;
  }

  if (estimators_.empty()) throw ValueError("AdaBoostClassifier: no estimator could be trained");
  fitted_ = true;
}

Mat AdaBoostClassifier::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("AdaBoostClassifier: not fitted");
  check_features(X, estimators_.front().n_features(), "AdaBoostClassifier");
  Mat votes = Mat::zeros(X.rows(), static_cast<Index>(classes_.size()));
  Real total = 0;
  for (Size t = 0; t < estimators_.size(); ++t) {
    const Labels pred = estimators_[t].predict(X);
    const Real weight = estimator_weights_[t];
    for (Index i = 0; i < X.rows(); ++i)
      votes(i, pred[static_cast<Size>(i)]) += weight;
    total += weight;
  }
  if (total > 0)
    for (Index i = 0; i < votes.rows(); ++i)
      for (Index c = 0; c < votes.cols(); ++c) votes(i, c) /= total;
  return votes;
}

Labels AdaBoostClassifier::predict(const Mat& X) const {
  const Mat proba = predict_proba(X);
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    int best = 0;
    for (Index c = 1; c < proba.cols(); ++c)
      if (proba(i, c) > proba(i, best)) best = static_cast<int>(c);
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

ParamMap AdaBoostClassifier::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("learning_rate", learning_rate_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void AdaBoostClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "learning_rate") learning_rate_ = as_real(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("adaboost_classifier: unknown parameter '" + key + "'");
}

void AdaBoostClassifier::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, learning_rate_, static_cast<int>(random_state_), classes_,
            estimator_weights_, estimator_errors_, fitted_);
  w.scalar<std::uint64_t>(estimators_.size());
  for (const auto& estimator : estimators_) estimator.save(w);
}

void AdaBoostClassifier::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_estimators_, learning_rate_, random_state, classes_, estimator_weights_,
           estimator_errors_, fitted_);
  random_state_ = random_state;
  const auto count = r.scalar<std::uint64_t>();
  estimators_.resize(static_cast<Size>(count));
  for (auto& estimator : estimators_) estimator.load(r);
}

// --- AdaBoostRegressor (AdaBoost.R2) ----------------------------------------

void AdaBoostRegressor::fit(const Mat& X, const Vec& y) {
  check_fit_input(X, y.size(), "AdaBoostRegressor");
  if (n_estimators_ < 1) throw ValueError("AdaBoostRegressor: n_estimators must be >= 1");
  if (learning_rate_ <= 0) throw ValueError("AdaBoostRegressor: learning_rate must be > 0");
  for (Real v : y)
    if (is_nan(v) || !is_finite(v)) throw ValueError("AdaBoostRegressor: target contains NaN or infinity");

  const Index n = X.rows();
  Vec weights(static_cast<Size>(n), 1.0 / static_cast<Real>(n));
  estimators_.clear();
  estimator_weights_.clear();
  estimator_errors_.clear();

  Rng rng(resolve_seed(random_state_));
  for (int t = 0; t < n_estimators_; ++t) {
    DecisionTreeRegressor stump;
    stump.set_param("max_depth", 3);
    stump.set_param("random_state", static_cast<int>(rng.next_u64() & 0x7fffffff));
    stump.fit(X, y, weights);

    const Vec pred = stump.predict(X);
    Vec abs_err(static_cast<Size>(n));
    Real max_err = 0;
    for (Index i = 0; i < n; ++i) {
      abs_err[static_cast<Size>(i)] = std::abs(pred[static_cast<Size>(i)] - y[static_cast<Size>(i)]);
      max_err = std::max(max_err, abs_err[static_cast<Size>(i)]);
    }
    if (max_err <= 0) {
      estimators_.push_back(std::move(stump));
      estimator_errors_.push_back(0);
      estimator_weights_.push_back(1.0);
      break;
    }
    Real err = 0;
    for (Index i = 0; i < n; ++i)
      err += weights[static_cast<Size>(i)] * abs_err[static_cast<Size>(i)] / max_err;
    err = std::min(std::max(err, Real(0)), Real(1));
    if (err >= 0.5) {
      if (estimators_.empty()) {
        // Degenerate data: keep a single weak stump so predict still works.
        estimators_.push_back(std::move(stump));
        estimator_errors_.push_back(err);
        estimator_weights_.push_back(1.0);
      }
      break;  // no better than chance
    }
    err = std::max(err, Real(1e-10));

    const Real beta = err / (1 - err);
    const Real alpha = learning_rate_ * std::log(1 / beta);

    estimators_.push_back(std::move(stump));
    estimator_errors_.push_back(err);
    estimator_weights_.push_back(alpha);

    Real total = 0;
    for (Index i = 0; i < n; ++i) {
      // exp(alpha * e_i) == beta^(-learning_rate * e_i), the classic R2
      // update at learning_rate == 1 (up to a constant that cancels).
      weights[static_cast<Size>(i)] *=
          std::exp(alpha * abs_err[static_cast<Size>(i)] / max_err);
      total += weights[static_cast<Size>(i)];
    }
    for (auto& w : weights) w /= total;
  }

  if (estimators_.empty()) throw ValueError("AdaBoostRegressor: no estimator could be trained");
  fitted_ = true;
}

Vec AdaBoostRegressor::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("AdaBoostRegressor: not fitted");
  check_features(X, estimators_.front().n_features(), "AdaBoostRegressor");
  std::vector<Vec> preds;
  preds.reserve(estimators_.size());
  for (const auto& estimator : estimators_) preds.push_back(estimator.predict(X));

  Vec out(static_cast<Size>(X.rows()));
  std::vector<std::pair<Real, Real>> votes;
  for (Index i = 0; i < X.rows(); ++i) {
    votes.clear();
    Real total = 0;
    for (Size t = 0; t < estimators_.size(); ++t) {
      if (estimator_weights_[t] <= 0) continue;
      votes.emplace_back(preds[t][static_cast<Size>(i)], estimator_weights_[t]);
      total += estimator_weights_[t];
    }
    if (votes.empty()) {
      out[static_cast<Size>(i)] = 0;
      continue;
    }
    std::sort(votes.begin(), votes.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    // Weighted median of the estimator predictions.
    Real cumulative = 0;
    out[static_cast<Size>(i)] = votes.back().first;
    for (const auto& vote : votes) {
      cumulative += vote.second;
      if (cumulative >= 0.5 * total) {
        out[static_cast<Size>(i)] = vote.first;
        break;
      }
    }
  }
  return out;
}

ParamMap AdaBoostRegressor::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("learning_rate", learning_rate_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void AdaBoostRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "learning_rate") learning_rate_ = as_real(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("adaboost_regressor: unknown parameter '" + key + "'");
}

void AdaBoostRegressor::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, learning_rate_, static_cast<int>(random_state_),
            estimator_weights_, estimator_errors_, fitted_);
  w.scalar<std::uint64_t>(estimators_.size());
  for (const auto& estimator : estimators_) estimator.save(w);
}

void AdaBoostRegressor::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_estimators_, learning_rate_, random_state, estimator_weights_, estimator_errors_,
           fitted_);
  random_state_ = random_state;
  const auto count = r.scalar<std::uint64_t>();
  estimators_.resize(static_cast<Size>(count));
  for (auto& estimator : estimators_) estimator.load(r);
}

}  // namespace eml
