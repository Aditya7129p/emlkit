#include "eml/ensemble/gradient_boosting.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/stats.hpp"
#include "eml/data/split.hpp"

namespace eml {
namespace {

DecisionTreeRegressor make_tree(int max_depth, int min_samples_split, int min_samples_leaf,
                                const std::string& max_features, int seed) {
  DecisionTreeRegressor tree;
  tree.set_param("max_depth", max_depth);
  tree.set_param("min_samples_split", min_samples_split);
  tree.set_param("min_samples_leaf", min_samples_leaf);
  tree.set_param("max_features", max_features);
  tree.set_param("random_state", seed);
  return tree;
}

void check_boosting_input(const Mat& X, Size target_size, const char* who) {
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (static_cast<Size>(X.rows()) != target_size) throw ShapeError(std::string(who) + ": X/y length mismatch");
}

Real sigmoid(Real z) { return 1 / (1 + std::exp(-z)); }

}  // namespace

// --- GradientBoostingRegressor ----------------------------------------------

void GradientBoostingRegressor::fit(const Mat& X, const Vec& y) {
  check_boosting_input(X, y.size(), "GradientBoostingRegressor");
  if (n_estimators_ < 1) throw ValueError("gradient boosting: n_estimators must be >= 1");
  if (!(subsample_ > 0 && subsample_ <= 1)) throw ValueError("gradient boosting: subsample must be in (0, 1]");

  Rng rng(resolve_seed(random_state_));
  const Index n = X.rows();
  init_ = stats::mean(y);
  Vec pred(static_cast<Size>(n), init_);
  trees_.clear();
  trees_.reserve(static_cast<Size>(n_estimators_));
  // Without subsampling every tree sees the same matrix: bin once and share.
  const bool share_bins = subsample_ >= 1;
  tree_detail::BinnedData binned;
  if (share_bins) binned = tree_detail::make_binned(X, 256);

  for (int m = 0; m < n_estimators_; ++m) {
    Vec residual(static_cast<Size>(n));
    for (Index i = 0; i < n; ++i) residual[static_cast<Size>(i)] = y[static_cast<Size>(i)] - pred[static_cast<Size>(i)];

    DecisionTreeRegressor tree = make_tree(max_depth_, min_samples_split_, min_samples_leaf_,
                                           max_features_, static_cast<int>(rng.next_u64() & 0x7fffffff));
    if (share_bins) {
      tree.fit_binned(binned, residual, Vec{});
    } else {
      Mat Xs = X;
      Vec gs = residual;
      const int k = std::max(1, static_cast<int>(static_cast<Real>(n) * subsample_));
      const auto idx = rng.choice(static_cast<int>(n), k, false);
      Xs = take_rows(X, idx);
      gs = take_values(residual, idx);
      tree.fit(Xs, gs);
    }
    const Vec update = tree.predict(X);
    for (Index i = 0; i < n; ++i) pred[static_cast<Size>(i)] += learning_rate_ * update[static_cast<Size>(i)];
    trees_.push_back(std::move(tree));
  }
  fitted_ = true;
}

Vec GradientBoostingRegressor::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("GradientBoostingRegressor: not fitted");
  Vec out(static_cast<Size>(X.rows()), init_);
  for (const auto& tree : trees_) {
    const Vec update = tree.predict(X);
    for (Size i = 0; i < out.size(); ++i) out[i] += learning_rate_ * update[i];
  }
  return out;
}

Vec GradientBoostingRegressor::staged_predict(const Mat& X, int n_trees) const {
  if (!fitted_) throw NotFittedError("GradientBoostingRegressor: not fitted");
  const int limit = std::clamp(n_trees, 0, static_cast<int>(trees_.size()));
  Vec out(static_cast<Size>(X.rows()), init_);
  for (int t = 0; t < limit; ++t) {
    const Vec update = trees_[static_cast<Size>(t)].predict(X);
    for (Size i = 0; i < out.size(); ++i) out[i] += learning_rate_ * update[i];
  }
  return out;
}

Vec GradientBoostingRegressor::feature_importances() const {
  Vec out(static_cast<Size>(trees_.empty() ? 0 : trees_.front().n_features()), 0);
  for (const auto& tree : trees_) {
    const Vec fi = tree.feature_importances();
    for (Size j = 0; j < out.size() && j < fi.size(); ++j) out[j] += fi[j];
  }
  Real total = 0;
  for (Real& v : out) total += v;
  if (total > 0)
    for (Real& v : out) v /= total;
  return out;
}

ParamMap GradientBoostingRegressor::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("learning_rate", learning_rate_);
  p.set("max_depth", max_depth_);
  p.set("min_samples_split", min_samples_split_);
  p.set("min_samples_leaf", min_samples_leaf_);
  p.set("subsample", subsample_);
  p.set("max_features", max_features_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void GradientBoostingRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "learning_rate") learning_rate_ = as_real(value);
  else if (key == "max_depth") max_depth_ = as_int(value);
  else if (key == "min_samples_split") min_samples_split_ = as_int(value);
  else if (key == "min_samples_leaf") min_samples_leaf_ = as_int(value);
  else if (key == "subsample") subsample_ = as_real(value);
  else if (key == "max_features") max_features_ = as_string(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("gradient_boosting_regressor: unknown parameter '" + key + "'");
}

void GradientBoostingRegressor::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, learning_rate_, max_depth_, min_samples_split_, min_samples_leaf_,
            subsample_, max_features_, static_cast<int>(random_state_), init_, fitted_);
  w.scalar<std::uint64_t>(trees_.size());
  for (const auto& tree : trees_) tree.save(w);
}

void GradientBoostingRegressor::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_estimators_, learning_rate_, max_depth_, min_samples_split_, min_samples_leaf_,
           subsample_, max_features_, random_state, init_, fitted_);
  random_state_ = random_state;
  const auto count = r.scalar<std::uint64_t>();
  trees_.resize(static_cast<Size>(count));
  for (auto& tree : trees_) tree.load(r);
}

// --- GradientBoostingClassifier ---------------------------------------------

void GradientBoostingClassifier::fit(const Mat& X, const Labels& y) {
  check_boosting_input(X, y.size(), "GradientBoostingClassifier");
  if (n_estimators_ < 1) throw ValueError("gradient boosting: n_estimators must be >= 1");
  if (!(subsample_ > 0 && subsample_ <= 1)) throw ValueError("gradient boosting: subsample must be in (0, 1]");

  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("GradientBoostingClassifier: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const bool binary = k == 2;
  const int rows = binary ? 1 : k;
  const Index n = X.rows();
  Rng rng(resolve_seed(random_state_));

  // Initial raw scores from class priors.
  init_raw_.assign(static_cast<Size>(rows), 0);
  Vec priors(static_cast<Size>(k), 0);
  for (int c : encoded) priors[static_cast<Size>(c)] += 1;
  for (auto& p : priors) p = std::max<Real>(p / static_cast<Real>(n), 1e-6);
  if (binary) {
    init_raw_[0] = std::log(priors[1] / priors[0]);
  } else {
    for (int c = 0; c < k; ++c) init_raw_[static_cast<Size>(c)] = std::log(priors[static_cast<Size>(c)]);
  }

  Mat raw(n, rows);
  for (Index i = 0; i < n; ++i)
    for (int c = 0; c < rows; ++c) raw(i, c) = init_raw_[static_cast<Size>(c)];

  Mat proba(n, k);
  auto compute_proba = [&](const Mat& raw_scores, Mat& out) {
    if (binary) {
      for (Index i = 0; i < n; ++i) {
        const Real p = sigmoid(raw_scores(i, 0));
        out(i, 0) = 1 - p;
        out(i, 1) = p;
      }
    } else {
      for (Index i = 0; i < n; ++i) {
        Real max_z = -std::numeric_limits<Real>::infinity();
        for (int c = 0; c < k; ++c) max_z = std::max(max_z, raw_scores(i, c));
        Real denom = 0;
        for (int c = 0; c < k; ++c) {
          out(i, c) = std::exp(raw_scores(i, c) - max_z);
          denom += out(i, c);
        }
        for (int c = 0; c < k; ++c) out(i, c) /= denom;
      }
    }
  };

  trees_.clear();
  trees_.reserve(static_cast<Size>(n_estimators_ * rows));
  const bool share_bins = subsample_ >= 1;
  tree_detail::BinnedData binned;
  if (share_bins) binned = tree_detail::make_binned(X, 256);

  for (int m = 0; m < n_estimators_; ++m) {
    compute_proba(raw, proba);
    for (int r = 0; r < rows; ++r) {
      Vec g(static_cast<Size>(n));
      Vec h(static_cast<Size>(n));
      for (Index i = 0; i < n; ++i) {
        const Real p = binary ? proba(i, 1) : proba(i, r);
        const Real indicator = binary ? (encoded[static_cast<Size>(i)] == 1 ? 1.0 : 0.0)
                                      : (encoded[static_cast<Size>(i)] == r ? 1.0 : 0.0);
        g[static_cast<Size>(i)] = p - indicator;
        h[static_cast<Size>(i)] = std::max(p * (1 - p), Real(1e-12));
      }

      Mat Xs = X;
      Vec gs = g, hs = h;
      if (subsample_ < 1) {
        const int take = std::max(1, static_cast<int>(static_cast<Real>(n) * subsample_));
        const auto idx = rng.choice(static_cast<int>(n), take, false);
        Xs = take_rows(X, idx);
        gs = take_values(g, idx);
        hs = take_values(h, idx);
      }

      DecisionTreeRegressor tree = make_tree(max_depth_, min_samples_split_, min_samples_leaf_,
                                             max_features_, static_cast<int>(rng.next_u64() & 0x7fffffff));
      if (share_bins)
        tree.fit_binned(binned, gs, Vec{});
      else
        tree.fit(Xs, gs);

      const Labels leaves = tree.apply(Xs);
      Vec g_sum(static_cast<Size>(tree.n_nodes()), 0);
      Vec h_sum(static_cast<Size>(tree.n_nodes()), 0);
      for (Size i = 0; i < leaves.size(); ++i) {
        g_sum[static_cast<Size>(leaves[i])] += gs[i];
        h_sum[static_cast<Size>(leaves[i])] += hs[i];
      }
      tree.update_leaf_values([&](int leaf) {
        const Real denom = std::max(h_sum[static_cast<Size>(leaf)], Real(1e-12));
        return -g_sum[static_cast<Size>(leaf)] / denom;
      });

      const Vec update = tree.predict(X);
      for (Index i = 0; i < n; ++i) raw(i, r) += learning_rate_ * update[static_cast<Size>(i)];
      trees_.push_back(std::move(tree));
    }
  }
  fitted_ = true;
}

Mat GradientBoostingClassifier::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("GradientBoostingClassifier: not fitted");
  const int k = static_cast<int>(classes_.size());
  const bool binary = k == 2;
  const int rows = binary ? 1 : k;
  Mat raw(static_cast<Size>(X.rows()), rows);
  for (Index i = 0; i < X.rows(); ++i)
    for (int c = 0; c < rows; ++c) raw(i, c) = init_raw_[static_cast<Size>(c)];
  for (Size t = 0; t < trees_.size(); ++t) {
    const int r = static_cast<int>(t % static_cast<Size>(rows));
    const Vec update = trees_[t].predict(X);
    for (Index i = 0; i < X.rows(); ++i) raw(i, r) += learning_rate_ * update[static_cast<Size>(i)];
  }
  Mat proba(static_cast<Size>(X.rows()), k);
  if (binary) {
    for (Index i = 0; i < X.rows(); ++i) {
      const Real p = sigmoid(raw(i, 0));
      proba(i, 0) = 1 - p;
      proba(i, 1) = p;
    }
  } else {
    for (Index i = 0; i < X.rows(); ++i) {
      Real max_z = -std::numeric_limits<Real>::infinity();
      for (int c = 0; c < k; ++c) max_z = std::max(max_z, raw(i, c));
      Real denom = 0;
      for (int c = 0; c < k; ++c) {
        proba(i, c) = std::exp(raw(i, c) - max_z);
        denom += proba(i, c);
      }
      for (int c = 0; c < k; ++c) proba(i, c) /= denom;
    }
  }
  return proba;
}

Labels GradientBoostingClassifier::predict(const Mat& X) const {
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

Vec GradientBoostingClassifier::feature_importances() const {
  Vec out(static_cast<Size>(trees_.empty() ? 0 : trees_.front().n_features()), 0);
  for (const auto& tree : trees_) {
    const Vec fi = tree.feature_importances();
    for (Size j = 0; j < out.size() && j < fi.size(); ++j) out[j] += fi[j];
  }
  Real total = 0;
  for (Real& v : out) total += v;
  if (total > 0)
    for (Real& v : out) v /= total;
  return out;
}

ParamMap GradientBoostingClassifier::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("learning_rate", learning_rate_);
  p.set("max_depth", max_depth_);
  p.set("min_samples_split", min_samples_split_);
  p.set("min_samples_leaf", min_samples_leaf_);
  p.set("subsample", subsample_);
  p.set("max_features", max_features_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void GradientBoostingClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "learning_rate") learning_rate_ = as_real(value);
  else if (key == "max_depth") max_depth_ = as_int(value);
  else if (key == "min_samples_split") min_samples_split_ = as_int(value);
  else if (key == "min_samples_leaf") min_samples_leaf_ = as_int(value);
  else if (key == "subsample") subsample_ = as_real(value);
  else if (key == "max_features") max_features_ = as_string(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("gradient_boosting_classifier: unknown parameter '" + key + "'");
}

void GradientBoostingClassifier::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, learning_rate_, max_depth_, min_samples_split_, min_samples_leaf_,
            subsample_, max_features_, static_cast<int>(random_state_), init_raw_, classes_, fitted_);
  w.scalar<std::uint64_t>(trees_.size());
  for (const auto& tree : trees_) tree.save(w);
}

void GradientBoostingClassifier::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_estimators_, learning_rate_, max_depth_, min_samples_split_, min_samples_leaf_,
           subsample_, max_features_, random_state, init_raw_, classes_, fitted_);
  random_state_ = random_state;
  const auto count = r.scalar<std::uint64_t>();
  trees_.resize(static_cast<Size>(count));
  for (auto& tree : trees_) tree.load(r);
}

}  // namespace eml
