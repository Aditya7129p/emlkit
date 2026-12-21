#include "eml/ensemble/forest.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/parallel.hpp"
#include "eml/metrics/metrics.hpp"

namespace eml {

// --- RandomForestClassifier -------------------------------------------------

void RandomForestClassifier::fit(const Mat& X, const Labels& y) { fit_impl(X, y); }

void RandomForestClassifier::fit_impl(const Mat& X, const Labels& y) {  if (X.rows() == 0) throw ValueError("forest: empty training data");
  if (n_estimators_ < 1) throw ValueError("forest: n_estimators must be >= 1");
  const Index n = X.rows();
  if (y.size() != static_cast<Size>(n)) throw ShapeError("forest: y length mismatch");
  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("forest: need at least 2 classes");

  TreeOptions options = tree_options_;
  if (options.criterion == Criterion::SquaredError) options.criterion = Criterion::Gini;

  trees_.clear();
  trees_.resize(static_cast<Size>(n_estimators_));
  std::vector<std::vector<Real>> bootstrap_weights(static_cast<Size>(n_estimators_));
  const std::uint64_t base_seed = resolve_seed(random_state_);

  const Labels encoded = encode_labels(y, classes_);
  // Bin once and share the discretized matrix across all trees.
  const tree_detail::BinnedData binned = tree_detail::make_binned(X, options.max_bins);

  parallel_for(n_estimators_, [&](Index begin, Index end) {
    for (Index t = begin; t < end; ++t) {
      Rng rng(base_seed + static_cast<std::uint64_t>(t) * 0x9E3779B97F4A7C15ull);
      Vec weights;
      if (bootstrap_) {
        weights.assign(static_cast<Size>(n), 0);
        for (Index i = 0; i < n; ++i) weights[static_cast<Size>(rng.uniform_int(static_cast<int>(n)))] += 1;
        bootstrap_weights[static_cast<Size>(t)] = weights;
      }
      auto& tree = trees_[static_cast<Size>(t)];
      TreeOptions tree_opts = options;
      tree.set_param("max_features", tree_opts.max_features);
      tree.set_param("max_depth", tree_opts.max_depth);
      tree.set_param("min_samples_split", tree_opts.min_samples_split);
      tree.set_param("min_samples_leaf", tree_opts.min_samples_leaf);
      tree.set_param("min_impurity_decrease", tree_opts.min_impurity_decrease);
      tree.set_param("max_bins", tree_opts.max_bins);
      tree.set_param("splitter", tree_opts.splitter);
      tree.set_param("criterion", to_string(tree_opts.criterion));
      tree.set_param("random_state", static_cast<int>(rng.next_u64() & 0x7fffffff));
      tree.fit_binned(binned, encoded, weights);
    }
  });

  if (oob_score_ && bootstrap_) {
    Mat votes = Mat::zeros(n, static_cast<Index>(classes_.size()));
    std::vector<int> counts(static_cast<Size>(n), 0);
    for (Size t = 0; t < trees_.size(); ++t) {
      const Mat proba = trees_[t].predict_proba(X);
      for (Index i = 0; i < n; ++i) {
        if (bootstrap_weights[t][static_cast<Size>(i)] == 0) {
          for (int c = 0; c < static_cast<int>(classes_.size()); ++c) votes(i, c) += proba(i, c);
          counts[static_cast<Size>(i)] += 1;
        }
      }
    }
    Size correct = 0, total = 0;
    for (Index i = 0; i < n; ++i) {
      if (counts[static_cast<Size>(i)] == 0) continue;
      int best = 0;
      for (Index c = 1; c < votes.cols(); ++c)
        if (votes(i, c) > votes(i, best)) best = static_cast<int>(c);
      correct += best == encoded[static_cast<Size>(i)] ? 1 : 0;
      ++total;
    }
    oob_score_value_ = total ? static_cast<Real>(correct) / static_cast<Real>(total) : 0;
  }
  fitted_ = true;
}

Labels RandomForestClassifier::predict(const Mat& X) const {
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

Mat RandomForestClassifier::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("RandomForestClassifier: not fitted");
  check_features(X, trees_.front().n_features(), "RandomForestClassifier");
  Mat out = Mat::zeros(X.rows(), static_cast<Index>(classes_.size()));
  for (const auto& tree : trees_) {
    const Mat proba = tree.predict_proba(X);
    for (Index i = 0; i < out.rows(); ++i)
      for (Index c = 0; c < out.cols(); ++c) out(i, c) += proba(i, c);
  }
  for (Index i = 0; i < out.rows(); ++i)
    for (Index c = 0; c < out.cols(); ++c) out(i, c) /= static_cast<Real>(trees_.size());
  return out;
}

Vec RandomForestClassifier::feature_importances() const {
  Vec out(static_cast<Size>(trees_.empty() ? 0 : trees_.front().n_features()), 0);
  for (const auto& tree : trees_) {
    const Vec fi = tree.feature_importances();
    for (Size j = 0; j < out.size() && j < fi.size(); ++j) out[j] += fi[j];
  }
  for (auto& v : out) v /= static_cast<Real>(std::max<Size>(trees_.size(), 1));
  return out;
}

ParamMap RandomForestClassifier::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("bootstrap", bootstrap_);
  p.set("oob_score", oob_score_);
  p.set("random_state", static_cast<int>(random_state_));
  tree_detail::add_params(p, tree_options_, true);
  return p;
}

void RandomForestClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "bootstrap") bootstrap_ = as_bool(value);
  else if (key == "oob_score") oob_score_ = as_bool(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else if (tree_detail::set_param(tree_options_, key, value, true)) {
  } else {
    throw ValueError("random_forest_classifier: unknown parameter '" + key + "'");
  }
}

void RandomForestClassifier::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, bootstrap_, oob_score_, static_cast<int>(random_state_),
            static_cast<int>(tree_options_.criterion), tree_options_.max_depth,
            tree_options_.min_samples_split, tree_options_.min_samples_leaf,
            tree_options_.min_impurity_decrease, tree_options_.max_features, tree_options_.max_bins,
            tree_options_.splitter, classes_, oob_score_value_, fitted_);
  w.scalar<std::uint64_t>(trees_.size());
  for (const auto& tree : trees_) tree.save(w);
}

void RandomForestClassifier::load(BinaryReader& r) {
  int random_state = -1;
  int criterion = 0;
  read_all(r, n_estimators_, bootstrap_, oob_score_, random_state, criterion,
           tree_options_.max_depth, tree_options_.min_samples_split,
           tree_options_.min_samples_leaf, tree_options_.min_impurity_decrease,
           tree_options_.max_features, tree_options_.max_bins, tree_options_.splitter, classes_,
           oob_score_value_, fitted_);
  random_state_ = random_state;
  tree_options_.criterion = static_cast<Criterion>(criterion);
  const auto count = r.scalar<std::uint64_t>();
  trees_.resize(static_cast<Size>(count));
  for (auto& tree : trees_) tree.load(r);
}

ExtraTreesClassifier::ExtraTreesClassifier() {
  tree_options_.splitter = "random";
  tree_options_.max_features = "sqrt";
  bootstrap_ = false;
}

RandomForestClassifier::RandomForestClassifier() { tree_options_.max_features = "sqrt"; }

// --- RandomForestRegressor --------------------------------------------------

void RandomForestRegressor::fit(const Mat& X, const Vec& y) {
  if (X.rows() == 0) throw ValueError("forest: empty training data");
  const Index n = X.rows();
  if (y.size() != static_cast<Size>(n)) throw ShapeError("forest: y length mismatch");
  trees_.clear();
  trees_.resize(static_cast<Size>(n_estimators_));
  std::vector<std::vector<Real>> bootstrap_weights(static_cast<Size>(n_estimators_));
  const std::uint64_t base_seed = resolve_seed(random_state_);
  TreeOptions options = tree_options_;
  options.criterion = Criterion::SquaredError;
  const tree_detail::BinnedData binned = tree_detail::make_binned(X, options.max_bins);

  parallel_for(n_estimators_, [&](Index begin, Index end) {
    for (Index t = begin; t < end; ++t) {
      Rng rng(base_seed + static_cast<std::uint64_t>(t) * 0x9E3779B97F4A7C15ull);
      Vec weights;
      if (bootstrap_) {
        weights.assign(static_cast<Size>(n), 0);
        for (Index i = 0; i < n; ++i) weights[static_cast<Size>(rng.uniform_int(static_cast<int>(n)))] += 1;
        bootstrap_weights[static_cast<Size>(t)] = weights;
      }
      auto& tree = trees_[static_cast<Size>(t)];
      tree.set_param("max_features", options.max_features);
      tree.set_param("max_depth", options.max_depth);
      tree.set_param("min_samples_split", options.min_samples_split);
      tree.set_param("min_samples_leaf", options.min_samples_leaf);
      tree.set_param("min_impurity_decrease", options.min_impurity_decrease);
      tree.set_param("max_bins", options.max_bins);
      tree.set_param("splitter", options.splitter);
      tree.set_param("random_state", static_cast<int>(rng.next_u64() & 0x7fffffff));
      tree.fit_binned(binned, y, weights);
    }
  });

  if (oob_score_ && bootstrap_) {
    Vec sums(static_cast<Size>(n), 0);
    std::vector<int> counts(static_cast<Size>(n), 0);
    for (Size t = 0; t < trees_.size(); ++t) {
      Vec pred = trees_[t].predict(X);
      for (Index i = 0; i < n; ++i) {
        if (bootstrap_weights[t][static_cast<Size>(i)] == 0) {
          sums[static_cast<Size>(i)] += pred[static_cast<Size>(i)];
          counts[static_cast<Size>(i)] += 1;
        }
      }
    }
    Vec oob_pred(static_cast<Size>(n));
    for (Index i = 0; i < n; ++i)
      oob_pred[static_cast<Size>(i)] = counts[static_cast<Size>(i)] ? sums[static_cast<Size>(i)] / counts[static_cast<Size>(i)] : 0;
    oob_score_value_ = metrics::r2_score(y, oob_pred);
  }
  fitted_ = true;
}

Vec RandomForestRegressor::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("RandomForestRegressor: not fitted");
  Vec out = Vec(static_cast<Size>(X.rows()), 0);
  for (const auto& tree : trees_) {
    const Vec pred = tree.predict(X);
    for (Size i = 0; i < out.size(); ++i) out[i] += pred[i];
  }
  for (auto& v : out) v /= static_cast<Real>(trees_.size());
  return out;
}

Vec RandomForestRegressor::feature_importances() const {
  Vec out(static_cast<Size>(trees_.empty() ? 0 : trees_.front().n_features()), 0);
  for (const auto& tree : trees_) {
    const Vec fi = tree.feature_importances();
    for (Size j = 0; j < out.size() && j < fi.size(); ++j) out[j] += fi[j];
  }
  for (auto& v : out) v /= static_cast<Real>(std::max<Size>(trees_.size(), 1));
  return out;
}

ParamMap RandomForestRegressor::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  p.set("bootstrap", bootstrap_);
  p.set("oob_score", oob_score_);
  p.set("random_state", static_cast<int>(random_state_));
  tree_detail::add_params(p, tree_options_, false);
  return p;
}

void RandomForestRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") n_estimators_ = as_int(value);
  else if (key == "bootstrap") bootstrap_ = as_bool(value);
  else if (key == "oob_score") oob_score_ = as_bool(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else if (tree_detail::set_param(tree_options_, key, value, false)) {
  } else {
    throw ValueError("random_forest_regressor: unknown parameter '" + key + "'");
  }
}

void RandomForestRegressor::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, bootstrap_, oob_score_, static_cast<int>(random_state_),
            tree_options_.max_depth, tree_options_.min_samples_split,
            tree_options_.min_samples_leaf, tree_options_.min_impurity_decrease,
            tree_options_.max_features, tree_options_.max_bins, tree_options_.splitter,
            oob_score_value_, fitted_);
  w.scalar<std::uint64_t>(trees_.size());
  for (const auto& tree : trees_) tree.save(w);
}

void RandomForestRegressor::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_estimators_, bootstrap_, oob_score_, random_state, tree_options_.max_depth,
           tree_options_.min_samples_split, tree_options_.min_samples_leaf,
           tree_options_.min_impurity_decrease, tree_options_.max_features,
           tree_options_.max_bins, tree_options_.splitter, oob_score_value_, fitted_);
  random_state_ = random_state;
  tree_options_.criterion = Criterion::SquaredError;
  const auto count = r.scalar<std::uint64_t>();
  trees_.resize(static_cast<Size>(count));
  for (auto& tree : trees_) tree.load(r);
}

ExtraTreesRegressor::ExtraTreesRegressor() {
  tree_options_.splitter = "random";
  tree_options_.max_features = "sqrt";
  bootstrap_ = false;
}

}  // namespace eml
