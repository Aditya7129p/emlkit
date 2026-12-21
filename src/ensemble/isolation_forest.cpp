#include "eml/ensemble/isolation_forest.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/stats.hpp"

namespace eml {
namespace {

constexpr Real kEulerGamma = 0.5772156649015329;

/// Average path length of an unsuccessful binary search tree lookup, c(n).
Real average_path_length(Real n) {
  if (n <= 1) return 0;
  if (n == 2) return 1;
  return 2 * (std::log(n - 1) + kEulerGamma) - 2 * (n - 1) / n;
}

int parse_positive_int(const std::string& text, const char* who) {
  try {
    Size pos = 0;
    const int value = std::stoi(text, &pos);
    if (pos != text.size() || value <= 0) throw std::invalid_argument("bad");
    return value;
  } catch (const std::exception&) {
    throw ValueError(std::string(who) + ": invalid integer '" + text + "'");
  }
}

Real parse_probability(const std::string& text, const char* who) {
  try {
    Size pos = 0;
    const Real value = std::stod(text, &pos);
    if (pos != text.size() || !(value > 0) || value > 0.5) throw std::invalid_argument("bad");
    return value;
  } catch (const std::exception&) {
    throw ValueError(std::string(who) + ": contamination must be in (0, 0.5]");
  }
}

IsolationTree build_tree(const Mat& X, const std::vector<int>& sample, int max_features,
                         int height_limit, Rng& rng) {
  std::vector<IsolationNode> nodes;
  std::vector<int> rows = sample;
  nodes.push_back(IsolationNode{});

  struct Work {
    int node;
    Index begin, end;
    int depth;
  };
  std::vector<Work> stack;
  stack.push_back({0, 0, static_cast<Index>(rows.size()), 0});

  std::vector<int> features(static_cast<Size>(X.cols()));

  while (!stack.empty()) {
    const Work work = stack.back();
    stack.pop_back();
    const Index count = work.end - work.begin;
    nodes[static_cast<Size>(work.node)].n_samples = static_cast<int>(count);
    if (work.depth >= height_limit || count <= 1) continue;

    std::iota(features.begin(), features.end(), 0);
    rng.shuffle(features);

    int feature = -1;
    Real lo = 0, hi = 0;
    for (int f = 0; f < max_features; ++f) {
      const int candidate = features[static_cast<Size>(f)];
      Real mn = X(rows[static_cast<Size>(work.begin)], candidate);
      Real mx = mn;
      for (Index s = work.begin + 1; s < work.end; ++s) {
        const Real v = X(rows[static_cast<Size>(s)], candidate);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      if (mx > mn) {
        feature = candidate;
        lo = mn;
        hi = mx;
        break;
      }
    }
    if (feature < 0) continue;

    Real threshold = rng.uniform(lo, hi);
    if (!(threshold > lo && threshold < hi)) threshold = 0.5 * (lo + hi);
    const auto split_it = std::partition(
        rows.begin() + work.begin, rows.begin() + work.end,
        [&](int idx) { return X(idx, feature) < threshold; });
    Index split = static_cast<Index>(split_it - (rows.begin() + work.begin));
    if (split == 0 || split == count) {
      threshold = 0.5 * (lo + hi);
      const auto retry = std::partition(
          rows.begin() + work.begin, rows.begin() + work.end,
          [&](int idx) { return X(idx, feature) < threshold; });
      split = static_cast<Index>(retry - (rows.begin() + work.begin));
      if (split == 0 || split == count) continue;
    }

    const int left = static_cast<int>(nodes.size());
    nodes.push_back(IsolationNode{});
    const int right = static_cast<int>(nodes.size());
    nodes.push_back(IsolationNode{});
    nodes[static_cast<Size>(work.node)].feature = feature;
    nodes[static_cast<Size>(work.node)].threshold = threshold;
    nodes[static_cast<Size>(work.node)].left = left;
    nodes[static_cast<Size>(work.node)].right = right;

    stack.push_back({right, work.begin + split, work.end, work.depth + 1});
    stack.push_back({left, work.begin, work.begin + split, work.depth + 1});
  }
  return IsolationTree(std::move(nodes));
}

}  // namespace

// --- IsolationTree ----------------------------------------------------------

Real IsolationTree::path_length(const Mat& X, Index row) const {
  if (nodes_.empty()) throw NotFittedError("IsolationTree: not fitted");
  Index depth = 0;
  int node = 0;
  while (nodes_[static_cast<Size>(node)].feature >= 0) {
    const IsolationNode& current = nodes_[static_cast<Size>(node)];
    node = X(row, current.feature) < current.threshold ? current.left : current.right;
    ++depth;
  }
  return static_cast<Real>(depth) +
         average_path_length(static_cast<Real>(nodes_[static_cast<Size>(node)].n_samples));
}

void IsolationTree::save(BinaryWriter& w) const {
  w.scalar<std::uint64_t>(nodes_.size());
  for (const auto& node : nodes_)
    write_all(w, node.feature, node.threshold, node.left, node.right, node.n_samples);
}

void IsolationTree::load(BinaryReader& r) {
  const auto count = r.scalar<std::uint64_t>();
  nodes_.resize(static_cast<Size>(count));
  for (auto& node : nodes_)
    read_all(r, node.feature, node.threshold, node.left, node.right, node.n_samples);
}

// --- IsolationForest --------------------------------------------------------

void IsolationForest::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("IsolationForest: empty training data");
  if (n_estimators_ < 1) throw ValueError("IsolationForest: n_estimators must be >= 1");
  if (!(max_features_ > 0)) throw ValueError("IsolationForest: max_features must be > 0");
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j)
      if (is_nan(X(i, j)) || !is_finite(X(i, j)))
        throw ValueError("IsolationForest: input contains NaN or infinity");

  const Index n = X.rows();
  const Index p = X.cols();

  Index max_samples = n;
  if (max_samples_ != "auto")
    max_samples = std::min<Index>(parse_positive_int(max_samples_, "IsolationForest"), n);
  else
    max_samples = std::min<Index>(n, 256);

  Real contamination = -1;
  if (contamination_ != "auto") contamination = parse_probability(contamination_, "IsolationForest");

  const int max_features =
      max_features_ <= 1.0
          ? std::max(1, static_cast<int>(std::lround(max_features_ * static_cast<Real>(p))))
          : std::min(static_cast<int>(max_features_), static_cast<int>(p));
  const int height_limit =
      static_cast<int>(std::ceil(std::log2(static_cast<double>(std::max<Index>(max_samples, 2)))));

  n_features_ = p;
  max_samples_resolved_ = max_samples;
  trees_.clear();
  trees_.resize(static_cast<Size>(n_estimators_));
  const std::uint64_t base_seed = resolve_seed(random_state_);

  parallel_for(n_estimators_, [&](Index begin, Index end) {
    for (Index t = begin; t < end; ++t) {
      Rng rng(base_seed + static_cast<std::uint64_t>(t) * 0x9E3779B97F4A7C15ull);
      std::vector<int> sample;
      if (max_samples < n) {
        sample = rng.choice(static_cast<int>(n), static_cast<int>(max_samples), false);
      } else {
        sample.resize(static_cast<Size>(n));
        std::iota(sample.begin(), sample.end(), 0);
      }
      trees_[static_cast<Size>(t)] = build_tree(X, sample, max_features, height_limit, rng);
    }
  });

  fitted_ = true;
  if (contamination > 0) {
    const Vec scores = score_samples(X);
    // Lower scores are more anomalous, so the threshold that flags a
    // `contamination` fraction of the training data is that percentile.
    offset_ = stats::quantile(scores, contamination);
  } else {
    offset_ = -0.5;
  }
}

Vec IsolationForest::score_samples(const Mat& X) const {
  if (!fitted_) throw NotFittedError("IsolationForest: not fitted");
  check_features(X, n_features_, "IsolationForest");
  const Real c = average_path_length(static_cast<Real>(max_samples_resolved_));
  const Real denom = c > 0 ? c : 1.0;
  Vec out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    Real depth = 0;
    for (const auto& tree : trees_) depth += tree.path_length(X, i);
    depth /= static_cast<Real>(trees_.size());
    out[static_cast<Size>(i)] = -std::pow(Real(2), -depth / denom);
  }
  return out;
}

Vec IsolationForest::decision_function(const Mat& X) const {
  Vec scores = score_samples(X);
  for (auto& s : scores) s -= offset_;
  return scores;
}

Labels IsolationForest::predict(const Mat& X) const {
  const Vec decision = decision_function(X);
  Labels out(decision.size());
  for (Size i = 0; i < decision.size(); ++i) out[i] = decision[i] < 0 ? -1 : 1;
  return out;
}

ParamMap IsolationForest::get_params() const {
  ParamMap p;
  p.set("n_estimators", n_estimators_);
  if (max_samples_ == "auto") p.set("max_samples", std::string("auto"));
  else p.set("max_samples", parse_positive_int(max_samples_, "IsolationForest"));
  if (contamination_ == "auto") p.set("contamination", std::string("auto"));
  else p.set("contamination", parse_probability(contamination_, "IsolationForest"));
  p.set("max_features", max_features_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void IsolationForest::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_estimators") {
    n_estimators_ = as_int(value);
  } else if (key == "max_samples") {
    if (std::holds_alternative<std::string>(value)) {
      const std::string& text = std::get<std::string>(value);
      if (text != "auto") parse_positive_int(text, "IsolationForest: max_samples");
      max_samples_ = text;
    } else {
      const int v = as_int(value);
      if (v <= 0) throw ValueError("IsolationForest: max_samples must be positive");
      max_samples_ = std::to_string(v);
    }
  } else if (key == "contamination") {
    if (std::holds_alternative<std::string>(value)) {
      const std::string& text = std::get<std::string>(value);
      if (text != "auto") parse_probability(text, "IsolationForest: contamination");
      contamination_ = text;
    } else {
      const Real v = as_real(value);
      if (!(v > 0) || v > 0.5)
        throw ValueError("IsolationForest: contamination must be in (0, 0.5]");
      contamination_ = std::to_string(v);
    }
  } else if (key == "max_features") {
    const Real v = as_real(value);
    if (!(v > 0)) throw ValueError("IsolationForest: max_features must be > 0");
    max_features_ = v;
  } else if (key == "random_state") {
    random_state_ = as_int(value);
  } else {
    throw ValueError("isolation_forest: unknown parameter '" + key + "'");
  }
}

void IsolationForest::save(BinaryWriter& w) const {
  write_all(w, n_estimators_, max_samples_, contamination_, max_features_,
            static_cast<int>(random_state_), static_cast<int>(max_samples_resolved_),
            static_cast<int>(n_features_), offset_, fitted_);
  w.scalar<std::uint64_t>(trees_.size());
  for (const auto& tree : trees_) tree.save(w);
}

void IsolationForest::load(BinaryReader& r) {
  int random_state = -1;
  int max_samples = 0;
  int n_features = 0;
  read_all(r, n_estimators_, max_samples_, contamination_, max_features_, random_state, max_samples,
           n_features, offset_, fitted_);
  random_state_ = random_state;
  max_samples_resolved_ = max_samples;
  n_features_ = n_features;
  const auto count = r.scalar<std::uint64_t>();
  trees_.resize(static_cast<Size>(count));
  for (auto& tree : trees_) tree.load(r);
}

}  // namespace eml
