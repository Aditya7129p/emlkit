#include "eml/tree/tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "eml/core/parallel.hpp"
#include "eml/core/stats.hpp"

namespace eml {

std::string to_string(Criterion criterion) {
  switch (criterion) {
    case Criterion::Gini: return "gini";
    case Criterion::Entropy: return "entropy";
    case Criterion::SquaredError: return "squared_error";
  }
  return "gini";
}

Criterion parse_criterion(const std::string& text) {
  if (text == "gini") return Criterion::Gini;
  if (text == "entropy" || text == "log_loss") return Criterion::Entropy;
  if (text == "squared_error" || text == "mse") return Criterion::SquaredError;
  throw ValueError("unknown criterion '" + text + "'");
}

int resolve_max_features(const std::string& spec, Index n_features) {
  const auto n = static_cast<int>(n_features);
  if (spec.empty() || spec == "all") return n;
  if (spec == "sqrt") return std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(n)))));
  if (spec == "log2") return std::max(1, static_cast<int>(std::floor(std::log2(static_cast<double>(n)))));
  try {
    Size pos = 0;
    const double v = std::stod(spec, &pos);
    if (pos != spec.size()) throw std::invalid_argument("trailing characters");
    if (spec.find('.') != std::string::npos) {
      return std::clamp(static_cast<int>(std::floor(v * static_cast<double>(n))), 1, n);
    }
    return std::clamp(static_cast<int>(v), 1, n);
  } catch (const std::exception&) {
    throw ValueError("invalid max_features '" + spec + "' (use all, sqrt, log2, an int or a fraction)");
  }
}

namespace {

// Per-thread scratch buffers for the split search. Reusing them (and only
// clearing the slice that was touched) removes the per-node/per-feature
// allocations and zero-fills that dominated tree building.
struct ClassificationScratch {
  std::vector<Real> hist, bin_weight, total, left, right;
  std::vector<Index> raw;
  std::vector<int> touched;
  Index dirty_begin = 0;
  Index dirty_end = 0;
  int dirty_k = 0;
};
ClassificationScratch& classification_scratch() {
  thread_local ClassificationScratch scratch;
  return scratch;
}

struct RegressionScratch {
  std::vector<Real> sum, sumsq, wsum;
  std::vector<Index> raw;
  std::vector<int> touched;
  Index dirty_begin = 0;
  Index dirty_end = 0;
};
RegressionScratch& regression_scratch() {
  thread_local RegressionScratch scratch;
  return scratch;
}

struct SplitCandidate {
  Real gain = -std::numeric_limits<Real>::infinity();
  int feature = -1;
  int bin = -1;
  Real threshold = 0;
};

inline Real gini(const Real* counts, int k, Real weight) {
  if (weight <= 0) return 0;
  Real sq = 0;
  for (int c = 0; c < k; ++c) {
    const Real p = counts[c] / weight;
    sq += p * p;
  }
  return 1 - sq;
}

inline Real entropy(const Real* counts, int k, Real weight) {
  if (weight <= 0) return 0;
  Real e = 0;
  for (int c = 0; c < k; ++c) {
    const Real p = counts[c] / weight;
    if (p > 0) e -= p * std::log(p);
  }
  return e;
}

inline Real class_impurity(const Real* counts, int k, Real weight, Criterion criterion) {
  return criterion == Criterion::Entropy ? entropy(counts, k, weight) : gini(counts, k, weight);
}

// Evaluates one feature for a classification node.
SplitCandidate eval_feature_classification(const tree_detail::BinnedData& data, const std::vector<int>& samples,
                                           Index begin, Index end, const Vec& weights,
                                           const Labels& y, int k, Criterion criterion,
                                           int feature, int min_leaf, bool random_split,
                                           std::uint64_t seed) {
  const Index bins = data.n_bins(feature);
  if (bins < 2) return {};
  const Index count = end - begin;

  auto& scratch = classification_scratch();
  const auto n_bins = static_cast<Size>(bins);
  const auto n_classes = static_cast<Size>(k);
  for (Index b = scratch.dirty_begin; b < scratch.dirty_end; ++b) {
    for (int c = 0; c < scratch.dirty_k; ++c)
      scratch.hist[static_cast<Size>(b) * static_cast<Size>(scratch.dirty_k) + static_cast<Size>(c)] = 0;
    scratch.bin_weight[static_cast<Size>(b)] = 0;
    scratch.raw[static_cast<Size>(b)] = 0;
  }
  if (scratch.raw.size() < n_bins || scratch.hist.size() < n_bins * n_classes) {
    scratch.hist.resize(n_bins * n_classes);
    scratch.bin_weight.resize(n_bins);
    scratch.raw.resize(n_bins);
  }
  std::vector<Real>& hist = scratch.hist;
  std::vector<Real>& bin_weight = scratch.bin_weight;
  std::vector<Index>& raw = scratch.raw;
  std::vector<int>& touched = scratch.touched;
  touched.clear();
  Index first_bin = bins, last_bin = -1;
  for (Index s = begin; s < end; ++s) {
    const int idx = samples[static_cast<Size>(s)];
    const int b = data.code(idx, feature);
    if (raw[static_cast<Size>(b)] == 0) {
      touched.push_back(b);
      first_bin = std::min(first_bin, static_cast<Index>(b));
    }
    last_bin = std::max(last_bin, static_cast<Index>(b));
    hist[static_cast<Size>(b) * n_classes + static_cast<Size>(y[static_cast<Size>(idx)])] +=
        weights[static_cast<Size>(idx)];
    raw[static_cast<Size>(b)] += 1;
  }
  scratch.dirty_begin = first_bin;
  scratch.dirty_end = last_bin + 1;
  scratch.dirty_k = k;
  std::sort(touched.begin(), touched.end());

  Vec& total = scratch.total;
  total.assign(static_cast<Size>(k), 0);
  Real total_w = 0;
  for (int b : touched) {
    for (int c = 0; c < k; ++c) {
      const Real v = hist[static_cast<Size>(b) * n_classes + static_cast<Size>(c)];
      total[static_cast<Size>(c)] += v;
      bin_weight[static_cast<Size>(b)] += v;
    }
    total_w += bin_weight[static_cast<Size>(b)];
  }
  if (total_w <= 0) return {};

  const Real parent = class_impurity(total.data(), k, total_w, criterion);

  int only_bin = -1;
  if (random_split && bins > 1) {
    Rng rng(seed);
    only_bin = rng.uniform_int(static_cast<int>(bins - 1));
  }

  Vec& left = scratch.left;
  left.assign(static_cast<Size>(k), 0);
  Vec& right = scratch.right;
  right.assign(static_cast<Size>(k), 0);
  Real left_w = 0;
  Index left_raw = 0;
  Real best_gain = -std::numeric_limits<Real>::infinity();
  int best_bin = -1;

  // Only non-empty bins can produce a new split.
  for (Size t = 0; t + 1 < touched.size(); ++t) {
    const Index b = touched[t];
    for (int c = 0; c < k; ++c) left[static_cast<Size>(c)] += hist[static_cast<Size>(b) * n_classes + static_cast<Size>(c)];
    left_w += bin_weight[static_cast<Size>(b)];
    left_raw += raw[static_cast<Size>(b)];
    if (left_raw < min_leaf) continue;
    if (count - left_raw < min_leaf) break;
    const Real right_w = total_w - left_w;
    if (left_w <= 0 || right_w <= 0) continue;
    if (only_bin >= 0 && b != only_bin) continue;
    for (int c = 0; c < k; ++c) right[static_cast<Size>(c)] = total[static_cast<Size>(c)] - left[static_cast<Size>(c)];
    const Real gain = parent - (left_w / total_w) * class_impurity(left.data(), k, left_w, criterion) -
                      (right_w / total_w) * class_impurity(right.data(), k, right_w, criterion);
    if (gain > best_gain) {
      best_gain = gain;
      best_bin = static_cast<int>(b);
    }
  }
  if (best_bin < 0) return {};
  return {best_gain, static_cast<int>(feature), best_bin,
          data.edges[static_cast<Size>(feature)][static_cast<Size>(best_bin + 1)]};
}

// Evaluates one feature for a regression node (squared error).
SplitCandidate eval_feature_regression(const tree_detail::BinnedData& data, const std::vector<int>& samples,
                                       Index begin, Index end, const Vec& weights, const Vec& y,
                                       int feature, int min_leaf, bool random_split,
                                       std::uint64_t seed) {
  const Index bins = data.n_bins(feature);
  if (bins < 2) return {};
  const Index count = end - begin;

  auto& scratch = regression_scratch();
  const auto n_bins = static_cast<Size>(bins);
  for (Index b = scratch.dirty_begin; b < scratch.dirty_end; ++b) {
    scratch.sum[static_cast<Size>(b)] = 0;
    scratch.sumsq[static_cast<Size>(b)] = 0;
    scratch.wsum[static_cast<Size>(b)] = 0;
    scratch.raw[static_cast<Size>(b)] = 0;
  }
  if (scratch.raw.size() < n_bins) {
    scratch.sum.resize(n_bins);
    scratch.sumsq.resize(n_bins);
    scratch.wsum.resize(n_bins);
    scratch.raw.resize(n_bins);
  }
  std::vector<Real>& sum = scratch.sum;
  std::vector<Real>& sumsq = scratch.sumsq;
  std::vector<Real>& wsum = scratch.wsum;
  std::vector<Index>& raw = scratch.raw;
  std::vector<int>& touched = scratch.touched;
  touched.clear();
  Index first_bin = bins, last_bin = -1;
  for (Index s = begin; s < end; ++s) {
    const int idx = samples[static_cast<Size>(s)];
    const int b = data.code(idx, feature);
    if (raw[static_cast<Size>(b)] == 0) {
      touched.push_back(b);
      first_bin = std::min(first_bin, static_cast<Index>(b));
    }
    last_bin = std::max(last_bin, static_cast<Index>(b));
    const Real w = weights[static_cast<Size>(idx)];
    const Real v = y[static_cast<Size>(idx)];
    sum[static_cast<Size>(b)] += w * v;
    sumsq[static_cast<Size>(b)] += w * v * v;
    wsum[static_cast<Size>(b)] += w;
    raw[static_cast<Size>(b)] += 1;
  }
  scratch.dirty_begin = first_bin;
  scratch.dirty_end = last_bin + 1;
  std::sort(touched.begin(), touched.end());

  Real total_w = 0, total_sum = 0, total_sumsq = 0;
  for (int b : touched) {
    total_w += wsum[static_cast<Size>(b)];
    total_sum += sum[static_cast<Size>(b)];
    total_sumsq += sumsq[static_cast<Size>(b)];
  }
  if (total_w <= 0) return {};
  const Real parent_sse = total_sumsq - total_sum * total_sum / total_w;

  int only_bin = -1;
  if (random_split && bins > 1) {
    Rng rng(seed);
    only_bin = rng.uniform_int(static_cast<int>(bins - 1));
  }

  Real left_w = 0, left_sum = 0, left_sumsq = 0;
  Index left_raw = 0;
  Real best_gain = -std::numeric_limits<Real>::infinity();
  int best_bin = -1;
  // Only non-empty bins can produce a new split.
  for (Size t = 0; t + 1 < touched.size(); ++t) {
    const Index b = touched[t];
    left_w += wsum[static_cast<Size>(b)];
    left_sum += sum[static_cast<Size>(b)];
    left_sumsq += sumsq[static_cast<Size>(b)];
    left_raw += raw[static_cast<Size>(b)];
    if (left_raw < min_leaf) continue;
    if (count - left_raw < min_leaf) break;
    const Real right_w = total_w - left_w;
    if (left_w <= 0 || right_w <= 0) continue;
    if (only_bin >= 0 && b != only_bin) continue;
    const Real right_sum = total_sum - left_sum;
    const Real right_sumsq = total_sumsq - left_sumsq;
    const Real sse = (left_sumsq - left_sum * left_sum / left_w) +
                     (right_sumsq - right_sum * right_sum / right_w);
    const Real gain = (parent_sse - sse) / total_w;
    if (gain > best_gain) {
      best_gain = gain;
      best_bin = static_cast<int>(b);
    }
  }
  if (best_bin < 0) return {};
  return {best_gain, static_cast<int>(feature), best_bin,
          data.edges[static_cast<Size>(feature)][static_cast<Size>(best_bin + 1)]};
}

}  // namespace

namespace tree_detail {

BinnedData make_binned(const Mat& X, int max_bins) {
  if (max_bins < 2) throw ValueError("max_bins must be >= 2");
  const Index n = X.rows();
  const Index p = X.cols();
  BinnedData data;
  data.codes = Matrix<BinCode>(p, n);  // feature-major
  data.edges.resize(static_cast<Size>(p));
  for (Index f = 0; f < p; ++f) {
    Vec values(static_cast<Size>(n));
    for (Index i = 0; i < n; ++i) {
      const Real v = X(i, f);
      if (is_nan(v) || !is_finite(v))
        throw ValueError("tree: input contains NaN or infinity (impute missing values first)");
      values[static_cast<Size>(i)] = v;
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    Vec edges;
    if (static_cast<int>(values.size()) <= max_bins) {
      edges = values;
    } else {
      edges.resize(static_cast<Size>(max_bins));
      for (int q = 0; q < max_bins; ++q) {
        const Real pos = static_cast<Real>(q) / static_cast<Real>(max_bins - 1) *
                         static_cast<Real>(values.size() - 1);
        edges[static_cast<Size>(q)] = values[static_cast<Size>(std::llround(pos))];
      }
      edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    }
    for (Index i = 0; i < n; ++i) {
      const auto it = std::upper_bound(edges.begin(), edges.end(), X(i, f));
      const Index code = std::clamp<Index>(static_cast<Index>(it - edges.begin()) - 1, 0,
                                          static_cast<Index>(edges.size()) - 1);
      data.codes(f, i) = static_cast<BinCode>(code);
    }
    data.edges[static_cast<Size>(f)] = std::move(edges);
  }
  return data;
}

}  // namespace tree_detail

// --- TreeBase ---------------------------------------------------------------

void TreeBase::build(const Mat& X, const Vec* y_reg, const Labels* y_cls,
                     const Vec& sample_weight, const TreeOptions& options, Rng& rng,
                     const tree_detail::BinnedData* prebinned) {
  const bool classification = y_cls != nullptr;
  if (classification == (y_reg != nullptr)) throw ValueError("tree: exactly one target required");
  const Index n = prebinned ? prebinned->n_rows() : X.rows();
  const Index p = prebinned ? prebinned->n_features() : X.cols();
  if (n == 0) throw ValueError("tree: empty training data");
  n_features_ = p;
  if (classification) {
    if (y_cls->size() != static_cast<Size>(n)) throw ShapeError("tree: y length mismatch");
    if (n_classes_ < 2) throw ValueError("tree: need at least 2 classes");
    for (int c : *y_cls)
      if (c < 0 || c >= n_classes_) throw ValueError("tree: class out of range");
  } else {
    if (y_reg->size() != static_cast<Size>(n)) throw ShapeError("tree: y length mismatch");
    for (Real v : *y_reg)
      if (is_nan(v) || !is_finite(v)) throw ValueError("tree: target contains NaN or infinity");
  }

  Vec weights;
  if (sample_weight.empty()) {
    weights.assign(static_cast<Size>(n), 1);
  } else {
    if (sample_weight.size() != static_cast<Size>(n)) throw ShapeError("tree: sample_weight length mismatch");
    weights = sample_weight;
    Real total = 0;
    for (Real w : weights) {
      if (w < 0 || !is_finite(w)) throw ValueError("tree: sample_weight must be finite and >= 0");
      total += w;
    }
    if (total <= 0) throw ValueError("tree: sample_weight sums to zero");
  }

  tree_detail::BinnedData local_bins;
  if (!prebinned) local_bins = tree_detail::make_binned(X, options.max_bins);
  const tree_detail::BinnedData& data = prebinned ? *prebinned : local_bins;

  nodes_.clear();
  leaf_proba_.clear();
  importance_raw_.assign(static_cast<Size>(p), 0);
  nodes_.reserve(static_cast<Size>(std::min<Index>(2 * n + 1, 1 << 20)));

  std::vector<int> samples(static_cast<Size>(n));
  std::iota(samples.begin(), samples.end(), 0);
  nodes_.push_back(TreeNode{});

  struct Work {
    int node;
    Index begin, end;
    int depth;
  };
  std::vector<Work> stack;
  stack.push_back({0, 0, n, 0});

  const int min_leaf = std::max(1, options.min_samples_leaf);
  const bool random_split = options.splitter == "random";
  if (options.splitter != "best" && options.splitter != "random")
    throw ValueError("tree: splitter must be 'best' or 'random'");
  const int mtry = resolve_max_features(options.max_features, p);

  auto make_leaf = [&](int node_id, Index begin, Index end) {
    TreeNode& node = nodes_[static_cast<Size>(node_id)];
    node.n_samples = static_cast<int>(end - begin);
    if (classification) {
      Vec counts(static_cast<Size>(n_classes_), 0);
      Real total = 0;
      for (Index s = begin; s < end; ++s) {
        const int idx = samples[static_cast<Size>(s)];
        counts[static_cast<Size>((*y_cls)[static_cast<Size>(idx)])] += weights[static_cast<Size>(idx)];
        total += weights[static_cast<Size>(idx)];
      }
      node.impurity = class_impurity(counts.data(), n_classes_, total, options.criterion);
      int best = 0;
      for (int c = 1; c < n_classes_; ++c)
        if (counts[static_cast<Size>(c)] > counts[static_cast<Size>(best)]) best = c;
      node.value = best;
      node.proba_offset = static_cast<int>(leaf_proba_.size() / static_cast<Size>(n_classes_));
      if (total <= 0) {
        for (int c = 0; c < n_classes_; ++c) leaf_proba_.push_back(1.0 / n_classes_);
      } else {
        for (int c = 0; c < n_classes_; ++c) leaf_proba_.push_back(counts[static_cast<Size>(c)] / total);
      }
    } else {
      Real sw = 0, sy = 0;
      for (Index s = begin; s < end; ++s) {
        const int idx = samples[static_cast<Size>(s)];
        sw += weights[static_cast<Size>(idx)];
        sy += weights[static_cast<Size>(idx)] * (*y_reg)[static_cast<Size>(idx)];
      }
      const Real mean = sw > 0 ? sy / sw : 0;
      Real sse = 0;
      for (Index s = begin; s < end; ++s) {
        const int idx = samples[static_cast<Size>(s)];
        const Real d = (*y_reg)[static_cast<Size>(idx)] - mean;
        sse += weights[static_cast<Size>(idx)] * d * d;
      }
      node.impurity = sw > 0 ? sse / sw : 0;
      node.value = mean;
    }
  };

  while (!stack.empty()) {
    const Work work = stack.back();
    stack.pop_back();
    const Index count = work.end - work.begin;

    bool stop = false;
    if (options.max_depth >= 0 && work.depth >= options.max_depth) stop = true;
    if (count < options.min_samples_split) stop = true;
    if (count < 2 * min_leaf) stop = true;

    if (!stop) {
      std::vector<int> features(static_cast<Size>(p));
      std::iota(features.begin(), features.end(), 0);
      if (mtry < p) {
        rng.shuffle(features);
        features.resize(static_cast<Size>(mtry));
      }
      const std::uint64_t base_seed = rng.next_u64();
      std::vector<SplitCandidate> per_feature(features.size());
      auto evaluate = [&](Index fb, Index fe) {
        for (Index t = fb; t < fe; ++t) {
          const int f = features[static_cast<Size>(t)];
          const std::uint64_t seed = base_seed ^ (static_cast<std::uint64_t>(f) * 0x9E3779B97F4A7C15ull) ^
                                     static_cast<std::uint64_t>(work.node);
          if (classification) {
            per_feature[static_cast<Size>(t)] = eval_feature_classification(
                data, samples, work.begin, work.end, weights, *y_cls, n_classes_, options.criterion, f,
                min_leaf, random_split, seed);
          } else {
            per_feature[static_cast<Size>(t)] = eval_feature_regression(
                data, samples, work.begin, work.end, weights, *y_reg, f, min_leaf, random_split, seed);
          }
        }
      };
      // Spawning a parallel region per node is only worth it for large nodes.
      if (count * p >= (1 << 20))
        parallel_for(static_cast<Index>(features.size()), evaluate);
      else
        evaluate(0, static_cast<Index>(features.size()));

      SplitCandidate best;
      for (const auto& candidate : per_feature)
        if (candidate.gain > best.gain) best = candidate;

      if (best.feature >= 0 && best.gain > 0 && best.gain >= options.min_impurity_decrease) {
        auto mid = std::partition(samples.begin() + work.begin, samples.begin() + work.end,
                                  [&](int idx) { return static_cast<int>(data.code(idx, best.feature)) <= best.bin; });
        const Index split = static_cast<Index>(mid - (samples.begin() + work.begin));
        if (split > 0 && split < count) {
          const int left = static_cast<int>(nodes_.size());
          nodes_.push_back(TreeNode{});
          const int right = static_cast<int>(nodes_.size());
          nodes_.push_back(TreeNode{});
          nodes_[static_cast<Size>(work.node)].feature = best.feature;
          nodes_[static_cast<Size>(work.node)].threshold = best.threshold;
          nodes_[static_cast<Size>(work.node)].left = left;
          nodes_[static_cast<Size>(work.node)].right = right;
          nodes_[static_cast<Size>(work.node)].n_samples = static_cast<int>(count);
          importance_raw_[static_cast<Size>(best.feature)] += best.gain * static_cast<Real>(count);
          stack.push_back({right, work.begin + split, work.end, work.depth + 1});
          stack.push_back({left, work.begin, work.begin + split, work.depth + 1});
          continue;
        }
      }
    }
    make_leaf(work.node, work.begin, work.end);
  }
  fitted_ = true;
}

Vec TreeBase::feature_importances() const {
  Vec out = importance_raw_;
  Real total = 0;
  for (Real& v : out) {
    v = std::max<Real>(v, 0);
    total += v;
  }
  if (total > 0)
    for (Real& v : out) v /= total;
  return out;
}

Labels TreeBase::apply(const Mat& X) const {
  if (!fitted_) throw NotFittedError("tree: not fitted");
  check_features(X, n_features_, "tree");
  Labels out(static_cast<Size>(X.rows()));
  const TreeNode* nodes = nodes_.data();
  auto traverse = [&](Index begin, Index end) {
    for (Index i = begin; i < end; ++i) {
      int node = 0;
      while (nodes[node].feature >= 0) {
        node = X(i, nodes[node].feature) < nodes[node].threshold ? nodes[node].left : nodes[node].right;
      }
      out[static_cast<Size>(i)] = node;
    }
  };
  // Small batches (e.g. one tree predicting 600 rows inside a boosting loop)
  // are much faster serially than paying for a parallel region each time.
  if (X.rows() >= 4096)
    parallel_for(X.rows(), traverse);
  else
    traverse(0, X.rows());
  return out;
}

void TreeBase::update_leaf_values(const std::function<Real(int)>& fn) {
  for (Size i = 0; i < nodes_.size(); ++i)
    if (nodes_[i].feature < 0) nodes_[i].value = fn(static_cast<int>(i));
}

Mat TreeBase::predict_proba_matrix(const Mat& X) const {
  if (n_classes_ <= 0) throw NotSupportedError("tree: not a classifier");
  const Labels leaves = apply(X);
  Mat out(X.rows(), n_classes_);
  for (Index i = 0; i < X.rows(); ++i) {
    const int offset = nodes_[static_cast<Size>(leaves[static_cast<Size>(i)])].proba_offset;
    for (int c = 0; c < n_classes_; ++c)
      out(i, c) = offset >= 0 ? leaf_proba_[static_cast<Size>(offset) * static_cast<Size>(n_classes_) + static_cast<Size>(c)] : 0;
  }
  return out;
}

Vec TreeBase::predict_values(const Mat& X) const {
  const Labels leaves = apply(X);
  Vec out(static_cast<Size>(leaves.size()));
  for (Size i = 0; i < leaves.size(); ++i) out[i] = nodes_[static_cast<Size>(leaves[i])].value;
  return out;
}

Mat TreeBase::leaf_proba(int leaf_id) const {
  if (leaf_id < 0 || leaf_id >= n_nodes()) throw ValueError("tree: invalid leaf id");
  const TreeNode& node = nodes_[static_cast<Size>(leaf_id)];
  if (node.proba_offset < 0) throw ValueError("tree: node is not a classification leaf");
  Mat out(1, n_classes_);
  for (int c = 0; c < n_classes_; ++c)
    out(0, c) = leaf_proba_[static_cast<Size>(node.proba_offset) * static_cast<Size>(n_classes_) + static_cast<Size>(c)];
  return out;
}

void TreeBase::save_state(BinaryWriter& w) const {
  write_all(w, n_classes_, static_cast<int>(n_features_), fitted_);
  w.scalar<std::uint64_t>(nodes_.size());
  for (const auto& node : nodes_)
    write_all(w, node.feature, node.threshold, node.left, node.right, node.n_samples, node.impurity,
              node.value, node.proba_offset);
  write_all(w, leaf_proba_, importance_raw_);
}

void TreeBase::load_state(BinaryReader& r) {
  int n_features = 0;
  read_all(r, n_classes_, n_features, fitted_);
  n_features_ = n_features;
  const auto count = r.scalar<std::uint64_t>();
  nodes_.resize(static_cast<Size>(count));
  for (auto& node : nodes_)
    read_all(r, node.feature, node.threshold, node.left, node.right, node.n_samples, node.impurity,
             node.value, node.proba_offset);
  read_all(r, leaf_proba_, importance_raw_);
}

// --- parameter plumbing -----------------------------------------------------

namespace tree_detail {

std::string max_features_text(const ParamValue& value) {
  if (std::holds_alternative<std::string>(value)) return std::get<std::string>(value);
  if (std::holds_alternative<int>(value)) return std::to_string(std::get<int>(value));
  if (std::holds_alternative<double>(value)) return std::to_string(std::get<double>(value));
  throw ValueError("max_features must be a string, int or float");
}

bool set_param(TreeOptions& options, const std::string& key, const ParamValue& value,
               bool classification) {
  if (key == "criterion") {
    const Criterion c = parse_criterion(as_string(value));
    if (!classification && c != Criterion::SquaredError)
      throw ValueError("regression trees only support criterion=squared_error");
    options.criterion = c;
    return true;
  }
  if (key == "max_depth") {
    options.max_depth = as_int(value);
    return true;
  }
  if (key == "min_samples_split") {
    options.min_samples_split = as_int(value);
    return true;
  }
  if (key == "min_samples_leaf") {
    options.min_samples_leaf = as_int(value);
    return true;
  }
  if (key == "min_impurity_decrease") {
    options.min_impurity_decrease = as_real(value);
    return true;
  }
  if (key == "max_features") {
    options.max_features = max_features_text(value);
    return true;
  }
  if (key == "max_bins") {
    options.max_bins = as_int(value);
    return true;
  }
  if (key == "splitter") {
    options.splitter = as_string(value);
    return true;
  }
  return false;
}

void add_params(ParamMap& params, const TreeOptions& options, bool classification) {
  if (classification) params.set("criterion", to_string(options.criterion));
  else params.set("criterion", "squared_error");
  params.set("max_depth", options.max_depth);
  params.set("min_samples_split", options.min_samples_split);
  params.set("min_samples_leaf", options.min_samples_leaf);
  params.set("min_impurity_decrease", options.min_impurity_decrease);
  params.set("max_features", options.max_features);
  params.set("max_bins", options.max_bins);
  params.set("splitter", options.splitter);
}

}  // namespace tree_detail

// --- DecisionTreeClassifier -------------------------------------------------

void DecisionTreeClassifier::fit(const Mat& X, const Labels& y) { fit(X, y, Vec{}); }

void DecisionTreeClassifier::fit(const Mat& X, const Labels& y, const Vec& sample_weight) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("DecisionTreeClassifier: X/y length mismatch");
  classes_ = unique_labels(y);
  if (classes_.empty()) throw ValueError("DecisionTreeClassifier: empty target");
  const Labels encoded = encode_labels(y, classes_);
  n_classes_ = static_cast<int>(classes_.size());
  if (options_.criterion == Criterion::SquaredError)
    throw ValueError("DecisionTreeClassifier: criterion must be gini or entropy");
  Rng rng(resolve_seed(random_state_));
  build(X, nullptr, &encoded, sample_weight, options_, rng);
}

void DecisionTreeClassifier::fit_binned(const tree_detail::BinnedData& binned, const Labels& y,
                                        const Vec& sample_weight) {
  if (binned.n_rows() != static_cast<Index>(y.size()))
    throw ShapeError("DecisionTreeClassifier: binned rows / y length mismatch");
  classes_ = unique_labels(y);
  if (classes_.empty()) throw ValueError("DecisionTreeClassifier: empty target");
  const Labels encoded = encode_labels(y, classes_);
  n_classes_ = static_cast<int>(classes_.size());
  if (options_.criterion == Criterion::SquaredError)
    throw ValueError("DecisionTreeClassifier: criterion must be gini or entropy");
  Rng rng(resolve_seed(random_state_));
  build(Mat{}, nullptr, &encoded, sample_weight, options_, rng, &binned);
}

Labels DecisionTreeClassifier::predict(const Mat& X) const {
  const Vec values = predict_values(X);
  Labels out(values.size());
  for (Size i = 0; i < values.size(); ++i) out[i] = classes_[static_cast<Size>(static_cast<int>(values[i]))];
  return out;
}

Mat DecisionTreeClassifier::predict_proba(const Mat& X) const { return predict_proba_matrix(X); }

ParamMap DecisionTreeClassifier::get_params() const {
  ParamMap p;
  tree_detail::add_params(p, options_, true);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void DecisionTreeClassifier::set_param(const std::string& key, const ParamValue& value) {
  if (tree_detail::set_param(options_, key, value, true)) return;
  if (key == "random_state") {
    random_state_ = as_int(value);
    return;
  }
  throw ValueError("decision_tree_classifier: unknown parameter '" + key + "'");
}

void DecisionTreeClassifier::save(BinaryWriter& w) const {
  save_state(w);
  write_all(w, static_cast<int>(options_.criterion), options_.max_depth, options_.min_samples_split,
            options_.min_samples_leaf, options_.min_impurity_decrease, options_.max_features,
            options_.max_bins, options_.splitter, classes_, static_cast<int>(random_state_));
}

void DecisionTreeClassifier::load(BinaryReader& r) {
  load_state(r);
  int criterion = 0;
  int random_state = -1;
  read_all(r, criterion, options_.max_depth, options_.min_samples_split, options_.min_samples_leaf,
           options_.min_impurity_decrease, options_.max_features, options_.max_bins,
           options_.splitter, classes_, random_state);
  options_.criterion = static_cast<Criterion>(criterion);
  random_state_ = random_state;
}

// --- DecisionTreeRegressor --------------------------------------------------

DecisionTreeRegressor::DecisionTreeRegressor() { options_.criterion = Criterion::SquaredError; }

DecisionTreeRegressor::DecisionTreeRegressor(TreeOptions options) : options_(std::move(options)) {
  options_.criterion = Criterion::SquaredError;
}

void DecisionTreeRegressor::fit(const Mat& X, const Vec& y) { fit(X, y, Vec{}); }

void DecisionTreeRegressor::fit(const Mat& X, const Vec& y, const Vec& sample_weight) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("DecisionTreeRegressor: X/y length mismatch");
  options_.criterion = Criterion::SquaredError;
  Rng rng(resolve_seed(random_state_));
  build(X, &y, nullptr, sample_weight, options_, rng);
}

void DecisionTreeRegressor::fit_binned(const tree_detail::BinnedData& binned, const Vec& y,
                                       const Vec& sample_weight) {
  if (binned.n_rows() != static_cast<Index>(y.size()))
    throw ShapeError("DecisionTreeRegressor: binned rows / y length mismatch");
  options_.criterion = Criterion::SquaredError;
  Rng rng(resolve_seed(random_state_));
  build(Mat{}, &y, nullptr, sample_weight, options_, rng, &binned);
}

Vec DecisionTreeRegressor::predict(const Mat& X) const { return predict_values(X); }

ParamMap DecisionTreeRegressor::get_params() const {
  ParamMap p;
  tree_detail::add_params(p, options_, false);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void DecisionTreeRegressor::set_param(const std::string& key, const ParamValue& value) {
  if (tree_detail::set_param(options_, key, value, false)) return;
  if (key == "random_state") {
    random_state_ = as_int(value);
    return;
  }
  throw ValueError("decision_tree_regressor: unknown parameter '" + key + "'");
}

void DecisionTreeRegressor::save(BinaryWriter& w) const {
  save_state(w);
  write_all(w, options_.max_depth, options_.min_samples_split, options_.min_samples_leaf,
            options_.min_impurity_decrease, options_.max_features, options_.max_bins,
            options_.splitter, static_cast<int>(random_state_));
}

void DecisionTreeRegressor::load(BinaryReader& r) {
  load_state(r);
  int random_state = -1;
  read_all(r, options_.max_depth, options_.min_samples_split, options_.min_samples_leaf,
           options_.min_impurity_decrease, options_.max_features, options_.max_bins,
           options_.splitter, random_state);
  options_.criterion = Criterion::SquaredError;
  random_state_ = random_state;
}

}  // namespace eml
