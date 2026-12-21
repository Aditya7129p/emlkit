#include "eml/preprocessing/impute.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "eml/core/stats.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {

std::string to_string(ImputeStrategy s) {
  switch (s) {
    case ImputeStrategy::Mean: return "mean";
    case ImputeStrategy::Median: return "median";
    case ImputeStrategy::MostFrequent: return "most_frequent";
    case ImputeStrategy::Constant: return "constant";
  }
  return "mean";
}

ImputeStrategy parse_impute_strategy(const std::string& s) {
  if (s == "mean") return ImputeStrategy::Mean;
  if (s == "median") return ImputeStrategy::Median;
  if (s == "most_frequent") return ImputeStrategy::MostFrequent;
  if (s == "constant") return ImputeStrategy::Constant;
  throw ValueError("unknown impute strategy '" + s + "'");
}

void SimpleImputer::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("SimpleImputer: empty input");
  const Index p = X.cols();
  statistics_.assign(static_cast<Size>(p), fill_value_);
  for (Index j = 0; j < p; ++j) {
    Vec observed;
    observed.reserve(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i)
      if (!is_nan(X(i, j))) observed.push_back(X(i, j));
    switch (strategy_) {
      case ImputeStrategy::Mean:
        statistics_[static_cast<Size>(j)] = observed.empty() ? 0 : stats::mean(observed);
        break;
      case ImputeStrategy::Median:
        statistics_[static_cast<Size>(j)] = observed.empty() ? 0 : stats::median(observed);
        break;
      case ImputeStrategy::MostFrequent: {
        std::map<Real, int> counts;
        for (Real v : observed) counts[v] += 1;
        int best = -1;
        Real best_v = 0;
        for (const auto& [v, c] : counts)
          if (c > best) {
            best = c;
            best_v = v;
          }
        statistics_[static_cast<Size>(j)] = observed.empty() ? 0 : best_v;
        break;
      }
      case ImputeStrategy::Constant:
        statistics_[static_cast<Size>(j)] = fill_value_;
        break;
    }
  }
  fitted_ = true;
}

Mat SimpleImputer::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("SimpleImputer: not fitted");
  if (X.cols() != static_cast<Index>(statistics_.size()))
    throw ShapeError("SimpleImputer: feature count mismatch");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j)
      if (is_nan(out(i, j))) out(i, j) = statistics_[static_cast<Size>(j)];
  return out;
}

ParamMap SimpleImputer::get_params() const {
  ParamMap p;
  p.set("strategy", to_string(strategy_));
  p.set("fill_value", fill_value_);
  return p;
}

void SimpleImputer::set_param(const std::string& key, const ParamValue& value) {
  if (key == "strategy") strategy_ = parse_impute_strategy(as_string(value));
  else if (key == "fill_value") fill_value_ = as_real(value);
  else throw ValueError("simple_imputer: unknown parameter '" + key + "'");
}

void SimpleImputer::save(BinaryWriter& w) const {
  write_all(w, static_cast<int>(strategy_), fill_value_, statistics_);
}

void SimpleImputer::load(BinaryReader& r) {
  int strategy = 0;
  read_all(r, strategy, fill_value_, statistics_);
  strategy_ = static_cast<ImputeStrategy>(strategy);
  fitted_ = true;
}

void KNNImputer::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("KNNImputer: empty input");
  const Index p = X.cols();
  column_means_.assign(static_cast<Size>(p), 0);
  std::vector<Index> counts(static_cast<Size>(p), 0);
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < p; ++j)
      if (!is_nan(X(i, j))) {
        column_means_[static_cast<Size>(j)] += X(i, j);
        counts[static_cast<Size>(j)] += 1;
      }
  for (Index j = 0; j < p; ++j)
    if (counts[static_cast<Size>(j)] > 0) column_means_[static_cast<Size>(j)] /= static_cast<Real>(counts[static_cast<Size>(j)]);
  fitted_ = true;
}

Mat KNNImputer::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("KNNImputer: not fitted");
  if (X.cols() != static_cast<Index>(column_means_.size()))
    throw ShapeError("KNNImputer: feature count mismatch");
  Mat out = X;
  const Index n = X.rows();
  const Index p = X.cols();
  for (Index i = 0; i < n; ++i) {
    bool has_missing = false;
    for (Index j = 0; j < p; ++j) has_missing |= is_nan(X(i, j));
    if (!has_missing) continue;

    // Find nearest rows by distance over observed dimensions only.
    std::vector<std::pair<Real, Index>> candidates;
    candidates.reserve(static_cast<Size>(n));
    for (Index r = 0; r < n; ++r) {
      if (r == i) continue;
      Real dist = 0;
      bool usable = true;
      Index shared = 0;
      for (Index j = 0; j < p; ++j) {
        if (is_nan(X(i, j)) || is_nan(X(r, j))) continue;
        const Real d = X(i, j) - X(r, j);
        dist += d * d;
        ++shared;
      }
      if (shared == 0) usable = false;
      if (usable) candidates.emplace_back(dist, r);
    }
    std::sort(candidates.begin(), candidates.end());
    const int k = std::min<int>(n_neighbors_, static_cast<int>(candidates.size()));
    for (Index j = 0; j < p; ++j) {
      if (!is_nan(out(i, j))) continue;
      Real sum = 0;
      int count = 0;
      for (int c = 0; c < k; ++c) {
        const Real v = X(candidates[static_cast<Size>(c)].second, j);
        if (!is_nan(v)) {
          sum += v;
          ++count;
        }
      }
      out(i, j) = count > 0 ? sum / count : column_means_[static_cast<Size>(j)];
    }
  }
  return out;
}

ParamMap KNNImputer::get_params() const {
  ParamMap p;
  p.set("n_neighbors", n_neighbors_);
  return p;
}

void KNNImputer::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_neighbors") n_neighbors_ = as_int(value);
  else throw ValueError("knn_imputer: unknown parameter '" + key + "'");
}

void KNNImputer::save(BinaryWriter& w) const { write_all(w, n_neighbors_, column_means_); }
void KNNImputer::load(BinaryReader& r) {
  read_all(r, n_neighbors_, column_means_);
  fitted_ = true;
}

}  // namespace eml
