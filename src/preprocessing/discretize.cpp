#include "eml/preprocessing/discretize.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "eml/cluster/kmeans.hpp"
#include "eml/core/stats.hpp"

namespace eml {
namespace {

std::string trim(std::string s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
  return s;
}

/// Parses "5" or "5,3,10" into one bin count per column.
std::vector<int> parse_n_bins(const std::string& text, Index n_columns) {
  std::vector<int> values;
  Size start = 0;
  while (true) {
    const Size comma = text.find(',', start);
    const std::string item =
        trim(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (item.empty()) throw ValueError("KBinsDiscretizer: empty n_bins entry");
    Size pos = 0;
    int value = 0;
    try {
      value = std::stoi(item, &pos);
    } catch (...) {
      throw ValueError("KBinsDiscretizer: invalid n_bins entry '" + item + "'");
    }
    if (pos != item.size()) throw ValueError("KBinsDiscretizer: invalid n_bins entry '" + item + "'");
    if (value < 2) throw ValueError("KBinsDiscretizer: n_bins must be >= 2");
    values.push_back(value);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (values.empty()) throw ValueError("KBinsDiscretizer: n_bins is empty");
  if (values.size() == 1) {
    const int only = values.front();
    values.assign(static_cast<Size>(n_columns), only);
  } else if (values.size() != static_cast<Size>(n_columns)) {
    throw ValueError("KBinsDiscretizer: n_bins must be a single value or one value per feature");
  }
  return values;
}

/// Bin index of v: number of inner edges <= v.
Index bin_of(const Vec& edges, Real v) {
  return static_cast<Index>(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
}

}  // namespace

void KBinsDiscretizer::fit(const Mat& X) {
  if (encode_ != "ordinal" && encode_ != "onehot")
    throw ValueError("KBinsDiscretizer: encode must be 'ordinal' or 'onehot'");
  if (strategy_ != "uniform" && strategy_ != "quantile" && strategy_ != "kmeans")
    throw ValueError("KBinsDiscretizer: strategy must be 'uniform', 'quantile' or 'kmeans'");
  if (X.rows() == 0) throw ValueError("KBinsDiscretizer: empty input");

  bins_ = parse_n_bins(n_bins_param_, X.cols());
  bin_edges_.assign(static_cast<Size>(X.cols()), {});

  for (Index j = 0; j < X.cols(); ++j) {
    Vec column(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) {
      const Real v = X(i, j);
      if (!is_finite(v)) throw ValueError("KBinsDiscretizer: input contains a non-finite value");
      column[static_cast<Size>(i)] = v;
    }
    const Real lo = *std::min_element(column.begin(), column.end());
    const Real hi = *std::max_element(column.begin(), column.end());
    const int k = bins_[static_cast<Size>(j)];
    Vec& edges = bin_edges_[static_cast<Size>(j)];

    if (strategy_ == "uniform") {
      if (hi > lo) {
        for (int b = 1; b < k; ++b)
          edges.push_back(lo + (hi - lo) * static_cast<Real>(b) / static_cast<Real>(k));
      }
    } else if (strategy_ == "quantile") {
      if (hi > lo) {
        for (int b = 1; b < k; ++b)
          edges.push_back(stats::quantile(column, static_cast<Real>(b) / static_cast<Real>(k)));
      }
    } else {
      std::vector<Real> distinct = column;
      std::sort(distinct.begin(), distinct.end());
      distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
      const int k_eff = std::min<int>(k, static_cast<int>(distinct.size()));
      bins_[static_cast<Size>(j)] = k_eff;
      if (k_eff > 1) {
        Mat data(X.rows(), 1);
        for (Index i = 0; i < X.rows(); ++i) data(i, 0) = column[static_cast<Size>(i)];
        KMeans kmeans(k_eff, 3, 300, 1e-4, random_state_);
        kmeans.fit(data);
        Vec centers;
        const Mat& raw = kmeans.cluster_centers();
        centers.reserve(static_cast<Size>(raw.rows()));
        for (Index r = 0; r < raw.rows(); ++r) centers.push_back(raw(r, 0));
        std::sort(centers.begin(), centers.end());
        for (Size b = 1; b < centers.size(); ++b)
          edges.push_back((centers[b - 1] + centers[b]) / 2);
      }
    }
  }
  fitted_ = true;
}

Mat KBinsDiscretizer::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("KBinsDiscretizer: not fitted");
  if (X.cols() != static_cast<Index>(bin_edges_.size()))
    throw ShapeError("KBinsDiscretizer: feature count mismatch");
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j)
      if (!is_finite(X(i, j)))
        throw ValueError("KBinsDiscretizer: input contains a non-finite value");

  if (encode_ == "ordinal") {
    Mat out(X.rows(), X.cols());
    for (Index i = 0; i < X.rows(); ++i)
      for (Index j = 0; j < X.cols(); ++j)
        out(i, j) = static_cast<Real>(bin_of(bin_edges_[static_cast<Size>(j)], X(i, j)));
    return out;
  }

  Mat out(X.rows(), n_features_out(), Real(0));
  Index offset = 0;
  for (Index j = 0; j < X.cols(); ++j) {
    const Vec& edges = bin_edges_[static_cast<Size>(j)];
    for (Index i = 0; i < X.rows(); ++i) out(i, offset + bin_of(edges, X(i, j))) = Real(1);
    offset += static_cast<Index>(edges.size()) + 1;
  }
  return out;
}

Index KBinsDiscretizer::n_features_out() const {
  if (!fitted_) throw NotFittedError("KBinsDiscretizer: not fitted");
  if (encode_ == "ordinal") return static_cast<Index>(bin_edges_.size());
  Index total = 0;
  for (const auto& edges : bin_edges_) total += static_cast<Index>(edges.size()) + 1;
  return total;
}

ParamMap KBinsDiscretizer::get_params() const {
  ParamMap p;
  p.set("n_bins", n_bins_param_);
  p.set("encode", encode_);
  p.set("strategy", strategy_);
  p.set("random_state", random_state_);
  return p;
}

void KBinsDiscretizer::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_bins") {
    if (const auto* s = std::get_if<std::string>(&value)) n_bins_param_ = *s;
    else if (const auto* i = std::get_if<int>(&value)) n_bins_param_ = std::to_string(*i);
    else if (std::holds_alternative<double>(value)) n_bins_param_ = std::to_string(as_int(value));
    else throw ValueError("kbins_discretizer: n_bins must be an int or a comma separated string");
  } else if (key == "encode") {
    encode_ = as_string(value);
  } else if (key == "strategy") {
    strategy_ = as_string(value);
  } else if (key == "random_state") {
    random_state_ = as_int(value);
  } else {
    throw ValueError("kbins_discretizer: unknown parameter '" + key + "'");
  }
}

void KBinsDiscretizer::save(BinaryWriter& w) const {
  write_all(w, n_bins_param_, encode_, strategy_, random_state_, bins_, bin_edges_);
}

void KBinsDiscretizer::load(BinaryReader& r) {
  read_all(r, n_bins_param_, encode_, strategy_, random_state_, bins_, bin_edges_);
  fitted_ = true;
}

}  // namespace eml
