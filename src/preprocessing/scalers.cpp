#include "eml/preprocessing/scalers.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "eml/core/stats.hpp"

namespace eml {

// --- StandardScaler ---------------------------------------------------------

void StandardScaler::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("StandardScaler: empty input");
  const Index p = X.cols();
  mean_.assign(static_cast<Size>(p), 0);
  scale_.assign(static_cast<Size>(p), 0);
  std::vector<Index> counts(static_cast<Size>(p), 0);
  for (Index i = 0; i < X.rows(); ++i) {
    for (Index j = 0; j < p; ++j) {
      const Real v = X(i, j);
      if (!is_nan(v)) {
        mean_[static_cast<Size>(j)] += v;
        counts[static_cast<Size>(j)] += 1;
      }
    }
  }
  for (Index j = 0; j < p; ++j) {
    if (counts[static_cast<Size>(j)] > 0) mean_[static_cast<Size>(j)] /= static_cast<Real>(counts[static_cast<Size>(j)]);
  }
  for (Index i = 0; i < X.rows(); ++i) {
    for (Index j = 0; j < p; ++j) {
      const Real v = X(i, j);
      if (!is_nan(v)) {
        const Real d = v - mean_[static_cast<Size>(j)];
        scale_[static_cast<Size>(j)] += d * d;
      }
    }
  }
  for (Index j = 0; j < p; ++j) {
    const Real c = static_cast<Real>(counts[static_cast<Size>(j)]);
    Real s = c > 0 ? std::sqrt(scale_[static_cast<Size>(j)] / c) : 1;
    if (s == 0 || !is_finite(s)) s = 1;
    scale_[static_cast<Size>(j)] = s;
  }
  fitted_ = true;
}

Mat StandardScaler::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("StandardScaler: not fitted");
  if (X.cols() != static_cast<Index>(mean_.size()))
    throw ShapeError("StandardScaler: feature count mismatch");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i) {
    for (Index j = 0; j < out.cols(); ++j) {
      Real v = out(i, j);
      if (is_nan(v)) continue;
      if (with_mean_) v -= mean_[static_cast<Size>(j)];
      if (with_std_) v /= scale_[static_cast<Size>(j)];
      out(i, j) = v;
    }
  }
  return out;
}

Mat StandardScaler::inverse_transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("StandardScaler: not fitted");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i) {
    for (Index j = 0; j < out.cols(); ++j) {
      Real v = out(i, j);
      if (is_nan(v)) continue;
      if (with_std_) v *= scale_[static_cast<Size>(j)];
      if (with_mean_) v += mean_[static_cast<Size>(j)];
      out(i, j) = v;
    }
  }
  return out;
}

ParamMap StandardScaler::get_params() const {
  ParamMap p;
  p.set("with_mean", with_mean_);
  p.set("with_std", with_std_);
  return p;
}

void StandardScaler::set_param(const std::string& key, const ParamValue& value) {
  if (key == "with_mean") with_mean_ = as_bool(value);
  else if (key == "with_std") with_std_ = as_bool(value);
  else throw ValueError("standard_scaler: unknown parameter '" + key + "'");
}

void StandardScaler::save(BinaryWriter& w) const { write_all(w, with_mean_, with_std_, mean_, scale_); }

void StandardScaler::load(BinaryReader& r) {
  read_all(r, with_mean_, with_std_, mean_, scale_);
  fitted_ = true;
}

// --- MinMaxScaler -----------------------------------------------------------

void MinMaxScaler::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("MinMaxScaler: empty input");
  const Index p = X.cols();
  data_min_.assign(static_cast<Size>(p), std::numeric_limits<Real>::infinity());
  Vec data_max(static_cast<Size>(p), -std::numeric_limits<Real>::infinity());
  for (Index i = 0; i < X.rows(); ++i) {
    for (Index j = 0; j < p; ++j) {
      const Real v = X(i, j);
      if (is_nan(v)) continue;
      data_min_[static_cast<Size>(j)] = std::min(data_min_[static_cast<Size>(j)], v);
      data_max[static_cast<Size>(j)] = std::max(data_max[static_cast<Size>(j)], v);
    }
  }
  scale_.resize(static_cast<Size>(p));
  offset_.resize(static_cast<Size>(p));
  const Real range = feature_max_ - feature_min_;
  for (Index j = 0; j < p; ++j) {
    Real span = data_max[static_cast<Size>(j)] - data_min_[static_cast<Size>(j)];
    if (!(span > 0)) span = 1;
    scale_[static_cast<Size>(j)] = range / span;
    offset_[static_cast<Size>(j)] = feature_min_ - data_min_[static_cast<Size>(j)] * scale_[static_cast<Size>(j)];
  }
  fitted_ = true;
}

Mat MinMaxScaler::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("MinMaxScaler: not fitted");
  if (X.cols() != static_cast<Index>(scale_.size()))
    throw ShapeError("MinMaxScaler: feature count mismatch");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i) {
    for (Index j = 0; j < out.cols(); ++j) {
      if (!is_nan(out(i, j))) out(i, j) = out(i, j) * scale_[static_cast<Size>(j)] + offset_[static_cast<Size>(j)];
    }
  }
  return out;
}

Mat MinMaxScaler::inverse_transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("MinMaxScaler: not fitted");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i) {
    for (Index j = 0; j < out.cols(); ++j) {
      if (!is_nan(out(i, j))) out(i, j) = (out(i, j) - offset_[static_cast<Size>(j)]) / scale_[static_cast<Size>(j)];
    }
  }
  return out;
}

ParamMap MinMaxScaler::get_params() const {
  ParamMap p;
  p.set("feature_min", feature_min_);
  p.set("feature_max", feature_max_);
  return p;
}

void MinMaxScaler::set_param(const std::string& key, const ParamValue& value) {
  if (key == "feature_min") feature_min_ = as_real(value);
  else if (key == "feature_max") feature_max_ = as_real(value);
  else throw ValueError("minmax_scaler: unknown parameter '" + key + "'");
}

void MinMaxScaler::save(BinaryWriter& w) const {
  write_all(w, feature_min_, feature_max_, data_min_, scale_, offset_);
}

void MinMaxScaler::load(BinaryReader& r) {
  read_all(r, feature_min_, feature_max_, data_min_, scale_, offset_);
  fitted_ = true;
}

// --- MaxAbsScaler -----------------------------------------------------------

void MaxAbsScaler::fit(const Mat& X) {
  const Index p = X.cols();
  scale_.assign(static_cast<Size>(p), 0);
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < p; ++j) {
      const Real v = std::abs(X(i, j));
      if (!is_nan(v)) scale_[static_cast<Size>(j)] = std::max(scale_[static_cast<Size>(j)], v);
    }
  for (auto& s : scale_)
    if (s == 0) s = 1;
  fitted_ = true;
}

Mat MaxAbsScaler::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("MaxAbsScaler: not fitted");
  if (X.cols() != static_cast<Index>(scale_.size())) throw ShapeError("MaxAbsScaler: feature count mismatch");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j)
      if (!is_nan(out(i, j))) out(i, j) /= scale_[static_cast<Size>(j)];
  return out;
}

Mat MaxAbsScaler::inverse_transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("MaxAbsScaler: not fitted");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j)
      if (!is_nan(out(i, j))) out(i, j) *= scale_[static_cast<Size>(j)];
  return out;
}

ParamMap MaxAbsScaler::get_params() const { return {}; }
void MaxAbsScaler::set_param(const std::string& key, const ParamValue&) {
  throw ValueError("maxabs_scaler: unknown parameter '" + key + "'");
}
void MaxAbsScaler::save(BinaryWriter& w) const { write_all(w, scale_); }
void MaxAbsScaler::load(BinaryReader& r) {
  read_all(r, scale_);
  fitted_ = true;
}

// --- RobustScaler -----------------------------------------------------------

void RobustScaler::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("RobustScaler: empty input");
  const Index p = X.cols();
  center_.assign(static_cast<Size>(p), 0);
  scale_.assign(static_cast<Size>(p), 1);
  for (Index j = 0; j < p; ++j) {
    Vec column(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) column[static_cast<Size>(i)] = X(i, j);
    // GCC 15 reports a bogus -Wfree-nonheap-object here (ASan/UBSan are clean).
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 15
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
    if (with_centering_) center_[static_cast<Size>(j)] = stats::median(column);
    if (with_scaling_) {
      const Real q_min = stats::quantile(column, q_min_ / 100);
      const Real q_max = stats::quantile(column, q_max_ / 100);
      Real iqr = q_max - q_min;
      if (!(iqr > 0)) iqr = 1;
      scale_[static_cast<Size>(j)] = iqr;
    }
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 15
#pragma GCC diagnostic pop
#endif
  }
  fitted_ = true;
}

Mat RobustScaler::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("RobustScaler: not fitted");
  if (X.cols() != static_cast<Index>(center_.size())) throw ShapeError("RobustScaler: feature count mismatch");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j) {
      Real v = out(i, j);
      if (is_nan(v)) continue;
      if (with_centering_) v -= center_[static_cast<Size>(j)];
      if (with_scaling_) v /= scale_[static_cast<Size>(j)];
      out(i, j) = v;
    }
  return out;
}

ParamMap RobustScaler::get_params() const {
  ParamMap p;
  p.set("with_centering", with_centering_);
  p.set("with_scaling", with_scaling_);
  p.set("q_min", q_min_);
  p.set("q_max", q_max_);
  return p;
}

void RobustScaler::set_param(const std::string& key, const ParamValue& value) {
  if (key == "with_centering") with_centering_ = as_bool(value);
  else if (key == "with_scaling") with_scaling_ = as_bool(value);
  else if (key == "q_min") q_min_ = as_real(value);
  else if (key == "q_max") q_max_ = as_real(value);
  else throw ValueError("robust_scaler: unknown parameter '" + key + "'");
}

void RobustScaler::save(BinaryWriter& w) const {
  write_all(w, with_centering_, with_scaling_, q_min_, q_max_, center_, scale_);
}

void RobustScaler::load(BinaryReader& r) {
  read_all(r, with_centering_, with_scaling_, q_min_, q_max_, center_, scale_);
  fitted_ = true;
}

// --- Normalizer -------------------------------------------------------------

void Normalizer::fit(const Mat& X) {
  (void)X;
  if (norm_ != "l1" && norm_ != "l2" && norm_ != "max")
    throw ValueError("Normalizer: norm must be l1, l2 or max");
  fitted_ = true;
}

Mat Normalizer::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("Normalizer: not fitted");
  Mat out = X;
  for (Index i = 0; i < out.rows(); ++i) {
    Real n = 0;
    for (Index j = 0; j < out.cols(); ++j) {
      const Real v = out(i, j);
      if (norm_ == "l1") n += std::abs(v);
      else if (norm_ == "l2") n += v * v;
      else n = std::max(n, std::abs(v));
    }
    if (norm_ == "l2") n = std::sqrt(n);
    if (n == 0) continue;
    for (Index j = 0; j < out.cols(); ++j) out(i, j) /= n;
  }
  return out;
}

ParamMap Normalizer::get_params() const {
  ParamMap p;
  p.set("norm", norm_);
  return p;
}

void Normalizer::set_param(const std::string& key, const ParamValue& value) {
  if (key == "norm") norm_ = as_string(value);
  else throw ValueError("normalizer: unknown parameter '" + key + "'");
}

void Normalizer::save(BinaryWriter& w) const { write_all(w, norm_); }
void Normalizer::load(BinaryReader& r) {
  read_all(r, norm_);
  fitted_ = true;
}

// --- Binarizer --------------------------------------------------------------

void Binarizer::fit(const Mat& X) {
  (void)X;
  fitted_ = true;
}

Mat Binarizer::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("Binarizer: not fitted");
  Mat out(X.rows(), X.cols());
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j) out(i, j) = X(i, j) > threshold_ ? Real(1) : Real(0);
  return out;
}

ParamMap Binarizer::get_params() const {
  ParamMap p;
  p.set("threshold", threshold_);
  return p;
}

void Binarizer::set_param(const std::string& key, const ParamValue& value) {
  if (key == "threshold") threshold_ = as_real(value);
  else throw ValueError("binarizer: unknown parameter '" + key + "'");
}

void Binarizer::save(BinaryWriter& w) const { write_all(w, threshold_); }
void Binarizer::load(BinaryReader& r) {
  read_all(r, threshold_);
  fitted_ = true;
}

// --- PolynomialFeatures -----------------------------------------------------

namespace {

void generate_combinations(int n_features, int degree, bool interaction_only,
                           std::vector<std::vector<int>>& out) {
  out.clear();
  std::vector<int> current;
  std::function<void(int, int)> rec = [&](int start, int remaining) {
    if (!current.empty()) out.push_back(current);
    if (remaining == 0) return;
    for (int f = start; f < n_features; ++f) {
      current.push_back(f);
      rec(interaction_only ? f + 1 : f, remaining - 1);
      current.pop_back();
    }
  };
  rec(0, degree);
}

}  // namespace

void PolynomialFeatures::fit(const Mat& X) {
  if (degree_ < 0) throw ValueError("PolynomialFeatures: degree must be >= 0");
  combinations_.clear();
  if (include_bias_) combinations_.push_back({});
  std::vector<std::vector<int>> generated;
  generate_combinations(static_cast<int>(X.cols()), degree_, interaction_only_, generated);
  for (auto& combo : generated) combinations_.push_back(std::move(combo));
  fitted_ = true;
}

Mat PolynomialFeatures::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("PolynomialFeatures: not fitted");
  Mat out(X.rows(), static_cast<Index>(combinations_.size()));
  for (Index i = 0; i < X.rows(); ++i) {
    for (Size c = 0; c < combinations_.size(); ++c) {
      Real v = 1;
      for (int f : combinations_[c]) v *= X(i, f);
      out(i, static_cast<Index>(c)) = v;
    }
  }
  return out;
}

ParamMap PolynomialFeatures::get_params() const {
  ParamMap p;
  p.set("degree", degree_);
  p.set("include_bias", include_bias_);
  p.set("interaction_only", interaction_only_);
  return p;
}

void PolynomialFeatures::set_param(const std::string& key, const ParamValue& value) {
  if (key == "degree") degree_ = as_int(value);
  else if (key == "include_bias") include_bias_ = as_bool(value);
  else if (key == "interaction_only") interaction_only_ = as_bool(value);
  else throw ValueError("polynomial_features: unknown parameter '" + key + "'");
}

void PolynomialFeatures::save(BinaryWriter& w) const {
  write_all(w, degree_, include_bias_, interaction_only_);
  w.scalar<std::uint64_t>(combinations_.size());
  for (const auto& combo : combinations_) {
    w.scalar<std::uint64_t>(combo.size());
    for (int f : combo) w.scalar(f);
  }
}

void PolynomialFeatures::load(BinaryReader& r) {
  read_all(r, degree_, include_bias_, interaction_only_);
  const auto n = r.scalar<std::uint64_t>();
  combinations_.resize(static_cast<Size>(n));
  for (auto& combo : combinations_) {
    const auto m = r.scalar<std::uint64_t>();
    combo.resize(static_cast<Size>(m));
    for (auto& f : combo) f = r.scalar<int>();
  }
  fitted_ = true;
}

std::vector<std::string> PolynomialFeatures::output_names(const std::vector<std::string>& input_names) const {
  std::vector<std::string> names;
  names.reserve(combinations_.size());
  for (const auto& combo : combinations_) {
    if (combo.empty()) {
      names.push_back("1");
      continue;
    }
    std::string s;
    for (Size k = 0; k < combo.size(); ++k) {
      if (k) s += " ";
      s += input_names[static_cast<Size>(combo[k])];
    }
    names.push_back(std::move(s));
  }
  return names;
}

}  // namespace eml
