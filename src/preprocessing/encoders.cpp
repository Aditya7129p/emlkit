#include "eml/preprocessing/encoders.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace eml {
namespace {

/// Converts a category cell to int, rejecting non-integral and non-finite
/// values (categorical columns are integer coded).
int category_value(Real v, const char* who, Index column) {
  if (!is_finite(v) || std::floor(v) != v)
    throw ValueError(std::string(who) + ": column " + std::to_string(column) +
                     " contains a non-integer value");
  if (v < static_cast<Real>(std::numeric_limits<int>::min()) ||
      v > static_cast<Real>(std::numeric_limits<int>::max()))
    throw ValueError(std::string(who) + ": column " + std::to_string(column) +
                     " contains a value outside the int range");
  return static_cast<int>(v);
}

void sort_unique(std::vector<int>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

void sort_unique(std::vector<std::string>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

/// NaN-aware ordering: NaN sorts after every number.
bool category_less(Real a, Real b) {
  if (is_nan(a)) return false;
  if (is_nan(b)) return true;
  return a < b;
}

/// NaN-aware equality.
bool category_equal(Real a, Real b) {
  if (is_nan(a) && is_nan(b)) return true;
  return a == b;
}

void sort_unique(std::vector<Real>& v) {
  std::sort(v.begin(), v.end(), category_less);
  v.erase(std::unique(v.begin(), v.end(), category_equal), v.end());
}

}  // namespace

// --- LabelEncoder -----------------------------------------------------------

void LabelEncoder::fit(const Labels& y) {
  if (y.empty()) throw ValueError("LabelEncoder: empty labels");
  int_classes_ = y;
  sort_unique(int_classes_);
  class_names_.clear();
  class_names_.reserve(int_classes_.size());
  for (int c : int_classes_) class_names_.push_back(std::to_string(c));
  string_labels_ = false;
  fitted_ = true;
}

void LabelEncoder::fit(const std::vector<std::string>& y) {
  if (y.empty()) throw ValueError("LabelEncoder: empty labels");
  class_names_ = y;
  sort_unique(class_names_);
  int_classes_.clear();
  string_labels_ = true;
  fitted_ = true;
}

Labels LabelEncoder::transform(const Labels& y) const {
  if (!fitted_) throw NotFittedError("LabelEncoder: not fitted");
  if (string_labels_)
    throw ValueError("LabelEncoder: fitted on string labels; use the string overload");
  Labels out(y.size());
  for (Size i = 0; i < y.size(); ++i) {
    const auto it = std::lower_bound(int_classes_.begin(), int_classes_.end(), y[i]);
    if (it == int_classes_.end() || *it != y[i])
      throw ValueError("LabelEncoder: unknown label " + std::to_string(y[i]));
    out[i] = static_cast<Label>(it - int_classes_.begin());
  }
  return out;
}

Labels LabelEncoder::transform(const std::vector<std::string>& y) const {
  if (!fitted_) throw NotFittedError("LabelEncoder: not fitted");
  if (!string_labels_)
    throw ValueError("LabelEncoder: fitted on integer labels; use the int overload");
  Labels out(y.size());
  for (Size i = 0; i < y.size(); ++i) {
    const auto it = std::lower_bound(class_names_.begin(), class_names_.end(), y[i]);
    if (it == class_names_.end() || *it != y[i])
      throw ValueError("LabelEncoder: unknown label '" + y[i] + "'");
    out[i] = static_cast<Label>(it - class_names_.begin());
  }
  return out;
}

std::vector<int> LabelEncoder::inverse_transform(const Labels& codes) const {
  if (!fitted_) throw NotFittedError("LabelEncoder: not fitted");
  if (string_labels_)
    throw ValueError("LabelEncoder: fitted on string labels; use inverse_transform_strings");
  std::vector<int> out(codes.size());
  for (Size i = 0; i < codes.size(); ++i) {
    if (codes[i] < 0 || static_cast<Size>(codes[i]) >= int_classes_.size())
      throw ValueError("LabelEncoder: code out of range");
    out[i] = int_classes_[static_cast<Size>(codes[i])];
  }
  return out;
}

std::vector<std::string> LabelEncoder::inverse_transform_strings(const Labels& codes) const {
  if (!fitted_) throw NotFittedError("LabelEncoder: not fitted");
  std::vector<std::string> out(codes.size());
  for (Size i = 0; i < codes.size(); ++i) {
    if (codes[i] < 0 || static_cast<Size>(codes[i]) >= class_names_.size())
      throw ValueError("LabelEncoder: code out of range");
    if (string_labels_) out[i] = class_names_[static_cast<Size>(codes[i])];
    else out[i] = std::to_string(int_classes_[static_cast<Size>(codes[i])]);
  }
  return out;
}

ParamMap LabelEncoder::get_params() const { return {}; }

void LabelEncoder::set_param(const std::string& key, const ParamValue&) {
  throw ValueError("label_encoder: unknown parameter '" + key + "'");
}

void LabelEncoder::save(BinaryWriter& w) const {
  write_all(w, string_labels_, int_classes_, class_names_);
}

void LabelEncoder::load(BinaryReader& r) {
  read_all(r, string_labels_, int_classes_, class_names_);
  fitted_ = true;
}

// --- OneHotEncoder ----------------------------------------------------------

void OneHotEncoder::fit(const Mat& X) {
  if (drop_ != "none" && drop_ != "first")
    throw ValueError("OneHotEncoder: drop must be 'none' or 'first'");
  if (handle_unknown_ != "error" && handle_unknown_ != "ignore")
    throw ValueError("OneHotEncoder: handle_unknown must be 'error' or 'ignore'");
  if (X.rows() == 0) throw ValueError("OneHotEncoder: empty input");
  categories_.assign(static_cast<Size>(X.cols()), {});
  for (Index j = 0; j < X.cols(); ++j) {
    auto& cats = categories_[static_cast<Size>(j)];
    cats.reserve(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) cats.push_back(category_value(X(i, j), "OneHotEncoder", j));
    sort_unique(cats);
  }
  fitted_ = true;
}

Mat OneHotEncoder::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("OneHotEncoder: not fitted");
  if (X.cols() != static_cast<Index>(categories_.size()))
    throw ShapeError("OneHotEncoder: feature count mismatch");
  const bool drop_first = drop_ == "first";
  Mat out(X.rows(), n_features_out(), Real(0));
  Index offset = 0;
  for (Index j = 0; j < X.cols(); ++j) {
    const auto& cats = categories_[static_cast<Size>(j)];
    const bool drop = drop_first && !cats.empty();
    for (Index i = 0; i < X.rows(); ++i) {
      const int value = category_value(X(i, j), "OneHotEncoder", j);
      const auto it = std::lower_bound(cats.begin(), cats.end(), value);
      if (it != cats.end() && *it == value) {
        Index local = it - cats.begin();
        if (drop) --local;
        if (local >= 0) out(i, offset + local) = Real(1);
      } else if (handle_unknown_ == "ignore") {
        // Unseen category: leave the whole block at zero.
      } else {
        throw ValueError("OneHotEncoder: unknown category " + std::to_string(value) +
                         " in column " + std::to_string(j));
      }
    }
    offset += static_cast<Index>(cats.size()) - (drop ? 1 : 0);
  }
  return out;
}

Index OneHotEncoder::n_features_out() const {
  if (!fitted_) throw NotFittedError("OneHotEncoder: not fitted");
  const bool drop_first = drop_ == "first";
  Index total = 0;
  for (const auto& cats : categories_) {
    Index count = static_cast<Index>(cats.size());
    if (drop_first && count > 0) --count;
    total += count;
  }
  return total;
}

std::vector<std::string> OneHotEncoder::get_feature_names_out(
    const std::vector<std::string>& input_names) const {
  if (!fitted_) throw NotFittedError("OneHotEncoder: not fitted");
  if (input_names.size() != categories_.size())
    throw ValueError("OneHotEncoder: expected " + std::to_string(categories_.size()) +
                     " input names, got " + std::to_string(input_names.size()));
  const bool drop_first = drop_ == "first";
  std::vector<std::string> names;
  names.reserve(static_cast<Size>(n_features_out()));
  for (Size j = 0; j < categories_.size(); ++j) {
    const Size begin = drop_first && !categories_[j].empty() ? 1 : 0;
    for (Size k = begin; k < categories_[j].size(); ++k)
      names.push_back(input_names[j] + "_" + std::to_string(categories_[j][k]));
  }
  return names;
}

ParamMap OneHotEncoder::get_params() const {
  ParamMap p;
  p.set("drop", drop_);
  p.set("handle_unknown", handle_unknown_);
  return p;
}

void OneHotEncoder::set_param(const std::string& key, const ParamValue& value) {
  if (key == "drop") drop_ = as_string(value);
  else if (key == "handle_unknown") handle_unknown_ = as_string(value);
  else throw ValueError("one_hot_encoder: unknown parameter '" + key + "'");
}

void OneHotEncoder::save(BinaryWriter& w) const {
  write_all(w, drop_, handle_unknown_, categories_);
}

void OneHotEncoder::load(BinaryReader& r) {
  read_all(r, drop_, handle_unknown_, categories_);
  fitted_ = true;
}

// --- OrdinalEncoder ---------------------------------------------------------

void OrdinalEncoder::fit(const Mat& X) {
  if (handle_unknown_ != "error" && handle_unknown_ != "use_encoded_value")
    throw ValueError("OrdinalEncoder: handle_unknown must be 'error' or 'use_encoded_value'");
  if (X.rows() == 0) throw ValueError("OrdinalEncoder: empty input");
  categories_.assign(static_cast<Size>(X.cols()), {});
  for (Index j = 0; j < X.cols(); ++j) {
    auto& cats = categories_[static_cast<Size>(j)];
    cats.reserve(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) cats.push_back(X(i, j));
    sort_unique(cats);
  }
  fitted_ = true;
}

Mat OrdinalEncoder::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("OrdinalEncoder: not fitted");
  if (X.cols() != static_cast<Index>(categories_.size()))
    throw ShapeError("OrdinalEncoder: feature count mismatch");
  const bool use_unknown = handle_unknown_ == "use_encoded_value";
  Mat out(X.rows(), X.cols());
  for (Index i = 0; i < X.rows(); ++i) {
    for (Index j = 0; j < X.cols(); ++j) {
      const Real value = X(i, j);
      const auto& cats = categories_[static_cast<Size>(j)];
      Index code = -1;
      for (Size c = 0; c < cats.size(); ++c) {
        if (category_equal(value, cats[c])) {
          code = static_cast<Index>(c);
          break;
        }
      }
      if (code >= 0) out(i, j) = static_cast<Real>(code);
      else if (use_unknown) out(i, j) = unknown_value_;
      else
        throw ValueError("OrdinalEncoder: unknown category in column " + std::to_string(j));
    }
  }
  return out;
}

ParamMap OrdinalEncoder::get_params() const {
  ParamMap p;
  p.set("handle_unknown", handle_unknown_);
  p.set("unknown_value", unknown_value_);
  return p;
}

void OrdinalEncoder::set_param(const std::string& key, const ParamValue& value) {
  if (key == "handle_unknown") handle_unknown_ = as_string(value);
  else if (key == "unknown_value") unknown_value_ = as_real(value);
  else throw ValueError("ordinal_encoder: unknown parameter '" + key + "'");
}

void OrdinalEncoder::save(BinaryWriter& w) const {
  write_all(w, handle_unknown_, unknown_value_, categories_);
}

void OrdinalEncoder::load(BinaryReader& r) {
  read_all(r, handle_unknown_, unknown_value_, categories_);
  fitted_ = true;
}

}  // namespace eml
