#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Maps arbitrary integer or string labels to contiguous codes 0..k-1.
///
/// Standalone Configurable (not a Transformer): it operates on label vectors
/// rather than on a Mat. Classes are kept sorted, so the encoding is
/// deterministic and inverse_transform is exact.
class LabelEncoder : public Configurable {
 public:
  LabelEncoder() = default;

  void fit(const Labels& y);
  void fit(const std::vector<std::string>& y);

  Labels transform(const Labels& y) const;
  Labels transform(const std::vector<std::string>& y) const;

  /// Decodes codes back to the original integer labels (throws when fitted on
  /// strings).
  std::vector<int> inverse_transform(const Labels& codes) const;
  /// Decodes codes back to strings (integer labels are rendered as text).
  std::vector<std::string> inverse_transform_strings(const Labels& codes) const;

  /// Sorted class names (always populated, also for integer labels).
  const std::vector<std::string>& classes() const { return class_names_; }
  /// Sorted integer classes (empty when fitted on strings).
  const Labels& int_classes() const { return int_classes_; }
  bool string_labels() const { return string_labels_; }
  Index n_classes() const { return static_cast<Index>(class_names_.size()); }
  bool fitted() const { return fitted_; }

  std::string name() const override { return "label_encoder"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<LabelEncoder>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  bool string_labels_ = false;
  Labels int_classes_;
  std::vector<std::string> class_names_;
  bool fitted_ = false;
};

/// Expands integer-coded categorical columns into dense one-hot columns.
///
/// Each input column contributes one output column per distinct value seen
/// during fit. Values are matched exactly, so non-contiguous codes such as
/// 0, 2, 5 are supported. Params: drop ("none" or "first"), handle_unknown
/// ("error" or "ignore"; ignored values produce an all-zero block).
class OneHotEncoder : public Transformer {
 public:
  OneHotEncoder() = default;
  OneHotEncoder(std::string drop, std::string handle_unknown)
      : drop_(std::move(drop)), handle_unknown_(std::move(handle_unknown)) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "one_hot_encoder"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<OneHotEncoder>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Sorted distinct integer values per input column.
  const std::vector<std::vector<int>>& categories() const { return categories_; }
  /// Number of columns transform() returns for the fitted state.
  Index n_features_out() const;
  /// Human readable output column names (input_name + "_" + category).
  std::vector<std::string> get_feature_names_out(
      const std::vector<std::string>& input_names) const;

 private:
  std::string drop_ = "none";
  std::string handle_unknown_ = "error";
  std::vector<std::vector<int>> categories_;
  bool fitted_ = false;
};

/// Maps each column's distinct values to their sorted rank 0..k-1.
///
/// Params: handle_unknown ("error" or "use_encoded_value"), unknown_value
/// (the value written for unknown categories, NaN by default). NaN inputs are
/// treated as a regular category (sorted last) when present during fit.
class OrdinalEncoder : public Transformer {
 public:
  OrdinalEncoder() = default;
  OrdinalEncoder(std::string handle_unknown, Real unknown_value)
      : handle_unknown_(std::move(handle_unknown)), unknown_value_(unknown_value) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "ordinal_encoder"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<OrdinalEncoder>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Sorted distinct values per input column (NaN, when present, comes last).
  const std::vector<std::vector<Real>>& categories() const { return categories_; }

 private:
  std::string handle_unknown_ = "error";
  Real unknown_value_ = kNaN;
  std::vector<std::vector<Real>> categories_;
  bool fitted_ = false;
};

}  // namespace eml
