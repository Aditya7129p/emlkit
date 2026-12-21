#pragma once

#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// Centers to zero mean and scales to unit variance (NaN aware).
class StandardScaler : public Transformer {
 public:
  StandardScaler() = default;
  StandardScaler(bool with_mean, bool with_std) : with_mean_(with_mean), with_std_(with_std) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  Mat inverse_transform(const Mat& X) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "standard_scaler"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<StandardScaler>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& mean() const { return mean_; }
  const Vec& scale() const { return scale_; }

 private:
  bool with_mean_ = true;
  bool with_std_ = true;
  Vec mean_, scale_;
  bool fitted_ = false;
};

/// Scales every feature to a given range (default [0, 1]).
class MinMaxScaler : public Transformer {
 public:
  MinMaxScaler() = default;
  explicit MinMaxScaler(Real min, Real max) : feature_min_(min), feature_max_(max) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  Mat inverse_transform(const Mat& X) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "minmax_scaler"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<MinMaxScaler>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  Real feature_min_ = 0;
  Real feature_max_ = 1;
  Vec data_min_, scale_, offset_;
  bool fitted_ = false;
};

/// Scales by the maximum absolute value of each feature (keeps sparsity).
class MaxAbsScaler : public Transformer {
 public:
  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  Mat inverse_transform(const Mat& X) const;
  bool fitted() const override { return fitted_; }
  std::string name() const override { return "maxabs_scaler"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<MaxAbsScaler>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  Vec scale_;
  bool fitted_ = false;
};

/// Centers with the median and scales with the inter-quartile range.
class RobustScaler : public Transformer {
 public:
  RobustScaler() = default;
  RobustScaler(bool with_centering, bool with_scaling, Real q_min = 25, Real q_max = 75)
      : with_centering_(with_centering),
        with_scaling_(with_scaling),
        q_min_(q_min),
        q_max_(q_max) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }
  std::string name() const override { return "robust_scaler"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<RobustScaler>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  bool with_centering_ = true;
  bool with_scaling_ = true;
  Real q_min_ = 25, q_max_ = 75;
  Vec center_, scale_;
  bool fitted_ = false;
};

/// Scales every sample to unit norm ("l1", "l2" or "max").
class Normalizer : public Transformer {
 public:
  Normalizer() = default;
  explicit Normalizer(std::string norm) : norm_(std::move(norm)) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }
  std::string name() const override { return "normalizer"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<Normalizer>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  std::string norm_ = "l2";
  bool fitted_ = false;
};

/// Maps values above a threshold to 1, others to 0.
class Binarizer : public Transformer {
 public:
  Binarizer() = default;
  explicit Binarizer(Real threshold) : threshold_(threshold) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }
  std::string name() const override { return "binarizer"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<Binarizer>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  Real threshold_ = 0;
  bool fitted_ = false;
};

/// Generates polynomial and interaction features up to a given degree.
class PolynomialFeatures : public Transformer {
 public:
  PolynomialFeatures() = default;
  PolynomialFeatures(int degree, bool include_bias = true, bool interaction_only = false)
      : degree_(degree), include_bias_(include_bias), interaction_only_(interaction_only) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }
  std::string name() const override { return "polynomial_features"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<PolynomialFeatures>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Index n_output_features() const { return static_cast<Index>(combinations_.size()); }
  std::vector<std::string> output_names(const std::vector<std::string>& input_names) const;

 private:
  int degree_ = 2;
  bool include_bias_ = true;
  bool interaction_only_ = false;
  std::vector<std::vector<int>> combinations_;  // per output feature: source column indices
  bool fitted_ = false;
};

}  // namespace eml
