#pragma once

#include <string>

#include "eml/model/model.hpp"

namespace eml {

enum class ImputeStrategy { Mean, Median, MostFrequent, Constant };

std::string to_string(ImputeStrategy s);
ImputeStrategy parse_impute_strategy(const std::string& s);

/// Replaces missing values (NaN) with a per-column statistic.
class SimpleImputer : public Transformer {
 public:
  SimpleImputer() = default;
  explicit SimpleImputer(ImputeStrategy strategy) : strategy_(strategy) {}
  SimpleImputer(ImputeStrategy strategy, Real fill_value) : strategy_(strategy), fill_value_(fill_value) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "simple_imputer"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<SimpleImputer>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& statistics() const { return statistics_; }

 private:
  ImputeStrategy strategy_ = ImputeStrategy::Mean;
  Real fill_value_ = 0;
  Vec statistics_;
  bool fitted_ = false;
};

/// Imputes missing entries from the mean of the k nearest complete neighbors.
class KNNImputer : public Transformer {
 public:
  KNNImputer() = default;
  explicit KNNImputer(int n_neighbors) : n_neighbors_(n_neighbors) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "knn_imputer"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<KNNImputer>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  int n_neighbors_ = 5;
  Vec column_means_;
  bool fitted_ = false;
};

}  // namespace eml
