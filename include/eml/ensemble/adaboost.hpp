#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "eml/tree/tree.hpp"

namespace eml {

/// AdaBoost classifier using the SAMME algorithm with decision stumps.
class AdaBoostClassifier : public Classifier {
 public:
  AdaBoostClassifier() = default;

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "adaboost_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<AdaBoostClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  const Vec& estimator_weights() const { return estimator_weights_; }
  const Vec& estimator_errors() const { return estimator_errors_; }
  int n_estimators() const { return static_cast<int>(estimators_.size()); }

 private:
  int n_estimators_ = 50;
  Real learning_rate_ = 1.0;
  std::int64_t random_state_ = -1;

  std::vector<DecisionTreeClassifier> estimators_;
  Vec estimator_weights_;
  Vec estimator_errors_;
  std::vector<int> classes_;
  bool fitted_ = false;
};

/// AdaBoost.R2 regression with shallow regression trees.
class AdaBoostRegressor : public Regressor {
 public:
  AdaBoostRegressor() = default;

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "adaboost_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<AdaBoostRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& estimator_weights() const { return estimator_weights_; }
  const Vec& estimator_errors() const { return estimator_errors_; }
  int n_estimators() const { return static_cast<int>(estimators_.size()); }

 private:
  int n_estimators_ = 50;
  Real learning_rate_ = 1.0;
  std::int64_t random_state_ = -1;

  std::vector<DecisionTreeRegressor> estimators_;
  Vec estimator_weights_;
  Vec estimator_errors_;
  bool fitted_ = false;
};

}  // namespace eml
