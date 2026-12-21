#pragma once

#include <memory>
#include <vector>

#include "eml/tree/tree.hpp"

namespace eml {

/// Random forest classifier: bagged CART trees with feature subsampling.
class RandomForestClassifier : public Classifier {
 public:
  RandomForestClassifier();

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "random_forest_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<RandomForestClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Vec feature_importances() const;
  Real oob_score() const { return oob_score_value_; }
  const std::vector<int>& classes() const { return classes_; }
  int n_estimators() const { return static_cast<int>(trees_.size()); }

 protected:
  void fit_impl(const Mat& X, const Labels& y);

  TreeOptions tree_options_;
  int n_estimators_ = 100;
  bool bootstrap_ = true;
  bool oob_score_ = false;
  std::int64_t random_state_ = -1;

  std::vector<DecisionTreeClassifier> trees_;
  std::vector<int> classes_;
  Real oob_score_value_ = 0;
  bool fitted_ = false;
};

/// Extra trees classifier: random split thresholds, no bootstrap by default.
class ExtraTreesClassifier : public RandomForestClassifier {
 public:
  ExtraTreesClassifier();
  std::string name() const override { return "extra_trees_classifier"; }
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<ExtraTreesClassifier>(*this);
  }
};

/// Random forest regressor.
class RandomForestRegressor : public Regressor {
 public:
  RandomForestRegressor() = default;

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "random_forest_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<RandomForestRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Vec feature_importances() const;
  Real oob_score() const { return oob_score_value_; }
  int n_estimators() const { return static_cast<int>(trees_.size()); }

 protected:
  TreeOptions tree_options_;
  int n_estimators_ = 100;
  bool bootstrap_ = true;
  bool oob_score_ = false;
  std::int64_t random_state_ = -1;

  std::vector<DecisionTreeRegressor> trees_;
  Real oob_score_value_ = 0;
  bool fitted_ = false;
};

/// Extra trees regressor.
class ExtraTreesRegressor : public RandomForestRegressor {
 public:
  ExtraTreesRegressor();
  std::string name() const override { return "extra_trees_regressor"; }
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<ExtraTreesRegressor>(*this);
  }
};

}  // namespace eml
