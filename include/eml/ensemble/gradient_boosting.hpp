#pragma once

#include <vector>

#include "eml/tree/tree.hpp"

namespace eml {

/// Gradient boosted regression trees with squared loss.
class GradientBoostingRegressor : public Regressor {
 public:
  GradientBoostingRegressor() = default;

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "gradient_boosting_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<GradientBoostingRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Vec feature_importances() const;
  Vec staged_predict(const Mat& X, int n_trees) const;

 private:
  int n_estimators_ = 100;
  Real learning_rate_ = 0.1;
  int max_depth_ = 3;
  int min_samples_split_ = 2;
  int min_samples_leaf_ = 1;
  Real subsample_ = 1.0;
  std::string max_features_ = "all";
  std::int64_t random_state_ = -1;

  Real init_ = 0;
  std::vector<DecisionTreeRegressor> trees_;
  bool fitted_ = false;
};

/// Gradient boosted trees for classification (logistic / softmax loss) with a
/// Newton step on the leaves.
class GradientBoostingClassifier : public Classifier {
 public:
  GradientBoostingClassifier() = default;

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "gradient_boosting_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<GradientBoostingClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Vec feature_importances() const;

 private:
  int n_estimators_ = 100;
  Real learning_rate_ = 0.1;
  int max_depth_ = 3;
  int min_samples_split_ = 2;
  int min_samples_leaf_ = 1;
  Real subsample_ = 1.0;
  std::string max_features_ = "all";
  std::int64_t random_state_ = -1;

  Vec init_raw_;                     // per-class initial raw score
  std::vector<DecisionTreeRegressor> trees_;  // n_estimators * n_classes trees
  std::vector<int> classes_;
  bool fitted_ = false;
};

}  // namespace eml
