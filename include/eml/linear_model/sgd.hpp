#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Linear classifier trained with stochastic gradient descent.
///
/// Multi-class problems are handled one-vs-rest (one weight vector per class).
/// Supported losses: "hinge" (default), "log_loss", "squared_hinge" and
/// "perceptron"; penalties: "l2" (default), "l1", "elasticnet" and "none".
class SGDClassifier : public Classifier {
 public:
  SGDClassifier() = default;

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "sgd_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<SGDClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Mat& coef() const { return coef_; }        // n_classes x n_features
  const Vec& intercept() const { return intercept_; }
  const std::vector<int>& classes() const { return classes_; }

 private:
  std::string loss_ = "hinge";
  std::string penalty_ = "l2";
  Real alpha_ = 1e-4;
  Real l1_ratio_ = 0.15;
  int max_iter_ = 1000;
  Real tol_ = 1e-3;
  std::string learning_rate_ = "optimal";
  Real eta0_ = 0.01;
  bool shuffle_ = true;
  std::int64_t random_state_ = -1;

  Mat coef_;
  Vec intercept_;
  std::vector<int> classes_;
  bool fitted_ = false;
};

/// Linear regressor trained with stochastic gradient descent.
///
/// Supported losses: "squared_error" (default) and "huber"; the penalty and
/// optimizer options match SGDClassifier.
class SGDRegressor : public Regressor {
 public:
  SGDRegressor() = default;

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "sgd_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<SGDRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& coef() const { return coef_; }
  Real intercept() const { return intercept_; }

 private:
  std::string loss_ = "squared_error";
  std::string penalty_ = "l2";
  Real alpha_ = 1e-4;
  Real l1_ratio_ = 0.15;
  int max_iter_ = 1000;
  Real tol_ = 1e-3;
  std::string learning_rate_ = "optimal";
  Real eta0_ = 0.01;
  bool shuffle_ = true;
  std::int64_t random_state_ = -1;

  Vec coef_;
  Real intercept_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
