#pragma once

#include "eml/model/model.hpp"

namespace eml {

/// Binary and multinomial logistic regression with L2 regularization,
/// optimized with L-BFGS.
class LogisticRegression : public Classifier {
 public:
  LogisticRegression() = default;
  LogisticRegression(Real C, bool fit_intercept = true, int max_iter = 200, Real tol = 1e-4)
      : C_(C), fit_intercept_(fit_intercept), max_iter_(max_iter), tol_(tol) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "logistic_regression"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<LogisticRegression>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Mat& coef() const { return coef_; }
  const Vec& intercept() const { return intercept_; }
  const std::vector<int>& classes() const { return classes_; }
  int n_iter() const { return n_iter_; }

 private:
  Real C_ = 1.0;
  bool fit_intercept_ = true;
  int max_iter_ = 200;
  Real tol_ = 1e-4;

  Mat coef_;       // (n_classes or 1) x n_features
  Vec intercept_;  // n_classes or 1
  std::vector<int> classes_;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
