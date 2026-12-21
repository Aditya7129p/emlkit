#pragma once

#include "eml/model/model.hpp"

namespace eml {

/// Ordinary least squares (optionally with intercept), solved with QR.
class LinearRegression : public Regressor {
 public:
  LinearRegression() = default;
  explicit LinearRegression(bool fit_intercept) : fit_intercept_(fit_intercept) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "linear_regression"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<LinearRegression>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& coef() const { return coef_; }
  Real intercept() const { return intercept_; }

 private:
  bool fit_intercept_ = true;
  Vec coef_;
  Real intercept_ = 0;
  bool fitted_ = false;
};

/// L2 regularized least squares. Uses the primal or dual formulation
/// depending on the shape (fast when n_features >> n_samples).
class Ridge : public Regressor {
 public:
  Ridge() = default;
  Ridge(Real alpha, bool fit_intercept = true) : alpha_(alpha), fit_intercept_(fit_intercept) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "ridge"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<Ridge>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& coef() const { return coef_; }
  Real intercept() const { return intercept_; }

 private:
  Real alpha_ = 1.0;
  bool fit_intercept_ = true;
  Vec coef_;
  Real intercept_ = 0;
  bool fitted_ = false;
};

/// L1 regularized least squares via cyclic coordinate descent.
class Lasso : public Regressor {
 public:
  Lasso() = default;
  Lasso(Real alpha, bool fit_intercept = true, int max_iter = 1000, Real tol = 1e-4)
      : alpha_(alpha), fit_intercept_(fit_intercept), max_iter_(max_iter), tol_(tol) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "lasso"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<Lasso>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& coef() const { return coef_; }
  Real intercept() const { return intercept_; }
  int n_iter() const { return n_iter_; }

 private:
  Real alpha_ = 0.01;
  bool fit_intercept_ = true;
  int max_iter_ = 1000;
  Real tol_ = 1e-4;
  Vec coef_;
  Real intercept_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

/// Elastic net (mixed L1/L2) via cyclic coordinate descent.
class ElasticNet : public Regressor {
 public:
  ElasticNet() = default;
  ElasticNet(Real alpha, Real l1_ratio = 0.5, bool fit_intercept = true, int max_iter = 1000,
             Real tol = 1e-4)
      : alpha_(alpha), l1_ratio_(l1_ratio), fit_intercept_(fit_intercept), max_iter_(max_iter), tol_(tol) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "elastic_net"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<ElasticNet>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& coef() const { return coef_; }
  Real intercept() const { return intercept_; }

 private:
  Real alpha_ = 0.01;
  Real l1_ratio_ = 0.5;
  bool fit_intercept_ = true;
  int max_iter_ = 1000;
  Real tol_ = 1e-4;
  Vec coef_;
  Real intercept_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
