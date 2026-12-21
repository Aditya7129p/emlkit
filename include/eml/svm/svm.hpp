#pragma once

#include <string>
#include <utility>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Linear support vector classifier trained with dual coordinate descent
/// (LIBLINEAR-style). Multiclass problems use a one-vs-rest scheme with one
/// hyperplane per class; binary problems use a single hyperplane.
///
/// Parameters:
///   * C              penalty (default 1.0)
///   * loss           "squared_hinge" (default) or "hinge"
///   * fit_intercept  whether to learn a bias term (default true)
///   * max_iter       maximum coordinate descent sweeps (default 1000)
///   * tol            stopping tolerance on the projected gradient (default 1e-4)
class LinearSVC : public Classifier {
 public:
  LinearSVC() = default;
  LinearSVC(Real C, std::string loss = "squared_hinge", bool fit_intercept = true,
            int max_iter = 1000, Real tol = 1e-4)
      : C_(C),
        loss_(std::move(loss)),
        fit_intercept_(fit_intercept),
        max_iter_(max_iter),
        tol_(tol) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "linear_svc"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<LinearSVC>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Raw decision values (n_samples x n_models; n_models is 1 for binary).
  Mat decision_function(const Mat& X) const;

  const Mat& coef() const { return coef_; }
  const Vec& intercept() const { return intercept_; }
  const std::vector<int>& classes() const { return classes_; }
  int n_iter() const { return n_iter_; }

 private:
  Real C_ = 1.0;
  std::string loss_ = "squared_hinge";
  bool fit_intercept_ = true;
  int max_iter_ = 1000;
  Real tol_ = 1e-4;

  Mat coef_;       // n_models x n_features
  Vec intercept_;  // n_models
  std::vector<int> classes_;
  int n_iter_ = 0;
  bool fitted_ = false;
};

/// Kernel support vector classifier (C-SVC) trained with Platt SMO, a kernel
/// cache and second-order working set selection. Multiclass problems use
/// one-vs-one voting; probabilities come from pairwise Platt scaling followed
/// by pairwise coupling.
///
/// Parameters:
///   * C        penalty (default 1.0)
///   * kernel   "rbf" (default), "linear", "poly" or "sigmoid"
///   * gamma    "scale" (default), "auto" or a positive number
///   * degree   degree of the "poly" kernel (default 3)
///   * coef0    independent term of "poly"/"sigmoid" kernels (default 0)
///   * tol      stopping tolerance (default 1e-3)
///   * max_iter maximum SMO iterations, <= 0 means unlimited (default -1)
class SVC : public Classifier {
 public:
  SVC() = default;
  SVC(Real C, std::string kernel = "rbf", ParamValue gamma = std::string("scale"), int degree = 3,
      Real coef0 = 0, Real tol = 1e-3, int max_iter = -1)
      : C_(C), kernel_(std::move(kernel)), degree_(degree), coef0_(coef0), tol_(tol), max_iter_(max_iter) {
    set_param("gamma", gamma);
  }

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "svc"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<SVC>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Pairwise decision values. Binary: (n_samples x 1). Multiclass:
  /// (n_samples x n_pairs) with pairs ordered (0,1), (0,2), ..., (k-2,k-1).
  Mat decision_function(const Mat& X) const;

  const std::vector<int>& classes() const { return classes_; }
  const Vec& pairwise_rho() const { return pair_rho_; }
  Real gamma_resolved() const { return gamma_resolved_; }
  int n_iter() const { return n_iter_; }

 private:
  Real C_ = 1.0;
  std::string kernel_ = "rbf";
  std::string gamma_mode_ = "scale";  // "scale", "auto" or "value"
  Real gamma_ = 0;                   // used when gamma_mode_ == "value"
  int degree_ = 3;
  Real coef0_ = 0;
  Real tol_ = 1e-3;
  int max_iter_ = -1;

  Mat X_train_;
  std::vector<int> classes_;
  std::vector<int> pair_i_;
  std::vector<int> pair_j_;
  std::vector<Vec> pair_coef_;   // alpha * y per pair (size n_train)
  Vec pair_rho_;
  Vec pair_prob_a_;  // Platt scaling slope per pair
  Vec pair_prob_b_;  // Platt scaling offset per pair
  Real gamma_resolved_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

/// Epsilon support vector regression trained with SMO.
///
/// Parameters:
///   * C        penalty (default 1.0)
///   * epsilon  width of the epsilon-insensitive tube (default 0.1)
///   * kernel   "rbf" (default), "linear", "poly" or "sigmoid"
///   * gamma    "scale" (default), "auto" or a positive number
///   * degree   degree of the "poly" kernel (default 3)
///   * coef0    independent term of "poly"/"sigmoid" kernels (default 0)
///   * tol      stopping tolerance (default 1e-3)
///   * max_iter maximum SMO iterations, <= 0 means unlimited (default -1)
class SVR : public Regressor {
 public:
  SVR() = default;
  SVR(Real C, Real epsilon = 0.1, std::string kernel = "rbf",
      ParamValue gamma = std::string("scale"), int degree = 3, Real coef0 = 0, Real tol = 1e-3,
      int max_iter = -1)
      : C_(C),
        epsilon_(epsilon),
        kernel_(std::move(kernel)),
        degree_(degree),
        coef0_(coef0),
        tol_(tol),
        max_iter_(max_iter) {
    set_param("gamma", gamma);
  }

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "svr"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<SVR>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  Real gamma_resolved() const { return gamma_resolved_; }
  int n_iter() const { return n_iter_; }
  int n_support_vectors() const;

 private:
  Real C_ = 1.0;
  Real epsilon_ = 0.1;
  std::string kernel_ = "rbf";
  std::string gamma_mode_ = "scale";
  Real gamma_ = 0;
  int degree_ = 3;
  Real coef0_ = 0;
  Real tol_ = 1e-3;
  int max_iter_ = -1;

  Mat X_train_;
  Vec dual_coef_;  // alpha - alpha*
  Real rho_ = 0;
  Real gamma_resolved_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
