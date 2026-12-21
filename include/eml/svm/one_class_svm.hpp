#pragma once

#include <string>
#include <utility>

#include "eml/model/model.hpp"

namespace eml {

/// One-class support vector machine (Scholkopf et al. 2001).
///
/// Solves the single-class dual
///   min 1/2 a^T K a   s.t. 0 <= a_i <= 1/(nu n), sum a_i = 1
/// with an SMO variant that keeps the equality constraint by moving mass
/// between a pair of multipliers. The decision function is
///   f(x) = sum_i a_i K(x_i, x) - offset_
/// and a sample is an inlier when f(x) > 0.
///
/// Parameters:
///   * kernel   "rbf" (default), "linear", "poly" or "sigmoid"
///   * nu       upper bound on the training outlier fraction and lower bound on
///              the support vector fraction, in (0, 1] (default 0.5)
///   * gamma    "scale" (default), "auto" or a positive number
///   * degree   degree of the "poly" kernel (default 3)
///   * coef0    independent term of "poly"/"sigmoid" (default 0)
///   * tol      stopping tolerance (default 1e-3)
///   * max_iter maximum SMO iterations, <= 0 means unlimited (default -1)
class OneClassSVM : public Configurable {
 public:
  OneClassSVM() = default;
  explicit OneClassSVM(Real nu, std::string kernel = "rbf",
                       ParamValue gamma = std::string("scale"), int degree = 3, Real coef0 = 0,
                       Real tol = 1e-3, int max_iter = -1)
      : nu_(nu),
        kernel_(std::move(kernel)),
        degree_(degree),
        coef0_(coef0),
        tol_(tol),
        max_iter_(max_iter) {
    set_param("gamma", gamma);
  }

  void fit(const Mat& X);
  /// +1 for inliers (decision value > 0) and -1 for outliers.
  Labels predict(const Mat& X) const;
  /// Signed distance to the separating surface: score_samples(X) - offset_.
  Vec decision_function(const Mat& X) const;
  /// Raw kernel expansion sum_i a_i K(x_i, x), before the offset is applied.
  /// The relation is decision_function = score_samples - offset_.
  Vec score_samples(const Mat& X) const;
  bool fitted() const { return fitted_; }

  std::string name() const override { return "one_class_svm"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<OneClassSVM>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Mat& support_vectors() const { return support_vectors_; }
  /// Dual coefficients of the support vectors (a_i > 0).
  const Vec& dual_coef() const { return dual_coef_; }
  /// Threshold subtracted from score_samples; decision_function = score - offset.
  Real offset() const { return offset_; }
  Real gamma_resolved() const { return gamma_resolved_; }
  int n_iter() const { return n_iter_; }

 private:
  Real nu_ = 0.5;
  std::string kernel_ = "rbf";
  std::string gamma_mode_ = "scale";  // "scale", "auto" or "value"
  Real gamma_ = 0;
  int degree_ = 3;
  Real coef0_ = 0;
  Real tol_ = 1e-3;
  int max_iter_ = -1;

  Mat support_vectors_;
  Vec dual_coef_;
  Real offset_ = 0;
  Real gamma_resolved_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
