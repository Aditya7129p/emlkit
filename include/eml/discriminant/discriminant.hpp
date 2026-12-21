#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Linear Discriminant Analysis.
///
/// Fits one Gaussian per class sharing a pooled covariance matrix. `reg_param`
/// shrinks the pooled covariance towards a multiple of the identity
/// ((1 - r) * S + r * (trace(S) / p) * I). When `n_components` is positive and
/// smaller than min(n_classes - 1, n_features), the data is first projected
/// onto the dominant directions spanned by the class means.
class LinearDiscriminantAnalysis : public Classifier {
 public:
  LinearDiscriminantAnalysis() = default;
  explicit LinearDiscriminantAnalysis(Real reg_param, int n_components = 0)
      : reg_param_(reg_param), n_components_(n_components) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "linear_discriminant_analysis"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<LinearDiscriminantAnalysis>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  /// Class means in the original feature space (n_classes x n_features).
  const Mat& means() const { return means_; }
  const Vec& priors() const { return priors_; }
  /// Pooled (possibly shrunk) covariance in the working space.
  const Mat& covariance() const { return covariance_; }
  /// Linear discriminant coefficients (n_classes x n_working_features).
  const Mat& coef() const { return coef_; }
  const Vec& intercept() const { return intercept_; }
  /// Projection applied before scoring (empty when no reduction is used).
  const Mat& projection() const { return projection_; }

 private:
  Mat decision_function(const Mat& X) const;

  Real reg_param_ = 0.0;
  int n_components_ = 0;
  Mat means_;
  Vec priors_;
  Mat covariance_;
  Mat coef_;
  Vec intercept_;
  Mat projection_;
  std::vector<int> classes_;
  int n_features_ = 0;
  bool fitted_ = false;
};

/// Quadratic Discriminant Analysis.
///
/// Each class gets its own covariance matrix, regularized by adding
/// `reg_param * trace(S) / p` to the diagonal before a Cholesky factorization
/// (with an automatic jitter fallback for singular estimates).
class QuadraticDiscriminantAnalysis : public Classifier {
 public:
  QuadraticDiscriminantAnalysis() = default;
  explicit QuadraticDiscriminantAnalysis(Real reg_param) : reg_param_(reg_param) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "quadratic_discriminant_analysis"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<QuadraticDiscriminantAnalysis>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  const Mat& means() const { return means_; }
  const Vec& priors() const { return priors_; }
  /// Per-class covariance matrices (regularized, n_features x n_features).
  const std::vector<Mat>& covariances() const { return covariances_; }

 private:
  Mat decision_function(const Mat& X) const;
  void rebuild_cholesky();

  Real reg_param_ = 0.0;
  Mat means_;
  Vec priors_;
  std::vector<Mat> covariances_;
  std::vector<Mat> chols_;
  std::vector<int> classes_;
  int n_features_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
