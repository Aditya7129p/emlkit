#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Gaussian Naive Bayes with per-class feature means and variances.
///
/// Missing feature values (NaN) are ignored while fitting and predicting.
/// `var_smoothing` adds that fraction of the largest feature variance to every
/// estimated variance for numerical stability.
class GaussianNB : public Classifier {
 public:
  GaussianNB() = default;
  explicit GaussianNB(Real var_smoothing) : var_smoothing_(var_smoothing) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "gaussian_nb"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<GaussianNB>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  /// Per-class feature means (n_classes x n_features).
  const Mat& theta() const { return theta_; }
  /// Per-class feature variances (n_classes x n_features).
  const Mat& var() const { return var_; }
  const Vec& class_prior() const { return class_prior_; }

 private:
  /// Unnormalized log posterior for every sample and class (n_samples x n_classes).
  Mat joint_log_likelihood(const Mat& X) const;

  Real var_smoothing_ = 1e-9;
  Mat theta_;
  Mat var_;
  Vec class_prior_;
  std::vector<int> classes_;
  Real epsilon_ = 0;
  bool fitted_ = false;
};

/// Multinomial Naive Bayes for non-negative count features.
///
/// `alpha` is the additive (Laplace) smoothing parameter. Priors are taken from
/// the class frequencies when `fit_prior` is true, or from an explicit
/// `class_prior` (a comma separated list accepted by set_param, or the Vec
/// overload of set_class_prior).
class MultinomialNB : public Classifier {
 public:
  MultinomialNB() = default;
  explicit MultinomialNB(Real alpha, bool fit_prior = true)
      : alpha_(alpha), fit_prior_(fit_prior) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "multinomial_nb"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<MultinomialNB>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Explicit class prior; an empty vector restores the automatic prior.
  void set_class_prior(const Vec& prior) {
    class_prior_ = prior;
    has_class_prior_ = !prior.empty();
  }

  const std::vector<int>& classes() const { return classes_; }
  const Mat& feature_log_prob() const { return feature_log_prob_; }
  const Vec& class_log_prior() const { return class_log_prior_; }
  const Mat& feature_count() const { return feature_count_; }
  const Vec& class_count() const { return class_count_; }

 private:
  Mat joint_log_likelihood(const Mat& X) const;

  Real alpha_ = 1.0;
  bool fit_prior_ = true;
  bool has_class_prior_ = false;
  Vec class_prior_;
  Mat feature_log_prob_;
  Vec class_log_prior_;
  Mat feature_count_;
  Vec class_count_;
  std::vector<int> classes_;
  bool fitted_ = false;
};

/// Bernoulli Naive Bayes using the presence/absence model.
///
/// Features are binarized with `x > binarize` and modeled with a per-class
/// Bernoulli distribution (smoothed by `alpha`).
class BernoulliNB : public Classifier {
 public:
  BernoulliNB() = default;
  explicit BernoulliNB(Real alpha, Real binarize = 0.0, bool fit_prior = true)
      : alpha_(alpha), binarize_(binarize), fit_prior_(fit_prior) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "bernoulli_nb"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<BernoulliNB>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  /// log P(feature present | class).
  const Mat& feature_log_prob() const { return feature_log_prob_; }
  /// log P(feature absent | class).
  const Mat& feature_log_neg_prob() const { return feature_log_neg_prob_; }
  const Mat& feature_count() const { return feature_count_; }
  const Vec& class_count() const { return class_count_; }

 private:
  Mat joint_log_likelihood(const Mat& X) const;

  Real alpha_ = 1.0;
  Real binarize_ = 0.0;
  bool fit_prior_ = true;
  Mat feature_log_prob_;
  Mat feature_log_neg_prob_;
  Mat feature_count_;
  Vec class_count_;
  Vec class_log_prior_;
  std::vector<int> classes_;
  bool fitted_ = false;
};

}  // namespace eml
