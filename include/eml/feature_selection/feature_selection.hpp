#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Boolean per-feature mask (true = column kept).
using SupportMask = std::vector<bool>;

/// Removes features whose variance is below `threshold` (population variance,
/// i.e. ddof = 0, like scikit-learn).
class VarianceThreshold : public Transformer {
 public:
  VarianceThreshold() = default;
  explicit VarianceThreshold(Real threshold) : threshold_(threshold) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  SupportMask get_support_mask() const;
  const Vec& variances() const { return variances_; }

  std::string name() const override { return "variance_threshold"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<VarianceThreshold>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  Real threshold_ = 0;
  Vec variances_;
  SupportMask support_;
  bool fitted_ = false;
};

/// Keeps the `k` highest-scoring features.
///
/// `k` is an integer or "all"; `score_func` is "f_classif", "f_regression",
/// "chi2" or "mutual_info_classif". The selectors are supervised: call
/// fit(X, y) with labels (classification scores) or a real target
/// (f_regression). Plain fit(X) throws.
class SelectKBest : public Transformer {
 public:
  SelectKBest() = default;
  explicit SelectKBest(int k) : k_(k) {}
  SelectKBest(int k, std::string score_func) : k_(k), score_func_(std::move(score_func)) {}

  /// Unsupervised fit is meaningless for a supervised selector.
  void fit(const Mat& X) override;
  void fit(const Mat& X, const Labels& y);
  void fit(const Mat& X, const Vec& y);

  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  const Vec& scores() const { return scores_; }
  const Vec& pvalues() const { return pvalues_; }
  SupportMask get_support_mask() const;

  std::string name() const override { return "select_k_best"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<SelectKBest>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  void set_scores(const Vec& scores, const Vec& pvalues);

  int k_ = 10;
  bool select_all_ = false;
  std::string score_func_ = "f_classif";
  Vec scores_;
  Vec pvalues_;
  SupportMask support_;
  bool fitted_ = false;
};

/// Keeps the best `percentile` percent of features.
class SelectPercentile : public Transformer {
 public:
  SelectPercentile() = default;
  explicit SelectPercentile(int percentile) : percentile_(percentile) {}
  SelectPercentile(int percentile, std::string score_func)
      : percentile_(percentile), score_func_(std::move(score_func)) {}

  void fit(const Mat& X) override;
  void fit(const Mat& X, const Labels& y);
  void fit(const Mat& X, const Vec& y);

  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  const Vec& scores() const { return scores_; }
  const Vec& pvalues() const { return pvalues_; }
  SupportMask get_support_mask() const;

  std::string name() const override { return "select_percentile"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<SelectPercentile>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  void set_scores(const Vec& scores, const Vec& pvalues);

  int percentile_ = 10;
  std::string score_func_ = "f_classif";
  Vec scores_;
  Vec pvalues_;
  SupportMask support_;
  bool fitted_ = false;
};

}  // namespace eml
