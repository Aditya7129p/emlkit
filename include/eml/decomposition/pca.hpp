#pragma once

#include "eml/model/model.hpp"

namespace eml {

/// Principal component analysis via the covariance or Gram matrix
/// (automatically picks the cheaper one), solved with symmetric Jacobi
/// eigendecomposition.
class PCA : public Transformer {
 public:
  PCA() = default;
  explicit PCA(int n_components, bool whiten = false) : n_components_(n_components), whiten_(whiten) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  Mat inverse_transform(const Mat& Z) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "pca"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<PCA>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Mat& components() const { return components_; }
  const Vec& explained_variance() const { return explained_variance_; }
  const Vec& explained_variance_ratio() const { return explained_variance_ratio_; }
  const Vec& singular_values() const { return singular_values_; }
  const Vec& mean() const { return mean_; }

 private:
  int n_components_ = -1;
  bool whiten_ = false;
  Mat components_;  // k x p
  Vec explained_variance_;
  Vec explained_variance_ratio_;
  Vec singular_values_;
  Vec mean_;
  bool fitted_ = false;
};

}  // namespace eml
