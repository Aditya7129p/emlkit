#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "eml/core/rng.hpp"
#include "eml/model/model.hpp"

namespace eml {

/// Gaussian mixture model fitted with expectation maximization.
///
/// Covariance types:
/// - "full":      one d x d covariance per component
/// - "tied":      one shared d x d covariance
/// - "diag":      one 1 x d variance row per component
/// - "spherical": one 1 x 1 variance per component
///
/// Stored covariances always include `reg_covar` (and any jitter needed to make
/// them positive definite), so covariances(), the cached Cholesky factors,
/// score_samples() and bic() all describe the same fitted distribution.
///
/// Initialization uses K-Means ("kmeans") or random responsibilities
/// ("random"), with `n_init` restarts keeping the best log likelihood.
/// `warm_start` reuses the current parameters as one of the restarts.
class GaussianMixture : public Configurable {
 public:
  GaussianMixture() = default;
  GaussianMixture(int n_components, const std::string& covariance_type = "full",
                  int max_iter = 100, Real tol = 1e-3, int n_init = 1,
                  std::int64_t random_state = -1, Real reg_covar = 1e-6)
      : n_components_(n_components),
        covariance_type_(covariance_type),
        max_iter_(max_iter),
        tol_(tol),
        n_init_(n_init),
        random_state_(random_state),
        reg_covar_(reg_covar) {}

  void fit(const Mat& X);
  Labels predict(const Mat& X) const;
  Mat predict_proba(const Mat& X) const;
  /// Per-sample log likelihood of the mixture.
  Vec score_samples(const Mat& X) const;
  /// Mean per-sample log likelihood.
  Real score(const Mat& X) const;
  Real bic(const Mat& X) const;
  Real aic(const Mat& X) const;
  bool fitted() const { return fitted_; }

  /// Draws `n_samples` points from the fitted mixture.
  Mat sample(int n_samples, Rng& rng) const;
  /// Convenience overload using a (possibly random) seed.
  Mat sample(int n_samples, std::int64_t random_state = -1) const;

  std::string name() const override { return "gaussian_mixture"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<GaussianMixture>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  int n_components() const { return n_components_; }
  const std::string& covariance_type() const { return covariance_type_; }
  const Vec& weights() const { return weights_; }
  const Mat& means() const { return means_; }
  const std::vector<Mat>& covariances() const { return covariances_; }
  /// Inverse covariances, same layout as covariances().
  std::vector<Mat> precisions() const;
  Real lower_bound() const { return lower_bound_; }
  int n_iter() const { return n_iter_; }
  bool converged() const { return converged_; }

 private:
  Mat log_prob_matrix(const Mat& X) const;
  void update_cholesky();
  int n_parameters() const;

  int n_components_ = 1;
  std::string covariance_type_ = "full";
  int max_iter_ = 100;
  Real tol_ = 1e-3;
  int n_init_ = 1;
  std::int64_t random_state_ = -1;
  Real reg_covar_ = 1e-6;
  std::string init_params_ = "kmeans";
  bool warm_start_ = false;

  Vec weights_;
  Mat means_;
  std::vector<Mat> covariances_;
  std::vector<Mat> chols_;
  Real lower_bound_ = 0;
  int n_iter_ = 0;
  bool converged_ = false;
  bool fitted_ = false;
};

}  // namespace eml
