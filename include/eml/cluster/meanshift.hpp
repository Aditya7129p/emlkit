#pragma once

#include "eml/model/model.hpp"

namespace eml {

/// Mean shift clustering with a flat (uniform) kernel.
///
/// Every seed repeatedly moves to the mean of the samples within `bandwidth`
/// until the shift drops below 1e-3 * bandwidth; converged modes closer than
/// `bandwidth` are merged, keeping the mode with the largest local density.
/// Distances are evaluated on blocks of rows, so the n x n distance matrix is
/// never materialized.
///
/// Parameters:
///   * bandwidth     kernel radius (default -1: median pairwise distance)
///   * bin_seeding   seed from dense bins instead of every sample (default false)
///   * cluster_all   assign every sample to a cluster, otherwise points farther
///                   than `bandwidth` from every mode get label -1 (default true)
///   * max_iter      maximum mean shift iterations per seed (default 300)
///   * min_bin_freq  minimum samples per bin when bin seeding (default 1)
class MeanShift : public Configurable {
 public:
  MeanShift() = default;
  explicit MeanShift(Real bandwidth, bool bin_seeding = false, bool cluster_all = true,
                     int max_iter = 300, int min_bin_freq = 1)
      : bandwidth_(bandwidth),
        bin_seeding_(bin_seeding),
        cluster_all_(cluster_all),
        max_iter_(max_iter),
        min_bin_freq_(min_bin_freq) {}

  void fit(const Mat& X);
  Labels fit_predict(const Mat& X);
  Labels predict(const Mat& X) const;
  bool fitted() const { return fitted_; }

  std::string name() const override { return "mean_shift"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<MeanShift>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Labels& labels() const { return labels_; }
  const Mat& cluster_centers() const { return centers_; }
  /// Bandwidth actually used by the last fit (the estimate when `bandwidth` is -1).
  Real bandwidth() const { return bandwidth_used_; }
  int n_iter() const { return n_iter_; }

 private:
  Real bandwidth_ = -1;
  bool bin_seeding_ = false;
  bool cluster_all_ = true;
  int max_iter_ = 300;
  int min_bin_freq_ = 1;

  Mat centers_;
  Labels labels_;
  Real bandwidth_used_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
