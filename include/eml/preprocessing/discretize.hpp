#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Bins continuous features into a fixed number of intervals per column.
///
/// n_bins is a single value ("5") or one comma separated value per feature
/// ("5,3,10"). Strategies: "uniform" (equal width edges), "quantile" (equal
/// mass edges) and "kmeans" (midpoints of a 1D K-Means fit). encode is
/// "ordinal" (bin index) or "onehot" (one dense column per bin).
class KBinsDiscretizer : public Transformer {
 public:
  KBinsDiscretizer() = default;
  explicit KBinsDiscretizer(std::string n_bins) : n_bins_param_(std::move(n_bins)) {}
  KBinsDiscretizer(std::string n_bins, std::string encode, std::string strategy = "uniform")
      : n_bins_param_(std::move(n_bins)),
        encode_(std::move(encode)),
        strategy_(std::move(strategy)) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "kbins_discretizer"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<KBinsDiscretizer>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Inner bin edges per input column (n_bins - 1 values).
  const std::vector<Vec>& bin_edges() const { return bin_edges_; }
  /// Effective number of bins per input column, resolved by fit().
  const std::vector<int>& n_bins() const { return bins_; }
  /// Number of columns transform() returns for the fitted state.
  Index n_features_out() const;

 private:
  std::string n_bins_param_ = "5";
  std::string encode_ = "ordinal";
  std::string strategy_ = "uniform";
  int random_state_ = 0;
  std::vector<int> bins_;
  std::vector<Vec> bin_edges_;
  bool fitted_ = false;
};

}  // namespace eml
