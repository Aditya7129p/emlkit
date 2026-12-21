#pragma once

#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// Density-based spatial clustering of applications with noise (DBSCAN).
///
/// A sample is a *core point* when at least `min_samples` samples (itself
/// included) lie within distance `eps`. Clusters grow from core points through
/// density reachability; everything that is not reachable is labelled noise
/// (-1).
///
/// Neighbourhood queries are evaluated in row blocks with
/// eml::distance::pairwise_squared_euclidean, so the full n x n distance matrix
/// is never materialized (memory O(block * n + n)).
class DBSCAN : public Configurable {
 public:
  DBSCAN() = default;
  explicit DBSCAN(Real eps, int min_samples = 5) : eps_(eps), min_samples_(min_samples) {}

  /// Runs the clustering. Results are available through labels(),
  /// core_sample_indices() and n_clusters().
  void fit(const Mat& X);
  /// fit() followed by returning the labels.
  Labels fit_predict(const Mat& X);
  bool fitted() const { return fitted_; }

  std::string name() const override { return "dbscan"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<DBSCAN>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Cluster label per training sample; -1 marks noise.
  const Labels& labels() const { return labels_; }
  /// Indices of the samples that are core points.
  const Labels& core_sample_indices() const { return core_sample_indices_; }
  /// Number of clusters (noise excluded).
  int n_clusters() const { return n_clusters_; }

 private:
  Real eps_ = 0.5;
  int min_samples_ = 5;
  Labels labels_;
  Labels core_sample_indices_;
  int n_clusters_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
