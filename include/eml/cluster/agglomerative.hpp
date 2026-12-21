#pragma once

#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// Bottom-up (agglomerative) hierarchical clustering.
///
/// Pairwise distances are kept in an O(n^2) matrix. At every step the closest
/// pair of active clusters is merged and the distances to the merged cluster
/// are refreshed with the Lance-Williams formula, driven by a cached
/// nearest-neighbour table over the active set.
///
/// Supported linkages: "ward" (euclidean metric only), "complete", "average",
/// "single". Supported metrics: "euclidean", "manhattan", "cosine",
/// "chebyshev".
///
/// Complexity: O(n^2) memory. The nearest-neighbour cache usually keeps the
/// running time at O(n^2), with an O(n^3) worst case. Practical for n up to a
/// few thousand.
class AgglomerativeClustering : public Configurable {
 public:
  AgglomerativeClustering() = default;
  explicit AgglomerativeClustering(int n_clusters, std::string linkage = "ward",
                                   std::string metric = "euclidean")
      : n_clusters_(n_clusters), linkage_(std::move(linkage)), metric_(std::move(metric)) {}

  void fit(const Mat& X);
  Labels fit_predict(const Mat& X) {
    fit(X);
    return labels_;
  }
  bool fitted() const { return fitted_; }

  std::string name() const override { return "agglomerative_clustering"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<AgglomerativeClustering>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Cluster label per training sample (0 .. n_clusters-1).
  const Labels& labels() const { return labels_; }
  /// Merge tree, one row per merge: (left child, right child). Leaves are
  /// 0..n-1 and merge t creates node n+t (stored as Real values).
  const Mat& children() const { return children_; }
  /// Linkage criterion value of every merge.
  const Vec& merge_distances() const { return merge_distances_; }

 private:
  int n_clusters_ = 2;
  std::string linkage_ = "ward";
  std::string metric_ = "euclidean";
  Labels labels_;
  Mat children_;
  Vec merge_distances_;
  bool fitted_ = false;
};

}  // namespace eml
