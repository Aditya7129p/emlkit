#pragma once

#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// K-Means clustering (k-means++ init, several restarts, chunked assignment).
///
/// As a Transformer, transform() returns the euclidean distance of every
/// sample to every centroid. predict() returns the nearest cluster.
class KMeans : public Transformer {
 public:
  KMeans() = default;
  explicit KMeans(int n_clusters, int n_init = 10, int max_iter = 300, Real tol = 1e-4,
                  std::int64_t random_state = -1)
      : n_clusters_(n_clusters),
        n_init_(n_init),
        max_iter_(max_iter),
        tol_(tol),
        random_state_(random_state) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  Labels predict(const Mat& X) const;
  Labels fit_predict(const Mat& X) {
    fit(X);
    return labels_;
  }
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "kmeans"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<KMeans>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Mat& cluster_centers() const { return centers_; }
  const Labels& labels() const { return labels_; }
  Real inertia() const { return inertia_; }
  int n_iter() const { return n_iter_; }

 private:
  int n_clusters_ = 8;
  int n_init_ = 10;
  int max_iter_ = 300;
  Real tol_ = 1e-4;
  std::int64_t random_state_ = -1;
  std::string init_ = "k-means++";

  Mat centers_;
  Labels labels_;
  Real inertia_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
