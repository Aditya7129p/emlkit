#pragma once

#include <string>
#include <utility>

#include "eml/model/model.hpp"

namespace eml {

/// Brute-force k nearest neighbors classifier.
///
/// `weights` is "uniform" or "distance", `metric` is "euclidean",
/// "manhattan", "cosine" or "minkowski" (using `p`). Euclidean distances are
/// computed with the gemm trick on blocks of query rows, and the k nearest
/// neighbors of every query are kept in a bounded max-heap.
class KNeighborsClassifier : public Classifier {
 public:
  KNeighborsClassifier() = default;
  explicit KNeighborsClassifier(int n_neighbors) : n_neighbors_(n_neighbors) {}
  KNeighborsClassifier(int n_neighbors, std::string weights, std::string metric = "euclidean")
      : n_neighbors_(n_neighbors), weights_(std::move(weights)), metric_(std::move(metric)) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  /// Distances (n_query x k) and training row indices (n_query x k), sorted by
  /// increasing distance. Ties are broken by the smaller training index.
  /// `n_neighbors <= 0` uses the configured value.
  std::pair<Mat, Matrix<Index>> kneighbors(const Mat& X, int n_neighbors = 0) const;

  /// Original class labels, in the order used by predict_proba columns.
  const Labels& classes() const { return classes_; }
  const Mat& training_data() const { return X_; }

  std::string name() const override { return "k_neighbors_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<KNeighborsClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  int n_neighbors_ = 5;
  std::string weights_ = "uniform";
  std::string metric_ = "euclidean";
  int p_ = 2;
  Mat X_;
  Labels y_;
  Labels y_encoded_;
  Labels classes_;
  bool fitted_ = false;
};

/// Brute-force k nearest neighbors regressor (same parameters as the
/// classifier; predictions are (weighted) averages of the neighbor targets).
class KNeighborsRegressor : public Regressor {
 public:
  KNeighborsRegressor() = default;
  explicit KNeighborsRegressor(int n_neighbors) : n_neighbors_(n_neighbors) {}
  KNeighborsRegressor(int n_neighbors, std::string weights, std::string metric = "euclidean")
      : n_neighbors_(n_neighbors), weights_(std::move(weights)), metric_(std::move(metric)) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::pair<Mat, Matrix<Index>> kneighbors(const Mat& X, int n_neighbors = 0) const;

  const Mat& training_data() const { return X_; }

  std::string name() const override { return "k_neighbors_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<KNeighborsRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  int n_neighbors_ = 5;
  std::string weights_ = "uniform";
  std::string metric_ = "euclidean";
  int p_ = 2;
  Mat X_;
  Vec y_;
  bool fitted_ = false;
};

}  // namespace eml
