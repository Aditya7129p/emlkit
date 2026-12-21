#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// One node of an isolation tree. External (leaf) nodes have feature == -1.
struct IsolationNode {
  int feature = -1;    // split feature, -1 for leaves
  Real threshold = 0;  // go left when value < threshold
  int left = -1;
  int right = -1;
  int n_samples = 0;  // samples reaching the node
};

/// A single fitted isolation tree stored as a compact node array.
class IsolationTree {
 public:
  IsolationTree() = default;
  explicit IsolationTree(std::vector<IsolationNode> nodes) : nodes_(std::move(nodes)) {}

  /// Path length of one sample: depth reached plus the average unsuccessful
  /// search length of the remaining samples at the leaf.
  Real path_length(const Mat& X, Index row) const;

  bool empty() const { return nodes_.empty(); }
  const std::vector<IsolationNode>& nodes() const { return nodes_; }

  void save(BinaryWriter& w) const;
  void load(BinaryReader& r);

 private:
  std::vector<IsolationNode> nodes_;
};

/// Isolation forest for unsupervised anomaly detection.
///
/// `predict` returns 1 for inliers and -1 for outliers. `score_samples`
/// returns the anomaly score -2^(-E[h]/c(max_samples)) (lower is more
/// anomalous) and `decision_function` subtracts the fitted `offset_`.
class IsolationForest : public Configurable {
 public:
  IsolationForest() = default;

  void fit(const Mat& X);
  Labels predict(const Mat& X) const;
  Vec decision_function(const Mat& X) const;
  Vec score_samples(const Mat& X) const;
  bool fitted() const { return fitted_; }

  std::string name() const override { return "isolation_forest"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<IsolationForest>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Threshold applied to the anomaly scores (-0.5 when contamination="auto").
  Real offset() const { return offset_; }
  const std::vector<IsolationTree>& estimators() const { return trees_; }
  int n_estimators() const { return static_cast<int>(trees_.size()); }
  Index max_samples_resolved() const { return max_samples_resolved_; }
  Index n_features() const { return n_features_; }

 private:
  int n_estimators_ = 100;
  std::string max_samples_ = "auto";     // "auto" or a positive integer
  std::string contamination_ = "auto";   // "auto" or a real in (0, 0.5]
  Real max_features_ = 1.0;
  std::int64_t random_state_ = -1;

  std::vector<IsolationTree> trees_;
  Index max_samples_resolved_ = 0;
  Index n_features_ = 0;
  Real offset_ = -0.5;
  bool fitted_ = false;
};

}  // namespace eml
