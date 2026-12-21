#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "eml/core/rng.hpp"
#include "eml/model/model.hpp"

namespace eml {

enum class Criterion { Gini, Entropy, SquaredError };

std::string to_string(Criterion criterion);
Criterion parse_criterion(const std::string& text);

/// One node of a fitted tree. Leaf nodes have feature == -1.
struct TreeNode {
  int feature = -1;      // split feature, -1 for leaves
  Real threshold = 0;    // go left when value < threshold
  int left = -1;
  int right = -1;
  int n_samples = 0;     // raw sample count reaching the node
  Real impurity = 0;
  Real value = 0;        // leaf prediction (mean or class index)
  int proba_offset = -1;  // row into the leaf probability table (classification)
};

/// Hyperparameters shared by trees, forests and boosting.
struct TreeOptions {
  Criterion criterion = Criterion::Gini;
  int max_depth = -1;              // -1 = unlimited
  int min_samples_split = 2;
  int min_samples_leaf = 1;
  Real min_impurity_decrease = 0;
  std::string max_features = "all";  // "all", "sqrt", "log2", an int or a fraction
  int max_bins = 256;                // histogram bins
  std::string splitter = "best";     // "best" or "random"
};

namespace tree_detail {

using BinCode = std::uint16_t;

/// Discretized feature matrix shared by every tree of an ensemble (binning is
/// the most expensive preprocessing step, so forests and boosting do it once).
/// Codes are stored feature-major so a feature's column is contiguous in
/// memory, which keeps the histogram loops cache friendly.
struct BinnedData {
  Matrix<BinCode> codes;   // p x n (feature-major)
  std::vector<Vec> edges;   // per feature: sorted bin edges

  Index n_rows() const { return codes.cols(); }
  Index n_features() const { return codes.rows(); }
  Index n_bins(Index feature) const {
    return static_cast<Index>(edges[static_cast<Size>(feature)].size());
  }
  BinCode code(Index row, Index feature) const { return codes(feature, row); }
};

/// Bins every feature into at most max_bins buckets (exact values when there
/// are few distinct ones, quantiles otherwise). Throws on NaN/inf.
BinnedData make_binned(const Mat& X, int max_bins);

}  // namespace tree_detail

/// Resolves a max_features specification against the feature count.
int resolve_max_features(const std::string& spec, Index n_features);

/// Shared tree storage, building and prediction. Used by decision trees,
/// random forests, extra trees and gradient boosting.
class TreeBase {
 public:
  const std::vector<TreeNode>& nodes() const { return nodes_; }
  int n_nodes() const { return static_cast<int>(nodes_.size()); }
  int n_classes() const { return n_classes_; }
  Index n_features() const { return n_features_; }

  /// Normalized feature importances (sums to 1 when any split happened).
  Vec feature_importances() const;

  /// Leaf id each sample ends up in.
  Labels apply(const Mat& X) const;

  /// Replaces leaf predictions (used by boosting's Newton step). The callback
  /// receives the leaf node id and returns the new prediction value.
  void update_leaf_values(const std::function<Real(int leaf_id)>& fn);

  /// Class distribution at a leaf (1 x n_classes row).
  Mat leaf_proba(int leaf_id) const;

 protected:
  /// Builds the tree. Exactly one of y_reg / y_cls is used depending on
  /// classification. sample_weight may be empty (all ones). When `prebinned`
  /// is given, the (shared) binned matrix is reused instead of re-binning X.
  void build(const Mat& X, const Vec* y_reg, const Labels* y_cls, const Vec& sample_weight,
             const TreeOptions& options, Rng& rng,
             const tree_detail::BinnedData* prebinned = nullptr);

  Mat predict_proba_matrix(const Mat& X) const;
  Vec predict_values(const Mat& X) const;

  void save_state(BinaryWriter& w) const;
  void load_state(BinaryReader& r);

  std::vector<TreeNode> nodes_;
  std::vector<Real> leaf_proba_;
  Vec importance_raw_;
  int n_classes_ = 0;
  Index n_features_ = 0;
  bool fitted_ = false;
};

/// CART decision tree classifier (histogram split finding).
class DecisionTreeClassifier : public Classifier, public TreeBase {
 public:
  DecisionTreeClassifier() = default;
  explicit DecisionTreeClassifier(TreeOptions options) : options_(std::move(options)) {}

  void fit(const Mat& X, const Labels& y) override;
  void fit(const Mat& X, const Labels& y, const Vec& sample_weight);
  /// Internal: fits from pre-binned features (shared by ensembles).
  void fit_binned(const tree_detail::BinnedData& binned, const Labels& y,
                  const Vec& sample_weight = Vec{});
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "decision_tree_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<DecisionTreeClassifier>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const TreeOptions& options() const { return options_; }
  const std::vector<int>& classes() const { return classes_; }
  Vec feature_importances() const { return TreeBase::feature_importances(); }

 private:
  TreeOptions options_;
  std::vector<int> classes_;
  std::int64_t random_state_ = -1;
};

/// CART decision tree regressor.
class DecisionTreeRegressor : public Regressor, public TreeBase {
 public:
  DecisionTreeRegressor();
  explicit DecisionTreeRegressor(TreeOptions options);

  void fit(const Mat& X, const Vec& y) override;
  void fit(const Mat& X, const Vec& y, const Vec& sample_weight);
  /// Internal: fits from pre-binned features (shared by ensembles).
  void fit_binned(const tree_detail::BinnedData& binned, const Vec& y,
                  const Vec& sample_weight = Vec{});
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "decision_tree_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<DecisionTreeRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const TreeOptions& options() const { return options_; }
  Vec feature_importances() const { return TreeBase::feature_importances(); }

 private:
  TreeOptions options_;
  std::int64_t random_state_ = -1;
};

/// Parameter plumbing shared by all tree-based estimators.
namespace tree_detail {
/// Handles a tree parameter; returns false when the key is not a tree param.
bool set_param(TreeOptions& options, const std::string& key, const ParamValue& value,
               bool classification);
/// Appends tree parameters to a ParamMap.
void add_params(ParamMap& params, const TreeOptions& options, bool classification);
}  // namespace tree_detail

}  // namespace eml
