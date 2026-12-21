#pragma once

#include <memory>
#include <vector>

#include "eml/pipeline/pipeline.hpp"

namespace eml {

/// Runs several transformers in parallel on the same input and concatenates
/// their outputs horizontally. Together with the pipelines this turns
/// preprocessing into a small computational graph:
///
///   FeatureUnion{ StandardScaler, PCA } -> RandomForestClassifier
///
/// Columns are emitted in the order the transformers were added.
class FeatureUnion : public Transformer, public PipelineBase {
 public:
  FeatureUnion() = default;
  FeatureUnion(const FeatureUnion& other);
  FeatureUnion& operator=(const FeatureUnion& other);

  FeatureUnion& add(std::unique_ptr<Transformer> transformer);

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  bool fitted() const override;

  std::string name() const override { return "feature_union"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<FeatureUnion>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

 private:
  bool fitted_ = false;
};

}  // namespace eml
