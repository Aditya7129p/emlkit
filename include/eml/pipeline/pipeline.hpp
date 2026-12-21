#pragma once

#include <memory>
#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Shared plumbing for pipelines: an ordered list of transformers applied
/// before the final estimator.
class PipelineBase {
 public:
  PipelineBase() = default;
  PipelineBase(const PipelineBase& other);
  PipelineBase& operator=(const PipelineBase& other);
  PipelineBase(PipelineBase&&) noexcept = default;
  PipelineBase& operator=(PipelineBase&&) noexcept = default;
  virtual ~PipelineBase() = default;

  PipelineBase& add(std::unique_ptr<Transformer> step);

  Index n_steps() const { return static_cast<Index>(steps_.size()); }
  const std::vector<std::unique_ptr<Transformer>>& steps() const { return steps_; }

  Mat transform_steps(const Mat& X) const;
  std::vector<std::string> step_names() const;
  std::string describe() const;

 protected:
  void copy_steps_from(const PipelineBase& other);
  void add_step_params(ParamMap& params) const;
  bool set_step_param(const std::string& key, const ParamValue& value);
  void save_steps(BinaryWriter& w) const;
  void load_steps(BinaryReader& r);

  std::vector<std::unique_ptr<Transformer>> steps_;
};

/// Transformer chain ending in a classifier.
class ClassifierPipeline : public Classifier, public PipelineBase {
 public:
  ClassifierPipeline() = default;
  ClassifierPipeline(const ClassifierPipeline& other);
  explicit ClassifierPipeline(std::unique_ptr<Classifier> final_estimator);

  ClassifierPipeline& add(std::unique_ptr<Transformer> step);
  ClassifierPipeline& set_final(std::unique_ptr<Classifier> final_estimator);

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override;

  std::string name() const override { return "classifier_pipeline"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<ClassifierPipeline>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Classifier& final_estimator() const;

 private:
  std::unique_ptr<Classifier> final_;
};

/// Transformer chain ending in a regressor.
class RegressorPipeline : public Regressor, public PipelineBase {
 public:
  RegressorPipeline() = default;
  RegressorPipeline(const RegressorPipeline& other);
  explicit RegressorPipeline(std::unique_ptr<Regressor> final_estimator);

  RegressorPipeline& add(std::unique_ptr<Transformer> step);
  RegressorPipeline& set_final(std::unique_ptr<Regressor> final_estimator);

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override;

  std::string name() const override { return "regressor_pipeline"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<RegressorPipeline>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Regressor& final_estimator() const;

 private:
  std::unique_ptr<Regressor> final_;
};

}  // namespace eml
