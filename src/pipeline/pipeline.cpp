#include "eml/pipeline/pipeline.hpp"

#include <sstream>

namespace eml {

// --- PipelineBase -----------------------------------------------------------

PipelineBase::PipelineBase(const PipelineBase& other) { copy_steps_from(other); }

PipelineBase& PipelineBase::operator=(const PipelineBase& other) {
  if (this != &other) {
    steps_.clear();
    copy_steps_from(other);
  }
  return *this;
}

void PipelineBase::copy_steps_from(const PipelineBase& other) {
  steps_.clear();
  steps_.reserve(other.steps_.size());
  for (const auto& step : other.steps_) {
    auto cloned = step->clone();
    auto* transformer = dynamic_cast<Transformer*>(cloned.release());
    if (!transformer) throw Error("pipeline: step is not a transformer");
    steps_.emplace_back(transformer);
  }
}

PipelineBase& PipelineBase::add(std::unique_ptr<Transformer> step) {
  if (!step) throw ValueError("pipeline: null step");
  steps_.push_back(std::move(step));
  return *this;
}

Mat PipelineBase::transform_steps(const Mat& X) const {
  Mat current = X;
  for (const auto& step : steps_) {
    if (!step->fitted())
      throw NotFittedError("pipeline: step '" + step->name() + "' is not fitted");
    current = step->transform(current);
  }
  return current;
}

std::vector<std::string> PipelineBase::step_names() const {
  std::vector<std::string> names;
  names.reserve(steps_.size());
  for (const auto& step : steps_) names.push_back(step->name());
  return names;
}

std::string PipelineBase::describe() const {
  std::ostringstream os;
  for (Size i = 0; i < steps_.size(); ++i) {
    if (i) os << " -> ";
    os << steps_[i]->name();
  }
  return os.str();
}

void PipelineBase::add_step_params(ParamMap& params) const {
  for (Size i = 0; i < steps_.size(); ++i) {
    const std::string prefix = "step" + std::to_string(i) + "__";
    const ParamMap step_params = steps_[i]->get_params();
    for (const auto& [key, value] : step_params.values()) params.set(prefix + key, value);
  }
}

bool PipelineBase::set_step_param(const std::string& key, const ParamValue& value) {
  const auto pos = key.find("__");
  if (pos == std::string::npos) return false;
  const std::string head = key.substr(0, pos);
  const std::string rest = key.substr(pos + 2);
  if (head.rfind("step", 0) != 0) return false;
  const int index = std::stoi(head.substr(4));
  if (index < 0 || index >= static_cast<int>(steps_.size()))
    throw ValueError("pipeline: no step " + std::to_string(index));
  steps_[static_cast<Size>(index)]->set_param(rest, value);
  return true;
}

void PipelineBase::save_steps(BinaryWriter& w) const {
  w.scalar<std::uint64_t>(steps_.size());
  for (const auto& step : steps_) {
    w.string(step->name());
    step->save(w);
  }
}

void PipelineBase::load_steps(BinaryReader& r) {
  const auto count = r.scalar<std::uint64_t>();
  steps_.clear();
  for (std::uint64_t i = 0; i < count; ++i) {
    const std::string type = r.string();
    auto model = create_model(type);
    auto* transformer = dynamic_cast<Transformer*>(model.release());
    if (!transformer) throw ValueError("pipeline: '" + type + "' is not a transformer");
    std::unique_ptr<Transformer> step(transformer);
    step->load(r);
    steps_.push_back(std::move(step));
  }
}

// --- ClassifierPipeline -----------------------------------------------------

ClassifierPipeline::ClassifierPipeline(const ClassifierPipeline& other) : PipelineBase(other) {
  if (other.final_) {
    auto cloned = other.final_->clone();
    final_.reset(dynamic_cast<Classifier*>(cloned.release()));
    if (!final_) throw Error("pipeline: final estimator is not a classifier");
  }
}

ClassifierPipeline::ClassifierPipeline(std::unique_ptr<Classifier> final_estimator)
    : final_(std::move(final_estimator)) {}

ClassifierPipeline& ClassifierPipeline::add(std::unique_ptr<Transformer> step) {
  PipelineBase::add(std::move(step));
  return *this;
}

ClassifierPipeline& ClassifierPipeline::set_final(std::unique_ptr<Classifier> final_estimator) {
  final_ = std::move(final_estimator);
  return *this;
}

void ClassifierPipeline::fit(const Mat& X, const Labels& y) {
  if (!final_) throw ValueError("pipeline: no final classifier");
  Mat current = X;
  for (auto& step : steps_) current = step->fit_transform(current);
  final_->fit(current, y);
}

Labels ClassifierPipeline::predict(const Mat& X) const {
  if (!final_) throw NotFittedError("pipeline: no final classifier");
  return final_->predict(transform_steps(X));
}

Mat ClassifierPipeline::predict_proba(const Mat& X) const {
  if (!final_) throw NotFittedError("pipeline: no final classifier");
  return final_->predict_proba(transform_steps(X));
}

bool ClassifierPipeline::fitted() const { return final_ && final_->fitted(); }

const Classifier& ClassifierPipeline::final_estimator() const {
  if (!final_) throw NotFittedError("pipeline: no final classifier");
  return *final_;
}

ParamMap ClassifierPipeline::get_params() const {
  ParamMap p;
  add_step_params(p);
  if (final_) {
    const ParamMap final_params = final_->get_params();
    for (const auto& [key, value] : final_params.values()) p.set("final__" + key, value);
  }
  return p;
}

void ClassifierPipeline::set_param(const std::string& key, const ParamValue& value) {
  if (set_step_param(key, value)) return;
  if (key.rfind("final__", 0) == 0) {
    if (!final_) throw ValueError("pipeline: no final classifier");
    final_->set_param(key.substr(7), value);
    return;
  }
  throw ValueError("classifier_pipeline: unknown parameter '" + key + "'");
}

void ClassifierPipeline::save(BinaryWriter& w) const {
  save_steps(w);
  w.scalar<std::uint8_t>(final_ ? 1 : 0);
  if (final_) {
    w.string(final_->name());
    final_->save(w);
  }
}

void ClassifierPipeline::load(BinaryReader& r) {
  load_steps(r);
  if (r.scalar<std::uint8_t>() != 0) {
    const std::string type = r.string();
    auto model = create_model(type);
    final_.reset(dynamic_cast<Classifier*>(model.release()));
    if (!final_) throw ValueError("pipeline: '" + type + "' is not a classifier");
    final_->load(r);
  } else {
    final_.reset();
  }
}

// --- RegressorPipeline ------------------------------------------------------

RegressorPipeline::RegressorPipeline(const RegressorPipeline& other) : PipelineBase(other) {
  if (other.final_) {
    auto cloned = other.final_->clone();
    final_.reset(dynamic_cast<Regressor*>(cloned.release()));
    if (!final_) throw Error("pipeline: final estimator is not a regressor");
  }
}

RegressorPipeline::RegressorPipeline(std::unique_ptr<Regressor> final_estimator)
    : final_(std::move(final_estimator)) {}

RegressorPipeline& RegressorPipeline::add(std::unique_ptr<Transformer> step) {
  PipelineBase::add(std::move(step));
  return *this;
}

RegressorPipeline& RegressorPipeline::set_final(std::unique_ptr<Regressor> final_estimator) {
  final_ = std::move(final_estimator);
  return *this;
}

void RegressorPipeline::fit(const Mat& X, const Vec& y) {
  if (!final_) throw ValueError("pipeline: no final regressor");
  Mat current = X;
  for (auto& step : steps_) current = step->fit_transform(current);
  final_->fit(current, y);
}

Vec RegressorPipeline::predict(const Mat& X) const {
  if (!final_) throw NotFittedError("pipeline: no final regressor");
  return final_->predict(transform_steps(X));
}

bool RegressorPipeline::fitted() const { return final_ && final_->fitted(); }

const Regressor& RegressorPipeline::final_estimator() const {
  if (!final_) throw NotFittedError("pipeline: no final regressor");
  return *final_;
}

ParamMap RegressorPipeline::get_params() const {
  ParamMap p;
  add_step_params(p);
  if (final_) {
    const ParamMap final_params = final_->get_params();
    for (const auto& [key, value] : final_params.values()) p.set("final__" + key, value);
  }
  return p;
}

void RegressorPipeline::set_param(const std::string& key, const ParamValue& value) {
  if (set_step_param(key, value)) return;
  if (key.rfind("final__", 0) == 0) {
    if (!final_) throw ValueError("pipeline: no final regressor");
    final_->set_param(key.substr(7), value);
    return;
  }
  throw ValueError("regressor_pipeline: unknown parameter '" + key + "'");
}

void RegressorPipeline::save(BinaryWriter& w) const {
  save_steps(w);
  w.scalar<std::uint8_t>(final_ ? 1 : 0);
  if (final_) {
    w.string(final_->name());
    final_->save(w);
  }
}

void RegressorPipeline::load(BinaryReader& r) {
  load_steps(r);
  if (r.scalar<std::uint8_t>() != 0) {
    const std::string type = r.string();
    auto model = create_model(type);
    final_.reset(dynamic_cast<Regressor*>(model.release()));
    if (!final_) throw ValueError("pipeline: '" + type + "' is not a regressor");
    final_->load(r);
  } else {
    final_.reset();
  }
}

}  // namespace eml
