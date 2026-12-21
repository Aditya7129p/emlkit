#include "eml/pipeline/feature_union.hpp"

#include <algorithm>

namespace eml {

FeatureUnion::FeatureUnion(const FeatureUnion& other) : PipelineBase(other), fitted_(other.fitted_) {}

FeatureUnion& FeatureUnion::operator=(const FeatureUnion& other) {
  if (this != &other) {
    PipelineBase::operator=(other);
    fitted_ = other.fitted_;
  }
  return *this;
}

FeatureUnion& FeatureUnion::add(std::unique_ptr<Transformer> transformer) {
  PipelineBase::add(std::move(transformer));
  return *this;
}

void FeatureUnion::fit(const Mat& X) {
  if (steps_.empty()) throw ValueError("FeatureUnion: no transformers");
  for (auto& step : steps_) step->fit(X);
  fitted_ = true;
}

Mat FeatureUnion::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("FeatureUnion: not fitted");
  std::vector<Mat> outputs;
  outputs.reserve(steps_.size());
  Index total_cols = 0;
  for (const auto& step : steps_) {
    if (!step->fitted()) throw NotFittedError("FeatureUnion: step '" + step->name() + "' is not fitted");
    outputs.push_back(step->transform(X));
    total_cols += outputs.back().cols();
  }
  Mat out(X.rows(), total_cols);
  Index offset = 0;
  for (const auto& block : outputs) {
    for (Index i = 0; i < out.rows(); ++i)
      std::copy_n(block.row(i).begin(), static_cast<Size>(block.cols()), out.row(i).begin() + offset);
    offset += block.cols();
  }
  return out;
}

bool FeatureUnion::fitted() const {
  if (!fitted_) return false;
  for (const auto& step : steps_)
    if (!step->fitted()) return false;
  return true;
}

ParamMap FeatureUnion::get_params() const {
  ParamMap p;
  add_step_params(p);
  return p;
}

void FeatureUnion::set_param(const std::string& key, const ParamValue& value) {
  if (set_step_param(key, value)) return;
  throw ValueError("feature_union: unknown parameter '" + key + "'");
}

void FeatureUnion::save(BinaryWriter& w) const {
  save_steps(w);
  write_all(w, fitted_);
}

void FeatureUnion::load(BinaryReader& r) {
  load_steps(r);
  read_all(r, fitted_);
}

}  // namespace eml
