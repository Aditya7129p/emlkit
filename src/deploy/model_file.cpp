#include "eml/deploy/model_file.hpp"

#include "eml/data/binary.hpp"

namespace eml {
namespace {

constexpr const char* kModelMagic = "EasyMlearning model";
constexpr int kModelFormatVersion = 1;

}  // namespace

SavedModel::SavedModel(std::string task, DataEncoder encoder,
                       std::unique_ptr<Configurable> estimator)
    : task_(std::move(task)), encoder_(std::move(encoder)), estimator_(std::move(estimator)) {}

void SavedModel::save(const std::string& path) const {
  if (!estimator_) throw ValueError("SavedModel::save: no estimator");
  BinaryWriter writer(path);
  writer.string(kModelMagic);
  writer.scalar<int>(kModelFormatVersion);
  writer.string(estimator_->name());
  writer.string(task_);
  encoder_.save(writer);
  estimator_->save(writer);
}

SavedModel SavedModel::load(const std::string& path) {
  BinaryReader reader(path);
  if (reader.string() != kModelMagic) throw ValueError("not an EasyMlearning model file: " + path);
  const int version = reader.scalar<int>();
  if (version != kModelFormatVersion)
    throw ValueError("unsupported model file version " + std::to_string(version));
  SavedModel model;
  const std::string type = reader.string();
  model.task_ = reader.string();
  model.encoder_.load(reader);
  model.estimator_ = create_model(type);
  model.estimator_->load(reader);
  return model;
}

const Configurable& SavedModel::estimator() const {
  if (!estimator_) throw NotFittedError("SavedModel: no estimator");
  return *estimator_;
}

Configurable& SavedModel::estimator() {
  if (!estimator_) throw NotFittedError("SavedModel: no estimator");
  return *estimator_;
}

bool SavedModel::is_classifier() const { return estimator_ && dynamic_cast<Classifier*>(estimator_.get()); }
bool SavedModel::is_regressor() const { return estimator_ && dynamic_cast<Regressor*>(estimator_.get()); }

Labels SavedModel::predict_labels(const DataFrame& table) const {
  const auto* classifier = dynamic_cast<const Classifier*>(estimator_.get());
  if (!classifier) throw ValueError("SavedModel: estimator is not a classifier");
  return classifier->predict(encoder_.transform(table));
}

Vec SavedModel::predict_values(const DataFrame& table) const {
  const auto* regressor = dynamic_cast<const Regressor*>(estimator_.get());
  if (!regressor) throw ValueError("SavedModel: estimator is not a regressor");
  return regressor->predict(encoder_.transform(table));
}

Mat SavedModel::predict_proba(const DataFrame& table) const {
  const auto* classifier = dynamic_cast<const Classifier*>(estimator_.get());
  if (!classifier) throw ValueError("SavedModel: estimator is not a classifier");
  return classifier->predict_proba(encoder_.transform(table));
}

}  // namespace eml
