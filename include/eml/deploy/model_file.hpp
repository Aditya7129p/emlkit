#pragma once

#include <memory>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/model/model.hpp"

namespace eml {

/// Self-describing deployment artifact: a fitted estimator plus the exact
/// table encoding that was used at training time, so new tables can be
/// featurized identically.
///
/// This is the file format written by `eml train` and consumed by
/// `eml predict` / `eml eval`, and by any embedding application that links the
/// inference runtime.
class SavedModel {
 public:
  SavedModel() = default;
  SavedModel(std::string task, DataEncoder encoder, std::unique_ptr<Configurable> estimator);

  static SavedModel load(const std::string& path);
  void save(const std::string& path) const;

  const std::string& task() const { return task_; }
  const DataEncoder& encoder() const { return encoder_; }
  const Configurable& estimator() const;
  Configurable& estimator();

  bool is_classifier() const;
  bool is_regressor() const;

  /// Featurizes the table and predicts class ids (classifier).
  Labels predict_labels(const DataFrame& table) const;
  /// Featurizes the table and predicts values (regressor).
  Vec predict_values(const DataFrame& table) const;
  /// Class probabilities (classifier with proba support).
  Mat predict_proba(const DataFrame& table) const;

 private:
  std::string task_;
  DataEncoder encoder_;
  std::unique_ptr<Configurable> estimator_;
};

}  // namespace eml
