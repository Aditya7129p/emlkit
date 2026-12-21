#pragma once

#include <string>
#include <vector>

#include "eml/model/model.hpp"

namespace eml {

/// Multi-layer perceptron classifier trained with backpropagation.
///
/// Parameters:
///   * hidden_layer_sizes  comma separated hidden widths, e.g. "100" or "100,50"
///                         (default "100")
///   * activation          "relu" (default), "tanh" or "logistic"
///   * solver              "adam" (default) or "sgd"
///   * alpha               L2 penalty on the weights (default 1e-4)
///   * batch_size          mini-batch size (default 200)
///   * learning_rate_init  step size (default 0.001)
///   * max_iter            maximum epochs (default 200)
///   * tol                 early stopping tolerance (default 1e-4)
///   * random_state        seed, negative means non deterministic (default -1)
///   * shuffle             shuffle the samples every epoch (default true)
class MLPClassifier : public Classifier {
 public:
  MLPClassifier() = default;
  explicit MLPClassifier(std::string hidden_layer_sizes) : hidden_layer_sizes_(std::move(hidden_layer_sizes)) {}

  void fit(const Mat& X, const Labels& y) override;
  Labels predict(const Mat& X) const override;
  Mat predict_proba(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "mlp_classifier"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<MLPClassifier>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const std::vector<int>& classes() const { return classes_; }
  const Vec& loss_curve() const { return loss_curve_; }
  int n_iter() const { return n_iter_; }

 private:
  std::string hidden_layer_sizes_ = "100";
  std::string activation_ = "relu";
  std::string solver_ = "adam";
  Real alpha_ = 1e-4;
  int batch_size_ = 200;
  Real learning_rate_init_ = 0.001;
  int max_iter_ = 200;
  Real tol_ = 1e-4;
  int random_state_ = -1;
  bool shuffle_ = true;

  std::vector<Mat> weights_;
  std::vector<Vec> biases_;
  std::vector<int> layer_sizes_;
  std::vector<int> classes_;
  Vec loss_curve_;
  int n_iter_ = 0;
  bool fitted_ = false;
};

/// Multi-layer perceptron regressor trained with backpropagation.
///
/// Parameters are the same as MLPClassifier (without class labels); the output
/// layer is linear and the loss is the mean squared error.
class MLPRegressor : public Regressor {
 public:
  MLPRegressor() = default;
  explicit MLPRegressor(std::string hidden_layer_sizes) : hidden_layer_sizes_(std::move(hidden_layer_sizes)) {}

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "mlp_regressor"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<MLPRegressor>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  const Vec& loss_curve() const { return loss_curve_; }
  int n_iter() const { return n_iter_; }

 private:
  std::string hidden_layer_sizes_ = "100";
  std::string activation_ = "relu";
  std::string solver_ = "adam";
  Real alpha_ = 1e-4;
  int batch_size_ = 200;
  Real learning_rate_init_ = 0.001;
  int max_iter_ = 200;
  Real tol_ = 1e-4;
  int random_state_ = -1;
  bool shuffle_ = true;

  std::vector<Mat> weights_;
  std::vector<Vec> biases_;
  std::vector<int> layer_sizes_;
  Vec loss_curve_;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
