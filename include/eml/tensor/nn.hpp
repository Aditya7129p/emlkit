#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "eml/tensor/tensor.hpp"

namespace eml {

/// Weight initialization scheme for Linear layers.
enum class Init {
  He,      ///< normal with std sqrt(2 / fan_in), good for ReLU
  Xavier,  ///< normal with std sqrt(2 / (fan_in + fan_out)), good for tanh
};

/// Base class for differentiable layers.
///
/// A module maps an input Tensor to an output Tensor, owns its parameters as
/// leaf tensors (requires_grad) and can switch between training and evaluation
/// mode. `parameters()` returns handles sharing the parameter nodes, so
/// optimizers update the same storage the module uses.
class Module {
 public:
  virtual ~Module() = default;

  virtual Tensor forward(const Tensor& x) = 0;
  Tensor operator()(const Tensor& x) { return forward(x); }

  /// Parameter tensors (empty for stateless layers).
  virtual std::vector<Tensor> parameters() { return {}; }

  virtual void train() { training_ = true; }
  virtual void eval() { training_ = false; }
  bool training() const { return training_; }

  /// Clears the gradient of every parameter.
  void zero_grad();

 protected:
  bool training_ = true;
};

/// Fully connected layer: y = x * W + b, with W of shape (in, out).
class Linear : public Module {
 public:
  Linear(Index in_features, Index out_features, bool bias = true, Init init = Init::He,
         std::uint64_t seed = 42);
  Linear(Index in_features, Index out_features, Rng& rng, bool bias = true, Init init = Init::He);

  Tensor forward(const Tensor& x) override;
  std::vector<Tensor> parameters() override;

  const Tensor& weight() const { return weight_; }
  const Tensor& bias() const { return bias_; }
  bool has_bias() const { return use_bias_; }
  Index in_features() const { return in_; }
  Index out_features() const { return out_; }

 private:
  void init_params(Rng& rng, Init init);

  Index in_ = 0;
  Index out_ = 0;
  bool use_bias_ = true;
  Tensor weight_;
  Tensor bias_;
};

/// Elementwise ReLU.
class ReLU : public Module {
 public:
  Tensor forward(const Tensor& x) override { return relu(x); }
};

/// Elementwise hyperbolic tangent.
class Tanh : public Module {
 public:
  Tensor forward(const Tensor& x) override { return tanh(x); }
};

/// Elementwise logistic sigmoid.
class Sigmoid : public Module {
 public:
  Tensor forward(const Tensor& x) override { return sigmoid(x); }
};

/// Row-wise softmax (useful as the last layer for probabilities).
class Softmax : public Module {
 public:
  Tensor forward(const Tensor& x) override { return softmax_rows(x); }
};

/// Chains layers in order.
class Sequential : public Module {
 public:
  Sequential() = default;

  /// Constructs a layer in place and returns a reference to it.
  template <class M, class... Args>
  M& add(Args&&... args) {
    auto layer = std::make_unique<M>(std::forward<Args>(args)...);
    M& ref = *layer;
    layers_.push_back(std::move(layer));
    return ref;
  }

  /// Appends an already constructed layer.
  Sequential& add(std::unique_ptr<Module> layer);

  Tensor forward(const Tensor& x) override;
  std::vector<Tensor> parameters() override;
  void train() override;
  void eval() override;

  Size size() const { return layers_.size(); }
  Module& operator[](Size index) { return *layers_[index]; }
  const std::vector<std::unique_ptr<Module>>& layers() const { return layers_; }

 private:
  std::vector<std::unique_ptr<Module>> layers_;
};

/// Mean squared error over all entries.
class MSELoss {
 public:
  Tensor operator()(const Tensor& prediction, const Tensor& target) const {
    return mse_loss(prediction, target);
  }
  Tensor forward(const Tensor& prediction, const Tensor& target) const {
    return (*this)(prediction, target);
  }
};

/// Softmax cross entropy from raw logits and integer labels.
class CrossEntropyLoss {
 public:
  Tensor operator()(const Tensor& logits, const Labels& labels) const {
    return cross_entropy(logits, labels);
  }
  Tensor forward(const Tensor& logits, const Labels& labels) const {
    return (*this)(logits, labels);
  }
};

/// Base class for parameter updates. Holds handles to the parameter nodes.
class Optimizer {
 public:
  explicit Optimizer(std::vector<Tensor> params);
  virtual ~Optimizer() = default;

  virtual void step() = 0;

  /// Clears the gradients of all managed parameters.
  void zero_grad();

  const std::vector<Tensor>& parameters() const { return params_; }

 protected:
  std::vector<Tensor> params_;
};

/// Stochastic gradient descent with optional momentum and L2 weight decay.
///
///   v <- momentum * v + (grad + weight_decay * param)
///   param <- param - lr * v
class SGD : public Optimizer {
 public:
  SGD(std::vector<Tensor> params, Real lr, Real momentum = 0, Real weight_decay = 0);

  void step() override;

  Real learning_rate() const { return lr_; }
  void set_learning_rate(Real lr) { lr_ = lr; }

 private:
  Real lr_;
  Real momentum_;
  Real weight_decay_;
  std::vector<Mat> velocity_;
};

/// Adam (Kingma & Ba, 2015) with bias correction and optional L2 weight decay.
class Adam : public Optimizer {
 public:
  Adam(std::vector<Tensor> params, Real lr = 1e-3, Real beta1 = 0.9, Real beta2 = 0.999,
       Real eps = 1e-8, Real weight_decay = 0);

  void step() override;

  Real learning_rate() const { return lr_; }
  void set_learning_rate(Real lr) { lr_ = lr; }
  int steps() const { return t_; }

 private:
  Real lr_;
  Real beta1_;
  Real beta2_;
  Real eps_;
  Real weight_decay_;
  int t_ = 0;
  std::vector<Mat> m_;
  std::vector<Mat> v_;
};

}  // namespace eml
