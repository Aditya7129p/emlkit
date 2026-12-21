#include "eml/tensor/nn.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "eml/core/rng.hpp"

namespace eml {

void Module::zero_grad() {
  for (auto& parameter : parameters()) parameter.zero_grad();
}

// --- Linear ------------------------------------------------------------------

Linear::Linear(Index in_features, Index out_features, bool bias, Init init, std::uint64_t seed)
    : in_(in_features), out_(out_features), use_bias_(bias) {
  Rng rng(seed);
  init_params(rng, init);
}

Linear::Linear(Index in_features, Index out_features, Rng& rng, bool bias, Init init)
    : in_(in_features), out_(out_features), use_bias_(bias) {
  init_params(rng, init);
}

void Linear::init_params(Rng& rng, Init init) {
  if (in_ <= 0 || out_ <= 0) throw ValueError("Linear: in_features and out_features must be positive");
  const Real fan_in = static_cast<Real>(in_);
  const Real fan_sum = static_cast<Real>(in_ + out_);
  const Real stddev = init == Init::He ? std::sqrt(2 / fan_in) : std::sqrt(2 / fan_sum);
  Mat w(in_, out_);
  for (auto& v : w.storage()) v = stddev * static_cast<Real>(rng.normal());
  weight_ = Tensor(std::move(w), true);
  if (use_bias_) bias_ = Tensor(Mat(1, out_, Real(0)), true);
}

Tensor Linear::forward(const Tensor& x) {
  if (x.cols() != in_)
    throw ShapeError("Linear: expected " + std::to_string(in_) + " input features, got " +
                     std::to_string(x.cols()));
  Tensor out = matmul(x, weight_);
  if (use_bias_) out = out + bias_;
  return out;
}

std::vector<Tensor> Linear::parameters() {
  std::vector<Tensor> params{weight_};
  if (use_bias_) params.push_back(bias_);
  return params;
}

// --- Sequential --------------------------------------------------------------

Sequential& Sequential::add(std::unique_ptr<Module> layer) {
  if (!layer) throw ValueError("Sequential::add: null layer");
  layers_.push_back(std::move(layer));
  return *this;
}

Tensor Sequential::forward(const Tensor& x) {
  Tensor out = x;
  for (auto& layer : layers_) out = layer->forward(out);
  return out;
}

std::vector<Tensor> Sequential::parameters() {
  std::vector<Tensor> params;
  for (auto& layer : layers_) {
    auto layer_params = layer->parameters();
    params.insert(params.end(), layer_params.begin(), layer_params.end());
  }
  return params;
}

void Sequential::train() {
  Module::train();
  for (auto& layer : layers_) layer->train();
}

void Sequential::eval() {
  Module::eval();
  for (auto& layer : layers_) layer->eval();
}

// --- Optimizer ---------------------------------------------------------------

Optimizer::Optimizer(std::vector<Tensor> params) : params_(std::move(params)) {}

void Optimizer::zero_grad() {
  for (auto& parameter : params_) parameter.zero_grad();
}

// --- SGD ---------------------------------------------------------------------

SGD::SGD(std::vector<Tensor> params, Real lr, Real momentum, Real weight_decay)
    : Optimizer(std::move(params)), lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {
  if (lr <= 0) throw ValueError("SGD: learning rate must be positive");
  if (momentum < 0 || momentum >= 1) throw ValueError("SGD: momentum must be in [0, 1)");
  if (weight_decay < 0) throw ValueError("SGD: weight_decay must be non-negative");
}

void SGD::step() {
  velocity_.resize(params_.size());
  for (Size i = 0; i < params_.size(); ++i) {
    Tensor& parameter = params_[i];
    if (!parameter.has_grad()) continue;
    Mat& value = parameter.mutable_value();
    const Mat& grad = parameter.grad();
    if (value.rows() != grad.rows() || value.cols() != grad.cols())
      throw ShapeError("SGD: gradient shape does not match parameter");
    if (momentum_ > 0 && (velocity_[i].rows() != value.rows() || velocity_[i].cols() != value.cols()))
      velocity_[i] = Mat(value.rows(), value.cols(), Real(0));
    for (Index k = 0; k < value.size(); ++k) {
      Real g = grad[k] + weight_decay_ * value[k];
      if (momentum_ > 0) {
        velocity_[i][k] = momentum_ * velocity_[i][k] + g;
        g = velocity_[i][k];
      }
      value[k] -= lr_ * g;
    }
  }
}

// --- Adam --------------------------------------------------------------------

Adam::Adam(std::vector<Tensor> params, Real lr, Real beta1, Real beta2, Real eps,
           Real weight_decay)
    : Optimizer(std::move(params)),
      lr_(lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay) {
  if (lr <= 0) throw ValueError("Adam: learning rate must be positive");
  if (beta1 < 0 || beta1 >= 1) throw ValueError("Adam: beta1 must be in [0, 1)");
  if (beta2 < 0 || beta2 >= 1) throw ValueError("Adam: beta2 must be in [0, 1)");
  if (eps <= 0) throw ValueError("Adam: eps must be positive");
  if (weight_decay < 0) throw ValueError("Adam: weight_decay must be non-negative");
}

void Adam::step() {
  ++t_;
  m_.resize(params_.size());
  v_.resize(params_.size());
  const Real bias1 = 1 - std::pow(beta1_, static_cast<Real>(t_));
  const Real bias2 = 1 - std::pow(beta2_, static_cast<Real>(t_));
  for (Size i = 0; i < params_.size(); ++i) {
    Tensor& parameter = params_[i];
    if (!parameter.has_grad()) continue;
    Mat& value = parameter.mutable_value();
    const Mat& grad = parameter.grad();
    if (value.rows() != grad.rows() || value.cols() != grad.cols())
      throw ShapeError("Adam: gradient shape does not match parameter");
    if (m_[i].rows() != value.rows() || m_[i].cols() != value.cols()) {
      m_[i] = Mat(value.rows(), value.cols(), Real(0));
      v_[i] = Mat(value.rows(), value.cols(), Real(0));
    }
    for (Index k = 0; k < value.size(); ++k) {
      const Real g = grad[k] + weight_decay_ * value[k];
      m_[i][k] = beta1_ * m_[i][k] + (1 - beta1_) * g;
      v_[i][k] = beta2_ * v_[i][k] + (1 - beta2_) * g * g;
      const Real m_hat = m_[i][k] / bias1;
      const Real v_hat = v_[i][k] / bias2;
      value[k] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
    }
  }
}

}  // namespace eml
