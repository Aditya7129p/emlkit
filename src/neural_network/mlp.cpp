#include "eml/neural_network/mlp.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"

namespace eml {
namespace {

enum class Activation { Relu, Tanh, Logistic };

Activation parse_activation(const std::string& name) {
  if (name == "relu") return Activation::Relu;
  if (name == "tanh") return Activation::Tanh;
  if (name == "logistic") return Activation::Logistic;
  throw ValueError("MLP: unknown activation '" + name + "'");
}

bool parse_solver(const std::string& name) {  // returns true for adam
  if (name == "adam") return true;
  if (name == "sgd") return false;
  throw ValueError("MLP: unknown solver '" + name + "'");
}

void apply_activation(Activation act, Mat& Z) {
  switch (act) {
    case Activation::Relu:
      for (auto& v : Z.storage()) v = v > 0 ? v : Real(0);
      break;
    case Activation::Tanh:
      for (auto& v : Z.storage()) v = std::tanh(v);
      break;
    case Activation::Logistic:
      for (auto& v : Z.storage()) v = 1 / (1 + std::exp(-v));
      break;
  }
}

Real activation_derivative(Activation act, Real z, Real a) {
  switch (act) {
    case Activation::Relu:
      return z > 0 ? 1 : 0;
    case Activation::Tanh:
      return 1 - a * a;
    case Activation::Logistic:
      return a * (1 - a);
  }
  return 0;
}

void softmax_rows(Mat& Z) {
  for (Index i = 0; i < Z.rows(); ++i) {
    Real mx = -std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < Z.cols(); ++j) mx = std::max(mx, Z(i, j));
    Real sum = 0;
    for (Index j = 0; j < Z.cols(); ++j) {
      Z(i, j) = std::exp(Z(i, j) - mx);
      sum += Z(i, j);
    }
    for (Index j = 0; j < Z.cols(); ++j) Z(i, j) /= sum;
  }
}

std::string trim(const std::string& text) {
  std::string out = text;
  while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
  while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
  return out;
}

std::vector<int> parse_hidden_sizes(const std::string& text) {
  std::vector<int> sizes;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const std::string token = trim(item);
    Size pos = 0;
    int value = 0;
    bool ok = true;
    try {
      value = std::stoi(token, &pos);
    } catch (const std::exception&) {
      ok = false;
    }
    if (!ok || token.empty() || pos != token.size() || value <= 0)
      throw ValueError("MLP: invalid hidden_layer_sizes '" + text + "'");
    sizes.push_back(value);
  }
  if (sizes.empty()) throw ValueError("MLP: invalid hidden_layer_sizes '" + text + "'");
  return sizes;
}

struct TrainOptions {
  Activation activation = Activation::Relu;
  bool adam = true;
  Real alpha = 1e-4;
  int batch_size = 200;
  Real learning_rate = 0.001;
  int max_iter = 200;
  Real tol = 1e-4;
  bool shuffle = true;
  bool classification = false;
};

/// Trains a fully connected network in place. `Y` is one-hot for
/// classification and a single column of targets for regression.
void train_mlp(std::vector<Mat>& weights, std::vector<Vec>& biases, const std::vector<int>& sizes,
               const TrainOptions& opt, const Mat& X, const Mat& Y, Rng& rng, Vec& loss_curve,
               int& n_iter) {
  const int n_layers = static_cast<int>(sizes.size()) - 1;
  weights.assign(static_cast<Size>(n_layers), Mat());
  biases.assign(static_cast<Size>(n_layers), Vec());
  for (int l = 0; l < n_layers; ++l) {
    const int fan_in = sizes[static_cast<Size>(l)];
    const int fan_out = sizes[static_cast<Size>(l + 1)];
    weights[static_cast<Size>(l)] = Mat(fan_out, fan_in);
    biases[static_cast<Size>(l)].assign(static_cast<Size>(fan_out), 0);
    Real stddev;
    if (opt.activation == Activation::Relu && l + 1 < n_layers)
      stddev = std::sqrt(2.0 / fan_in);  // He init for ReLU hidden layers
    else
      stddev = std::sqrt(2.0 / (fan_in + fan_out));  // Xavier otherwise
    for (auto& v : weights[static_cast<Size>(l)].storage()) v = stddev * rng.normal();
  }

  std::vector<Mat> m_w(static_cast<Size>(n_layers)), v_w(static_cast<Size>(n_layers));
  std::vector<Vec> m_b(static_cast<Size>(n_layers)), v_b(static_cast<Size>(n_layers));
  if (opt.adam) {
    for (int l = 0; l < n_layers; ++l) {
      m_w[static_cast<Size>(l)] = Mat(weights[static_cast<Size>(l)].rows(), weights[static_cast<Size>(l)].cols(), Real(0));
      v_w[static_cast<Size>(l)] = Mat(weights[static_cast<Size>(l)].rows(), weights[static_cast<Size>(l)].cols(), Real(0));
      m_b[static_cast<Size>(l)].assign(biases[static_cast<Size>(l)].size(), 0);
      v_b[static_cast<Size>(l)].assign(biases[static_cast<Size>(l)].size(), 0);
    }
  }

  const Index n = X.rows();
  const Index p = X.cols();
  const Index n_out = sizes.back();
  const int bs = std::max<int>(1, std::min<int>(opt.batch_size, static_cast<int>(n)));
  constexpr Real beta1 = 0.9;
  constexpr Real beta2 = 0.999;
  constexpr Real adam_eps = 1e-8;

  int step = 0;
  Real best = std::numeric_limits<Real>::infinity();
  int bad_epochs = 0;
  loss_curve.clear();
  n_iter = 0;

  for (int epoch = 0; epoch < opt.max_iter; ++epoch) {
    std::vector<int> order = rng.permutation(static_cast<int>(n));
    if (!opt.shuffle) std::iota(order.begin(), order.end(), 0);
    Real epoch_loss = 0;

    for (Index start = 0; start < n; start += bs) {
      const Index B = std::min<Index>(bs, n - start);
      Mat Xb(B, p), Yb(B, n_out);
      for (Index t = 0; t < B; ++t) {
        const int src = order[static_cast<Size>(start + t)];
        std::copy(X.row(src).begin(), X.row(src).end(), Xb.row(t).begin());
        std::copy(Y.row(src).begin(), Y.row(src).end(), Yb.row(t).begin());
      }

      // --- forward ---
      std::vector<Mat> A;
      std::vector<Mat> Zs;
      A.push_back(std::move(Xb));
      for (int l = 0; l < n_layers; ++l) {
        Mat Z(B, sizes[static_cast<Size>(l + 1)]);
        linalg::gemm(false, true, 1, A.back(), weights[static_cast<Size>(l)], 0, Z);
        for (Index t = 0; t < B; ++t)
          for (Index o = 0; o < Z.cols(); ++o) Z(t, o) += biases[static_cast<Size>(l)][static_cast<Size>(o)];
        if (l + 1 == n_layers) {
          if (opt.classification) softmax_rows(Z);
          A.push_back(std::move(Z));
        } else {
          Mat H = Z;
          apply_activation(opt.activation, H);
          Zs.push_back(std::move(Z));
          A.push_back(std::move(H));
        }
      }

      // --- loss and output gradient ---
      const Mat& out = A.back();
      Real batch_loss = 0;
      Mat delta(B, n_out);
      if (opt.classification) {
        for (Index t = 0; t < B; ++t)
          for (Index o = 0; o < n_out; ++o) {
            batch_loss -= Yb(t, o) * std::log(std::max(out(t, o), Real(1e-12)));
            delta(t, o) = (out(t, o) - Yb(t, o)) / static_cast<Real>(B);
          }
        epoch_loss += batch_loss / static_cast<Real>(n);
      } else {
        for (Index t = 0; t < B; ++t)
          for (Index o = 0; o < n_out; ++o) {
            const Real diff = out(t, o) - Yb(t, o);
            batch_loss += 0.5 * diff * diff;
            delta(t, o) = diff / static_cast<Real>(B);
          }
        epoch_loss += batch_loss / static_cast<Real>(n);
      }

      // --- backward ---
      ++step;
      const Real bc1 = 1 - std::pow(beta1, step);
      const Real bc2 = 1 - std::pow(beta2, step);
      auto update = [&](Mat& W, Mat& m, Mat& v, const Mat& g) {
        if (opt.adam) {
          for (Size k = 0; k < W.storage().size(); ++k) {
            m.storage()[k] = beta1 * m.storage()[k] + (1 - beta1) * g.storage()[k];
            v.storage()[k] = beta2 * v.storage()[k] + (1 - beta2) * g.storage()[k] * g.storage()[k];
            W.storage()[k] -= opt.learning_rate * (m.storage()[k] / bc1) /
                              (std::sqrt(v.storage()[k] / bc2) + adam_eps);
          }
        } else {
          for (Size k = 0; k < W.storage().size(); ++k) W.storage()[k] -= opt.learning_rate * g.storage()[k];
        }
      };
      auto update_vec = [&](Vec& b, Vec& m, Vec& v, const Vec& g) {
        if (opt.adam) {
          for (Size k = 0; k < b.size(); ++k) {
            m[k] = beta1 * m[k] + (1 - beta1) * g[k];
            v[k] = beta2 * v[k] + (1 - beta2) * g[k] * g[k];
            b[k] -= opt.learning_rate * (m[k] / bc1) / (std::sqrt(v[k] / bc2) + adam_eps);
          }
        } else {
          for (Size k = 0; k < b.size(); ++k) b[k] -= opt.learning_rate * g[k];
        }
      };

      for (int l = n_layers - 1; l >= 0; --l) {
        Mat dW(sizes[static_cast<Size>(l + 1)], sizes[static_cast<Size>(l)]);
        linalg::gemm(true, false, 1, delta, A[static_cast<Size>(l)], 0, dW);
        if (opt.alpha != 0)
          for (Index o = 0; o < dW.rows(); ++o)
            for (Index j = 0; j < dW.cols(); ++j)
              dW(o, j) += opt.alpha * weights[static_cast<Size>(l)](o, j);
        Vec db(static_cast<Size>(sizes[static_cast<Size>(l + 1)]), 0);
        for (Size o = 0; o < db.size(); ++o) {
          Real s = 0;
          for (Index t = 0; t < B; ++t) s += delta(t, static_cast<Index>(o));
          db[o] = s;
        }
        if (l > 0) {
          Mat delta_prev(B, sizes[static_cast<Size>(l)]);
          linalg::gemm(false, false, 1, delta, weights[static_cast<Size>(l)], 0, delta_prev);
          const Mat& Z = Zs[static_cast<Size>(l - 1)];
          const Mat& H = A[static_cast<Size>(l)];
          for (Index t = 0; t < B; ++t)
            for (Index j = 0; j < delta_prev.cols(); ++j)
              delta_prev(t, j) *= activation_derivative(opt.activation, Z(t, j), H(t, j));
          delta = std::move(delta_prev);
        }
        update(weights[static_cast<Size>(l)], m_w[static_cast<Size>(l)], v_w[static_cast<Size>(l)], dW);
        update_vec(biases[static_cast<Size>(l)], m_b[static_cast<Size>(l)], v_b[static_cast<Size>(l)], db);
      }
    }

    // L2 penalty (once per epoch).
    if (opt.alpha != 0) {
      Real reg = 0;
      for (const auto& W : weights)
        for (Real v : W.storage()) reg += v * v;
      epoch_loss += 0.5 * opt.alpha * reg;
    }

    loss_curve.push_back(epoch_loss);
    n_iter = epoch + 1;
    const bool improved =
        !std::isfinite(best) || epoch_loss < best - opt.tol * std::max<Real>(1, std::abs(best));
    if (improved) {
      best = epoch_loss;
      bad_epochs = 0;
    } else if (++bad_epochs >= 10) {
      break;
    }
  }
}

Mat mlp_forward(const std::vector<Mat>& weights, const std::vector<Vec>& biases, Activation act,
                const Mat& X, bool classification) {
  Mat A = X;
  for (Size l = 0; l < weights.size(); ++l) {
    Mat Z(A.rows(), weights[l].rows());
    linalg::gemm(false, true, 1, A, weights[l], 0, Z);
    for (Index t = 0; t < Z.rows(); ++t)
      for (Index o = 0; o < Z.cols(); ++o) Z(t, o) += biases[l][static_cast<Size>(o)];
    if (l + 1 == weights.size()) {
      if (classification) softmax_rows(Z);
    } else {
      apply_activation(act, Z);
    }
    A = std::move(Z);
  }
  return A;
}

void check_classifier_params(const char* who, Real alpha, int batch_size, Real lr, int max_iter, Real tol) {
  if (alpha < 0) throw ValueError(std::string(who) + ": alpha must be >= 0");
  if (batch_size <= 0) throw ValueError(std::string(who) + ": batch_size must be > 0");
  if (lr <= 0) throw ValueError(std::string(who) + ": learning_rate_init must be > 0");
  if (max_iter <= 0) throw ValueError(std::string(who) + ": max_iter must be > 0");
  if (tol < 0) throw ValueError(std::string(who) + ": tol must be >= 0");
}

void set_common_param(const std::string& owner, const std::string& key, const ParamValue& value,
                      std::string& hidden, std::string& activation, std::string& solver, Real& alpha,
                      int& batch_size, Real& lr, int& max_iter, Real& tol, int& random_state,
                      bool& shuffle) {
  if (key == "hidden_layer_sizes") {
    if (std::holds_alternative<std::string>(value)) hidden = as_string(value);
    else hidden = std::to_string(as_int(value));
  } else if (key == "activation") {
    activation = as_string(value);
  } else if (key == "solver") {
    solver = as_string(value);
  } else if (key == "alpha") {
    alpha = as_real(value);
  } else if (key == "batch_size") {
    batch_size = as_int(value);
  } else if (key == "learning_rate_init") {
    lr = as_real(value);
  } else if (key == "max_iter") {
    max_iter = as_int(value);
  } else if (key == "tol") {
    tol = as_real(value);
  } else if (key == "random_state") {
    random_state = as_int(value);
  } else if (key == "shuffle") {
    shuffle = as_bool(value);
  } else {
    throw ValueError(owner + ": unknown parameter '" + key + "'");
  }
}

}  // namespace

// ===========================================================================
// MLPClassifier
// ===========================================================================

void MLPClassifier::fit(const Mat& X, const Labels& y) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("MLPClassifier: X/y length mismatch");
  if (X.rows() == 0) throw ValueError("MLPClassifier: empty training data");
  check_classifier_params("mlp_classifier", alpha_, batch_size_, learning_rate_init_, max_iter_, tol_);
  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("MLPClassifier: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const std::vector<int> hidden = parse_hidden_sizes(hidden_layer_sizes_);
  const Activation act = parse_activation(activation_);
  const bool adam = parse_solver(solver_);

  layer_sizes_.clear();
  layer_sizes_.push_back(X.cols());
  for (int h : hidden) layer_sizes_.push_back(h);
  layer_sizes_.push_back(static_cast<int>(classes_.size()));

  Mat Y(X.rows(), static_cast<Index>(classes_.size()), Real(0));
  for (Index i = 0; i < X.rows(); ++i) Y(i, encoded[static_cast<Size>(i)]) = 1;

  TrainOptions opt;
  opt.activation = act;
  opt.adam = adam;
  opt.alpha = alpha_;
  opt.batch_size = batch_size_;
  opt.learning_rate = learning_rate_init_;
  opt.max_iter = max_iter_;
  opt.tol = tol_;
  opt.shuffle = shuffle_;
  opt.classification = true;

  Rng rng(resolve_seed(random_state_));
  train_mlp(weights_, biases_, layer_sizes_, opt, X, Y, rng, loss_curve_, n_iter_);
  fitted_ = true;
}

Mat MLPClassifier::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("mlp_classifier: not fitted");
  if (X.cols() != layer_sizes_.front()) throw ShapeError("mlp_classifier: feature count mismatch");
  return mlp_forward(weights_, biases_, parse_activation(activation_), X, true);
}

Labels MLPClassifier::predict(const Mat& X) const {
  const Mat proba = predict_proba(X);
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < proba.rows(); ++i) {
    Index best = 0;
    for (Index c = 1; c < proba.cols(); ++c)
      if (proba(i, c) > proba(i, best)) best = c;
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

ParamMap MLPClassifier::get_params() const {
  ParamMap pm;
  pm.set("hidden_layer_sizes", hidden_layer_sizes_);
  pm.set("activation", activation_);
  pm.set("solver", solver_);
  pm.set("alpha", alpha_);
  pm.set("batch_size", batch_size_);
  pm.set("learning_rate_init", learning_rate_init_);
  pm.set("max_iter", max_iter_);
  pm.set("tol", tol_);
  pm.set("random_state", random_state_);
  pm.set("shuffle", shuffle_);
  return pm;
}

void MLPClassifier::set_param(const std::string& key, const ParamValue& value) {
  set_common_param("mlp_classifier", key, value, hidden_layer_sizes_, activation_, solver_, alpha_,
                   batch_size_, learning_rate_init_, max_iter_, tol_, random_state_, shuffle_);
}

void MLPClassifier::save(BinaryWriter& w) const {
  write_all(w, hidden_layer_sizes_, activation_, solver_, alpha_, batch_size_, learning_rate_init_,
            max_iter_, tol_, random_state_, shuffle_, weights_, biases_, layer_sizes_, classes_,
            loss_curve_, n_iter_);
}

void MLPClassifier::load(BinaryReader& r) {
  read_all(r, hidden_layer_sizes_, activation_, solver_, alpha_, batch_size_, learning_rate_init_,
           max_iter_, tol_, random_state_, shuffle_, weights_, biases_, layer_sizes_, classes_,
           loss_curve_, n_iter_);
  fitted_ = true;
}

// ===========================================================================
// MLPRegressor
// ===========================================================================

void MLPRegressor::fit(const Mat& X, const Vec& y) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("MLPRegressor: X/y length mismatch");
  if (X.rows() == 0) throw ValueError("MLPRegressor: empty training data");
  check_classifier_params("mlp_regressor", alpha_, batch_size_, learning_rate_init_, max_iter_, tol_);
  const std::vector<int> hidden = parse_hidden_sizes(hidden_layer_sizes_);
  const Activation act = parse_activation(activation_);
  const bool adam = parse_solver(solver_);

  layer_sizes_.clear();
  layer_sizes_.push_back(X.cols());
  for (int h : hidden) layer_sizes_.push_back(h);
  layer_sizes_.push_back(1);

  Mat Y(X.rows(), 1);
  for (Index i = 0; i < X.rows(); ++i) Y(i, 0) = y[static_cast<Size>(i)];

  TrainOptions opt;
  opt.activation = act;
  opt.adam = adam;
  opt.alpha = alpha_;
  opt.batch_size = batch_size_;
  opt.learning_rate = learning_rate_init_;
  opt.max_iter = max_iter_;
  opt.tol = tol_;
  opt.shuffle = shuffle_;
  opt.classification = false;

  Rng rng(resolve_seed(random_state_));
  train_mlp(weights_, biases_, layer_sizes_, opt, X, Y, rng, loss_curve_, n_iter_);
  fitted_ = true;
}

Vec MLPRegressor::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("mlp_regressor: not fitted");
  if (X.cols() != layer_sizes_.front()) throw ShapeError("mlp_regressor: feature count mismatch");
  const Mat out = mlp_forward(weights_, biases_, parse_activation(activation_), X, false);
  Vec y(static_cast<Size>(out.rows()));
  for (Index i = 0; i < out.rows(); ++i) y[static_cast<Size>(i)] = out(i, 0);
  return y;
}

ParamMap MLPRegressor::get_params() const {
  ParamMap pm;
  pm.set("hidden_layer_sizes", hidden_layer_sizes_);
  pm.set("activation", activation_);
  pm.set("solver", solver_);
  pm.set("alpha", alpha_);
  pm.set("batch_size", batch_size_);
  pm.set("learning_rate_init", learning_rate_init_);
  pm.set("max_iter", max_iter_);
  pm.set("tol", tol_);
  pm.set("random_state", random_state_);
  pm.set("shuffle", shuffle_);
  return pm;
}

void MLPRegressor::set_param(const std::string& key, const ParamValue& value) {
  set_common_param("mlp_regressor", key, value, hidden_layer_sizes_, activation_, solver_, alpha_,
                   batch_size_, learning_rate_init_, max_iter_, tol_, random_state_, shuffle_);
}

void MLPRegressor::save(BinaryWriter& w) const {
  write_all(w, hidden_layer_sizes_, activation_, solver_, alpha_, batch_size_, learning_rate_init_,
            max_iter_, tol_, random_state_, shuffle_, weights_, biases_, layer_sizes_, loss_curve_,
            n_iter_);
}

void MLPRegressor::load(BinaryReader& r) {
  read_all(r, hidden_layer_sizes_, activation_, solver_, alpha_, batch_size_, learning_rate_init_,
           max_iter_, tol_, random_state_, shuffle_, weights_, biases_, layer_sizes_, loss_curve_,
           n_iter_);
  fitted_ = true;
}

}  // namespace eml
