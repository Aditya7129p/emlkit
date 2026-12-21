#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "eml/core/rng.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/tensor/nn.hpp"
#include "eml/tensor/tensor.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

using Builder = std::function<Tensor(const std::vector<Tensor>&)>;

/// Reduces an op output to a scalar: scalar outputs are used directly, other
/// outputs are weighted by `weights` and summed (so every element's gradient
/// path is exercised).
double loss_value(const Tensor& out, const Mat& weights) {
  if (out.rows() == 1 && out.cols() == 1) return out.value()(0, 0);
  return sum(out * Tensor::constant(weights)).value()(0, 0);
}

/// Compares analytic gradients (via backward) against central finite
/// differences for every element of every input.
void check_gradients(const std::string& name, const Builder& build,
                     const std::vector<Mat>& input_values, double eps = 1e-6,
                     double tol = 1e-5) {
  std::vector<Tensor> leaves;
  leaves.reserve(input_values.size());
  for (const auto& m : input_values) leaves.emplace_back(m, true);

  Tensor out = build(leaves);
  Mat weights(out.rows(), out.cols());
  Rng rng(1234);
  for (auto& v : weights.storage()) v = rng.uniform(-1, 1);

  Tensor loss = (out.rows() == 1 && out.cols() == 1) ? out
                                                    : sum(out * Tensor::constant(weights));
  loss.backward();

  for (Size t = 0; t < input_values.size(); ++t) {
    for (Index i = 0; i < input_values[t].rows(); ++i) {
      for (Index j = 0; j < input_values[t].cols(); ++j) {
        std::vector<Mat> plus = input_values;
        std::vector<Mat> minus = input_values;
        plus[t](i, j) += eps;
        minus[t](i, j) -= eps;
        std::vector<Tensor> plus_leaves;
        std::vector<Tensor> minus_leaves;
        for (const auto& m : plus) plus_leaves.emplace_back(m, true);
        for (const auto& m : minus) minus_leaves.emplace_back(m, true);

        const double lp = loss_value(build(plus_leaves), weights);
        const double lm = loss_value(build(minus_leaves), weights);
        const double numeric = (lp - lm) / (2 * eps);
        const double analytic = leaves[t].grad()(i, j);
        const double scale = std::max(1.0, std::max(std::abs(numeric), std::abs(analytic)));
        if (std::abs(numeric - analytic) > tol * scale) {
          throw ::emltest::Failure(
              name + ": gradient mismatch at input " + std::to_string(t) + " (" +
              std::to_string(i) + "," + std::to_string(j) + "): numeric " +
              std::to_string(numeric) + " vs analytic " + std::to_string(analytic));
        }
      }
    }
  }
}

/// Finite-difference check of every module parameter for a scalar loss.
void check_parameter_gradients(Module& module, const Tensor& x, const Tensor& target,
                               double eps = 1e-6, double tol = 1e-4) {
  auto params = module.parameters();
  module.zero_grad();
  Tensor loss = mse_loss(module.forward(x), target);
  loss.backward();
  for (auto& p : params) {
    for (Index i = 0; i < p.value().rows(); ++i) {
      for (Index j = 0; j < p.value().cols(); ++j) {
        const Real original = p.value()(i, j);
        p.mutable_value()(i, j) = original + eps;
        const double plus = mse_loss(module.forward(x), target).value()(0, 0);
        p.mutable_value()(i, j) = original - eps;
        const double minus = mse_loss(module.forward(x), target).value()(0, 0);
        p.mutable_value()(i, j) = original;
        const double numeric = (plus - minus) / (2 * eps);
        const double analytic = p.grad()(i, j);
        const double scale = std::max(1.0, std::max(std::abs(numeric), std::abs(analytic)));
        if (std::abs(numeric - analytic) > tol * scale) {
          throw ::emltest::Failure("mlp parameter gradient mismatch at (" + std::to_string(i) +
                                   "," + std::to_string(j) + "): numeric " +
                                   std::to_string(numeric) + " vs analytic " +
                                   std::to_string(analytic));
        }
      }
    }
  }
}

}  // namespace

EML_TEST(tensor_factories_and_accessors) {
  Tensor zeros = Tensor::zeros(2, 3, true);
  EML_CHECK(zeros.rows() == 2 && zeros.cols() == 3);
  EML_CHECK(zeros.requires_grad());
  EML_CHECK(zeros.device() == Device::cpu());
  for (const auto& v : zeros.value().storage()) EML_CHECK(v == 0);

  Tensor ones = Tensor::ones(3, 1);
  EML_CHECK(!ones.requires_grad());
  for (const auto& v : ones.value().storage()) EML_CHECK(v == 1);

  Rng rng(7);
  Tensor random = Tensor::random(4, 5, rng, 0.25);
  EML_CHECK(random.rows() == 4 && random.cols() == 5);
  for (const auto& v : random.value().storage()) EML_CHECK(std::abs(v) <= 0.25);

  Tensor vec = Tensor::from_vector(Vec{1.5, -2.0, 0.0}, true);
  EML_CHECK(vec.rows() == 3 && vec.cols() == 1);
  EML_CHECK_NEAR(vec.value()(0, 0), 1.5, 1e-12);
  EML_CHECK_NEAR(vec.value()(1, 0), -2.0, 1e-12);

  Tensor detached = vec.detach();
  EML_CHECK(!detached.requires_grad());
  EML_CHECK(detached.value() == vec.value());

  Tensor constant = Tensor::constant(Mat{{1, 2}, {3, 4}});
  EML_CHECK(!constant.requires_grad());
  EML_CHECK(constant.op().empty());
}

EML_TEST(tensor_elementwise_gradients) {
  const Mat a{{1.1, -0.7, 0.4}, {2.0, 0.3, -1.2}};
  const Mat b{{0.5, 1.3, -2.1}, {0.9, -0.4, 1.7}};
  check_gradients("add", [](const std::vector<Tensor>& x) { return x[0] + x[1]; }, {a, b});
  check_gradients("sub", [](const std::vector<Tensor>& x) { return x[0] - x[1]; }, {a, b});
  check_gradients("mul", [](const std::vector<Tensor>& x) { return x[0] * x[1]; }, {a, b});
  check_gradients("div", [](const std::vector<Tensor>& x) { return x[0] / x[1]; }, {a, b});
  check_gradients("add_scalar", [](const std::vector<Tensor>& x) { return x[0] + 0.37; }, {a});
  check_gradients("radd_scalar", [](const std::vector<Tensor>& x) { return Real(0.37) + x[0]; }, {a});
  check_gradients("sub_scalar", [](const std::vector<Tensor>& x) { return x[0] - 0.37; }, {a});
  check_gradients("rsub_scalar", [](const std::vector<Tensor>& x) { return Real(0.37) - x[0]; }, {a});
  check_gradients("mul_scalar", [](const std::vector<Tensor>& x) { return x[0] * -1.3; }, {a});
  check_gradients("rmul_scalar", [](const std::vector<Tensor>& x) { return Real(-1.3) * x[0]; }, {a});
  check_gradients("div_scalar", [](const std::vector<Tensor>& x) { return x[0] / 1.7; }, {a});
  check_gradients("rdiv_scalar", [](const std::vector<Tensor>& x) { return Real(1.7) / x[0]; }, {a});
  check_gradients("neg", [](const std::vector<Tensor>& x) { return -x[0]; }, {a});
}

EML_TEST(tensor_broadcast_add_gradient) {
  const Mat row_bias{{0.1, -0.2, 0.3}};
  const Mat data{{1.0, 2.0, 3.0}, {-1.0, 0.5, 2.5}, {0.3, -0.7, 1.1}};
  check_gradients("broadcast_add",
                  [](const std::vector<Tensor>& x) { return x[0] + x[1]; },
                  {row_bias, data});
}

EML_TEST(tensor_matmul_transpose_gradients) {
  const Mat a{{1.1, -0.7}, {2.0, 0.3}, {-1.2, 0.5}};
  const Mat b{{0.5, 1.3, -2.1, 0.2}, {0.9, -0.4, 1.7, -1.0}};
  check_gradients("matmul", [](const std::vector<Tensor>& x) { return matmul(x[0], x[1]); },
                  {a, b});
  check_gradients("transpose", [](const std::vector<Tensor>& x) { return transpose(x[0]); },
                  {a});
}

EML_TEST(tensor_activation_gradients) {
  const Mat a{{1.1, -0.7, 0.4}, {2.0, 0.3, -1.2}};
  const Mat positive{{1.1, 0.7, 0.4}, {2.0, 0.3, 1.2}};
  check_gradients("relu", [](const std::vector<Tensor>& x) { return relu(x[0]); }, {a});
  check_gradients("sigmoid", [](const std::vector<Tensor>& x) { return sigmoid(x[0]); }, {a});
  check_gradients("tanh", [](const std::vector<Tensor>& x) { return tanh(x[0]); }, {a});
  check_gradients("exp", [](const std::vector<Tensor>& x) { return exp(x[0]); }, {a});
  check_gradients("log", [](const std::vector<Tensor>& x) { return log(x[0]); }, {positive});
  check_gradients("pow", [](const std::vector<Tensor>& x) { return pow(x[0], 2.5); },
                  {positive});
}

EML_TEST(tensor_reduction_gradients) {
  const Mat a{{1.1, -0.7, 0.4}, {2.0, 0.3, -1.2}};
  check_gradients("sum", [](const std::vector<Tensor>& x) { return sum(x[0]); }, {a});
  check_gradients("mean", [](const std::vector<Tensor>& x) { return mean(x[0]); }, {a});
}

EML_TEST(tensor_softmax_gradients) {
  const Mat a{{1.1, -0.7, 0.4}, {2.0, 0.3, -1.2}, {0.0, 0.5, -0.2}};
  check_gradients("softmax_rows", [](const std::vector<Tensor>& x) { return softmax_rows(x[0]); },
                  {a});
  check_gradients("log_softmax_rows",
                  [](const std::vector<Tensor>& x) { return log_softmax_rows(x[0]); }, {a});
  Tensor s = softmax_rows(Tensor::constant(a));
  for (Index i = 0; i < s.rows(); ++i) {
    Real total = 0;
    for (Index j = 0; j < s.cols(); ++j) total += s.value()(i, j);
    EML_CHECK_NEAR(total, 1.0, 1e-12);
  }
}

EML_TEST(tensor_loss_gradients) {
  const Mat prediction{{0.5, -1.0, 2.0}, {1.5, 0.2, -0.3}};
  const Mat target{{0.0, 0.5, 1.0}, {-1.0, 0.25, 0.75}};
  check_gradients("mse_loss",
                  [](const std::vector<Tensor>& x) { return mse_loss(x[0], x[1]); },
                  {prediction, target});
  const Mat logits{{0.5, -1.0, 2.0}, {1.5, 0.2, -0.3}, {-0.4, 0.8, 0.1}};
  const Labels labels{2, 0, 1};
  check_gradients("cross_entropy",
                  [labels](const std::vector<Tensor>& x) { return cross_entropy(x[0], labels); },
                  {logits});
}

EML_TEST(tensor_slice_gradients) {
  const Mat a{{1.1, -0.7, 0.4, 2.0}, {2.0, 0.3, -1.2, 0.5}, {0.1, 0.9, -0.4, 1.3}};
  check_gradients("slice",
                  [](const std::vector<Tensor>& x) { return slice(x[0], 1, 1, 2, 2); }, {a});
  check_gradients("row", [](const std::vector<Tensor>& x) { return row(x[0], 2); }, {a});
}

EML_TEST(tensor_softmax_cross_entropy_gradient) {
  Tensor logits(Mat{{0.5, -1.0, 2.0}, {1.5, 0.2, -0.3}, {-0.4, 0.8, 0.1}}, true);
  const Labels labels{2, 0, 1};
  Tensor loss = cross_entropy(logits, labels);
  loss.backward();
  const Mat& analytic = logits.grad();
  const double eps = 1e-6;
  for (Index i = 0; i < logits.rows(); ++i) {
    Real row_sum = 0;
    for (Index j = 0; j < logits.cols(); ++j) {
      Mat plus = logits.value();
      Mat minus = logits.value();
      plus(i, j) += eps;
      minus(i, j) -= eps;
      const double lp = cross_entropy(Tensor::constant(plus), labels).value()(0, 0);
      const double lm = cross_entropy(Tensor::constant(minus), labels).value()(0, 0);
      EML_CHECK_NEAR(analytic(i, j), (lp - lm) / (2 * eps), 1e-7);
      row_sum += analytic(i, j);
    }
    // dL/dlogits rows sum to zero because softmax rows sum to one.
    EML_CHECK_NEAR(row_sum, 0.0, 1e-12);
  }
}

EML_TEST(tensor_shape_errors) {
  Tensor a(Mat{{1, 2}, {3, 4}});
  Tensor b(Mat(1, 3, Real(0)));
  EML_CHECK_THROWS(a + b, ShapeError);
  EML_CHECK_THROWS(a - b, ShapeError);
  EML_CHECK_THROWS(a * b, ShapeError);
  EML_CHECK_THROWS(matmul(a, b), ShapeError);
  EML_CHECK_THROWS(mse_loss(a, b), ShapeError);
  EML_CHECK_THROWS(cross_entropy(Tensor(Mat(2, 3, Real(0))), Labels{0}), ShapeError);
  EML_CHECK_THROWS(cross_entropy(Tensor(Mat(1, 2, Real(0))), Labels{5}), ValueError);
  EML_CHECK_THROWS(log(Tensor(Mat{{1.0, -1.0}})), ValueError);
  EML_CHECK_THROWS(a / Tensor(Mat{{0.0, 1.0}, {1.0, 1.0}}), ValueError);
}

EML_TEST(tensor_backward_accumulates) {
  Tensor x(Mat{{1, 2}, {3, 4}}, true);
  Tensor y = sum(x * x);
  y.backward();
  const Mat first = x.grad();
  EML_CHECK(first.rows() == 2 && first.cols() == 2);
  for (Index k = 0; k < first.size(); ++k) EML_CHECK_NEAR(first[k], 2 * x.value()[k], 1e-12);

  // A second backward accumulates instead of overwriting (documented semantics).
  y.backward();
  for (Index k = 0; k < first.size(); ++k) EML_CHECK_NEAR(x.grad()[k], 2 * first[k], 1e-12);
  // ... and never touches the stored values.
  EML_CHECK(x.value() == Mat({{1, 2}, {3, 4}}));

  x.zero_grad();
  EML_CHECK(!x.has_grad());
  Tensor z = sum(x * x);
  z.backward();
  for (Index k = 0; k < first.size(); ++k) EML_CHECK_NEAR(x.grad()[k], first[k], 1e-12);
}

EML_TEST(tensor_backward_without_grad_is_noop) {
  Tensor x(Mat{{1, 2}, {3, 4}});
  Tensor y = sum(x * x);
  y.backward();
  EML_CHECK(!x.has_grad());
}

EML_TEST(tensor_device_extension) {
  Tensor gpu(Mat(1, 1, Real(1)), false, Device::gpu());
  EML_CHECK(gpu.device().is_gpu());
  EML_CHECK_THROWS(gpu + Tensor::ones(1, 1), NotSupportedError);
  EML_CHECK_THROWS(relu(gpu), NotSupportedError);
  EML_CHECK_THROWS(matmul(gpu, gpu), NotSupportedError);
}

EML_TEST(tensor_module_api) {
  Sequential model;
  Linear& fc1 = model.add<Linear>(3, 4, true, Init::He, 11);
  model.add<ReLU>();
  Linear& fc2 = model.add<Linear>(4, 2, true, Init::Xavier, 12);
  EML_CHECK(model.size() == 3);

  auto params = model.parameters();
  EML_CHECK(params.size() == 4);  // two weights + two biases
  EML_CHECK(fc1.weight().rows() == 3 && fc1.weight().cols() == 4);
  EML_CHECK(fc1.bias().rows() == 1 && fc1.bias().cols() == 4);
  EML_CHECK(fc2.weight().rows() == 4 && fc2.weight().cols() == 2);
  for (auto& p : params) EML_CHECK(p.requires_grad());

  Tensor x(Mat(5, 3, Real(0.5)));
  Tensor y = model.forward(x);
  EML_CHECK(y.rows() == 5 && y.cols() == 2);

  model.eval();
  EML_CHECK(!model.training());
  EML_CHECK(!fc1.training());
  model.train();
  EML_CHECK(model.training());
  EML_CHECK(fc1.training());

  Linear no_bias(2, 3, false);
  EML_CHECK(no_bias.parameters().size() == 1);
  EML_CHECK(!no_bias.has_bias());

  // zero_grad clears every parameter gradient.
  model.zero_grad();
  for (auto& p : model.parameters()) EML_CHECK(!p.has_grad());
}

EML_TEST(tensor_mlp_parameter_gradients) {
  Sequential mlp;
  mlp.add<Linear>(2, 4, true, Init::Xavier, 5);
  mlp.add<Tanh>();
  mlp.add<Linear>(4, 1, true, Init::Xavier, 6);
  Tensor x(Mat{{0.3, -1.2}, {2.0, 0.5}, {-0.7, 1.1}});
  Tensor y(Mat{{1.0}, {-0.5}, {0.25}});
  check_parameter_gradients(mlp, x, y);
}

EML_TEST(tensor_xor_learns) {
  Mat X(4, 2);
  Mat Y(4, 1);
  const Real inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const Real targets[4] = {0, 1, 1, 0};
  for (int i = 0; i < 4; ++i) {
    X(i, 0) = inputs[i][0];
    X(i, 1) = inputs[i][1];
    Y(i, 0) = targets[i];
  }
  Tensor x = Tensor::constant(X);
  Tensor y = Tensor::constant(Y);

  Sequential model;
  model.add<Linear>(2, 8, true, Init::Xavier, 7);
  model.add<Tanh>();
  model.add<Linear>(8, 1, true, Init::Xavier, 8);
  model.add<Sigmoid>();

  MSELoss loss;
  SGD optimizer(model.parameters(), 0.5);
  Real final_loss = 0;
  for (int iter = 0; iter < 2000; ++iter) {
    optimizer.zero_grad();
    Tensor prediction = model.forward(x);
    Tensor l = loss(prediction, y);
    l.backward();
    optimizer.step();
    final_loss = l.value()(0, 0);
  }
  EML_CHECK(final_loss < 0.05);
  Tensor prediction = model.forward(x);
  for (int i = 0; i < 4; ++i) EML_CHECK_NEAR(prediction.value()(i, 0), targets[i], 0.25);
}

EML_TEST(tensor_linear_regression_adam) {
  Rng rng(21);
  const Index n = 200;
  const Index p = 3;
  Mat X(n, p);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) X(i, j) = rng.normal();
  const Vec coef{1.5, -2.0, 0.75};
  Vec y(n);
  for (Index i = 0; i < n; ++i) {
    Real v = 0.5;
    for (Index j = 0; j < p; ++j) v += X(i, j) * coef[static_cast<Size>(j)];
    y[static_cast<Size>(i)] = v + 0.01 * rng.normal();
  }

  Linear model(p, 1, true, Init::Xavier, 3);
  Adam optimizer(model.parameters(), 0.05);
  MSELoss loss;
  Tensor xt = Tensor::constant(X);
  Tensor yt = Tensor::from_vector(y);
  for (int iter = 0; iter < 600; ++iter) {
    optimizer.zero_grad();
    Tensor l = loss(model.forward(xt), yt);
    l.backward();
    optimizer.step();
  }
  Tensor prediction = model.forward(xt);
  Vec predicted(n);
  for (Index i = 0; i < n; ++i) predicted[static_cast<Size>(i)] = prediction.value()(i, 0);
  EML_CHECK(metrics::r2_score(y, predicted) > 0.99);
}

EML_TEST(tensor_optimizer_state) {
  // SGD with momentum: v1 = g, v2 = momentum * v1 + g.
  Tensor p(Mat(1, 1, Real(1)), true);
  p.mutable_grad() = Mat(1, 1, Real(1));
  SGD sgd({p}, 0.1, 0.9);
  sgd.step();
  EML_CHECK_NEAR(p.value()(0, 0), 0.9, 1e-12);
  sgd.step();
  EML_CHECK_NEAR(p.value()(0, 0), 0.9 - 0.1 * 1.9, 1e-12);

  // Momentum in the opposite direction moves the parameter back up.
  Tensor q(Mat(1, 1, Real(1)), true);
  q.mutable_grad() = Mat(1, 1, Real(-2));
  SGD sgd2({q}, 0.1, 0.5);
  sgd2.step();
  EML_CHECK_NEAR(q.value()(0, 0), 1.2, 1e-12);

  // Adam first step: m_hat = g, v_hat = g^2 so the update is lr * g / (|g| + eps).
  Tensor a(Mat(1, 1, Real(1)), true);
  a.mutable_grad() = Mat(1, 1, Real(1));
  Adam adam({a}, 0.1);
  adam.step();
  EML_CHECK_NEAR(a.value()(0, 0), 1 - 0.1 / (1 + 1e-8), 1e-6);
  const Real after_first = a.value()(0, 0);
  a.mutable_grad() = Mat(1, 1, Real(1));
  adam.step();
  // With a constant gradient m_hat = 1 and v_hat = 1 again, so the update is
  // still lr * g / (|g| + eps).
  EML_CHECK_NEAR(a.value()(0, 0), after_first - 0.1 / (1 + 1e-8), 1e-6);
  EML_CHECK(adam.steps() == 2);

  // zero_grad clears the gradients the optimizer consumed.
  adam.zero_grad();
  EML_CHECK(!a.has_grad());

  // Weight decay shrinks the parameter even with a zero gradient.
  Tensor w(Mat(1, 1, Real(2)), true);
  w.mutable_grad() = Mat(1, 1, Real(0));
  SGD decay({w}, 0.1, 0, 0.5);
  decay.step();
  EML_CHECK_NEAR(w.value()(0, 0), 2 - 0.1 * 1.0, 1e-12);
}
