#include "eml/tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "eml/linalg/blas.hpp"

namespace eml {
namespace {

void require_cpu(const Tensor& t) {
  if (t.device().is_gpu())
    throw NotSupportedError("Tensor: GPU devices are not supported yet (use Device::cpu())");
}

std::string shape_string(const Tensor& t) {
  return std::to_string(t.rows()) + "x" + std::to_string(t.cols());
}

void check_same_shape(const Tensor& a, const Tensor& b, const char* op) {
  if (a.rows() != b.rows() || a.cols() != b.cols())
    throw ShapeError(std::string("Tensor ") + op + ": shape mismatch (" + shape_string(a) +
                     " vs " + shape_string(b) + ")");
}

Tensor make_node(Mat value, std::vector<Tensor> inputs,
                 std::function<std::vector<Mat>(const Mat&)> backward, std::string op) {
  auto node = std::make_shared<Tensor::Node>();
  node->value = std::move(value);
  for (const auto& input : inputs) node->requires_grad = node->requires_grad || input.requires_grad();
  if (!inputs.empty()) node->device = inputs.front().device();
  node->inputs = std::move(inputs);
  node->backward = std::move(backward);
  node->op = std::move(op);
  return Tensor(std::move(node));
}

Mat zeros_like(const Mat& m) { return Mat(m.rows(), m.cols(), Real(0)); }

void ensure_shape(Mat& m, const Mat& like) {
  if (m.rows() != like.rows() || m.cols() != like.cols()) m = zeros_like(like);
}

Real stable_sigmoid(Real x) {
  if (x >= 0) {
    const Real e = std::exp(-x);
    return 1 / (1 + e);
  }
  const Real e = std::exp(x);
  return e / (1 + e);
}

/// Elementwise unary op. `df` is the local derivative evaluated at the input.
Tensor unary_op(const Tensor& a, const char* op, const std::function<Real(Real)>& f,
                const std::function<Real(Real)>& df) {
  require_cpu(a);
  Mat out(a.rows(), a.cols());
  for (Index k = 0; k < out.size(); ++k) out[k] = f(a.value()[k]);
  return make_node(std::move(out), {a}, [a, df](const Mat& g) {
    Mat dx(g.rows(), g.cols());
    for (Index k = 0; k < g.size(); ++k) dx[k] = g[k] * df(a.value()[k]);
    return std::vector<Mat>{std::move(dx)};
  }, op);
}

/// Elementwise binary op on equal shapes. `da`/`db` take (upstream, a, b).
Tensor binary_op(const Tensor& a, const Tensor& b, const char* op,
                 const std::function<Real(Real, Real)>& f,
                 const std::function<Real(Real, Real, Real)>& da,
                 const std::function<Real(Real, Real, Real)>& db) {
  require_cpu(a);
  require_cpu(b);
  check_same_shape(a, b, op);
  Mat out(a.rows(), a.cols());
  for (Index k = 0; k < out.size(); ++k) out[k] = f(a.value()[k], b.value()[k]);
  return make_node(std::move(out), {a, b}, [a, b, da, db](const Mat& g) {
    Mat ga(g.rows(), g.cols());
    Mat gb(g.rows(), g.cols());
    for (Index k = 0; k < g.size(); ++k) {
      ga[k] = da(g[k], a.value()[k], b.value()[k]);
      gb[k] = db(g[k], a.value()[k], b.value()[k]);
    }
    return std::vector<Mat>{std::move(ga), std::move(gb)};
  }, op);
}

/// Elementwise op between a tensor and a scalar. `df` is d/dx at (x, scalar).
Tensor scalar_op(const Tensor& a, Real scalar, const char* op,
                 const std::function<Real(Real, Real)>& f,
                 const std::function<Real(Real, Real)>& df) {
  require_cpu(a);
  Mat out(a.rows(), a.cols());
  for (Index k = 0; k < out.size(); ++k) out[k] = f(a.value()[k], scalar);
  return make_node(std::move(out), {a}, [a, scalar, df](const Mat& g) {
    Mat dx(g.rows(), g.cols());
    for (Index k = 0; k < g.size(); ++k) dx[k] = g[k] * df(a.value()[k], scalar);
    return std::vector<Mat>{std::move(dx)};
  }, op);
}

}  // namespace

// --- Tensor ------------------------------------------------------------------

Tensor::Tensor() = default;

Tensor::Tensor(Mat value, bool requires_grad, Device device) {
  node_ = std::make_shared<Node>();
  node_->value = std::move(value);
  node_->requires_grad = requires_grad;
  node_->device = device;
}

Tensor::Tensor(std::shared_ptr<Node> node) : node_(std::move(node)) {}

Tensor Tensor::constant(const Mat& value) { return Tensor(value, false); }

Tensor Tensor::zeros(Index rows, Index cols, bool requires_grad) {
  return Tensor(Mat(rows, cols, Real(0)), requires_grad);
}

Tensor Tensor::ones(Index rows, Index cols, bool requires_grad) {
  return Tensor(Mat(rows, cols, Real(1)), requires_grad);
}

Tensor Tensor::from_vector(const Vec& values, bool requires_grad) {
  Mat m(static_cast<Index>(values.size()), 1);
  for (Size i = 0; i < values.size(); ++i) m[static_cast<Index>(i)] = values[i];
  return Tensor(std::move(m), requires_grad);
}

Tensor Tensor::random(Index rows, Index cols, Rng& rng, Real scale, bool requires_grad) {
  Mat m(rows, cols);
  for (auto& v : m.storage()) v = rng.uniform(-scale, scale);
  return Tensor(std::move(m), requires_grad);
}

const Mat& Tensor::value() const {
  if (!node_) throw ValueError("Tensor: empty tensor");
  return node_->value;
}

Mat& Tensor::mutable_value() {
  if (!node_) throw ValueError("Tensor: empty tensor");
  return node_->value;
}

const Mat& Tensor::grad() const {
  if (!node_) throw ValueError("Tensor: empty tensor");
  return node_->grad;
}

Mat& Tensor::mutable_grad() {
  if (!node_) throw ValueError("Tensor: empty tensor");
  return node_->grad;
}

bool Tensor::has_grad() const { return node_ && !node_->grad.empty(); }

Index Tensor::rows() const { return node_ ? node_->value.rows() : 0; }

Index Tensor::cols() const { return node_ ? node_->value.cols() : 0; }

bool Tensor::requires_grad() const { return node_ && node_->requires_grad; }

const Device& Tensor::device() const {
  static const Device cpu = Device::cpu();
  return node_ ? node_->device : cpu;
}

const std::string& Tensor::op() const {
  static const std::string empty;
  return node_ ? node_->op : empty;
}

const std::vector<Tensor>& Tensor::inputs() const {
  static const std::vector<Tensor> empty;
  return node_ ? node_->inputs : empty;
}

void Tensor::zero_grad() {
  if (node_) node_->grad = Mat();
}

void Tensor::backward() {
  if (!node_ || !node_->requires_grad) return;

  // Reverse topological order over the sub-graph that requires gradients.
  std::vector<Node*> order;
  std::unordered_set<Node*> seen;
  std::function<void(Node*)> visit = [&](Node* n) {
    if (!seen.insert(n).second) return;
    for (const auto& input : n->inputs)
      if (input.node_ && input.node_->requires_grad) visit(input.node_.get());
    order.push_back(n);
  };
  visit(node_.get());

  // Intermediate gradients are recomputed on every pass; only leaves keep
  // accumulating across backward() calls.
  for (Node* n : order)
    if (n->backward) n->grad = Mat();

  ensure_shape(node_->grad, node_->value);
  for (Index k = 0; k < node_->grad.size(); ++k) node_->grad[k] += Real(1);

  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    Node* n = *it;
    if (!n->backward) continue;
    const std::vector<Mat> grads = n->backward(n->grad);
    const Size count = std::min(grads.size(), n->inputs.size());
    for (Size i = 0; i < count; ++i) {
      Node* input = n->inputs[i].node_.get();
      if (!input || !input->requires_grad || grads[i].empty()) continue;
      ensure_shape(input->grad, input->value);
      for (Index k = 0; k < input->grad.size(); ++k) input->grad[k] += grads[i][k];
    }
  }
}

Tensor Tensor::detach() const {
  Tensor out(node_ ? node_->value : Mat(), false);
  return out;
}

// --- elementwise arithmetic --------------------------------------------------

Tensor operator+(const Tensor& a, const Tensor& b) {
  // Broadcast a single-row tensor over the rows of the other operand (this is
  // what lets Linear add its 1 x out bias).
  const bool rows_differ = a.rows() != b.rows();
  if (rows_differ && a.cols() == b.cols() && (a.rows() == 1 || b.rows() == 1)) {
    require_cpu(a);
    require_cpu(b);
    const bool a_broadcasts = a.rows() == 1;
    const Tensor& big = a_broadcasts ? b : a;
    const Tensor& small = a_broadcasts ? a : b;
    Mat out(big.rows(), big.cols());
    for (Index i = 0; i < big.rows(); ++i)
      for (Index j = 0; j < big.cols(); ++j) out(i, j) = big.value()(i, j) + small.value()(0, j);
    return make_node(std::move(out), {a, b}, [a_broadcasts](const Mat& g) {
      Mat dsmall(1, g.cols(), Real(0));
      for (Index i = 0; i < g.rows(); ++i)
        for (Index j = 0; j < g.cols(); ++j) dsmall(0, j) += g(i, j);
      if (a_broadcasts) return std::vector<Mat>{dsmall, g};
      return std::vector<Mat>{g, dsmall};
    }, "add_broadcast");
  }
  return binary_op(a, b, "+",
                   [](Real x, Real y) { return x + y; },
                   [](Real g, Real, Real) { return g; },
                   [](Real g, Real, Real) { return g; });
}

Tensor operator-(const Tensor& a, const Tensor& b) {
  return binary_op(a, b, "-",
                   [](Real x, Real y) { return x - y; },
                   [](Real g, Real, Real) { return g; },
                   [](Real g, Real, Real) { return -g; });
}

Tensor operator*(const Tensor& a, const Tensor& b) {
  return binary_op(a, b, "*",
                   [](Real x, Real y) { return x * y; },
                   [](Real g, Real, Real y) { return g * y; },
                   [](Real g, Real x, Real) { return g * x; });
}

Tensor operator/(const Tensor& a, const Tensor& b) {
  require_cpu(a);
  require_cpu(b);
  check_same_shape(a, b, "/");
  for (const auto& v : b.value().storage())
    if (v == 0) throw ValueError("Tensor /: division by zero");
  return binary_op(a, b, "/",
                   [](Real x, Real y) { return x / y; },
                   [](Real g, Real, Real y) { return g / y; },
                   [](Real g, Real x, Real y) { return -g * x / (y * y); });
}

Tensor operator+(const Tensor& a, Real scalar) {
  return scalar_op(a, scalar, "+",
                   [](Real x, Real s) { return x + s; },
                   [](Real, Real) { return Real(1); });
}

Tensor operator+(Real scalar, const Tensor& a) {
  return scalar_op(a, scalar, "+",
                   [](Real x, Real s) { return s + x; },
                   [](Real, Real) { return Real(1); });
}

Tensor operator-(const Tensor& a, Real scalar) {
  return scalar_op(a, scalar, "-",
                   [](Real x, Real s) { return x - s; },
                   [](Real, Real) { return Real(1); });
}

Tensor operator-(Real scalar, const Tensor& a) {
  return scalar_op(a, scalar, "-",
                   [](Real x, Real s) { return s - x; },
                   [](Real, Real) { return Real(-1); });
}

Tensor operator*(const Tensor& a, Real scalar) {
  return scalar_op(a, scalar, "*",
                   [](Real x, Real s) { return x * s; },
                   [](Real, Real s) { return s; });
}

Tensor operator*(Real scalar, const Tensor& a) {
  return scalar_op(a, scalar, "*",
                   [](Real x, Real s) { return s * x; },
                   [](Real, Real s) { return s; });
}

Tensor operator/(const Tensor& a, Real scalar) {
  if (scalar == 0) throw ValueError("Tensor /: division by zero");
  return scalar_op(a, scalar, "/",
                   [](Real x, Real s) { return x / s; },
                   [](Real, Real s) { return Real(1) / s; });
}

Tensor operator/(Real scalar, const Tensor& a) {
  require_cpu(a);
  for (const auto& v : a.value().storage())
    if (v == 0) throw ValueError("Tensor /: division by zero");
  return scalar_op(a, scalar, "/",
                   [](Real x, Real s) { return s / x; },
                   [](Real x, Real s) { return -s / (x * x); });
}

Tensor operator-(const Tensor& a) {
  return scalar_op(a, Real(-1), "neg",
                   [](Real x, Real) { return -x; },
                   [](Real, Real) { return Real(-1); });
}

// --- matrix / reduction / activation ops -------------------------------------

Tensor matmul(const Tensor& a, const Tensor& b) {
  require_cpu(a);
  require_cpu(b);
  if (a.cols() != b.rows())
    throw ShapeError("matmul: inner dimensions differ (" + shape_string(a) + " x " +
                     shape_string(b) + ")");
  Mat out;
  linalg::gemm(a.value(), b.value(), out);
  return make_node(std::move(out), {a, b}, [a, b](const Mat& g) {
    Mat da(a.rows(), a.cols());
    Mat db(a.cols(), b.cols());
    linalg::gemm(false, true, Real(1), g, b.value(), Real(0), da);
    linalg::gemm(true, false, Real(1), a.value(), g, Real(0), db);
    return std::vector<Mat>{std::move(da), std::move(db)};
  }, "matmul");
}

Tensor transpose(const Tensor& a) {
  require_cpu(a);
  Mat out = a.value().transpose();
  return make_node(std::move(out), {a}, [](const Mat& g) {
    return std::vector<Mat>{g.transpose()};
  }, "transpose");
}

Tensor relu(const Tensor& a) {
  return unary_op(a, "relu",
                  [](Real x) { return x > 0 ? x : Real(0); },
                  [](Real x) { return x > 0 ? Real(1) : Real(0); });
}

Tensor sigmoid(const Tensor& a) {
  return unary_op(a, "sigmoid", stable_sigmoid,
                  [](Real x) {
                    const Real s = stable_sigmoid(x);
                    return s * (1 - s);
                  });
}

Tensor tanh(const Tensor& a) {
  return unary_op(a, "tanh", [](Real x) { return std::tanh(x); },
                  [](Real x) {
                    const Real t = std::tanh(x);
                    return 1 - t * t;
                  });
}

Tensor exp(const Tensor& a) {
  return unary_op(a, "exp", [](Real x) { return std::exp(x); },
                  [](Real x) { return std::exp(x); });
}

Tensor log(const Tensor& a) {
  require_cpu(a);
  for (const auto& v : a.value().storage())
    if (v <= 0) throw ValueError("Tensor log: input must be positive");
  return unary_op(a, "log", [](Real x) { return std::log(x); },
                  [](Real x) { return Real(1) / x; });
}

Tensor pow(const Tensor& a, Real exponent) {
  require_cpu(a);
  if (exponent != std::floor(exponent)) {
    for (const auto& v : a.value().storage())
      if (v < 0)
        throw ValueError("Tensor pow: negative base with a fractional exponent");
  }
  return unary_op(a, "pow",
                  [exponent](Real x) { return std::pow(x, exponent); },
                  [exponent](Real x) { return exponent * std::pow(x, exponent - 1); });
}

Tensor sum(const Tensor& a) {
  require_cpu(a);
  Real total = 0;
  for (const auto& v : a.value().storage()) total += v;
  Mat out(1, 1, total);
  return make_node(std::move(out), {a}, [a](const Mat& g) {
    return std::vector<Mat>{Mat(a.rows(), a.cols(), g(0, 0))};
  }, "sum");
}

Tensor mean(const Tensor& a) {
  require_cpu(a);
  if (a.value().empty()) throw ValueError("Tensor mean: empty tensor");
  Real total = 0;
  for (const auto& v : a.value().storage()) total += v;
  const Real n = static_cast<Real>(a.value().size());
  Mat out(1, 1, total / n);
  return make_node(std::move(out), {a}, [a, n](const Mat& g) {
    return std::vector<Mat>{Mat(a.rows(), a.cols(), g(0, 0) / n)};
  }, "mean");
}

Tensor softmax_rows(const Tensor& a) {
  require_cpu(a);
  Mat out(a.rows(), a.cols());
  for (Index i = 0; i < a.rows(); ++i) {
    Real mx = -std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < a.cols(); ++j) mx = std::max(mx, a.value()(i, j));
    Real denom = 0;
    for (Index j = 0; j < a.cols(); ++j) {
      out(i, j) = std::exp(a.value()(i, j) - mx);
      denom += out(i, j);
    }
    if (denom == 0) denom = 1;
    for (Index j = 0; j < a.cols(); ++j) out(i, j) /= denom;
  }
  return make_node(std::move(out), {a}, [a](const Mat& g) {
    Mat dx(a.rows(), a.cols());
    // Recompute the softmax output; it equals value() of this node, but the
    // closure only sees the input.
    for (Index i = 0; i < a.rows(); ++i) {
      Real mx = -std::numeric_limits<Real>::infinity();
      for (Index j = 0; j < a.cols(); ++j) mx = std::max(mx, a.value()(i, j));
      Real denom = 0;
      std::vector<Real> s(static_cast<Size>(a.cols()));
      for (Index j = 0; j < a.cols(); ++j) {
        s[static_cast<Size>(j)] = std::exp(a.value()(i, j) - mx);
        denom += s[static_cast<Size>(j)];
      }
      Real dot = 0;
      for (Index j = 0; j < a.cols(); ++j) {
        s[static_cast<Size>(j)] /= denom;
        dot += g(i, j) * s[static_cast<Size>(j)];
      }
      for (Index j = 0; j < a.cols(); ++j) dx(i, j) = s[static_cast<Size>(j)] * (g(i, j) - dot);
    }
    return std::vector<Mat>{std::move(dx)};
  }, "softmax_rows");
}

Tensor log_softmax_rows(const Tensor& a) {
  require_cpu(a);
  Mat out(a.rows(), a.cols());
  for (Index i = 0; i < a.rows(); ++i) {
    Real mx = -std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < a.cols(); ++j) mx = std::max(mx, a.value()(i, j));
    Real denom = 0;
    for (Index j = 0; j < a.cols(); ++j) denom += std::exp(a.value()(i, j) - mx);
    const Real log_denom = mx + std::log(denom);
    for (Index j = 0; j < a.cols(); ++j) out(i, j) = a.value()(i, j) - log_denom;
  }
  return make_node(std::move(out), {a}, [a](const Mat& g) {
    Mat dx(a.rows(), a.cols());
    for (Index i = 0; i < a.rows(); ++i) {
      Real mx = -std::numeric_limits<Real>::infinity();
      for (Index j = 0; j < a.cols(); ++j) mx = std::max(mx, a.value()(i, j));
      Real denom = 0;
      for (Index j = 0; j < a.cols(); ++j) denom += std::exp(a.value()(i, j) - mx);
      const Real log_denom = mx + std::log(denom);
      Real total = 0;
      for (Index j = 0; j < a.cols(); ++j) total += g(i, j);
      for (Index j = 0; j < a.cols(); ++j)
        dx(i, j) = g(i, j) - std::exp(a.value()(i, j) - log_denom) * total;
    }
    return std::vector<Mat>{std::move(dx)};
  }, "log_softmax_rows");
}

// --- losses ------------------------------------------------------------------

Tensor mse_loss(const Tensor& prediction, const Tensor& target) {
  require_cpu(prediction);
  require_cpu(target);
  check_same_shape(prediction, target, "mse_loss");
  const Index n = prediction.value().size();
  if (n == 0) throw ValueError("mse_loss: empty tensors");
  Real total = 0;
  Mat diff(prediction.rows(), prediction.cols());
  for (Index k = 0; k < n; ++k) {
    diff[k] = prediction.value()[k] - target.value()[k];
    total += diff[k] * diff[k];
  }
  Mat out(1, 1, total / static_cast<Real>(n));
  return make_node(std::move(out), {prediction, target}, [diff, n](const Mat& g) {
    Mat ga(diff.rows(), diff.cols());
    Mat gb(diff.rows(), diff.cols());
    const Real scale = Real(2) * g(0, 0) / static_cast<Real>(n);
    for (Index k = 0; k < diff.size(); ++k) {
      ga[k] = scale * diff[k];
      gb[k] = -ga[k];
    }
    return std::vector<Mat>{std::move(ga), std::move(gb)};
  }, "mse_loss");
}

Tensor cross_entropy(const Tensor& logits, const Labels& labels) {
  require_cpu(logits);
  const Index n = logits.rows();
  const Index k = logits.cols();
  if (n == 0 || k == 0) throw ValueError("cross_entropy: empty logits");
  if (n != static_cast<Index>(labels.size()))
    throw ShapeError("cross_entropy: expected " + std::to_string(n) + " labels, got " +
                     std::to_string(labels.size()));
  Mat probs(n, k);
  Real total = 0;
  for (Index i = 0; i < n; ++i) {
    const Label label = labels[static_cast<Size>(i)];
    if (label < 0 || label >= k)
      throw ValueError("cross_entropy: label " + std::to_string(label) + " out of range [0, " +
                       std::to_string(k) + ")");
    Real mx = -std::numeric_limits<Real>::infinity();
    for (Index j = 0; j < k; ++j) mx = std::max(mx, logits.value()(i, j));
    Real denom = 0;
    for (Index j = 0; j < k; ++j) {
      probs(i, j) = std::exp(logits.value()(i, j) - mx);
      denom += probs(i, j);
    }
    for (Index j = 0; j < k; ++j) probs(i, j) /= denom;
    total += -(logits.value()(i, label) - mx - std::log(denom));
  }
  Mat out(1, 1, total / static_cast<Real>(n));
  return make_node(std::move(out), {logits}, [probs, labels, n, k](const Mat& g) {
    Mat grad_logits(n, k);
    const Real scale = g(0, 0) / static_cast<Real>(n);
    for (Index i = 0; i < n; ++i)
      for (Index j = 0; j < k; ++j)
        grad_logits(i, j) = scale * (probs(i, j) - (j == labels[static_cast<Size>(i)] ? Real(1) : Real(0)));
    return std::vector<Mat>{std::move(grad_logits)};
  }, "cross_entropy");
}

// --- slicing -----------------------------------------------------------------

Tensor slice(const Tensor& a, Index r0, Index c0, Index nrows, Index ncols) {
  require_cpu(a);
  Mat out = a.value().block(r0, c0, nrows, ncols);
  return make_node(std::move(out), {a}, [a, r0, c0, nrows, ncols](const Mat& g) {
    Mat dx(a.rows(), a.cols(), Real(0));
    for (Index i = 0; i < nrows; ++i)
      for (Index j = 0; j < ncols; ++j) dx(r0 + i, c0 + j) = g(i, j);
    return std::vector<Mat>{std::move(dx)};
  }, "slice");
}

Tensor row(const Tensor& a, Index i) {
  if (i < 0 || i >= a.rows()) throw ShapeError("Tensor row: index out of bounds");
  return slice(a, i, 0, 1, a.cols());
}

}  // namespace eml
