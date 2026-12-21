#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "eml/core/device.hpp"
#include "eml/core/matrix.hpp"
#include "eml/core/rng.hpp"

namespace eml {

/// A dense 2D value together with a reverse-mode automatic differentiation
/// graph.
///
/// Every Tensor is a handle to a `Node` holding the value, the accumulated
/// gradient and (for non-leaf nodes) the inputs that produced it plus a
/// backward closure. Operations build new nodes, so expressions compose into a
/// directed acyclic graph. `backward()` walks that graph in reverse topological
/// order and accumulates gradients into every node that requires one.
///
/// Gradients accumulate on leaves: calling `backward()` twice without
/// `zero_grad()` doubles a leaf's gradient, exactly like "push" style autograd
/// libraries.
///
/// The `Device` of a tensor defaults to CPU. GPU backends are an explicit
/// extension point: every operation rejects non-CPU tensors with
/// NotSupportedError until a GPU kernel surface exists.
class Tensor {
 public:
  /// One node of the autograd graph.
  ///
  /// `backward(upstream)` returns one gradient per entry of `inputs` (the
  /// gradient of the loss with respect to each input, given dL/d(value)).
  /// Entries for inputs that do not require gradients may be empty.
  struct Node;

  /// Creates an empty tensor (a node holding an empty matrix).
  Tensor();

  /// Wraps `value` into a leaf node. `requires_grad` marks the leaf as a
  /// differentiable input; `device` selects where its operations would run.
  explicit Tensor(Mat value, bool requires_grad = false, Device device = Device::cpu());

  /// Wraps an existing graph node (low level, used by the operation builders).
  explicit Tensor(std::shared_ptr<Node> node);

  // --- factories -------------------------------------------------------------

  /// A constant leaf (no gradient).
  static Tensor constant(const Mat& value);
  static Tensor zeros(Index rows, Index cols, bool requires_grad = false);
  static Tensor ones(Index rows, Index cols, bool requires_grad = false);
  /// A column vector (n x 1) built from `values`.
  static Tensor from_vector(const Vec& values, bool requires_grad = false);
  /// Uniform in [-scale, scale), useful for initializing small tensors.
  static Tensor random(Index rows, Index cols, Rng& rng, Real scale = 1.0,
                       bool requires_grad = false);

  // --- accessors -------------------------------------------------------------

  bool valid() const { return node_ != nullptr; }
  const Mat& value() const;
  /// Mutable access to the stored value (used by optimizers).
  Mat& mutable_value();
  /// Accumulated gradient (empty until `backward()` reached this node).
  const Mat& grad() const;
  Mat& mutable_grad();
  bool has_grad() const;
  Index rows() const;
  Index cols() const;
  bool requires_grad() const;
  const Device& device() const;
  /// Name of the operation that produced this tensor ("" for leaves).
  const std::string& op() const;
  const std::shared_ptr<Node>& node() const { return node_; }
  const std::vector<Tensor>& inputs() const;

  // --- autograd --------------------------------------------------------------

  /// Clears the gradient of this node (optimizers call it on every parameter).
  void zero_grad();

  /// Runs reverse-mode differentiation from this tensor, seeding its gradient
  /// with ones. Only nodes with requires_grad are visited. Leaf gradients
  /// accumulate across calls (intermediate buffers are recomputed each pass);
  /// call zero_grad() first for a fresh pass.
  void backward();

  /// A new leaf sharing the value but detached from the graph.
  Tensor detach() const;

 private:
  std::shared_ptr<Node> node_;
};

struct Tensor::Node {
  Mat value;
  Mat grad;
  bool requires_grad = false;
  std::vector<Tensor> inputs;
  std::function<std::vector<Mat>(const Mat& upstream)> backward;
  std::string op;
  Device device = Device::cpu();
};

// --- elementwise arithmetic (same shape, or a 1-row tensor broadcast over the
// rows of the other operand for operator+) -----------------------------------

Tensor operator+(const Tensor& a, const Tensor& b);
Tensor operator-(const Tensor& a, const Tensor& b);
Tensor operator*(const Tensor& a, const Tensor& b);
Tensor operator/(const Tensor& a, const Tensor& b);

Tensor operator+(const Tensor& a, Real scalar);
Tensor operator+(Real scalar, const Tensor& a);
Tensor operator-(const Tensor& a, Real scalar);
Tensor operator-(Real scalar, const Tensor& a);
Tensor operator*(const Tensor& a, Real scalar);
Tensor operator*(Real scalar, const Tensor& a);
Tensor operator/(const Tensor& a, Real scalar);
Tensor operator/(Real scalar, const Tensor& a);
Tensor operator-(const Tensor& a);

// --- matrix / reduction / activation ops -------------------------------------

/// Matrix product using the active backend's gemm.
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor transpose(const Tensor& a);

Tensor relu(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor tanh(const Tensor& a);
Tensor exp(const Tensor& a);
/// Natural logarithm; throws ValueError on non-positive entries.
Tensor log(const Tensor& a);
/// Elementwise x^exponent (throws ValueError for a negative base with a
/// fractional exponent, where the result would be NaN).
Tensor pow(const Tensor& a, Real exponent);

/// Sum of all entries as a 1x1 tensor.
Tensor sum(const Tensor& a);
/// Mean of all entries as a 1x1 tensor.
Tensor mean(const Tensor& a);

/// Row-wise softmax (numerically stable).
Tensor softmax_rows(const Tensor& a);
/// Row-wise log-softmax (numerically stable).
Tensor log_softmax_rows(const Tensor& a);

// --- losses ------------------------------------------------------------------

/// Mean squared error over all entries: mean((prediction - target)^2).
Tensor mse_loss(const Tensor& prediction, const Tensor& target);

/// Mean softmax cross entropy of `logits` (n x k) against integer labels.
/// Throws ShapeError when the label count differs from the batch size and
/// ValueError when a label is outside [0, k).
Tensor cross_entropy(const Tensor& logits, const Labels& labels);

// --- slicing -----------------------------------------------------------------

/// Sub-block copy with gradient scatter back into the full tensor.
Tensor slice(const Tensor& a, Index r0, Index c0, Index nrows, Index ncols);

/// Row `i` as a 1 x cols tensor.
Tensor row(const Tensor& a, Index i);

}  // namespace eml
