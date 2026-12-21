# Tensors, autograd and neural networks

`eml/tensor/` is a small reverse-mode automatic differentiation engine on top of
the same matrix/backend core: a 2D `Tensor` with a computation graph, a set of
differentiable operations, composable layers, losses and optimizers. It is a
separate, lower-level stack from the scikit-learn-style estimators - use it for
custom deep-learning experiments, and `MLPClassifier`/`MLPRegressor` when you
want a ready-made estimator.

```
#include <eml/tensor/nn.hpp>   // Tensor + layers + losses + optimizers
```

## The Tensor

A `Tensor` is a handle to a graph node holding a value (`Mat`), an accumulated
gradient, and - for non-leaf nodes - the inputs that produced it plus a
backward closure:

```cpp
struct Tensor::Node {
  Mat value;
  Mat grad;
  bool requires_grad = false;
  std::vector<Tensor> inputs;
  std::function<std::vector<Mat>(const Mat& upstream)> backward;
  std::string op;
  Device device = Device::cpu();
};
```

Tensors are always 2D. Operations build new nodes, so expressions form a DAG.

### Factories

| Expression | Result |
|---|---|
| `Tensor()` | empty tensor |
| `Tensor(value, requires_grad = false, device = Device::cpu())` | leaf wrapping a `Mat` |
| `Tensor::constant(m)` | non-differentiable leaf |
| `Tensor::zeros(rows, cols, requires_grad = false)` | zeros |
| `Tensor::ones(rows, cols, requires_grad = false)` | ones |
| `Tensor::from_vector(v, requires_grad = false)` | column vector `n x 1` |
| `Tensor::random(rows, cols, rng, scale = 1.0, requires_grad = false)` | uniform in `[-scale, scale)` |

### Accessors

| Member | Description |
|---|---|
| `value()` | stored `Mat` |
| `grad()` | accumulated gradient (empty before `backward`) |
| `mutable_value()` / `mutable_grad()` | writable access (used by optimizers) |
| `rows()`, `cols()`, `device()`, `op()`, `inputs()` | graph metadata |
| `requires_grad()`, `has_grad()`, `valid()` | state queries |
| `detach()` | leaf sharing the value, detached from the graph |
| `zero_grad()` | clear this node's gradient |
| `backward()` | run reverse-mode differentiation |

## Operations

### Arithmetic

```cpp
Tensor operator+(const Tensor&, const Tensor&);
Tensor operator-(const Tensor&, const Tensor&);
Tensor operator*(const Tensor&, const Tensor&);
Tensor operator/(const Tensor&, const Tensor&);
// scalar variants: +, -, *, / with Real on either side, and unary -
```

Elementwise operations require equal shapes, except `operator+` which broadcasts
a 1-row operand over the rows of the other one.

### Matrix, activation, reduction and losses

| Function | Meaning |
|---|---|
| `matmul(a, b)` | matrix product through the backend's `gemm` |
| `transpose(a)` | transpose |
| `relu`, `sigmoid`, `tanh`, `exp`, `log`, `pow(a, exponent)` | elementwise |
| `sum(a)`, `mean(a)` | reduction to a `1 x 1` tensor |
| `softmax_rows(a)`, `log_softmax_rows(a)` | numerically stable row-wise |
| `mse_loss(prediction, target)` | mean squared error |
| `cross_entropy(logits, labels)` | mean softmax cross entropy |
| `slice(a, r0, c0, nrows, ncols)` | sub-block with gradient scatter |
| `row(a, i)` | row `i` as `1 x cols` |

Invalid arguments throw `ValueError` (division by zero, `log` of a
non-positive value, bad label) or `ShapeError` (incompatible shapes).

## Autograd semantics

```cpp
Tensor x(Mat{{1, 2}, {3, 4}}, true);   // requires_grad
Tensor y = sum(x * x);
y.backward();                          // dy/dx = 2x
Mat g = x.grad();

y.backward();                          // gradients accumulate: g doubles
x.zero_grad();                         // reset before the next pass
```

- `backward()` seeds the output gradient with ones, so it is meant for scalar
  losses; wrap non-scalar outputs with `sum(...)` or `mean(...)` first.
- Only nodes with `requires_grad` are visited; leaves receive accumulated
  gradients, intermediate buffers are recomputed each pass.
- Gradients accumulate across calls until `zero_grad()`.
- `detach()` stops gradient flow through a value.

## Layers

Layers derive from `Module` and own their parameters as leaf tensors:

```cpp
class Module {
 public:
  virtual Tensor forward(const Tensor& x) = 0;
  Tensor operator()(const Tensor& x);       // calls forward
  virtual std::vector<Tensor> parameters(); // shared handles to weights
  virtual void train();
  virtual void eval();
  void zero_grad();
};
```

| Layer | Constructor | Notes |
|---|---|---|
| `Linear` | `Linear(in, out, bias = true, init = Init::He, seed = 42)` or `Linear(in, out, rng, ...)` | `y = x W + b`, `W` is `in x out` |
| `ReLU` | `ReLU()` | elementwise |
| `Tanh` | `Tanh()` | elementwise |
| `Sigmoid` | `Sigmoid()` | elementwise |
| `Softmax` | `Softmax()` | row-wise |
| `Sequential` | `Sequential()` | chain; `add<M>(args...)` builds in place and returns `M&` |

`Linear` initializes weights with He (`sqrt(2/fan_in)`) or Xavier
(`sqrt(2/(fan_in+fan_out))`) normal initialization.

## Losses

| Loss | Call |
|---|---|
| `MSELoss` | `loss(prediction, target)` or `loss.forward(...)` |
| `CrossEntropyLoss` | `loss(logits, labels)` where labels is `Labels` |

## Optimizers

```cpp
SGD(std::vector<Tensor> params, Real lr, Real momentum = 0, Real weight_decay = 0);
Adam(std::vector<Tensor> params, Real lr = 1e-3, Real beta1 = 0.9,
     Real beta2 = 0.999, Real eps = 1e-8, Real weight_decay = 0);
```

- `SGD`: `v <- momentum * v + (grad + weight_decay * param)`,
  `param <- param - lr * v`.
- `Adam`: bias-corrected moments with optional L2 weight decay.
- Both expose `zero_grad()` and are constructed from `module.parameters()`,
  which share storage with the module's weights.
- `set_learning_rate(lr)` changes the step size after construction.

## XOR example

From `examples/tensor_xor.cpp`:

```cpp
#include <iostream>

#include "eml/core/matrix.hpp"
#include "eml/tensor/nn.hpp"

using namespace eml;

int main() {
  Mat X{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  Mat Y{{0}, {1}, {1}, {0}};

  Sequential model;
  model.add<Linear>(2, 16);
  model.add<Tanh>();
  model.add<Linear>(16, 1);
  model.add<Sigmoid>();

  SGD optimizer(model.parameters(), 0.5);
  MSELoss loss_fn;

  const Tensor input = Tensor::constant(X);
  const Tensor target = Tensor::constant(Y);

  for (int epoch = 0; epoch < 3000; ++epoch) {
    Tensor prediction = model.forward(input);
    Tensor loss = loss_fn.forward(prediction, target);
    optimizer.zero_grad();
    loss.backward();
    optimizer.step();
  }

  Tensor output = model.forward(input);
  const Mat& values = output.value();
  for (Index i = 0; i < values.rows(); ++i)
    std::cout << X(i, 0) << " xor " << X(i, 1) << " -> " << values(i, 0) << "\n";
}
```

Build and run it with:

```bash
cmake --build build --target eml_example_tensor_xor
./build/eml_example_tensor_xor
```

A classification variant with `CrossEntropyLoss`:

```cpp
Sequential model;
model.add<Linear>(4, 16);
model.add<ReLU>();
model.add<Linear>(16, 3);

Adam optimizer(model.parameters(), 1e-2);
CrossEntropyLoss loss_fn;

Tensor logits = model.forward(Tensor::constant(X));
Tensor loss = loss_fn(logits, y);   // y: Labels, one per row
optimizer.zero_grad();
loss.backward();
optimizer.step();
```

## Device semantics

Every tensor carries a `Device`:

```cpp
struct Device {
  DeviceKind kind = DeviceKind::CPU;  // CPU or GPU
  int index = 0;
  static Device cpu();
  static Device gpu(int index = 0);
  bool is_gpu() const;
};
```

- The CPU device is always available.
- `gpu_available()` / `gpu_count()` report whether a GPU backend was compiled in
  and a device is present; `device_name(device)` gives a readable name.
- GPU tensors are an extension point: every operation throws
  `NotSupportedError` for a non-CPU tensor until a GPU kernel surface exists, so
  code written against `Tensor` will run unchanged once those kernels land.

```cpp
Tensor gpu(Mat(1, 1, Real(1)), false, Device::gpu());
gpu + Tensor::ones(1, 1);   // throws NotSupportedError today
```

The `eml::GpuBackend` struct in `core/device.hpp` is the narrow seam a future
CUDA/HIP backend registers itself into, so the CPU code carries no GPU
dependency.
