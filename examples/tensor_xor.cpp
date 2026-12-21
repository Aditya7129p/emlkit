// XOR with a small MLP trained through the autograd engine.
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
  std::cout << "trained XOR network (3000 epochs, SGD):\n";
  for (Index i = 0; i < values.rows(); ++i)
    std::cout << "  " << X(i, 0) << " xor " << X(i, 1) << " -> " << values(i, 0) << "\n";
  return 0;
}
