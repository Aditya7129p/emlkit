#pragma once

#include <functional>

#include "eml/core/matrix.hpp"

namespace eml {
namespace optim {

struct LbfgsOptions {
  int max_iter = 200;
  int history = 10;
  Real tol = 1e-8;
  int max_linesearch = 40;
  bool verbose = false;
};

struct LbfgsResult {
  Vec x;
  Real f = 0;
  int iterations = 0;
  int evaluations = 0;
  bool converged = false;
};

/// Minimizes a smooth function with L-BFGS and backtracking line search.
/// `fun(x, grad)` must fill grad with the gradient and return f(x).
LbfgsResult lbfgs(const std::function<Real(const Vec&, Vec&)>& fun, Vec x0,
                  const LbfgsOptions& options = {});

/// Projected gradient descent with simple box constraints (used by NMF and
/// non-negative problems). `fun` is as above.
struct ProjectedGdOptions {
  int max_iter = 1000;
  Real lr = 1e-2;
  Real tol = 1e-7;
  bool verbose = false;
};

Vec projected_gradient_descent(const std::function<Real(const Vec&, Vec&)>& fun, Vec x0,
                               const ProjectedGdOptions& options = {});

}  // namespace optim
}  // namespace eml
