#include "eml/linalg/optim.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "eml/linalg/blas.hpp"

namespace eml {
namespace optim {

LbfgsResult lbfgs(const std::function<Real(const Vec&, Vec&)>& fun, Vec x0,
                  const LbfgsOptions& options) {
  const Size n = x0.size();
  Vec x = std::move(x0);
  Vec g(static_cast<Size>(n));
  Real f = fun(x, g);
  int evaluations = 1;

  std::vector<Vec> s_hist, y_hist;
  std::vector<Real> rho_hist;
  s_hist.reserve(static_cast<Size>(options.history));
  y_hist.reserve(static_cast<Size>(options.history));
  rho_hist.reserve(static_cast<Size>(options.history));

  LbfgsResult result;
  result.f = f;
  int iter = 0;
  for (; iter < options.max_iter; ++iter) {
    const Real gnorm = linalg::norm(g);
    if (gnorm <= options.tol) {
      result.converged = true;
      break;
    }

    // Two-loop recursion.
    Vec q = g;
    const int k = static_cast<int>(s_hist.size());
    std::vector<Real> alpha(static_cast<Size>(k));
    for (int i = k - 1; i >= 0; --i) {
      alpha[static_cast<Size>(i)] = rho_hist[static_cast<Size>(i)] * linalg::dot(s_hist[static_cast<Size>(i)], q);
      linalg::axpy(-alpha[static_cast<Size>(i)], y_hist[static_cast<Size>(i)], q);
    }
    Real scale = 1;
    if (k > 0) {
      const Vec& s = s_hist.back();
      const Vec& y = y_hist.back();
      const Real yy = linalg::dot(y, y);
      if (yy > 0) scale = linalg::dot(s, y) / yy;
    }
    linalg::scale(scale, q);
    for (int i = 0; i < k; ++i) {
      const Real beta = rho_hist[static_cast<Size>(i)] * linalg::dot(y_hist[static_cast<Size>(i)], q);
      linalg::axpy(alpha[static_cast<Size>(i)] - beta, s_hist[static_cast<Size>(i)], q);
    }
    Vec d = q;
    for (auto& v : d) v = -v;

    const Real dg = linalg::dot(d, g);
    if (dg >= 0) {
      // Not a descent direction: restart with steepest descent.
      for (Size i = 0; i < n; ++i) d[i] = -g[i];
      s_hist.clear();
      y_hist.clear();
      rho_hist.clear();
    }

    // Backtracking line search (Armijo).
    Real step = 1.0;
    Real c1 = 1e-4;
    Vec x_new(static_cast<Size>(n));
    Vec g_new(static_cast<Size>(n));
    Real f_new = 0;
    bool accepted = false;
    for (int ls = 0; ls < options.max_linesearch; ++ls) {
      for (Size i = 0; i < n; ++i) x_new[i] = x[i] + step * d[i];
      f_new = fun(x_new, g_new);
      ++evaluations;
      if (std::isfinite(f_new) && f_new <= f + c1 * step * dg) {
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;

    Vec s = linalg::sub(x_new, x);
    Vec y = linalg::sub(g_new, g);
    const Real sy = linalg::dot(s, y);
    if (sy > 1e-12) {
      if (static_cast<int>(s_hist.size()) == options.history) {
        s_hist.erase(s_hist.begin());
        y_hist.erase(y_hist.begin());
        rho_hist.erase(rho_hist.begin());
      }
      s_hist.push_back(std::move(s));
      y_hist.push_back(std::move(y));
      rho_hist.push_back(1 / sy);
    }

    const Real improvement = f - f_new;
    x = std::move(x_new);
    f = f_new;
    g = std::move(g_new);

    if (options.verbose) std::cout << "lbfgs iter " << iter << " f=" << f << " gnorm=" << linalg::norm(g) << "\n";
    if (improvement < 0) break;
  }

  result.x = std::move(x);
  result.f = f;
  result.iterations = iter;
  result.evaluations = evaluations;
  return result;
}

Vec projected_gradient_descent(const std::function<Real(const Vec&, Vec&)>& fun, Vec x0,
                               const ProjectedGdOptions& options) {
  Vec x = std::move(x0);
  Vec g(x.size());
  Real f = fun(x, g);
  for (int it = 0; it < options.max_iter; ++it) {
    Vec x_new = x;
    for (Size i = 0; i < x.size(); ++i) x_new[i] = std::max<Real>(0, x[i] - options.lr * g[i]);
    Vec g_new(x.size());
    const Real f_new = fun(x_new, g_new);
    if (f_new > f) {
      for (Size i = 0; i < x.size(); ++i) x_new[i] = std::max<Real>(0, x[i] - options.lr * 0.5 * g[i]);
      // simple halving retry
      Vec g_tmp(x.size());
      const Real f_try = fun(x_new, g_tmp);
      if (f_try > f) break;
    }
    const Real delta = linalg::norm(linalg::sub(x_new, x));
    x = std::move(x_new);
    g = std::move(g_new);
    f = fun(x, g);
    if (delta < options.tol) break;
  }
  return x;
}

}  // namespace optim
}  // namespace eml
