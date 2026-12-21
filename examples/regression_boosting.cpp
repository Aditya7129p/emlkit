// Non-linear regression with gradient boosting + ridge baseline.
#include <cmath>
#include <iostream>

#include "eml/core/rng.hpp"
#include "eml/ensemble/gradient_boosting.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/metrics/metrics.hpp"

using namespace eml;

int main() {
  Rng rng(1);
  const int n = 500;
  Mat X(n, 2);
  Vec y(n);
  for (int i = 0; i < n; ++i) {
    X(i, 0) = rng.uniform(-3, 3);
    X(i, 1) = rng.uniform(-3, 3);
    y[i] = std::sin(X(i, 0)) + 0.3 * X(i, 1) * X(i, 1) + 0.05 * rng.normal();
  }

  LinearRegression ridge_baseline;
  ridge_baseline.fit(X, y);
  std::cout << "linear regression r2: " << metrics::r2_score(y, ridge_baseline.predict(X)) << "\n";

  GradientBoostingRegressor gb;
  gb.set_param("n_estimators", 200);
  gb.set_param("learning_rate", 0.1);
  gb.set_param("max_depth", 3);
  gb.set_param("random_state", 0);
  gb.fit(X, y);
  std::cout << "gradient boosting r2: " << metrics::r2_score(y, gb.predict(X)) << "\n";
  return 0;
}
