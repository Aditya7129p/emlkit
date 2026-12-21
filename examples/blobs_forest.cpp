// Classification on synthetic blobs (no data files needed) with a random forest, including a
// train/test split and feature importances.
#include <cmath>
#include <iostream>

#include "eml/core/rng.hpp"
#include "eml/data/split.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/metrics/metrics.hpp"

using namespace eml;

int main() {
  Rng rng(42);
  const int n = 1000, k = 3, p = 4;
  Mat X(n, p);
  Labels y(n);
  for (int i = 0; i < n; ++i) {
    const int c = i % k;
    const double angle = 6.2831853 * c / k;
    X(i, 0) = 3 * std::cos(angle) + rng.normal();
    X(i, 1) = 3 * std::sin(angle) + rng.normal();
    X(i, 2) = c + rng.normal();
    X(i, 3) = rng.normal();
    y[i] = c;
  }

  const auto [train, test] = train_test_indices(n, 0.25, true, 7);
  RandomForestClassifier forest;
  forest.set_param("n_estimators", 200);
  forest.set_param("max_depth", 8);
  forest.set_param("random_state", 0);

  forest.fit(take_rows(X, train), take_labels(y, train));
  const Labels pred = forest.predict(take_rows(X, test));
  std::cout << "test accuracy: " << metrics::accuracy_score(take_labels(y, test), pred) << "\n";

  const Vec importance = forest.feature_importances();
  std::cout << "feature importance:";
  for (Real v : importance) std::cout << " " << v;
  std::cout << "\n";
  return 0;
}
