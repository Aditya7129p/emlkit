#include <cmath>

#include "eml/ensemble/forest.hpp"
#include "eml/ensemble/gradient_boosting.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/tree/tree.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

void make_blobs(Index n, int k, Mat& X, Labels& y, std::uint64_t seed) {
  Rng rng(seed);
  X = Mat(n, 3);
  y.resize(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % k);
    const Real angle = 6.2831853 * c / k;
    X(i, 0) = 3 * std::cos(angle) + rng.normal();
    X(i, 1) = 3 * std::sin(angle) + rng.normal();
    X(i, 2) = c + rng.normal();
    y[static_cast<Size>(i)] = c;
  }
}

}  // namespace

EML_TEST(random_forest_classifier_blobs) {
  Mat X;
  Labels y;
  make_blobs(300, 3, X, y, 1);
  RandomForestClassifier forest;
  forest.set_param("n_estimators", 30);
  forest.set_param("random_state", 0);
  forest.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, forest.predict(X)) > 0.95);
  const Mat proba = forest.predict_proba(X);
  for (Index i = 0; i < 10; ++i) EML_CHECK_NEAR(proba(i, 0) + proba(i, 1) + proba(i, 2), 1.0, 1e-9);
  const Vec importance = forest.feature_importances();
  Real total = 0;
  for (Real v : importance) total += v;
  EML_CHECK_NEAR(total, 1.0, 1e-9);
  EML_CHECK(forest.oob_score() == 0);
}

EML_TEST(random_forest_oob) {
  Mat X;
  Labels y;
  make_blobs(200, 2, X, y, 2);
  RandomForestClassifier forest;
  forest.set_param("n_estimators", 20);
  forest.set_param("oob_score", true);
  forest.set_param("random_state", 1);
  forest.fit(X, y);
  EML_CHECK(forest.oob_score() > 0.85);
}

EML_TEST(random_forest_regressor) {
  Rng rng(3);
  Mat X(300, 2);
  Vec y(static_cast<Size>(300));
  for (Index i = 0; i < 300; ++i) {
    X(i, 0) = rng.uniform(-2, 2);
    X(i, 1) = rng.uniform(-2, 2);
    y[static_cast<Size>(i)] = std::sin(X(i, 0)) + X(i, 1) * X(i, 1) + 0.05 * rng.normal();
  }
  RandomForestRegressor forest;
  forest.set_param("n_estimators", 30);
  forest.set_param("random_state", 0);
  forest.fit(X, y);
  EML_CHECK(metrics::r2_score(y, forest.predict(X)) > 0.85);
}

EML_TEST(extra_trees_variants) {
  Mat X;
  Labels y;
  make_blobs(200, 3, X, y, 4);
  ExtraTreesClassifier forest;
  forest.set_param("n_estimators", 20);
  forest.set_param("random_state", 0);
  forest.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, forest.predict(X)) > 0.9);
}

EML_TEST(gradient_boosting_regressor) {
  Rng rng(5);
  Mat X(400, 2);
  Vec y(static_cast<Size>(400));
  for (Index i = 0; i < 400; ++i) {
    X(i, 0) = rng.uniform(-2, 2);
    X(i, 1) = rng.uniform(-2, 2);
    y[static_cast<Size>(i)] = std::sin(X(i, 0)) + 0.5 * X(i, 1) + 0.02 * rng.normal();
  }
  GradientBoostingRegressor gb;
  gb.set_param("n_estimators", 80);
  gb.set_param("learning_rate", 0.2);
  gb.set_param("max_depth", 3);
  gb.set_param("random_state", 0);
  gb.fit(X, y);
  EML_CHECK(metrics::r2_score(y, gb.predict(X)) > 0.95);
  // Staged predictions improve as trees are added.
  const Real early = metrics::mean_squared_error(y, gb.staged_predict(X, 5));
  const Real late = metrics::mean_squared_error(y, gb.staged_predict(X, 40));
  EML_CHECK(late < early);
}

EML_TEST(gradient_boosting_classifier_binary_and_multiclass) {
  Rng rng(6);
  Mat X(400, 2);
  Labels y(static_cast<Size>(400));
  for (Index i = 0; i < 400; ++i) {
    X(i, 0) = rng.uniform(-3, 3);
    X(i, 1) = rng.uniform(-3, 3);
    const Real z = X(i, 0) * X(i, 0) - X(i, 1) + 0.3 * rng.normal();
    y[static_cast<Size>(i)] = z > 0 ? 1 : 0;
  }
  GradientBoostingClassifier binary;
  binary.set_param("n_estimators", 50);
  binary.set_param("random_state", 0);
  binary.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, binary.predict(X)) > 0.95);

  Mat X3;
  Labels y3;
  make_blobs(300, 3, X3, y3, 7);
  GradientBoostingClassifier multi;
  multi.set_param("n_estimators", 40);
  multi.set_param("random_state", 0);
  multi.fit(X3, y3);
  EML_CHECK(metrics::accuracy_score(y3, multi.predict(X3)) > 0.95);
  const Mat proba = multi.predict_proba(X3);
  for (Index i = 0; i < 5; ++i)
    EML_CHECK_NEAR(proba(i, 0) + proba(i, 1) + proba(i, 2), 1.0, 1e-9);
}
