#include <cmath>

#include "eml/core/rng.hpp"
#include "eml/data/split.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model_selection/model_selection.hpp"
#include "eml/pipeline/feature_union.hpp"
#include "eml/pipeline/pipeline.hpp"
#include "eml/preprocessing/scalers.hpp"
#include "eml_test.hpp"

using namespace eml;

EML_TEST(parse_params_types) {
  const ParamMap p = parse_params("alpha=0.5, n_estimators=10, fit_intercept=true, kernel=rbf");
  EML_CHECK(std::get<double>(p.get("alpha")) == 0.5);
  EML_CHECK(std::get<int>(p.get("n_estimators")) == 10);
  EML_CHECK(std::get<bool>(p.get("fit_intercept")) == true);
  EML_CHECK(std::get<std::string>(p.get("kernel")) == "rbf");
}

EML_TEST(cross_val_score_regression) {
  Rng rng(1);
  Mat X(200, 3);
  Vec coef{2, -1, 0.5};
  Vec y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
    y[static_cast<Size>(i)] = X(i, 0) * coef[0] + X(i, 1) * coef[1] + X(i, 2) * coef[2] + 0.05 * rng.normal();
  }
  LinearRegression model;
  const auto score = cross_val_score(model, X, y, 5, "r2", 0);
  EML_CHECK(score.mean > 0.99);
  EML_CHECK(score.scores.size() == 5u);
}

EML_TEST(cross_val_score_classification) {
  Rng rng(2);
  Mat X(300, 2);
  Labels y(static_cast<Size>(300));
  for (Index i = 0; i < 300; ++i) {
    const int c = static_cast<int>(i % 2);
    X(i, 0) = (c ? 2 : -2) + rng.normal();
    X(i, 1) = (c ? 1.5 : -1.5) + rng.normal();
    y[static_cast<Size>(i)] = c;
  }
  LogisticRegression model;
  const auto score = cross_val_score(model, X, y, 5, "accuracy", 0);
  EML_CHECK(score.mean > 0.95);
}

EML_TEST(grid_search_ridge) {
  Rng rng(3);
  Mat X(200, 4);
  Vec y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    for (Index j = 0; j < 4; ++j) X(i, j) = rng.normal();
    y[static_cast<Size>(i)] = X(i, 0) + 0.5 * X(i, 2) + 0.1 * rng.normal();
  }
  std::map<std::string, std::vector<ParamValue>> grid;
  grid["alpha"] = {0.001, 0.1, 10.0};
  GridSearchCVRegressor search(std::make_unique<Ridge>(), grid, 4, "r2", 0);
  search.fit(X, y);
  EML_CHECK(search.results().size() == 3u);
  EML_CHECK(search.best_score() > 0.98);
  EML_CHECK(search.results()[0].rank >= 1);
  EML_CHECK(search.best_estimator().fitted());
}

EML_TEST(grid_search_classifier) {
  Rng rng(4);
  Mat X(200, 2);
  Labels y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    const int c = static_cast<int>(i % 3);
    const Real angle = 6.2831853 * c / 3;
    X(i, 0) = 4 * std::cos(angle) + 0.5 * rng.normal();
    X(i, 1) = 4 * std::sin(angle) + 0.5 * rng.normal();
    y[static_cast<Size>(i)] = c;
  }
  std::map<std::string, std::vector<ParamValue>> grid;
  grid["C"] = {0.1, 1.0};
  GridSearchCVClassifier search(std::make_unique<LogisticRegression>(), grid, 3, "accuracy", 0);
  search.fit(X, y);
  EML_CHECK(search.best_score() > 0.85);
  const Labels pred = search.best_estimator().predict(X);
  EML_CHECK(metrics::accuracy_score(y, pred) > 0.9);
}

EML_TEST(expand_grid_cartesian) {
  std::map<std::string, std::vector<ParamValue>> grid;
  grid["a"] = {1, 2};
  grid["b"] = {0.5, 0.25, 0.1};
  EML_CHECK(expand_grid(grid).size() == 6u);
}

EML_TEST(randomized_search_classifier) {
  Rng rng(8);
  Mat X(200, 2);
  Labels y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    const int c = static_cast<int>(i % 3);
    const Real angle = 6.2831853 * c / 3;
    X(i, 0) = 4 * std::cos(angle) + 0.5 * rng.normal();
    X(i, 1) = 4 * std::sin(angle) + 0.5 * rng.normal();
    y[static_cast<Size>(i)] = c;
  }
  std::map<std::string, std::vector<ParamValue>> distributions;
  distributions["C"] = {0.1, 1.0, 10.0};
  distributions["max_iter"] = {50, 100};
  RandomizedSearchCVClassifier search(std::make_unique<LogisticRegression>(), distributions, 4, 3,
                                      "accuracy", 0);
  search.fit(X, y);
  EML_CHECK(search.results().size() == 4u);
  EML_CHECK(search.best_score() > 0.85);
  EML_CHECK(search.best_params().has("C"));
  EML_CHECK(search.best_estimator().fitted());
}

EML_TEST(randomized_search_regressor) {
  Rng rng(9);
  Mat X(150, 3);
  Vec y(static_cast<Size>(150));
  for (Index i = 0; i < 150; ++i) {
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
    y[static_cast<Size>(i)] = X(i, 0) - 2 * X(i, 1) + 0.5 * X(i, 2) + 0.05 * rng.normal();
  }
  std::map<std::string, std::vector<ParamValue>> distributions;
  distributions["alpha"] = {0.0, 0.01, 0.1, 1.0};
  RandomizedSearchCVRegressor search(std::make_unique<Ridge>(), distributions, 3, 3, "r2", 1);
  search.fit(X, y);
  EML_CHECK(search.results().size() == 3u);
  EML_CHECK(search.best_score() > 0.95);
  const Vec pred = search.best_estimator().predict(X);
  EML_CHECK(metrics::r2_score(y, pred) > 0.98);
}

EML_TEST(pipeline_classifier) {
  Rng rng(5);
  Mat X(300, 2);
  Labels y(static_cast<Size>(300));
  for (Index i = 0; i < 300; ++i) {
    const int c = static_cast<int>(i % 2);
    X(i, 0) = (c ? 3 : -3) + 0.1 * rng.normal();
    X(i, 1) = (c ? -3 : 3) + 0.1 * rng.normal();
    y[static_cast<Size>(i)] = c;
  }
  // Scale features then classify.
  auto pipeline = std::make_unique<ClassifierPipeline>();
  pipeline->add(std::make_unique<StandardScaler>());
  pipeline->add(std::make_unique<PolynomialFeatures>(2, false, false));
  pipeline->set_final(std::make_unique<LogisticRegression>());
  pipeline->fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, pipeline->predict(X)) > 0.95);

  // Nested params.
  const ParamMap params = pipeline->get_params();
  EML_CHECK(params.has("step0__with_mean"));
  EML_CHECK(params.has("step1__degree"));
  EML_CHECK(params.has("final__C"));
  pipeline->set_param("step0__with_mean", false);
  EML_CHECK(pipeline->steps()[0]->get_params().get_bool("with_mean", true) == false);

  // Save/load through the registry.
  const std::string path = "/tmp/opencode/pipeline.eml";
  {
    BinaryWriter w(path);
    pipeline->save(w);
  }
  ClassifierPipeline loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  const Labels a = pipeline->predict(X);
  const Labels b = loaded.predict(X);
  EML_CHECK(a == b);
}

EML_TEST(pipeline_regressor) {
  Rng rng(6);
  Mat X(200, 3);
  Vec y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.uniform(0, 10);
    y[static_cast<Size>(i)] = 2 * X(i, 0) - X(i, 1) + 0.5 * X(i, 2) + 0.01 * rng.normal();
  }
  RegressorPipeline pipeline;
  pipeline.add(std::make_unique<StandardScaler>());
  pipeline.set_final(std::make_unique<Ridge>(0.01));
  pipeline.fit(X, y);
  EML_CHECK(metrics::r2_score(y, pipeline.predict(X)) > 0.99);
}

EML_TEST(feature_union_concatenates) {
  Rng rng(7);
  Mat X(100, 3);
  for (Index i = 0; i < 100; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();

  FeatureUnion union_transformer;
  union_transformer.add(std::make_unique<StandardScaler>());
  union_transformer.add(std::make_unique<PolynomialFeatures>(2, false, false));
  const Mat out = union_transformer.fit_transform(X);
  EML_CHECK(out.cols() == 3 + 9);
  EML_CHECK(union_transformer.fitted());
  EML_CHECK(union_transformer.get_params().has("step0__with_mean"));
  EML_CHECK(union_transformer.get_params().has("step1__degree"));

  // First block equals the scaler output.
  StandardScaler scaler;
  scaler.fit(X);
  const Mat scaled = scaler.transform(X);
  for (Index i = 0; i < 8; ++i)
    for (Index j = 0; j < 3; ++j) EML_CHECK_NEAR(out(i, j), scaled(i, j), 1e-12);

  // Persistence roundtrip.
  const std::string path = "/tmp/opencode/feature_union.eml";
  {
    BinaryWriter w(path);
    union_transformer.save(w);
  }
  FeatureUnion loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  const Mat again = loaded.transform(X);
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j) EML_CHECK_NEAR(again(i, j), out(i, j), 1e-12);
}
