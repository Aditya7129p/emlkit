#include <cmath>
#include <filesystem>
#include <fstream>

#include "eml/data/binary.hpp"
#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/preprocessing/impute.hpp"
#include "eml/preprocessing/scalers.hpp"
#include "eml/tree/tree.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

Mat make_regression_data(Index n, Index p, std::uint64_t seed, Vec& coef, Real noise = 0.1) {
  Rng rng(seed);
  Mat X(n, p);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) X(i, j) = rng.normal();
  coef.resize(static_cast<Size>(p));
  for (auto& c : coef) c = rng.uniform(-2, 2);
  return X;
}

void add_noise(Vec& y, Real noise, std::uint64_t seed) {
  if (noise <= 0) return;
  Rng rng(seed);
  for (auto& v : y) v += noise * rng.normal();
}

}  // namespace

EML_TEST(linear_regression_recovers_coefficients) {
  Vec coef;
  Mat X = make_regression_data(500, 4, 1, coef, 0.0);
  Vec y = linalg::gemv(X, coef);
  for (auto& v : y) v += 2.5;
  LinearRegression model;
  model.fit(X, y);
  EML_CHECK_NEAR(model.intercept(), 2.5, 1e-8);
  for (Size j = 0; j < coef.size(); ++j) EML_CHECK_NEAR(model.coef()[j], coef[j], 1e-8);
  const Vec pred = model.predict(X);
  EML_CHECK_NEAR(metrics::r2_score(y, pred), 1.0, 1e-10);
}

EML_TEST(ridge_close_to_ols_for_small_alpha) {
  Vec coef;
  Mat X = make_regression_data(300, 5, 2, coef, 0.0);
  Vec y = linalg::gemv(X, coef);
  LinearRegression ols;
  ols.fit(X, y);
  Ridge ridge(1e-8);
  ridge.fit(X, y);
  for (Size j = 0; j < coef.size(); ++j) EML_CHECK_NEAR(ridge.coef()[j], ols.coef()[j], 1e-5);
}

EML_TEST(lasso_selects_sparse_signal) {
  Rng rng(3);
  const Index n = 400, p = 10;
  Mat X(n, p);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) X(i, j) = rng.normal();
  Vec true_coef(static_cast<Size>(p), 0);
  true_coef[0] = 3;
  true_coef[3] = -2;
  Vec y = linalg::gemv(X, true_coef);
  add_noise(y, 0.05, 4);
  Lasso model(0.005, true, 5000, 1e-6);
  model.fit(X, y);
  EML_CHECK(model.coef()[0] > 2.5);
  EML_CHECK(model.coef()[3] < -1.5);
  EML_CHECK(std::abs(model.coef()[1]) < 0.2);
}

EML_TEST(logistic_regression_separable) {
  Rng rng(5);
  const Index n = 400;
  Mat X(n, 2);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const bool positive = rng.bernoulli(0.5);
    const Real shift = positive ? 2.0 : -2.0;
    X(i, 0) = shift + rng.normal();
    X(i, 1) = shift + rng.normal();
    y[static_cast<Size>(i)] = positive ? 1 : 0;
  }
  LogisticRegression model;
  model.fit(X, y);
  const Labels pred = model.predict(X);
  EML_CHECK(metrics::accuracy_score(y, pred) > 0.97);
  const Mat proba = model.predict_proba(X);
  EML_CHECK(proba.rows() == n && proba.cols() == 2);
  for (Index i = 0; i < n; ++i) EML_CHECK_NEAR(proba(i, 0) + proba(i, 1), 1.0, 1e-9);
}

EML_TEST(logistic_regression_multiclass) {
  Rng rng(6);
  const Index n = 600;
  const int k = 3;
  Mat X(n, 2);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = rng.uniform_int(k);
    const Real angle = 6.283185307 * c / k;
    X(i, 0) = 3 * std::cos(angle) + rng.normal();
    X(i, 1) = 3 * std::sin(angle) + rng.normal();
    y[static_cast<Size>(i)] = c;
  }
  LogisticRegression model;
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.9);
}

EML_TEST(decision_tree_classifier_basic) {
  Mat X{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {5, 5}, {6, 5}, {5, 6}, {6, 6}};
  Labels y{0, 0, 0, 0, 1, 1, 1, 1};
  DecisionTreeClassifier tree;
  tree.fit(X, y);
  const Labels pred = tree.predict(X);
  EML_CHECK(metrics::accuracy_score(y, pred) == 1.0);
  const Mat proba = tree.predict_proba(Mat{{5.5, 5.5}});
  EML_CHECK(proba(0, 1) > 0.99);
  EML_CHECK(!tree.nodes().empty());
}

EML_TEST(decision_tree_regressor_basic) {
  Rng rng(8);
  Mat X(200, 1);
  Vec y(static_cast<Size>(200));
  for (Index i = 0; i < 200; ++i) {
    X(i, 0) = rng.uniform(-3, 3);
    y[static_cast<Size>(i)] = 2 * X(i, 0) + 1 + 0.05 * rng.normal();
  }
  DecisionTreeRegressor tree;
  tree.set_param("max_depth", 8);
  tree.fit(X, y);
  EML_CHECK(metrics::r2_score(y, tree.predict(X)) > 0.98);
}

EML_TEST(standard_scaler) {
  Mat X{{1, 10}, {2, 20}, {3, 30}};
  StandardScaler scaler;
  Mat Z = scaler.fit_transform(X);
  EML_CHECK_NEAR(Z(0, 0), -1.224744871, 1e-8);
  EML_CHECK_NEAR(Z(2, 1), 1.224744871, 1e-8);
  Mat back = scaler.inverse_transform(Z);
  for (Index i = 0; i < 3; ++i)
    for (Index j = 0; j < 2; ++j) EML_CHECK_NEAR(back(i, j), X(i, j), 1e-10);
}

EML_TEST(polynomial_features_count) {
  Mat X(4, 3, Real(1));
  PolynomialFeatures poly(2, true, false);
  Mat out = poly.fit_transform(X);
  EML_CHECK(out.cols() == 10);  // 1 + 3 + 6
}

EML_TEST(simple_imputer) {
  Mat X{{1, 2}, {kNaN, 4}, {3, kNaN}};
  SimpleImputer imputer;
  Mat out = imputer.fit_transform(X);
  EML_CHECK_NEAR(out(1, 0), 2.0, 1e-12);
  EML_CHECK_NEAR(out(2, 1), 3.0, 1e-12);
}

EML_TEST(csv_roundtrip) {
  const std::string path = "/tmp/opencode/eml_test.csv";
  {
    std::ofstream out(path);
    out << "a,b,c\n1,x,2.5\n2,y,3.5\n";
  }
  DataFrame df = read_csv(path);
  EML_CHECK(df.n_rows() == 2);
  EML_CHECK(df.n_cols() == 3);
  EML_CHECK(df.column_names[1] == "b");
  EML_CHECK(df.column(1)[0] == "x");
  write_csv(path, df);
  DataFrame again = read_csv(path);
  EML_CHECK(again.n_rows() == 2 && again.column(0)[1] == "2");
}

EML_TEST(dataset_encoding_and_binary_roundtrip) {
  const std::string path = "/tmp/opencode/eml_dataset.csv";
  {
    std::ofstream out(path);
    out << "x1,x2,color,target\n";
    out << "1.0,2.0,red,3.0\n";
    out << "2.0,3.0,blue,5.0\n";
    out << "3.0,4.0,red,7.0\n";
  }
  Dataset ds = load_dataset(path, "target");
  EML_CHECK(!ds.is_classification());
  EML_CHECK(ds.X.rows() == 3);
  EML_CHECK(ds.X.cols() == 4);  // x1, x2, color=blue, color=red
  EML_CHECK_NEAR(ds.y[1], 5.0, 1e-12);

  const std::string bin = "/tmp/opencode/eml_dataset.eml";
  save_dataset(bin, ds);
  Dataset back = load_dataset_binary(bin);
  EML_CHECK(back.X.rows() == ds.X.rows());
  for (Index i = 0; i < ds.X.rows(); ++i)
    for (Index j = 0; j < ds.X.cols(); ++j) EML_CHECK_NEAR(back.X(i, j), ds.X(i, j), 1e-12);
}

EML_TEST(classification_encoding) {
  const std::string path = "/tmp/opencode/eml_class.csv";
  {
    std::ofstream out(path);
    out << "f,target\n1,cat\n2,dog\n3,cat\n4,dog\n";
  }
  Dataset ds = load_dataset(path, "target");
  EML_CHECK(ds.is_classification());
  EML_CHECK(ds.classes.size() == 2);
  EML_CHECK(ds.classes[0] == "cat");
  EML_CHECK(ds.y_class[0] == 0 && ds.y_class[1] == 1);
}

EML_TEST(kfold_coverage) {
  const auto folds = kfold_indices(20, 5, true, 42);
  EML_CHECK(folds.size() == 5);
  for (const auto& fold : folds) {
    EML_CHECK(fold.test.size() == 4);
    EML_CHECK(fold.train.size() == 16);
  }
}

EML_TEST(train_test_split_sizes) {
  const Split s = train_test_indices(100, 0.25, true, 1);
  EML_CHECK(s.test.size() == 25 && s.train.size() == 75);
}

EML_TEST(train_test_split_regression_dataset) {
  Dataset d;
  d.X = Mat(20, 2, Real(1));
  d.y = Vec(20, Real(2));
  const auto [a, b] = train_test_split(d, 0.25, true, 0);
  EML_CHECK(a.X.rows() == 15 && b.X.rows() == 5);
  EML_CHECK(a.y.size() == 15 && b.y.size() == 5);
  EML_CHECK(a.y_class.empty() && b.y_class.empty());
}

EML_TEST(train_test_split_classification_dataset) {
  Dataset d;
  d.X = Mat(20, 2, Real(1));
  d.y = Vec(20, Real(0));
  d.y_class = Labels(20, 1);
  d.classes = {"a", "b"};
  const auto [a, b] = train_test_split(d, 0.5, true, 0);
  EML_CHECK(a.X.rows() == 10 && b.X.rows() == 10);
  EML_CHECK(a.y_class.size() == 10 && b.y_class.size() == 10);
  EML_CHECK(a.classes.size() == 2);
}
