#include <cmath>
#include <sstream>
#include <string>

#include "eml/ensemble/adaboost.hpp"
#include "eml/ensemble/isolation_forest.hpp"
#include "eml/linear_model/sgd.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

void make_blobs(Index n, int k, Mat& X, Labels& y, std::uint64_t seed, Real spread = 1.0) {
  Rng rng(seed);
  X = Mat(n, 2);
  y.resize(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % k);
    const Real angle = 6.283185307 * c / k;
    X(i, 0) = 2.5 * std::cos(angle) + spread * rng.normal();
    X(i, 1) = 2.5 * std::sin(angle) + spread * rng.normal();
    y[static_cast<Size>(i)] = c;
  }
}

template <class T>
T roundtrip(const T& model) {
  std::ostringstream os;
  {
    BinaryWriter writer(os);
    model.save(writer);
  }
  std::istringstream is(os.str());
  BinaryReader reader(is);
  T restored;
  restored.load(reader);
  return restored;
}

}  // namespace

EML_TEST(adaboost_classifier_accuracy) {
  Mat X;
  Labels y;
  make_blobs(300, 3, X, y, 11, 1.0);
  AdaBoostClassifier model;
  model.set_param("n_estimators", 60);
  model.set_param("random_state", 0);
  model.fit(X, y);
  EML_CHECK(model.fitted());
  EML_CHECK(model.n_estimators() > 0);
  EML_CHECK(model.classes().size() == 3);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.9);

  const Mat proba = model.predict_proba(X);
  EML_CHECK(proba.rows() == X.rows() && proba.cols() == 3);
  for (Index i = 0; i < 10; ++i)
    EML_CHECK_NEAR(proba(i, 0) + proba(i, 1) + proba(i, 2), 1.0, 1e-9);
}

EML_TEST(adaboost_regressor_r2) {
  Rng rng(12);
  Mat X(300, 2);
  Vec y(static_cast<Size>(300));
  for (Index i = 0; i < 300; ++i) {
    X(i, 0) = rng.uniform(-2, 2);
    X(i, 1) = rng.uniform(-2, 2);
    y[static_cast<Size>(i)] = std::sin(X(i, 0)) + 0.5 * X(i, 1);
  }
  AdaBoostRegressor model;
  model.set_param("n_estimators", 60);
  model.set_param("random_state", 0);
  model.fit(X, y);
  EML_CHECK(model.n_estimators() > 0);
  EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.9);
}

EML_TEST(adaboost_save_load_roundtrip) {
  Mat X;
  Labels y;
  make_blobs(150, 2, X, y, 21, 0.8);
  AdaBoostClassifier model;
  model.set_param("n_estimators", 15);
  model.set_param("learning_rate", 0.7);
  model.set_param("random_state", 3);
  model.fit(X, y);

  AdaBoostClassifier restored = roundtrip(model);
  EML_CHECK(restored.fitted());
  EML_CHECK(restored.n_estimators() == model.n_estimators());
  EML_CHECK(restored.get_params().get_int("n_estimators", 0) == 15);
  EML_CHECK_NEAR(restored.get_params().get_real("learning_rate", 0), 0.7, 1e-12);
  const Labels a = model.predict(X);
  const Labels b = restored.predict(X);
  EML_CHECK(a == b);
  for (Size t = 0; t < model.estimator_weights().size(); ++t)
    EML_CHECK_NEAR(restored.estimator_weights()[t], model.estimator_weights()[t], 1e-12);

  Rng rng(22);
  Mat Xr(120, 2);
  Vec yr(static_cast<Size>(120));
  for (Index i = 0; i < 120; ++i) {
    Xr(i, 0) = rng.uniform(-1, 1);
    Xr(i, 1) = rng.uniform(-1, 1);
    yr[static_cast<Size>(i)] = Xr(i, 0) * Xr(i, 0) + Xr(i, 1);
  }
  AdaBoostRegressor reg;
  reg.set_param("n_estimators", 12);
  reg.set_param("random_state", 1);
  reg.fit(Xr, yr);
  AdaBoostRegressor reg_restored = roundtrip(reg);
  const Vec pa = reg.predict(Xr);
  const Vec pb = reg_restored.predict(Xr);
  EML_CHECK(pa.size() == pb.size());
  for (Size i = 0; i < pa.size(); ++i) EML_CHECK_NEAR(pa[i], pb[i], 1e-12);
}

EML_TEST(isolation_forest_flags_outliers) {
  Rng rng(13);
  const Index n_inliers = 200;
  const Index n_outliers = 10;
  Mat X(n_inliers + n_outliers, 2);
  for (Index i = 0; i < n_inliers; ++i) {
    X(i, 0) = rng.uniform(-1, 1);
    X(i, 1) = rng.uniform(-1, 1);
  }
  for (Index i = n_inliers; i < n_inliers + n_outliers; ++i) {
    X(i, 0) = rng.uniform(8, 12);
    X(i, 1) = rng.uniform(8, 12);
  }

  IsolationForest model;
  model.set_param("n_estimators", 100);
  model.set_param("contamination", 0.05);
  model.set_param("random_state", 0);
  model.fit(X);
  EML_CHECK(model.fitted());
  EML_CHECK(model.max_samples_resolved() == 210);  // "auto" -> min(256, n)

  const Labels pred = model.predict(X);
  Index flagged_outliers = 0;
  for (Index i = n_inliers; i < n_inliers + n_outliers; ++i)
    flagged_outliers += pred[static_cast<Size>(i)] == -1 ? 1 : 0;
  EML_CHECK(flagged_outliers == n_outliers);

  Index kept_inliers = 0;
  for (Index i = 0; i < n_inliers; ++i) kept_inliers += pred[static_cast<Size>(i)] == 1 ? 1 : 0;
  EML_CHECK(kept_inliers >= n_inliers - 5);

  const Vec scores = model.score_samples(X);
  Real mean_inlier = 0;
  Real mean_outlier = 0;
  for (Index i = 0; i < n_inliers; ++i) mean_inlier += scores[static_cast<Size>(i)];
  for (Index i = n_inliers; i < n_inliers + n_outliers; ++i)
    mean_outlier += scores[static_cast<Size>(i)];
  mean_inlier /= static_cast<Real>(n_inliers);
  mean_outlier /= static_cast<Real>(n_outliers);
  EML_CHECK(mean_outlier < mean_inlier - 0.1);
  EML_CHECK(mean_inlier <= 0 && mean_outlier <= 0);

  const Vec decision = model.decision_function(X);
  EML_CHECK(decision[static_cast<Size>(n_inliers)] < 0);
  EML_CHECK_NEAR(model.offset(), -0.5, 0.5);  // offset is a score quantile in [-1, 0]
}

EML_TEST(isolation_forest_params_and_roundtrip) {
  Rng rng(14);
  Mat X(150, 3);
  for (Index i = 0; i < 150; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();

  IsolationForest model;
  model.set_param("n_estimators", 25);
  model.set_param("max_samples", 64);
  model.set_param("max_features", 0.5);
  model.set_param("contamination", 0.1);
  model.set_param("random_state", 5);
  model.fit(X);

  EML_CHECK(model.n_estimators() == 25);
  EML_CHECK(model.max_samples_resolved() == 64);
  EML_CHECK(model.get_params().get_int("max_samples", 0) == 64);
  EML_CHECK_NEAR(model.get_params().get_real("contamination", 0), 0.1, 1e-9);

  IsolationForest restored = roundtrip(model);
  EML_CHECK(restored.fitted());
  EML_CHECK(restored.n_estimators() == model.n_estimators());
  const Labels a = model.predict(X);
  const Labels b = restored.predict(X);
  EML_CHECK(a == b);
  const Vec sa = model.score_samples(X);
  const Vec sb = restored.score_samples(X);
  for (Size i = 0; i < sa.size(); ++i) EML_CHECK_NEAR(sa[i], sb[i], 1e-12);
}

EML_TEST(sgd_classifier_accuracy) {
  Mat X;
  Labels y;
  make_blobs(240, 2, X, y, 15, 0.6);
  SGDClassifier model;
  model.set_param("random_state", 0);
  model.fit(X, y);
  EML_CHECK(model.fitted());
  EML_CHECK(model.classes().size() == 2);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);

  Mat X3;
  Labels y3;
  make_blobs(300, 3, X3, y3, 16, 0.8);
  SGDClassifier multi;
  multi.set_param("loss", std::string("log_loss"));
  multi.set_param("max_iter", 300);
  multi.set_param("random_state", 0);
  multi.fit(X3, y3);
  EML_CHECK(metrics::accuracy_score(y3, multi.predict(X3)) > 0.9);
  const Mat proba = multi.predict_proba(X3);
  EML_CHECK(proba.cols() == 3);
  for (Index i = 0; i < 10; ++i)
    EML_CHECK_NEAR(proba(i, 0) + proba(i, 1) + proba(i, 2), 1.0, 1e-9);
}

EML_TEST(sgd_regressor_r2) {
  Rng rng(17);
  Mat X(300, 3);
  Vec y(static_cast<Size>(300));
  const Vec coef{2.5, -1.5, 0.5};
  for (Index i = 0; i < 300; ++i) {
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
    y[static_cast<Size>(i)] = 2.5 * X(i, 0) - 1.5 * X(i, 1) + 0.5 * X(i, 2) + 1.0 +
                              0.05 * rng.normal();
  }
  SGDRegressor model;
  model.set_param("random_state", 0);
  model.fit(X, y);
  EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.9);

  SGDRegressor huber;
  huber.set_param("loss", std::string("huber"));
  huber.set_param("penalty", std::string("elasticnet"));
  huber.set_param("random_state", 0);
  huber.fit(X, y);
  EML_CHECK(metrics::r2_score(y, huber.predict(X)) > 0.85);
}

EML_TEST(sgd_save_load_roundtrip) {
  Mat X;
  Labels y;
  make_blobs(160, 2, X, y, 18, 0.7);
  SGDClassifier model;
  model.set_param("loss", std::string("log_loss"));
  model.set_param("penalty", std::string("l1"));
  model.set_param("alpha", 1e-4);
  model.set_param("random_state", 2);
  model.fit(X, y);

  SGDClassifier restored = roundtrip(model);
  EML_CHECK(restored.fitted());
  EML_CHECK(restored.get_params().get_string("loss", "") == "log_loss");
  const Labels a = model.predict(X);
  const Labels b = restored.predict(X);
  EML_CHECK(a == b);
  const Mat pa = model.predict_proba(X);
  const Mat pb = restored.predict_proba(X);
  for (Index i = 0; i < pa.rows(); ++i)
    for (Index j = 0; j < pa.cols(); ++j) EML_CHECK_NEAR(pa(i, j), pb(i, j), 1e-12);

  Rng rng(19);
  Mat Xr(150, 2);
  Vec yr(static_cast<Size>(150));
  for (Index i = 0; i < 150; ++i) {
    Xr(i, 0) = rng.uniform(-2, 2);
    Xr(i, 1) = rng.uniform(-2, 2);
    yr[static_cast<Size>(i)] = 1.5 * Xr(i, 0) - Xr(i, 1) + 0.5;
  }
  SGDRegressor reg;
  reg.set_param("random_state", 4);
  reg.fit(Xr, yr);
  SGDRegressor reg_restored = roundtrip(reg);
  const Vec ra = reg.predict(Xr);
  const Vec rb = reg_restored.predict(Xr);
  for (Size i = 0; i < ra.size(); ++i) EML_CHECK_NEAR(ra[i], rb[i], 1e-12);
}

EML_TEST(adaboost_sgd_parameter_validation) {
  AdaBoostClassifier ada;
  EML_CHECK_THROWS(ada.set_param("bogus", 1), ValueError);
  ada.set_param("n_estimators", 5);
  EML_CHECK(ada.get_params().get_int("n_estimators", 0) == 5);
  Mat Xq(1, 2, Real(0));
  EML_CHECK_THROWS(ada.predict(Xq), NotFittedError);

  AdaBoostRegressor ada_reg;
  EML_CHECK_THROWS(ada_reg.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(ada_reg.predict(Mat(1, 1, Real(0))), NotFittedError);

  SGDClassifier sgd;
  EML_CHECK_THROWS(sgd.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(sgd.set_param("loss", std::string("nope")), ValueError);
  EML_CHECK_THROWS(sgd.predict(Xq), NotFittedError);

  SGDRegressor sgd_reg;
  EML_CHECK_THROWS(sgd_reg.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(sgd_reg.set_param("loss", std::string("nope")), ValueError);
  EML_CHECK_THROWS(sgd_reg.predict(Mat(1, 1, Real(0))), NotFittedError);
  sgd_reg.set_param("alpha", -1.0);
  Mat Xs(4, 1);
  Xs(0, 0) = Xs(1, 0) = 0;
  Xs(2, 0) = Xs(3, 0) = 1;
  Vec ys{0, 1, 0, 1};
  EML_CHECK_THROWS(sgd_reg.fit(Xs, ys), ValueError);

  IsolationForest iso;
  EML_CHECK_THROWS(iso.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(iso.set_param("contamination", 0.9), ValueError);
  EML_CHECK_THROWS(iso.set_param("max_samples", -3), ValueError);
  EML_CHECK_THROWS(iso.predict(Mat(1, 1, Real(0))), NotFittedError);
  iso.set_param("max_samples", 64);
  EML_CHECK(iso.get_params().get_int("max_samples", 0) == 64);
  iso.set_param("max_samples", std::string("auto"));
  EML_CHECK(iso.get_params().get_string("max_samples", "") == "auto");

  // clone() is a deep copy that keeps the parameters.
  AdaBoostClassifier original;
  original.set_param("n_estimators", 7);
  auto copy = original.clone();
  EML_CHECK(copy->name() == "adaboost_classifier");
  EML_CHECK(copy->get_params().get_int("n_estimators", 0) == 7);
  EML_CHECK(dynamic_cast<AdaBoostClassifier*>(copy.get()) != nullptr);
}
