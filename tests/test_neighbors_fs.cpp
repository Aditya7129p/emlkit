#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/feature_selection/feature_selection.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/neighbors/knn.hpp"
#include "eml_test.hpp"

using namespace eml;

// --- k nearest neighbors -----------------------------------------------------

EML_TEST(knn_classifier_separable) {
  Rng rng(11);
  const Index n = 300;
  const int n_classes = 3;
  Mat X(n, 2);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % n_classes);
    const Real angle = 6.283185307179586 * c / n_classes;
    X(i, 0) = 6 * std::cos(angle) + rng.normal();
    X(i, 1) = 6 * std::sin(angle) + rng.normal();
    y[static_cast<Size>(i)] = c;
  }

  KNeighborsClassifier knn(5);
  EML_CHECK(!knn.fitted());
  knn.fit(X, y);
  EML_CHECK(knn.fitted());
  EML_CHECK(knn.classes().size() == 3);

  EML_CHECK(metrics::accuracy_score(y, knn.predict(X)) > 0.95);

  const Mat proba = knn.predict_proba(X);
  EML_CHECK(proba.rows() == n && proba.cols() == 3);
  for (Index i = 0; i < n; ++i) {
    Real sum = 0;
    for (Index c = 0; c < proba.cols(); ++c) sum += proba(i, c);
    EML_CHECK_NEAR(sum, 1.0, 1e-9);
  }

  const auto [distances, indices] = knn.kneighbors(X.block(0, 0, 4, 2));
  EML_CHECK(distances.rows() == 4 && distances.cols() == 5);
  EML_CHECK(indices.rows() == 4 && indices.cols() == 5);
  for (Index i = 0; i < 4; ++i) {
    EML_CHECK_NEAR(distances(i, 0), 0.0, 1e-6);  // query is a training point (gemm roundoff)
    EML_CHECK(indices(i, 0) == i);
    for (Index j = 1; j < 5; ++j) EML_CHECK(distances(i, j) >= distances(i, j - 1));
  }
}

EML_TEST(knn_classifier_distance_weights) {
  Mat X{{10, 0}, {11, 0}, {0.1, 0}};
  Labels y{0, 0, 1};

  KNeighborsClassifier uniform(3);
  uniform.fit(X, y);
  EML_CHECK(uniform.predict(Mat{{0, 0}})[0] == 0);

  KNeighborsClassifier weighted(3);
  weighted.set_param("weights", std::string("distance"));
  weighted.fit(X, y);
  EML_CHECK(weighted.predict(Mat{{0, 0}})[0] == 1);
  EML_CHECK(weighted.predict_proba(Mat{{0, 0}})(0, 1) > 0.9);

  // An exact match dominates all other neighbors.
  const Mat proba = weighted.predict_proba(Mat{{10, 0}});
  EML_CHECK_NEAR(proba(0, 0), 1.0, 1e-12);

  EML_CHECK_THROWS(weighted.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(weighted.set_param("weights", std::string("bad")), ValueError);
}

EML_TEST(knn_metrics_manhattan_cosine) {
  Mat X{{0, 0}, {1, 0}, {0, 2}, {3, 3}};
  Labels y{0, 1, 2, 3};

  KNeighborsClassifier knn(2);
  knn.set_param("metric", std::string("manhattan"));
  knn.fit(X, y);
  const auto [distances, indices] = knn.kneighbors(Mat{{0.5, 0}});
  // Distances to {0,0} and {1,0} tie at 0.5: the smaller index comes first.
  EML_CHECK(indices(0, 0) == 0);
  EML_CHECK(indices(0, 1) == 1);
  EML_CHECK_NEAR(distances(0, 0), 0.5, 1e-12);
  EML_CHECK_NEAR(distances(0, 1), 0.5, 1e-12);

  KNeighborsClassifier cos_knn(2);
  cos_knn.set_param("metric", std::string("cosine"));
  cos_knn.fit(X, y);
  const auto [cos_dist, cos_idx] = cos_knn.kneighbors(Mat{{1, 0}});
  EML_CHECK(cos_idx(0, 0) == 1);
  EML_CHECK_NEAR(cos_dist(0, 0), 0.0, 1e-12);
  EML_CHECK(cos_idx(0, 1) == 3);

  KNeighborsClassifier mink(2);
  mink.set_param("metric", std::string("minkowski"));
  mink.set_param("p", 1);  // p = 1 is the manhattan distance
  mink.fit(X, y);
  const auto [mink_dist, mink_idx] = mink.kneighbors(Mat{{0.5, 0}});
  EML_CHECK_NEAR(mink_dist(0, 0), distances(0, 0), 1e-12);
  EML_CHECK_NEAR(mink_dist(0, 1), distances(0, 1), 1e-12);
}

EML_TEST(knn_regressor_fit) {
  Rng rng(12);
  const Index n = 120;
  Mat X(n, 1);
  Vec y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    X(i, 0) = rng.uniform(-3, 3);
    y[static_cast<Size>(i)] = 2 * X(i, 0) + 1 + 0.01 * rng.normal();
  }

  KNeighborsRegressor knn(3);
  knn.fit(X, y);
  EML_CHECK(knn.fitted());
  EML_CHECK(metrics::r2_score(y, knn.predict(X)) > 0.99);

  // Uniform weights: the prediction is the mean of the neighbor targets.
  const auto [distances, indices] = knn.kneighbors(Mat{{0.5}});
  EML_CHECK(distances.rows() == 1 && distances.cols() == 3);
  Real expected = 0;
  for (Index j = 0; j < indices.cols(); ++j) expected += y[static_cast<Size>(indices(0, j))];
  expected /= static_cast<Real>(indices.cols());
  EML_CHECK_NEAR(knn.predict(Mat{{0.5}})[0], expected, 1e-12);

  KNeighborsRegressor weighted(3, "distance");
  weighted.fit(X, y);
  Vec wpred = weighted.predict(Mat{{0.5}});
  EML_CHECK(wpred.size() == 1);
  EML_CHECK_NEAR(wpred[0], expected, 0.5);  // close to the uniform estimate
}

EML_TEST(knn_save_load) {
  Rng rng(13);
  const Index n = 20;
  Mat X(n, 2);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    X(i, 0) = rng.normal();
    X(i, 1) = rng.normal();
    y[static_cast<Size>(i)] = X(i, 0) >= 0 ? 1 : 0;
  }

  KNeighborsClassifier knn(4, "distance");
  knn.set_param("metric", std::string("manhattan"));
  knn.fit(X, y);

  const std::string path = "/tmp/opencode/eml_knn_classifier.eml";
  {
    BinaryWriter w(path);
    knn.save(w);
  }
  KNeighborsClassifier loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  EML_CHECK(loaded.fitted());
  EML_CHECK(loaded.get_params().get_int("n_neighbors", -1) == 4);
  EML_CHECK(loaded.get_params().get_string("weights", "") == "distance");
  EML_CHECK(loaded.get_params().get_string("metric", "") == "manhattan");
  EML_CHECK(loaded.predict(X) == knn.predict(X));
  const Mat pa = knn.predict_proba(X);
  const Mat pb = loaded.predict_proba(X);
  for (Index i = 0; i < pa.rows(); ++i)
    for (Index j = 0; j < pa.cols(); ++j) EML_CHECK_NEAR(pa(i, j), pb(i, j), 1e-12);

  Vec target(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) target[static_cast<Size>(i)] = 3 * X(i, 0) - X(i, 1);
  KNeighborsRegressor reg(3);
  reg.fit(X, target);
  const std::string rpath = "/tmp/opencode/eml_knn_regressor.eml";
  {
    BinaryWriter w(rpath);
    reg.save(w);
  }
  KNeighborsRegressor reg_loaded;
  {
    BinaryReader r(rpath);
    reg_loaded.load(r);
  }
  const Vec ta = reg.predict(X);
  const Vec tb = reg_loaded.predict(X);
  for (Size i = 0; i < ta.size(); ++i) EML_CHECK_NEAR(ta[i], tb[i], 1e-12);
}

EML_TEST(knn_validation) {
  KNeighborsClassifier knn;
  EML_CHECK_THROWS(knn.predict(Mat{{0, 0}}), NotFittedError);
  EML_CHECK_THROWS(knn.kneighbors(Mat{{0, 0}}), NotFittedError);
  EML_CHECK_THROWS(knn.set_param("n_neighbors", 0), ValueError);
  EML_CHECK_THROWS(knn.set_param("metric", std::string("hamming")), ValueError);
  EML_CHECK_THROWS(knn.set_param("nope", true), ValueError);

  Mat X{{0, 0}, {1, 1}};
  Labels y{0, 1};
  knn.fit(X, y);
  EML_CHECK_THROWS(knn.predict(Mat{{0, 0, 0}}), ShapeError);
  EML_CHECK_THROWS(knn.kneighbors(X, 3), ValueError);  // k > n_samples
}

// --- feature selection -------------------------------------------------------

EML_TEST(variance_threshold_drops_constant_columns) {
  Mat X{{0, 5, 1}, {1, 5, 2}, {2, 5, 3}, {3, 5, 4}};
  VarianceThreshold vt;
  const Mat Z = vt.fit_transform(X);
  EML_CHECK(Z.rows() == 4 && Z.cols() == 2);

  const SupportMask mask = vt.get_support_mask();
  EML_CHECK(mask.size() == 3);
  EML_CHECK(mask[0] && !mask[1] && mask[2]);
  for (Index i = 0; i < 4; ++i) {
    EML_CHECK_NEAR(Z(i, 0), X(i, 0), 1e-12);
    EML_CHECK_NEAR(Z(i, 1), X(i, 2), 1e-12);
  }
  EML_CHECK_NEAR(vt.variances()[0], 1.25, 1e-12);
  EML_CHECK_NEAR(vt.variances()[1], 0.0, 1e-12);

  VarianceThreshold strict(10.0);
  EML_CHECK(strict.fit_transform(X).cols() == 0);

  VarianceThreshold unfitted;
  EML_CHECK_THROWS(unfitted.transform(X), NotFittedError);
  EML_CHECK_THROWS(unfitted.get_support_mask(), NotFittedError);
}

EML_TEST(select_k_best_informative_columns) {
  Rng rng(21);
  const Index n = 200;
  const Index p = 5;
  Mat X(n, p);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = rng.bernoulli(0.5) ? 1 : 0;
    y[static_cast<Size>(i)] = c;
    X(i, 0) = 3 * c + rng.normal();
    X(i, 1) = rng.normal();
    X(i, 2) = 3 * c + rng.normal();
    X(i, 3) = rng.normal();
    X(i, 4) = rng.normal();
  }

  SelectKBest best(2);
  best.fit(X, y);
  EML_CHECK(best.fitted());
  EML_CHECK(best.scores().size() == static_cast<Size>(p));
  EML_CHECK(best.pvalues().size() == static_cast<Size>(p));

  const SupportMask mask = best.get_support_mask();
  EML_CHECK(mask[0] && mask[2]);
  int kept = 0;
  for (bool m : mask) kept += m;
  EML_CHECK(kept == 2);
  EML_CHECK(best.scores()[0] > best.scores()[1]);
  EML_CHECK(best.scores()[2] > best.scores()[3]);

  const Mat Z = best.transform(X);
  EML_CHECK(Z.rows() == n && Z.cols() == 2);
  for (Index i = 0; i < n; ++i) {
    EML_CHECK_NEAR(Z(i, 0), X(i, 0), 1e-12);
    EML_CHECK_NEAR(Z(i, 1), X(i, 2), 1e-12);
  }

  // f_regression on a continuous target.
  Vec target(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i)
    target[static_cast<Size>(i)] = 2 * X(i, 1) - 4 * X(i, 4) + 0.1 * rng.normal();
  SelectKBest reg_best(2);
  reg_best.set_param("score_func", std::string("f_regression"));
  reg_best.fit(X, target);
  const SupportMask reg_mask = reg_best.get_support_mask();
  EML_CHECK(reg_mask[1] && reg_mask[4]);

  // k = "all" keeps every feature.
  reg_best.set_param("k", std::string("all"));
  reg_best.fit(X, target);
  const SupportMask all_mask = reg_best.get_support_mask();
  EML_CHECK(std::all_of(all_mask.begin(), all_mask.end(), [](bool b) { return b; }));
}

EML_TEST(select_percentile_and_chi2) {
  Rng rng(22);
  const Index n = 150;
  Mat X(n, 4);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % 2);
    y[static_cast<Size>(i)] = c;
    X(i, 0) = std::abs(rng.normal()) + 4 * c;  // informative
    X(i, 1) = std::abs(rng.normal());
    X(i, 2) = std::abs(rng.normal());
    X(i, 3) = std::abs(rng.normal());
  }

  SelectKBest chi(1);
  chi.set_param("score_func", std::string("chi2"));
  chi.fit(X, y);
  EML_CHECK(chi.get_support_mask()[0]);
  EML_CHECK(chi.pvalues()[0] >= 0 && chi.pvalues()[0] <= 1);

  SelectPercentile perc(25);  // keep 1 of 4
  perc.fit(X, y);
  int kept = 0;
  for (bool m : perc.get_support_mask()) kept += m;
  EML_CHECK(kept == 1);
  EML_CHECK(perc.get_support_mask()[0]);
}

EML_TEST(select_k_best_mutual_info) {
  Rng rng(23);
  const Index n = 200;
  Mat X(n, 3);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = rng.bernoulli(0.5) ? 1 : 0;
    y[static_cast<Size>(i)] = c;
    X(i, 0) = 4 * c + rng.normal();
    X(i, 1) = rng.normal();
    X(i, 2) = rng.normal();
  }
  SelectKBest mi(1);
  mi.set_param("score_func", std::string("mutual_info_classif"));
  mi.fit(X, y);
  EML_CHECK(mi.get_support_mask()[0]);
}

EML_TEST(feature_selection_save_load_roundtrip) {
  Rng rng(24);
  const Index n = 60;
  Mat X(n, 4);
  Labels y(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % 2);
    y[static_cast<Size>(i)] = c;
    X(i, 0) = c * 5 + rng.normal();
    X(i, 1) = rng.normal();
    X(i, 2) = 7;  // constant column
    X(i, 3) = 2 * c + rng.normal();
  }

  SelectKBest best(2);
  best.fit(X, y);
  const std::string path = "/tmp/opencode/eml_select_k_best.eml";
  {
    BinaryWriter w(path);
    best.save(w);
  }
  SelectKBest loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  EML_CHECK(loaded.fitted());
  EML_CHECK(loaded.get_support_mask() == best.get_support_mask());
  EML_CHECK(loaded.get_params().get_int("k", -1) == 2);
  for (Size j = 0; j < best.scores().size(); ++j)
    EML_CHECK_NEAR(loaded.scores()[j], best.scores()[j], 1e-12);
  const Mat a = best.transform(X);
  const Mat b = loaded.transform(X);
  EML_CHECK(a.rows() == b.rows() && a.cols() == b.cols());
  for (Index i = 0; i < a.rows(); ++i)
    for (Index j = 0; j < a.cols(); ++j) EML_CHECK_NEAR(a(i, j), b(i, j), 1e-12);

  VarianceThreshold vt(0.1);
  vt.fit(X);
  EML_CHECK(vt.get_support_mask().size() == 4);
  EML_CHECK(!vt.get_support_mask()[2]);  // constant column dropped
  const std::string vpath = "/tmp/opencode/eml_variance_threshold.eml";
  {
    BinaryWriter w(vpath);
    vt.save(w);
  }
  VarianceThreshold vt_loaded;
  {
    BinaryReader r(vpath);
    vt_loaded.load(r);
  }
  EML_CHECK(vt_loaded.get_support_mask() == vt.get_support_mask());
  EML_CHECK_NEAR(vt_loaded.get_params().get_real("threshold", -1), 0.1, 1e-12);
}

EML_TEST(feature_selection_requires_target) {
  Mat X{{1, 2}, {3, 4}, {5, 6}};
  SelectKBest best;
  EML_CHECK_THROWS(best.fit(X), ValueError);
  SelectPercentile perc;
  EML_CHECK_THROWS(perc.fit(X), ValueError);

  Labels y{0, 1, 0};
  best.fit(X, y);
  EML_CHECK_THROWS(best.transform(Mat{{1, 2, 3}}), ShapeError);
  best.set_param("k", 2);
  EML_CHECK(best.get_params().get_int("k", -1) == 2);
  best.set_param("k", std::string("all"));
  EML_CHECK(best.get_params().get_string("k", "") == "all");
  EML_CHECK_THROWS(best.set_param("k", 0), ValueError);
  EML_CHECK_THROWS(best.set_param("nope", 1), ValueError);

  SelectKBest unfitted;
  EML_CHECK_THROWS(unfitted.transform(X), NotFittedError);
  EML_CHECK_THROWS(unfitted.get_support_mask(), NotFittedError);
}
