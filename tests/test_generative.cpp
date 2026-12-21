#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "eml/cluster/gmm.hpp"
#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/discriminant/discriminant.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/naive_bayes/naive_bayes.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

struct Blobs {
  Mat X;
  Labels y;
};

/// `per_class` isotropic gaussian samples around every 2D center.
Blobs make_blobs(int per_class, const std::vector<std::pair<Real, Real>>& centers, Real spread,
                 std::uint64_t seed, const std::vector<int>& class_labels = {}) {
  Rng rng(seed);
  const int k = static_cast<int>(centers.size());
  Blobs b;
  b.X = Mat(per_class * k, 2);
  b.y.resize(static_cast<Size>(per_class) * static_cast<Size>(k));
  Index row = 0;
  for (int c = 0; c < k; ++c) {
    for (int i = 0; i < per_class; ++i, ++row) {
      b.X(row, 0) = centers[static_cast<Size>(c)].first + spread * rng.normal();
      b.X(row, 1) = centers[static_cast<Size>(c)].second + spread * rng.normal();
      b.y[static_cast<Size>(row)] =
          class_labels.empty() ? c : class_labels[static_cast<Size>(c)];
    }
  }
  return b;
}

template <class Model>
void check_param_roundtrip(const Model& model) {
  Model copy;
  const ParamMap params = model.get_params();
  for (const auto& [key, value] : params.values()) copy.set_param(key, value);
  EML_CHECK(copy.get_params().to_string() == model.get_params().to_string());
  EML_CHECK_THROWS(copy.set_param("not_a_real_parameter", 1), ValueError);
}

template <class Model>
void check_save_load(const Model& model, const Mat& X, const std::string& path) {
  {
    BinaryWriter writer(path);
    model.save(writer);
  }
  Model restored;
  EML_CHECK(!restored.fitted());
  {
    BinaryReader reader(path);
    restored.load(reader);
  }
  EML_CHECK(restored.fitted());
  EML_CHECK(model.predict(X) == restored.predict(X));
  const Mat expected = model.predict_proba(X);
  const Mat actual = restored.predict_proba(X);
  EML_CHECK(expected.rows() == actual.rows());
  EML_CHECK(expected.cols() == actual.cols());
  for (Index i = 0; i < expected.rows(); ++i)
    for (Index j = 0; j < expected.cols(); ++j) EML_CHECK_NEAR(actual(i, j), expected(i, j), 1e-9);
}

void check_proba_sane(const Mat& proba, Index n_samples, int n_classes) {
  EML_CHECK(proba.rows() == n_samples);
  EML_CHECK(proba.cols() == n_classes);
  for (Index i = 0; i < proba.rows(); ++i) {
    Real sum = 0;
    for (Index c = 0; c < proba.cols(); ++c) {
      EML_CHECK(proba(i, c) >= 0);
      EML_CHECK(proba(i, c) <= 1);
      sum += proba(i, c);
    }
    EML_CHECK_NEAR(sum, 1.0, 1e-9);
  }
}

/// Fraction of samples that fall in the majority predicted cluster of their
/// true group (clusters are unlabeled, so plain accuracy is meaningless).
Real cluster_purity(const Labels& truth, const Labels& predicted) {
  std::map<int, std::map<int, int>> table;
  for (Size i = 0; i < truth.size(); ++i) table[truth[i]][predicted[i]] += 1;
  int correct = 0;
  for (const auto& [group, row] : table) {
    int best = 0;
    for (const auto& [cluster, count] : row) best = std::max(best, count);
    correct += best;
  }
  return static_cast<Real>(correct) / static_cast<Real>(truth.size());
}

}  // namespace

// --- GaussianNB -------------------------------------------------------------

EML_TEST(gaussian_nb_separable_and_nan_aware) {
  const Blobs b = make_blobs(120, {{0, 0}, {4, 3}}, 0.8, 11, {7, 42});
  GaussianNB model;
  model.fit(b.X, b.y);
  EML_CHECK(model.classes().size() == 2);
  EML_CHECK(model.classes()[0] == 7);
  EML_CHECK(model.classes()[1] == 42);
  EML_CHECK(metrics::accuracy_score(b.y, model.predict(b.X)) > 0.95);
  check_proba_sane(model.predict_proba(b.X), b.X.rows(), 2);

  // NaN feature values are ignored while fitting and predicting.
  Mat X_nan = b.X;
  X_nan(0, 0) = kNaN;
  X_nan(5, 1) = kNaN;
  GaussianNB nan_model;
  nan_model.fit(X_nan, b.y);
  Mat X_query = b.X;
  X_query(0, 1) = kNaN;
  EML_CHECK(metrics::accuracy_score(b.y, nan_model.predict(X_query)) > 0.95);
}

EML_TEST(gaussian_nb_params_and_persistence) {
  const Blobs b = make_blobs(80, {{0, 0}, {3, 3}}, 1.0, 12);
  GaussianNB model(1e-3);
  check_param_roundtrip(model);
  model.fit(b.X, b.y);
  check_save_load(model, b.X, "/tmp/opencode/eml_generative_gaussian_nb.eml");
}

// --- MultinomialNB ----------------------------------------------------------

EML_TEST(multinomial_nb_counts) {
  Mat X{{5, 1, 0}, {4, 2, 0}, {0, 1, 5}, {0, 2, 4}};
  Labels y{0, 0, 1, 1};
  MultinomialNB model;
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) == 1.0);
  check_proba_sane(model.predict_proba(X), X.rows(), 2);

  Mat negative{{-1, 0}, {2, 1}};
  MultinomialNB strict;
  EML_CHECK_THROWS(strict.fit(negative, Labels{0, 1}), ValueError);
}

EML_TEST(multinomial_nb_params_and_persistence) {
  Mat X{{5, 1, 0}, {4, 2, 0}, {0, 1, 5}, {0, 2, 4}};
  Labels y{0, 0, 1, 1};
  MultinomialNB model(0.5, false);
  model.set_param("class_prior", std::string("0.3,0.7"));
  check_param_roundtrip(model);
  model.fit(X, y);
  check_save_load(model, X, "/tmp/opencode/eml_generative_multinomial_nb.eml");
}

// --- BernoulliNB ------------------------------------------------------------

EML_TEST(bernoulli_nb_presence) {
  Mat X{{1, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 1, 1}};
  Labels y{0, 0, 0, 1, 1, 1};
  BernoulliNB model;
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) == 1.0);
  check_proba_sane(model.predict_proba(X), X.rows(), 2);

  BernoulliNB thresholded(1.0, 0.5);
  Mat Xv{{0.2, 0.9}, {0.9, 0.1}, {0.2, 0.9}, {0.9, 0.1}};
  Labels yv{0, 1, 0, 1};
  thresholded.fit(Xv, yv);
  EML_CHECK(metrics::accuracy_score(yv, thresholded.predict(Xv)) == 1.0);
}

EML_TEST(bernoulli_nb_params_and_persistence) {
  Mat X{{1, 0, 0}, {1, 0, 1}, {0, 1, 0}, {0, 1, 1}};
  Labels y{0, 0, 1, 1};
  BernoulliNB model(2.0, 0.25, false);
  check_param_roundtrip(model);
  model.fit(X, y);
  check_save_load(model, X, "/tmp/opencode/eml_generative_bernoulli_nb.eml");
}

// --- LinearDiscriminantAnalysis --------------------------------------------

EML_TEST(linear_discriminant_analysis_separable) {
  const Blobs b = make_blobs(100, {{0, 0}, {3, 2}, {6, 0}}, 0.9, 21);
  LinearDiscriminantAnalysis model;
  model.fit(b.X, b.y);
  EML_CHECK(metrics::accuracy_score(b.y, model.predict(b.X)) > 0.95);
  check_proba_sane(model.predict_proba(b.X), b.X.rows(), 3);
  EML_CHECK(model.means().rows() == 3);
  EML_CHECK(model.means().cols() == 2);
  EML_CHECK(model.covariance().rows() == 2);

  LinearDiscriminantAnalysis reduced(0.1, 1);
  reduced.fit(b.X, b.y);
  EML_CHECK(metrics::accuracy_score(b.y, reduced.predict(b.X)) > 0.9);
  EML_CHECK(reduced.projection().cols() == 1);

  LinearDiscriminantAnalysis cold;
  EML_CHECK_THROWS(cold.predict(b.X), NotFittedError);
}

EML_TEST(linear_discriminant_analysis_params_and_persistence) {
  const Blobs b = make_blobs(80, {{0, 0}, {3, 2}}, 1.0, 22);
  LinearDiscriminantAnalysis model(0.05, 1);
  check_param_roundtrip(model);
  model.fit(b.X, b.y);
  check_save_load(model, b.X, "/tmp/opencode/eml_generative_lda.eml");
}

// --- QuadraticDiscriminantAnalysis ----------------------------------------

EML_TEST(quadratic_discriminant_analysis_separable) {
  Rng rng(31);
  const int per_class = 150;
  Mat X(2 * per_class, 2);
  Labels y(static_cast<Size>(2 * per_class));
  for (int i = 0; i < per_class; ++i) {
    X(i, 0) = rng.normal() * 0.6;
    X(i, 1) = 1.0 + rng.normal() * 0.6;
    y[static_cast<Size>(i)] = 0;
    X(per_class + i, 0) = 4.0 + rng.normal() * 1.5;
    X(per_class + i, 1) = 4.0 + rng.normal() * 1.5;
    y[static_cast<Size>(per_class + i)] = 1;
  }
  QuadraticDiscriminantAnalysis model(0.01);
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
  check_proba_sane(model.predict_proba(X), X.rows(), 2);
  EML_CHECK(model.covariances().size() == 2);
}

EML_TEST(quadratic_discriminant_analysis_params_and_persistence) {
  const Blobs b = make_blobs(80, {{0, 0}, {4, 2}}, 1.2, 32);
  QuadraticDiscriminantAnalysis model(0.05);
  check_param_roundtrip(model);
  model.fit(b.X, b.y);
  check_save_load(model, b.X, "/tmp/opencode/eml_generative_qda.eml");
}

// --- GaussianMixture --------------------------------------------------------

EML_TEST(gaussian_mixture_full_clusters) {
  const Blobs b = make_blobs(120, {{0, 0}, {5, 5}, {-5, 5}}, 0.8, 41);
  GaussianMixture model(3, "full", 200, 1e-6, 3, 7);
  model.fit(b.X);
  EML_CHECK(model.fitted());
  EML_CHECK(model.weights().size() == 3);
  EML_CHECK(model.means().rows() == 3);
  EML_CHECK(model.means().cols() == 2);
  EML_CHECK(model.covariances().size() == 3);
  Real weight_sum = 0;
  for (Real w : model.weights()) weight_sum += w;
  EML_CHECK_NEAR(weight_sum, 1.0, 1e-9);
  EML_CHECK(cluster_purity(b.y, model.predict(b.X)) > 0.95);
  check_proba_sane(model.predict_proba(b.X), b.X.rows(), 3);

  const Vec samples = model.score_samples(b.X);
  EML_CHECK(samples.size() == static_cast<Size>(b.X.rows()));
  Real mean = 0;
  for (Real v : samples) {
    EML_CHECK(std::isfinite(v));
    mean += v;
  }
  mean /= static_cast<Real>(samples.size());
  EML_CHECK_NEAR(model.score(b.X), mean, 1e-10);
  EML_CHECK(std::isfinite(model.lower_bound()));
  EML_CHECK(std::isfinite(model.bic(b.X)));
  EML_CHECK(std::isfinite(model.aic(b.X)));
  EML_CHECK(model.bic(b.X) > model.aic(b.X));
}

EML_TEST(gaussian_mixture_diag_clusters) {
  const Blobs b = make_blobs(100, {{0, 0}, {4, 4}}, 0.7, 42);
  GaussianMixture model(2, "diag", 200, 1e-6, 2, 3);
  model.fit(b.X);
  EML_CHECK(model.get_params().get_string("covariance_type", "") == "diag");
  EML_CHECK(model.covariances().size() == 2);
  EML_CHECK(model.covariances()[0].rows() == 1);
  EML_CHECK(model.covariances()[0].cols() == 2);
  EML_CHECK(cluster_purity(b.y, model.predict(b.X)) > 0.95);
  check_proba_sane(model.predict_proba(b.X), b.X.rows(), 2);
}

EML_TEST(gaussian_mixture_params_and_persistence) {
  GaussianMixture params(4, "diag", 50, 1e-4, 2, 3);
  check_param_roundtrip(params);

  const Blobs b = make_blobs(80, {{0, 0}, {4, 4}}, 0.8, 43);
  GaussianMixture model(2, "full", 200, 1e-6, 2, 5);
  model.fit(b.X);
  check_save_load(model, b.X, "/tmp/opencode/eml_generative_gmm.eml");

  GaussianMixture restored;
  {
    BinaryReader reader("/tmp/opencode/eml_generative_gmm.eml");
    restored.load(reader);
  }
  const Vec expected = model.score_samples(b.X);
  const Vec actual = restored.score_samples(b.X);
  EML_CHECK(expected.size() == actual.size());
  for (Size i = 0; i < expected.size(); ++i) EML_CHECK_NEAR(actual[i], expected[i], 1e-9);
}

// --- shared validation ------------------------------------------------------

EML_TEST(generative_input_validation) {
  GaussianNB nb;
  EML_CHECK_THROWS(nb.predict(Mat{{1, 2}}), NotFittedError);
  EML_CHECK_THROWS(nb.fit(Mat{{1, 2}}, Labels{0, 1}), ShapeError);

  MultinomialNB multinomial;
  EML_CHECK_THROWS(multinomial.fit(Mat{{1, -2}}, Labels{0}), ValueError);

  GaussianMixture empty(0);
  EML_CHECK_THROWS(empty.fit(Mat{{1, 2}, {3, 4}}), ValueError);

  GaussianMixture bad_type(2, "banded");
  EML_CHECK_THROWS(bad_type.fit(Mat{{1, 2}, {3, 4}}), ValueError);
}
