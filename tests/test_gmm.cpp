#include <cmath>
#include <limits>

#include "eml/cluster/gmm.hpp"
#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

Mat draw_gmm(int n, const Mat& means, const std::vector<Mat>& covs, const Vec& weights, Rng& rng) {
  const Index d = means.cols();
  Mat out(n, d);
  Vec cumulative = weights;
  for (Size c = 1; c < cumulative.size(); ++c) cumulative[c] += cumulative[c - 1];
  std::vector<Mat> chols(covs.size());
  for (Size c = 0; c < covs.size(); ++c)
    if (!linalg::cholesky(covs[c], chols[c])) throw ValueError("test: bad covariance");
  Vec z(static_cast<Size>(d));
  for (int i = 0; i < n; ++i) {
    const Real u = rng.uniform() * cumulative.back();
    int c = 0;
    while (c + 1 < static_cast<int>(cumulative.size()) && cumulative[static_cast<Size>(c)] < u) ++c;
    for (Index j = 0; j < d; ++j) z[static_cast<Size>(j)] = rng.normal();
    for (Index a = 0; a < d; ++a) {
      Real v = means(c, a);
      for (Index b = 0; b <= a; ++b) v += chols[static_cast<Size>(c)](a, b) * z[static_cast<Size>(b)];
      out(i, a) = v;
    }
  }
  return out;
}

Mat spherical_cov(Real variance, Index d) {
  Mat cov = Mat::eye(d);
  for (Index i = 0; i < d; ++i) cov(i, i) = variance;
  return cov;
}

// Independent log-density computation from the stored parameters.
Vec manual_score_samples(const GaussianMixture& gmm, const Mat& X) {
  const auto& means = gmm.means();
  const auto& covs = gmm.covariances();
  const auto& weights = gmm.weights();
  const std::string type = gmm.covariance_type();
  const Index n = X.rows();
  const Index d = X.cols();
  const int k = static_cast<int>(means.rows());
  Vec out(static_cast<Size>(n), -std::numeric_limits<Real>::infinity());
  for (int c = 0; c < k; ++c) {
    const Mat& cov = covs[type == "tied" ? 0 : static_cast<Size>(c)];
    Mat L;
    if (!linalg::cholesky(cov, L)) throw ValueError("stored covariance is not positive definite");
    Real log_det = 0;
    for (Index a = 0; a < d; ++a) log_det += 2 * std::log(L(a, a));
    const Real log_w = std::log(weights[static_cast<Size>(c)]);
    for (Index i = 0; i < n; ++i) {
      Vec diff(static_cast<Size>(d));
      for (Index j = 0; j < d; ++j) diff[static_cast<Size>(j)] = X(i, j) - means(c, j);
      const Vec z = linalg::forward_substitution(L, diff);
      Real maha = 0;
      for (Real v : z) maha += v * v;
      const Real value = log_w - 0.5 * (static_cast<Real>(d) * 1.8378770664093454836 + log_det + maha);
      // log-sum-exp accumulate
      const Real m = std::max(out[static_cast<Size>(i)], value);
      out[static_cast<Size>(i)] =
          m + std::log(std::exp(out[static_cast<Size>(i)] - m) + std::exp(value - m));
    }
  }
  return out;
}

int expected_n_parameters(const GaussianMixture& gmm) {
  const int k = static_cast<int>(gmm.means().rows());
  const int d = static_cast<int>(gmm.means().cols());
  int count = k * d + (k - 1);
  const std::string& type = gmm.covariance_type();
  if (type == "full") count += k * d * (d + 1) / 2;
  else if (type == "tied") count += d * (d + 1) / 2;
  else if (type == "diag") count += k * d;
  else count += k;
  return count;
}

}  // namespace

EML_TEST(gmm_recovers_two_gaussians) {
  Rng rng(1);
  Mat means{{-4, 0}, {4, 0}};
  std::vector<Mat> covs{spherical_cov(0.5, 2), spherical_cov(0.5, 2)};
  Vec weights{0.5, 0.5};
  const Mat X = draw_gmm(2000, means, covs, weights, rng);
  GaussianMixture model(2, "full", 200, 1e-6, 3, 7);
  model.fit(X);
  EML_CHECK(model.fitted());
  EML_CHECK(model.converged());
  const Labels labels = model.predict(X);
  Labels truth(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) truth[static_cast<Size>(i)] = X(i, 0) > 0 ? 1 : 0;
  EML_CHECK(metrics::adjusted_rand_score(truth, labels) > 0.9);
  EML_CHECK_NEAR(std::abs(model.means()(0, 0)), 4.0, 0.5);
  EML_CHECK_NEAR(std::abs(model.means()(1, 0)), 4.0, 0.5);
  EML_CHECK_NEAR(model.weights()[0], 0.5, 0.08);
}

EML_TEST(gmm_diag_high_dim) {
  Rng rng(2);
  const Index d = 30;
  Mat means = Mat::zeros(2, d);
  for (Index j = 0; j < d; ++j) {
    means(0, j) = (j % 2 == 0) ? -1.5 : 1.5;
    means(1, j) = -means(0, j);
  }
  std::vector<Mat> covs(2);
  for (int c = 0; c < 2; ++c) {
    covs[static_cast<Size>(c)] = Mat(d, d, Real(0));
    for (Index j = 0; j < d; ++j) covs[static_cast<Size>(c)](j, j) = 0.3 + 0.1 * j;
  }
  const Mat X = draw_gmm(1500, means, covs, Vec{0.5, 0.5}, rng);
  GaussianMixture model(2, "diag", 200, 1e-6, 2, 3);
  model.fit(X);
  EML_CHECK(model.converged());
  EML_CHECK(model.covariances().size() == 2u);
  EML_CHECK(model.covariances()[0].rows() == 1 && model.covariances()[0].cols() == d);
  const Labels labels = model.predict(X);
  Labels truth(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) truth[static_cast<Size>(i)] = X(i, 0) > 0 ? 1 : 0;
  EML_CHECK(metrics::adjusted_rand_score(truth, labels) > 0.85);
}

EML_TEST(gmm_singular_covariance) {
  // Data exactly on a line: the covariance is rank deficient.
  Rng rng(3);
  Mat X(200, 3);
  for (Index i = 0; i < 200; ++i) {
    const Real t = rng.normal();
    X(i, 0) = t;
    X(i, 1) = 2 * t;
    X(i, 2) = -t;
  }
  GaussianMixture model(2, "full", 100, 1e-6, 2, 0, 1e-4);
  model.fit(X);
  EML_CHECK(std::isfinite(model.score(X)));
  for (const Mat& cov : model.covariances()) {
    Mat L;
    EML_CHECK(linalg::cholesky(cov, L));  // stored covariance is positive definite
  }
}

EML_TEST(gmm_duplicate_samples) {
  Rng rng(4);
  Mat X(400, 2);
  for (Index i = 0; i < 400; ++i) {
    const Real base = i % 2 ? 1.0 : -1.0;
    X(i, 0) = base + 1e-3 * rng.normal();
    X(i, 1) = base + 1e-3 * rng.normal();
  }
  GaussianMixture model(2, "full", 100, 1e-6, 2, 0);
  model.fit(X);
  EML_CHECK(std::isfinite(model.score(X)));
  const Mat proba = model.predict_proba(X);
  for (Index i = 0; i < proba.rows(); ++i) EML_CHECK_NEAR(proba(i, 0) + proba(i, 1), 1.0, 1e-9);
}

EML_TEST(gmm_imbalanced_clusters) {
  Rng rng(5);
  Mat X(1000, 2);
  for (Index i = 0; i < 1000; ++i) {
    if (i < 980) {
      X(i, 0) = 0.1 * rng.normal();
      X(i, 1) = 0.1 * rng.normal();
    } else {
      X(i, 0) = 10 + rng.normal();
      X(i, 1) = 10 + rng.normal();
    }
  }
  GaussianMixture model(2, "full", 200, 1e-6, 3, 0);
  model.fit(X);
  Real minor = std::min(model.weights()[0], model.weights()[1]);
  EML_CHECK(minor > 0.01);
  const Labels labels = model.predict(X);
  const int outlier_label = labels[999];
  int matches = 0;
  for (Index i = 980; i < 1000; ++i) matches += labels[static_cast<Size>(i)] == outlier_label ? 1 : 0;
  EML_CHECK(matches >= 18);
}

EML_TEST(gmm_one_component) {
  Rng rng(6);
  Mat X(500, 3);
  for (Index i = 0; i < 500; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = 2 + rng.normal();
  GaussianMixture model(1, "full", 100, 1e-8, 1, 0);
  model.fit(X);
  EML_CHECK_NEAR(model.weights()[0], 1.0, 1e-12);
  for (Index j = 0; j < 3; ++j) EML_CHECK_NEAR(model.means()(0, j), 2.0, 0.3);
  EML_CHECK(model.covariances().size() == 1u);
}

EML_TEST(gmm_more_components_than_clusters) {
  Rng rng(7);
  Mat X(300, 2);
  for (Index i = 0; i < 300; ++i) {
    X(i, 0) = (i < 150 ? -2 : 2) + 0.2 * rng.normal();
    X(i, 1) = (i < 150 ? -2 : 2) + 0.2 * rng.normal();
  }
  GaussianMixture model(5, "full", 100, 1e-5, 2, 0);
  model.fit(X);
  EML_CHECK(std::isfinite(model.lower_bound()));
  Real weight_sum = 0;
  for (Real w : model.weights()) weight_sum += w;
  EML_CHECK_NEAR(weight_sum, 1.0, 1e-9);
  EML_CHECK(std::isfinite(model.bic(X)));
}

EML_TEST(gmm_feature_magnitudes) {
  for (Real scale : {Real(1e-8), Real(1), Real(1e8)}) {
    Rng rng(8);
    Mat X(400, 2);
    for (Index i = 0; i < 400; ++i) {
      const Real shift = i < 200 ? -1 : 1;
      X(i, 0) = scale * (shift + rng.normal());
      X(i, 1) = scale * (shift + rng.normal());
    }
    GaussianMixture model(2, "full", 100, 1e-6, 2, 0);
    model.fit(X);
    EML_CHECK(std::isfinite(model.score(X)));
    for (const Mat& cov : model.covariances()) {
      Mat L;
      EML_CHECK(linalg::cholesky(cov, L));
      for (Index a = 0; a < cov.rows(); ++a) EML_CHECK(cov(a, a) > 0);
    }
  }
}

EML_TEST(gmm_reproducible_with_seed) {
  Rng rng(9);
  Mat X(500, 2);
  for (Index i = 0; i < 500; ++i) {
    const Real shift = i < 250 ? -3 : 3;
    X(i, 0) = shift + rng.normal();
    X(i, 1) = -shift + rng.normal();
  }
  GaussianMixture a(3, "full", 100, 1e-5, 3, 42);
  GaussianMixture b(3, "full", 100, 1e-5, 3, 42);
  a.fit(X);
  b.fit(X);
  EML_CHECK_NEAR(a.lower_bound(), b.lower_bound(), 1e-12);
  for (Index i = 0; i < a.means().rows(); ++i)
    for (Index j = 0; j < a.means().cols(); ++j) EML_CHECK_NEAR(a.means()(i, j), b.means()(i, j), 1e-12);
  EML_CHECK(a.predict(X) == b.predict(X));
}

EML_TEST(gmm_save_load_identical) {
  Rng rng(10);
  Mat X(600, 3);
  for (Index i = 0; i < 600; ++i) {
    const Real shift = i % 3;
    for (Index j = 0; j < 3; ++j) X(i, j) = shift + rng.normal();
  }
  GaussianMixture model(3, "full", 100, 1e-6, 2, 5, 1e-8);
  model.fit(X);

  const std::string path = "/tmp/opencode/gmm_roundtrip.eml";
  {
    BinaryWriter w(path);
    model.save(w);
  }
  GaussianMixture loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  EML_CHECK(model.predict(X) == loaded.predict(X));
  EML_CHECK_NEAR(model.score(X), loaded.score(X), 1e-12);
  EML_CHECK_NEAR(model.bic(X), loaded.bic(X), 1e-12);
  const Mat pa = model.predict_proba(X), pb = loaded.predict_proba(X);
  for (Index i = 0; i < pa.rows(); ++i)
    for (Index j = 0; j < pa.cols(); ++j) EML_CHECK_NEAR(pa(i, j), pb(i, j), 1e-12);
  for (Size c = 0; c < model.covariances().size(); ++c)
    for (Index i = 0; i < model.covariances()[c].rows(); ++i)
      for (Index j = 0; j < model.covariances()[c].cols(); ++j)
        EML_CHECK_NEAR(model.covariances()[c](i, j), loaded.covariances()[c](i, j), 1e-15);
}

EML_TEST(gmm_stored_parameters_are_self_consistent) {
  // The stored covariance, its Cholesky factor, score_samples() and bic()
  // must all describe the same fitted distribution.
  Rng rng(11);
  Mat means{{-2, 1, 0}, {3, -1, 2}};
  std::vector<Mat> covs{Mat{{1.0, 0.3, 0.1}, {0.3, 0.8, 0.0}, {0.1, 0.0, 0.5}},
                       Mat{{0.7, -0.2, 0.0}, {-0.2, 1.2, 0.4}, {0.0, 0.4, 0.9}}};
  const Mat X = draw_gmm(800, means, covs, Vec{0.4, 0.6}, rng);
  GaussianMixture model(2, "full", 200, 1e-8, 2, 1, 1e-9);
  model.fit(X);

  const Vec stored_scores = model.score_samples(X);
  const Vec independent = manual_score_samples(model, X);
  for (Index i = 0; i < X.rows(); ++i) EML_CHECK_NEAR(stored_scores[static_cast<Size>(i)], independent[static_cast<Size>(i)], 1e-8);

  // bic = -2 loglik + k log(n) with the documented parameter count.
  Real total = 0;
  for (Real v : stored_scores) total += v;
  const Real expected_bic = -2 * total + expected_n_parameters(model) * std::log(static_cast<Real>(X.rows()));
  EML_CHECK_NEAR(model.bic(X), expected_bic, 1e-6);
  EML_CHECK_NEAR(model.aic(X), -2 * total + 2 * expected_n_parameters(model), 1e-6);
  EML_CHECK_NEAR(model.score(X), total / static_cast<Real>(X.rows()), 1e-12);
}

EML_TEST(gmm_spherical_and_tied) {
  Rng rng(17);
  const Mat X = draw_gmm(600, Mat{{-3, 0}, {3, 0}}, {spherical_cov(1, 2), spherical_cov(2, 2)},
                         Vec{0.5, 0.5}, rng);
  Labels truth(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) truth[static_cast<Size>(i)] = X(i, 0) > 0 ? 1 : 0;

  GaussianMixture spherical(2, "spherical", 100, 1e-5, 2, 0);
  spherical.fit(X);
  EML_CHECK(spherical.covariances().size() == 2u);
  for (const auto& cov : spherical.covariances()) EML_CHECK(cov.rows() == 1 && cov.cols() == 1);
  EML_CHECK(metrics::adjusted_rand_score(truth, spherical.predict(X)) > 0.8);
  EML_CHECK(std::isfinite(spherical.score(X)));

  GaussianMixture tied(2, "tied", 100, 1e-5, 2, 0);
  tied.fit(X);
  EML_CHECK(tied.covariances().size() == 1u);
  EML_CHECK(tied.covariances()[0].rows() == 2 && tied.covariances()[0].cols() == 2);
  EML_CHECK(std::isfinite(tied.score(X)));
  EML_CHECK(std::isfinite(tied.bic(X)));

  for (GaussianMixture* model : {&spherical, &tied}) {
    const Mat drawn = model->sample(50, 7);
    EML_CHECK(drawn.rows() == 50 && drawn.cols() == 2);
    EML_CHECK(std::isfinite(model->score(drawn)));
    const auto precisions = model->precisions();
    EML_CHECK(!precisions.empty());
  }
}

EML_TEST(gmm_reg_covar_roundtrip) {
  Rng rng(12);
  Mat X = draw_gmm(300, Mat{{0, 0}, {5, 5}}, {spherical_cov(1, 2), spherical_cov(1, 2)}, Vec{0.5, 0.5}, rng);
  GaussianMixture model(2, "full", 50, 1e-4, 1, 0);
  EML_CHECK(model.get_params().get_real("reg_covar", -1) == 1e-6);
  model.set_param("reg_covar", 1e-2);
  EML_CHECK_NEAR(model.get_params().get_real("reg_covar", -1), 1e-2, 1e-15);
  model.fit(X);
  // Every covariance diagonal includes the regularization.
  for (const Mat& cov : model.covariances())
    for (Index a = 0; a < cov.rows(); ++a) EML_CHECK(cov(a, a) >= 1e-2);
}

EML_TEST(gmm_precisions_match_covariances) {
  Rng rng(13);
  const Mat X = draw_gmm(400, Mat{{0, 0}, {4, 0}}, {spherical_cov(1, 2), spherical_cov(0.5, 2)}, Vec{0.5, 0.5}, rng);
  GaussianMixture model(2, "full", 100, 1e-5, 2, 0);
  model.fit(X);
  const auto precisions = model.precisions();
  EML_CHECK(precisions.size() == model.covariances().size());
  for (Size c = 0; c < precisions.size(); ++c) {
    Mat prod;
    linalg::gemm(model.covariances()[c], precisions[c], prod);
    for (Index i = 0; i < prod.rows(); ++i)
      for (Index j = 0; j < prod.cols(); ++j) EML_CHECK_NEAR(prod(i, j), i == j ? 1.0 : 0.0, 1e-9);
  }
}

EML_TEST(gmm_sample_shapes_and_seeds) {
  Rng rng(14);
  const Mat X = draw_gmm(500, Mat{{0, 0}, {6, 6}}, {spherical_cov(1, 2), spherical_cov(0.5, 2)}, Vec{0.3, 0.7}, rng);
  GaussianMixture model(2, "full", 100, 1e-5, 2, 0);
  model.fit(X);
  const Mat a = model.sample(100, 123);
  const Mat b = model.sample(100, 123);
  EML_CHECK(a.rows() == 100 && a.cols() == 2);
  for (Index i = 0; i < a.rows(); ++i)
    for (Index j = 0; j < a.cols(); ++j) EML_CHECK(a(i, j) == b(i, j));
  EML_CHECK(std::isfinite(model.score(a)));
}

EML_TEST(gmm_warm_start_improves_or_keeps_likelihood) {
  Rng rng(15);
  Mat X = draw_gmm(400, Mat{{-3, 0}, {3, 0}, {0, 3}}, {spherical_cov(1, 2), spherical_cov(1, 2), spherical_cov(1, 2)}, Vec{0.33, 0.33, 0.34}, rng);
  GaussianMixture model(3, "full", 30, 1e-6, 1, 0);
  model.fit(X);
  const Real first = model.lower_bound();
  model.set_param("warm_start", true);
  model.fit(X);
  EML_CHECK(model.lower_bound() >= first - 1e-6);
}

EML_TEST(gmm_init_random_works) {
  Rng rng(16);
  Mat X = draw_gmm(400, Mat{{-3, 0}, {3, 0}}, {spherical_cov(0.5, 2), spherical_cov(0.5, 2)}, Vec{0.5, 0.5}, rng);
  GaussianMixture model(2, "full", 100, 1e-5, 2, 0);
  model.set_param("init_params", "random");
  model.fit(X);
  EML_CHECK(std::isfinite(model.score(X)));
  EML_CHECK(model.predict(X).size() == static_cast<Size>(X.rows()));
}

EML_TEST(gmm_invalid_params) {
  Mat X = Mat::zeros(10, 2);
  EML_CHECK_THROWS(GaussianMixture(0).fit(X), ValueError);
  EML_CHECK_THROWS(GaussianMixture(2, "banded").fit(X), ValueError);
  EML_CHECK_THROWS(GaussianMixture(2, "full", 0).fit(X), ValueError);
  {
    GaussianMixture model(2);
    model.set_param("reg_covar", -1.0);
    EML_CHECK_THROWS(model.fit(X), ValueError);
  }
  {
    GaussianMixture model(2);
    model.set_param("init_params", "nope");
    EML_CHECK_THROWS(model.fit(X), ValueError);
  }
  EML_CHECK_THROWS(GaussianMixture(20).fit(X), ValueError);  // more components than samples
}
