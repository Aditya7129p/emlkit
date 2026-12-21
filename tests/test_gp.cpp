#include <cmath>
#include <memory>
#include <sstream>
#include <string>

#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/gaussian_process/gp.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

constexpr double kPi = 3.14159265358979323846;

Mat linspace(int n, double lo, double hi) {
  Mat X(n, 1);
  for (int i = 0; i < n; ++i) X(i, 0) = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
  return X;
}

Vec sine_target(const Mat& X) {
  Vec y(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) y[static_cast<Size>(i)] = std::sin(X(i, 0));
  return y;
}

}  // namespace

EML_TEST(gp_interpolates_sine) {
  const Mat X = linspace(14, 0.0, 2 * kPi);
  const Vec y = sine_target(X);

  GaussianProcessRegressor gp;
  gp.set_param("optimizer", false);
  gp.fit(X, y);
  EML_CHECK(gp.fitted());

  // Interpolation at the training points is (almost) exact.
  const Vec train_pred = gp.predict(X);
  for (Size i = 0; i < train_pred.size(); ++i) EML_CHECK_NEAR(train_pred[i], y[i], 1e-4);

  // Midpoints between the training points are predicted accurately too.
  Mat Xt(13, 1);
  for (int i = 0; i < 13; ++i) Xt(i, 0) = kPi / 13.0 * (2 * i + 1);
  const Vec truth = sine_target(Xt);
  Vec stddev;
  const Vec pred = gp.predict(Xt, stddev);
  for (Size i = 0; i < pred.size(); ++i) {
    EML_CHECK_NEAR(pred[i], truth[i], 0.1);
    EML_CHECK(stddev[i] >= 0);
    EML_CHECK(stddev[i] < 0.5);
  }
}

EML_TEST(gp_stddev_grows_away_from_training_data) {
  const Mat X = linspace(8, 0.0, 1.0);
  Vec y(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) y[static_cast<Size>(i)] = std::sin(3 * X(i, 0));

  GaussianProcessRegressor gp;
  gp.set_param("optimizer", false);
  gp.fit(X, y);

  Mat near(1, 1), far(1, 1);
  near(0, 0) = 0.5;
  far(0, 0) = 4.0;
  Vec sd_near, sd_far;
  gp.predict(near, sd_near);
  gp.predict(far, sd_far);

  EML_CHECK(sd_near[0] < 0.2);
  EML_CHECK(sd_far[0] > sd_near[0]);
  EML_CHECK(sd_far[0] > 0.9);

  Vec mean, sd;
  gp.predict(far, mean, sd);
  EML_CHECK(mean.size() == 1 && sd.size() == 1);
  EML_CHECK_NEAR(sd[0], sd_far[0], 1e-12);
}

EML_TEST(gp_optimizer_improves_marginal_likelihood) {
  const Mat X = linspace(20, 0.0, 2 * kPi);
  const Vec y = sine_target(X);

  GaussianProcessRegressor plain;
  plain.set_param("optimizer", false);
  plain.fit(X, y);

  GaussianProcessRegressor tuned;
  tuned.set_param("random_state", 0);
  tuned.fit(X, y);

  EML_CHECK(tuned.log_marginal_likelihood() >= plain.log_marginal_likelihood() - 1e-6);
  EML_CHECK(tuned.log_marginal_likelihood() > plain.log_marginal_likelihood() + 1e-3);

  // Restarts only search more starting points, so they cannot do worse.
  GaussianProcessRegressor restarted;
  restarted.set_param("random_state", 5);
  restarted.set_param("n_restarts_optimizer", 2);
  restarted.fit(X, y);
  EML_CHECK(restarted.log_marginal_likelihood() >= tuned.log_marginal_likelihood() - 1e-6);
}

EML_TEST(gp_save_load_roundtrip) {
  const Mat X = linspace(16, 0.0, 2 * kPi);
  const Vec y = sine_target(X);

  GaussianProcessRegressor gp;
  gp.set_param("normalize_y", true);
  gp.set_param("random_state", 3);
  gp.fit(X, y);

  std::ostringstream out;
  BinaryWriter writer(out);
  gp.save(writer);

  std::istringstream in(out.str());
  BinaryReader reader(in);
  GaussianProcessRegressor loaded;
  loaded.load(reader);

  EML_CHECK(loaded.fitted());
  EML_CHECK(loaded.get_params().get_string("kernel", "") == gp.get_params().get_string("kernel", ""));
  EML_CHECK(loaded.get_params().get_bool("normalize_y", false));
  EML_CHECK_NEAR(loaded.log_marginal_likelihood(), gp.log_marginal_likelihood(), 1e-12);

  const Mat Xt = linspace(9, -0.5, 2 * kPi + 0.5);
  Vec sd_a, sd_b;
  const Vec pa = gp.predict(Xt, sd_a);
  const Vec pb = loaded.predict(Xt, sd_b);
  for (Size i = 0; i < pa.size(); ++i) {
    EML_CHECK_NEAR(pa[i], pb[i], 1e-12);
    EML_CHECK_NEAR(sd_a[i], sd_b[i], 1e-12);
  }
}

EML_TEST(gp_param_validation) {
  GaussianProcessRegressor gp;
  EML_CHECK_THROWS(gp.predict(Mat(1, 1)), NotFittedError);
  EML_CHECK_THROWS(gp.log_marginal_likelihood(), NotFittedError);
  EML_CHECK_THROWS(gp.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(gp.set_param("kernel", std::string("poly")), ValueError);
  EML_CHECK_THROWS(gp.set_param("alpha", -1.0), ValueError);
  EML_CHECK_THROWS(gp.set_param("n_restarts_optimizer", -1), ValueError);

  gp.set_param("kernel", std::string("matern52"));
  EML_CHECK(gp.get_params().get_string("kernel", "") == "matern52");
  gp.set_param("alpha", 1e-6);
  EML_CHECK_NEAR(gp.get_params().get_real("alpha", 0), 1e-6, 1e-18);

  EML_CHECK_THROWS(gp.fit(Mat(3, 2), Vec(2)), ShapeError);
  EML_CHECK_THROWS(gp.fit(Mat(), Vec()), ValueError);
  EML_CHECK_THROWS(gp.fit(Mat(3, 0), Vec(3)), ValueError);
  EML_CHECK(!gp.fitted());

  EML_CHECK_THROWS(MaternKernel(2.0), ValueError);
  EML_CHECK_THROWS(RbfKernel(-1.0), ValueError);
  EML_CHECK_THROWS(make_kernel("poly"), ValueError);
}

EML_TEST(gp_clone_is_independent) {
  const Mat X = linspace(10, 0.0, 2.0);
  const Vec y = sine_target(X);
  GaussianProcessRegressor gp;
  gp.set_param("optimizer", false);
  gp.fit(X, y);

  std::unique_ptr<Configurable> copy = gp.clone();
  auto* cloned = dynamic_cast<GaussianProcessRegressor*>(copy.get());
  EML_CHECK(cloned != nullptr);
  cloned->set_param("alpha", 1e-3);
  EML_CHECK_NEAR(gp.get_params().get_real("alpha", 0), 1e-10, 1e-20);

  Mat Xt = linspace(4, 0.2, 1.8);
  const Vec a = gp.predict(Xt);
  const Vec b = cloned->predict(Xt);
  for (Size i = 0; i < a.size(); ++i) EML_CHECK_NEAR(a[i], b[i], 1e-12);
}

EML_TEST(gp_kernel_gradients_match_finite_differences) {
  Rng rng(11);
  Mat X(6, 2);
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j) X(i, j) = rng.normal();

  for (const char* name : {"rbf", "matern32", "matern52", "linear", "white"}) {
    std::unique_ptr<Kernel> kernel = make_kernel(name);
    Vec theta = kernel->log_params();
    for (auto& t : theta) t += 0.3;
    kernel->set_log_params(theta);

    // Cross covariance agrees with evaluate() when both arguments are X.
    const Mat K = kernel->evaluate(X);
    const Mat Kc = kernel->cross(X, X);
    for (Index i = 0; i < X.rows(); ++i)
      for (Index j = 0; j < X.rows(); ++j) EML_CHECK_NEAR(K(i, j), Kc(i, j), 1e-12);
    for (Index i = 0; i < X.rows(); ++i) EML_CHECK_NEAR(K(i, i), kernel->diag(X)[static_cast<Size>(i)], 1e-12);

    const std::vector<Mat> grads = kernel->gradients(X);
    EML_CHECK(grads.size() == theta.size());
    const Real eps = 1e-6;
    for (Size p = 0; p < theta.size(); ++p) {
      Vec plus = theta, minus = theta;
      plus[p] += eps;
      minus[p] -= eps;
      kernel->set_log_params(plus);
      const Mat Kp = kernel->evaluate(X);
      kernel->set_log_params(minus);
      const Mat Km = kernel->evaluate(X);
      kernel->set_log_params(theta);
      for (Index i = 0; i < X.rows(); ++i)
        for (Index j = 0; j < X.rows(); ++j) {
          const Real numeric = (Kp(i, j) - Km(i, j)) / (2 * eps);
          EML_CHECK_NEAR(grads[p](i, j), numeric, 1e-5 + 1e-4 * std::abs(numeric));
        }
    }
  }
}

EML_TEST(gp_normalize_y) {
  const Mat X = linspace(15, 0.0, 2 * kPi);
  Vec y = sine_target(X);
  for (auto& v : y) v = 10 + 3 * v;

  GaussianProcessRegressor gp;
  gp.set_param("normalize_y", true);
  gp.set_param("optimizer", false);
  gp.fit(X, y);
  EML_CHECK_NEAR(gp.y_mean(), 10.0, 0.5);
  EML_CHECK(gp.y_std() > 1.5);

  const Vec pred = gp.predict(X);
  for (Size i = 0; i < pred.size(); ++i) EML_CHECK_NEAR(pred[i], y[i], 1e-3);
}

EML_TEST(gp_matern_kernel_fits_sine) {
  const Mat X = linspace(16, 0.0, 2 * kPi);
  const Vec y = sine_target(X);
  for (const char* name : {"matern32", "matern52"}) {
    GaussianProcessRegressor gp;
    gp.set_param("kernel", std::string(name));
    gp.set_param("optimizer", false);
    gp.fit(X, y);
    EML_CHECK(gp.kernel().name() == name);
    const Vec pred = gp.predict(X);
    for (Size i = 0; i < pred.size(); ++i) EML_CHECK_NEAR(pred[i], y[i], 1e-4);
  }
}

EML_TEST(gp_sample_y_is_reproducible) {
  const Mat X = linspace(10, 0.0, 2.0);
  const Vec y = sine_target(X);
  GaussianProcessRegressor gp;
  gp.set_param("optimizer", false);
  gp.set_param("random_state", 7);
  gp.fit(X, y);

  Mat Xt = linspace(3, 0.2, 1.8);
  const Mat s1 = gp.sample_y(Xt, 5);
  const Mat s2 = gp.sample_y(Xt, 5);
  EML_CHECK(s1.rows() == 5 && s1.cols() == 3);
  for (Index i = 0; i < s1.rows(); ++i)
    for (Index j = 0; j < s1.cols(); ++j) {
      EML_CHECK(std::isfinite(s1(i, j)));
      EML_CHECK_NEAR(s1(i, j), s2(i, j), 0.0);
    }
  EML_CHECK_THROWS(gp.sample_y(Xt, 0), ValueError);
}
