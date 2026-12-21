#include <cmath>
#include <utility>

#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/neural_network/mlp.hpp"
#include "eml/svm/svm.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

std::pair<Mat, Labels> make_blobs(int n, int k, std::uint64_t seed, Real spread = 0.7,
                                 int label_offset = 0) {
  Rng rng(seed);
  Mat X(n, 2);
  Labels y(static_cast<Size>(n));
  for (int i = 0; i < n; ++i) {
    const int c = i % k;
    const Real angle = 6.283185307179586 * static_cast<Real>(c) / static_cast<Real>(k);
    X(i, 0) = 3 * std::cos(angle) + spread * rng.normal();
    X(i, 1) = 3 * std::sin(angle) + spread * rng.normal();
    y[static_cast<Size>(i)] = c + label_offset;
  }
  return {X, y};
}

template <class Model>
void save_model(const Model& model, const std::string& path) {
  BinaryWriter writer(path);
  model.save(writer);
}

template <class Model>
void load_model(Model& model, const std::string& path) {
  BinaryReader reader(path);
  model.load(reader);
}

}  // namespace

// ---------------------------------------------------------------------------
// LinearSVC
// ---------------------------------------------------------------------------

EML_TEST(linear_svc_binary_and_multiclass) {
  {
    const auto [X, y] = make_blobs(200, 2, 1);
    LinearSVC model;
    model.fit(X, y);
    EML_CHECK(model.fitted());
    EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
    EML_CHECK(model.classes().size() == 2);
    EML_CHECK(model.coef().rows() == 1);
  }
  {
    // Arbitrary labels must be preserved.
    const auto [X, y] = make_blobs(300, 3, 2, 0.7, 7);
    LinearSVC model;
    model.fit(X, y);
    const Labels pred = model.predict(X);
    EML_CHECK(metrics::accuracy_score(y, pred) > 0.9);
    for (int label : pred) EML_CHECK(label >= 7 && label <= 9);
  }
}

EML_TEST(linear_svc_hinge_loss) {
  const auto [X, y] = make_blobs(200, 2, 3);
  LinearSVC model;
  model.set_param("loss", std::string("hinge"));
  model.set_param("C", 10.0);
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
}

EML_TEST(linear_svc_param_validation) {
  const auto [X, y] = make_blobs(50, 2, 4);
  LinearSVC model;
  EML_CHECK_THROWS(model.set_param("nope", 1), ValueError);
  EML_CHECK_THROWS(model.predict(X), NotFittedError);
  EML_CHECK_THROWS(model.predict_proba(X), NotSupportedError);
  model.set_param("loss", std::string("bogus"));
  EML_CHECK_THROWS(model.fit(X, y), ValueError);
}

EML_TEST(linear_svc_save_load) {
  const auto [X, y] = make_blobs(120, 3, 5);
  LinearSVC model;
  model.fit(X, y);
  const std::string path = "/tmp/opencode/eml_linear_svc.bin";
  save_model(model, path);
  LinearSVC loaded;
  load_model(loaded, path);
  const Labels a = model.predict(X);
  const Labels b = loaded.predict(X);
  EML_CHECK(a == b);
  EML_CHECK(loaded.get_params().get_int("max_iter", 0) == 1000);
}

// ---------------------------------------------------------------------------
// SVC
// ---------------------------------------------------------------------------

EML_TEST(svc_rbf_solves_xor) {
  Mat X{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  Labels y{0, 1, 1, 0};
  SVC model(10.0);
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) == 1.0);
  const Mat dec = model.decision_function(X);
  EML_CHECK(dec.rows() == 4 && dec.cols() == 1);
  const Mat proba = model.predict_proba(X);
  EML_CHECK(proba.rows() == 4 && proba.cols() == 2);
  for (Index i = 0; i < proba.rows(); ++i) {
    EML_CHECK_NEAR(proba(i, 0) + proba(i, 1), 1.0, 1e-9);
    EML_CHECK((proba(i, 1) > proba(i, 0)) == (y[static_cast<Size>(i)] == 1));
  }
}

EML_TEST(svc_multiclass_and_probabilities) {
  const auto [X, y] = make_blobs(300, 3, 6, 0.7, 3);
  SVC model(10.0);
  model.fit(X, y);
  const Labels pred = model.predict(X);
  EML_CHECK(metrics::accuracy_score(y, pred) > 0.9);
  const Mat proba = model.predict_proba(X);
  EML_CHECK(proba.rows() == X.rows() && proba.cols() == 3);
  for (Index i = 0; i < proba.rows(); ++i) {
    Real sum = 0;
    Index best = 0;
    for (Index c = 0; c < proba.cols(); ++c) {
      sum += proba(i, c);
      if (proba(i, c) > proba(i, best)) best = c;
    }
    EML_CHECK_NEAR(sum, 1.0, 1e-9);
    EML_CHECK(model.classes()[static_cast<Size>(best)] == pred[static_cast<Size>(i)]);
  }
}

EML_TEST(svc_kernels_and_params) {
  const auto [X, y] = make_blobs(160, 2, 7);
  {
    SVC model(1.0, "linear");
    model.fit(X, y);
    EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
  }
  {
    SVC model(10.0, "poly");
    model.set_param("degree", 2);
    model.set_param("coef0", 1.0);
    model.fit(X, y);
    EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
  }
  {
    SVC model(10.0);
    model.set_param("gamma", 0.5);  // numeric gamma
    model.fit(X, y);
    EML_CHECK_NEAR(model.gamma_resolved(), 0.5, 1e-12);
    EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.95);
  }
  SVC bad;
  EML_CHECK_THROWS(bad.set_param("nope", 1), ValueError);
  EML_CHECK_THROWS(bad.set_param("gamma", std::string("bogus")), ValueError);
  bad.set_param("kernel", std::string("bogus"));
  EML_CHECK_THROWS(bad.fit(X, y), ValueError);
}

EML_TEST(svc_save_load) {
  const auto [X, y] = make_blobs(120, 3, 8);
  SVC model(5.0);
  model.fit(X, y);
  const std::string path = "/tmp/opencode/eml_svc.bin";
  save_model(model, path);
  SVC loaded;
  load_model(loaded, path);
  const Labels a = model.predict(X);
  const Labels b = loaded.predict(X);
  EML_CHECK(a == b);
  const Mat pa = model.predict_proba(X);
  const Mat pb = loaded.predict_proba(X);
  for (Index i = 0; i < pa.rows(); ++i)
    for (Index j = 0; j < pa.cols(); ++j) EML_CHECK_NEAR(pa(i, j), pb(i, j), 1e-12);
}

// ---------------------------------------------------------------------------
// SVR
// ---------------------------------------------------------------------------

EML_TEST(svr_fits_linear_and_nonlinear) {
  const std::string path = "/tmp/opencode/eml_svr.bin";
  {
    Rng rng(9);
    Mat X(80, 1);
    Vec y(80);
    for (Index i = 0; i < 80; ++i) {
      X(i, 0) = rng.uniform(-3, 3);
      y[static_cast<Size>(i)] = 2 * X(i, 0) + 1;
    }
    SVR model(10.0, 0.05, "linear");
    model.fit(X, y);
    EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.95);
  }
  {
    Rng rng(10);
    Mat X(100, 1);
    Vec y(100);
    for (Index i = 0; i < 100; ++i) {
      X(i, 0) = rng.uniform(-3, 3);
      y[static_cast<Size>(i)] = std::sin(2 * X(i, 0)) + 0.02 * rng.normal();
    }
    SVR model(10.0, 0.05);
    model.set_param("gamma", 0.5);
    model.fit(X, y);
    EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.9);
    EML_CHECK(model.n_support_vectors() > 0);

    save_model(model, path);
    SVR loaded;
    load_model(loaded, path);
    const Vec a = model.predict(X);
    const Vec b = loaded.predict(X);
    for (Size i = 0; i < a.size(); ++i) EML_CHECK_NEAR(a[i], b[i], 1e-12);
  }
  SVR bad;
  EML_CHECK_THROWS(bad.predict(Mat(2, 1)), NotFittedError);
  EML_CHECK_THROWS(bad.set_param("nope", 1), ValueError);
}

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

EML_TEST(mlp_classifier_solves_xor) {
  Mat X{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  Labels y{0, 1, 1, 0};
  MLPClassifier model;
  model.set_param("hidden_layer_sizes", std::string("8"));
  model.set_param("activation", std::string("tanh"));
  model.set_param("max_iter", 3000);
  model.set_param("tol", 1e-6);
  model.set_param("random_state", 0);
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) == 1.0);
  const Mat proba = model.predict_proba(X);
  for (Index i = 0; i < proba.rows(); ++i) EML_CHECK_NEAR(proba(i, 0) + proba(i, 1), 1.0, 1e-9);
  EML_CHECK(!model.loss_curve().empty());
}

EML_TEST(mlp_classifier_multiclass) {
  const auto [X, y] = make_blobs(300, 3, 11);
  MLPClassifier model;
  model.set_param("hidden_layer_sizes", std::string("32"));
  model.set_param("max_iter", 300);
  model.set_param("random_state", 1);
  model.fit(X, y);
  EML_CHECK(metrics::accuracy_score(y, model.predict(X)) > 0.9);
  const Mat proba = model.predict_proba(X);
  EML_CHECK(proba.cols() == 3);
  for (Index i = 0; i < proba.rows(); ++i) {
    Real sum = 0;
    for (Index c = 0; c < proba.cols(); ++c) sum += proba(i, c);
    EML_CHECK_NEAR(sum, 1.0, 1e-9);
  }
}

EML_TEST(mlp_regressor_fits_curve) {
  Rng rng(12);
  Mat X(100, 1);
  Vec y(100);
  for (Index i = 0; i < 100; ++i) {
    X(i, 0) = rng.uniform(-3, 3);
    y[static_cast<Size>(i)] = std::sin(X(i, 0));
  }
  MLPRegressor model;
  model.set_param("hidden_layer_sizes", std::string("32,16"));
  model.set_param("activation", std::string("tanh"));
  model.set_param("learning_rate_init", 0.01);
  model.set_param("max_iter", 2000);
  model.set_param("random_state", 2);
  model.fit(X, y);
  EML_CHECK(metrics::r2_score(y, model.predict(X)) > 0.9);
}

EML_TEST(mlp_param_validation) {
  const auto [X, y] = make_blobs(50, 2, 13);
  MLPClassifier model;
  EML_CHECK_THROWS(model.set_param("nope", 1), ValueError);
  EML_CHECK_THROWS(model.predict(X), NotFittedError);

  MLPClassifier bad_hidden;
  bad_hidden.set_param("hidden_layer_sizes", std::string("abc"));
  EML_CHECK_THROWS(bad_hidden.fit(X, y), ValueError);

  MLPClassifier bad_activation;
  bad_activation.set_param("activation", std::string("bogus"));
  EML_CHECK_THROWS(bad_activation.fit(X, y), ValueError);

  MLPClassifier bad_solver;
  bad_solver.set_param("solver", std::string("bogus"));
  EML_CHECK_THROWS(bad_solver.fit(X, y), ValueError);

  MLPRegressor reg;
  reg.set_param("hidden_layer_sizes", std::string("8"));
  reg.set_param("max_iter", 20);
  reg.set_param("random_state", 0);
  Vec y_reg(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) y_reg[static_cast<Size>(i)] = X(i, 0) - X(i, 1);
  reg.fit(X, y_reg);
  const std::string path = "/tmp/opencode/eml_mlp_reg.bin";
  save_model(reg, path);
  MLPRegressor loaded;
  load_model(loaded, path);
  const Vec a = reg.predict(X);
  const Vec b = loaded.predict(X);
  for (Size i = 0; i < a.size(); ++i) EML_CHECK_NEAR(a[i], b[i], 1e-12);
}

EML_TEST(mlp_classifier_save_load) {
  const auto [X, y] = make_blobs(120, 3, 14);
  MLPClassifier model;
  model.set_param("hidden_layer_sizes", std::string("16,8"));
  model.set_param("max_iter", 50);
  model.set_param("random_state", 3);
  model.fit(X, y);
  const std::string path = "/tmp/opencode/eml_mlp_clf.bin";
  save_model(model, path);
  MLPClassifier loaded;
  load_model(loaded, path);
  EML_CHECK(model.predict(X) == loaded.predict(X));
  const Mat pa = model.predict_proba(X);
  const Mat pb = loaded.predict_proba(X);
  for (Index i = 0; i < pa.rows(); ++i)
    for (Index j = 0; j < pa.cols(); ++j) EML_CHECK_NEAR(pa(i, j), pb(i, j), 1e-12);
}
