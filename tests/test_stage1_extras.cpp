#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>
#include <vector>

#include "eml/cluster/meanshift.hpp"
#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/decomposition/kernel_pca.hpp"
#include "eml/decomposition/pca.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/neighbors/knn.hpp"
#include "eml/svm/one_class_svm.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

Mat make_blobs(Index per_cluster, const std::vector<std::pair<Real, Real>>& centers, Real spread,
               std::uint64_t seed, Labels& y) {
  Rng rng(seed);
  const Index k = static_cast<Index>(centers.size());
  Mat X(per_cluster * k, 2);
  y.resize(static_cast<Size>(per_cluster * k));
  Index row = 0;
  for (Index c = 0; c < k; ++c) {
    for (Index i = 0; i < per_cluster; ++i, ++row) {
      X(row, 0) = centers[static_cast<Size>(c)].first + spread * rng.normal();
      X(row, 1) = centers[static_cast<Size>(c)].second + spread * rng.normal();
      y[static_cast<Size>(row)] = static_cast<Label>(c);
    }
  }
  return X;
}

void make_rings(Index per_class, Mat& X, Labels& y, std::uint64_t seed) {
  Rng rng(seed);
  X = Mat(2 * per_class, 2);
  y.resize(static_cast<Size>(2 * per_class));
  for (Index i = 0; i < per_class; ++i) {
    const Real angle = rng.uniform(0, 6.283185307179586);
    const Real r = 0.5 + 0.12 * rng.normal();
    X(i, 0) = r * std::cos(angle);
    X(i, 1) = r * std::sin(angle);
    y[static_cast<Size>(i)] = 0;
  }
  for (Index i = 0; i < per_class; ++i) {
    const Real angle = rng.uniform(0, 6.283185307179586);
    const Real r = 2.5 + 0.12 * rng.normal();
    X(per_class + i, 0) = r * std::cos(angle);
    X(per_class + i, 1) = r * std::sin(angle);
    y[static_cast<Size>(per_class + i)] = 1;
  }
}

template <class T>
T save_load_roundtrip(const T& model) {
  std::ostringstream out;
  BinaryWriter writer(out);
  model.save(writer);
  std::istringstream in(out.str());
  BinaryReader reader(in);
  T loaded;
  loaded.load(reader);
  return loaded;
}

Real column_variance(const Mat& Z, Index col, int ddof = 1) {
  Real mean = 0;
  for (Index i = 0; i < Z.rows(); ++i) mean += Z(i, col);
  mean /= static_cast<Real>(Z.rows());
  Real s = 0;
  for (Index i = 0; i < Z.rows(); ++i) {
    const Real d = Z(i, col) - mean;
    s += d * d;
  }
  return s / static_cast<Real>(Z.rows() - ddof);
}

/// |mean(class 0) - mean(class 1)| / pooled std of one projected component.
Real class_separation(const Mat& Z, const Labels& y, Index col) {
  Real mean[2] = {0, 0};
  Index count[2] = {0, 0};
  for (Index i = 0; i < Z.rows(); ++i) {
    const int c = y[static_cast<Size>(i)] == 0 ? 0 : 1;
    mean[c] += Z(i, col);
    ++count[c];
  }
  for (int c = 0; c < 2; ++c) mean[c] /= static_cast<Real>(count[c]);
  Real var[2] = {0, 0};
  for (Index i = 0; i < Z.rows(); ++i) {
    const int c = y[static_cast<Size>(i)] == 0 ? 0 : 1;
    const Real d = Z(i, col) - mean[c];
    var[c] += d * d;
  }
  for (int c = 0; c < 2; ++c) var[c] /= static_cast<Real>(count[c]);
  const Real pooled = std::sqrt((var[0] + var[1]) / 2);
  return pooled > 0 ? std::abs(mean[0] - mean[1]) / pooled : 0;
}

Real squared_row_distance(const Mat& Z, Index i, Index j) {
  Real d = 0;
  for (Index c = 0; c < Z.cols(); ++c) {
    const Real diff = Z(i, c) - Z(j, c);
    d += diff * diff;
  }
  return d;
}

int count_label(const Labels& labels, Label value) {
  return static_cast<int>(std::count(labels.begin(), labels.end(), value));
}

}  // namespace

// ---------------------------------------------------------------------------
// MeanShift
// ---------------------------------------------------------------------------

EML_TEST(meanshift_recovers_blobs) {
  Labels y;
  const Mat X = make_blobs(60, {{0, 0}, {8, 0}, {0, 8}}, 0.3, 21, y);
  MeanShift model;
  model.set_param("bandwidth", 1.5);
  const Labels labels = model.fit_predict(X);
  EML_CHECK(labels.size() == static_cast<Size>(X.rows()));
  EML_CHECK(model.cluster_centers().rows() == 3);
  EML_CHECK(model.cluster_centers().cols() == 2);
  EML_CHECK(metrics::adjusted_rand_score(y, labels) > 0.9);
  EML_CHECK_NEAR(model.bandwidth(), 1.5, 1e-12);
  EML_CHECK(model.n_iter() > 0);
  for (Label l : labels) EML_CHECK(l >= 0 && l < 3);
  // predict assigns the same clusters as fit.
  EML_CHECK(model.predict(X) == labels);
}

EML_TEST(meanshift_estimates_bandwidth) {
  // 1D points 0, 1, 3, 6, 10: the pairwise distances are
  // 1,2,3,3,4,5,6,7,9,10 so the median is (4 + 5) / 2 = 4.5.
  Mat X(5, 1);
  const Real values[5] = {0, 1, 3, 6, 10};
  for (Index i = 0; i < 5; ++i) X(i, 0) = values[i];
  MeanShift estimated;
  estimated.fit(X);
  EML_CHECK_NEAR(estimated.bandwidth(), 4.5, 1e-6);

  // An explicit bandwidth is used verbatim.
  MeanShift explicit_bw;
  explicit_bw.set_param("bandwidth", 2.0);
  explicit_bw.fit(X);
  EML_CHECK_NEAR(explicit_bw.bandwidth(), 2.0, 1e-12);

  MeanShift bad;
  bad.set_param("bandwidth", 0.0);
  EML_CHECK_THROWS(bad.fit(X), ValueError);
  MeanShift bad_iter;
  bad_iter.set_param("max_iter", 0);
  EML_CHECK_THROWS(bad_iter.fit(X), ValueError);
  MeanShift bad_freq;
  bad_freq.set_param("min_bin_freq", 0);
  EML_CHECK_THROWS(bad_freq.fit(X), ValueError);
}

EML_TEST(meanshift_bin_seeding) {
  Labels y;
  const Mat X = make_blobs(50, {{0, 0}, {10, 0}, {0, 10}}, 0.25, 22, y);
  MeanShift plain;
  plain.set_param("bandwidth", 1.0);
  const Labels a = plain.fit_predict(X);

  MeanShift binned;
  binned.set_param("bandwidth", 1.0);
  binned.set_param("bin_seeding", true);
  binned.set_param("min_bin_freq", 2);
  const Labels b = binned.fit_predict(X);

  EML_CHECK(binned.cluster_centers().rows() == 3);
  EML_CHECK(metrics::adjusted_rand_score(y, a) > 0.9);
  EML_CHECK(metrics::adjusted_rand_score(y, b) > 0.9);
  EML_CHECK(metrics::adjusted_rand_score(a, b) > 0.9);
}

EML_TEST(meanshift_cluster_all_false) {
  Labels y;
  const Mat X = make_blobs(40, {{0, 0}, {6, 0}}, 0.3, 23, y);

  MeanShift with_noise;
  with_noise.set_param("bandwidth", 1.0);
  with_noise.set_param("cluster_all", false);
  with_noise.fit(X);
  // An unseen point far from every mode is reported as noise.
  EML_CHECK(with_noise.predict(Mat{{30, 30}})[0] == -1);
  EML_CHECK(with_noise.predict(Mat{{0, 0}})[0] >= 0);

  MeanShift assign_all;
  assign_all.set_param("bandwidth", 1.0);
  assign_all.fit(X);
  EML_CHECK(assign_all.predict(Mat{{30, 30}})[0] >= 0);
}

EML_TEST(meanshift_save_load) {
  Labels y;
  const Mat X = make_blobs(30, {{0, 0}, {5, 5}}, 0.25, 24, y);
  MeanShift model;
  model.set_param("bandwidth", 1.2);
  model.set_param("bin_seeding", true);
  model.fit(X);

  const MeanShift loaded = save_load_roundtrip(model);
  EML_CHECK(loaded.labels() == model.labels());
  EML_CHECK(loaded.predict(X) == model.predict(X));
  EML_CHECK_NEAR(loaded.bandwidth(), model.bandwidth(), 1e-12);
  EML_CHECK(loaded.cluster_centers().rows() == model.cluster_centers().rows());
  EML_CHECK(loaded.get_params().get_bool("bin_seeding", false));
  EML_CHECK_NEAR(loaded.get_params().get_real("bandwidth", 0), 1.2, 1e-12);
  EML_CHECK_THROWS(model.set_param("nope", 1), ValueError);
}

// ---------------------------------------------------------------------------
// KernelPCA
// ---------------------------------------------------------------------------

EML_TEST(kernel_pca_separates_rings) {
  Mat X;
  Labels y;
  make_rings(120, X, y, 31);

  PCA linear(1);
  const Mat Zl = linear.fit_transform(X);
  KernelPCA kernel(1, "rbf", 1.0);
  const Mat Zk = kernel.fit_transform(X);

  const Real sep_linear = class_separation(Zl, y, 0);
  const Real sep_kernel = class_separation(Zk, y, 0);
  EML_CHECK(sep_kernel > 1.5);
  EML_CHECK(sep_linear < 0.5);
  EML_CHECK(sep_kernel > 3 * sep_linear);
}

EML_TEST(kernel_pca_projection_is_centered) {
  Rng rng(36);
  Mat X(100, 3);
  for (Index i = 0; i < 100; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
  KernelPCA kpca(4, "rbf", 0.7);
  const Mat Z = kpca.fit_transform(X);
  EML_CHECK(Z.rows() == 100 && Z.cols() == 4);
  // The centered training kernel has zero row sums, so every projection has
  // exactly zero mean on the training data.
  for (Index c = 0; c < Z.cols(); ++c) {
    Real mean = 0;
    for (Index i = 0; i < Z.rows(); ++i) mean += Z(i, c);
    EML_CHECK_NEAR(mean / static_cast<Real>(Z.rows()), 0.0, 1e-9);
  }
  // A nearest neighbor classifier on the kernel projection separates rings.
  Mat rings;
  Labels y;
  make_rings(80, rings, y, 37);
  KernelPCA ring_kpca(2, "rbf", 1.0);
  const Mat Zr = ring_kpca.fit_transform(rings);
  KNeighborsClassifier knn(5);
  knn.fit(Zr, y);
  EML_CHECK(metrics::accuracy_score(y, knn.predict(Zr)) > 0.95);
}

EML_TEST(kernel_pca_linear_matches_pca) {
  Rng rng(32);
  Mat X(120, 3);
  for (Index i = 0; i < 120; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
  PCA pca(2);
  const Mat Zp = pca.fit_transform(X);
  KernelPCA kpca(2, "linear");
  const Mat Zk = kpca.fit_transform(X);
  // Same subspace up to a rotation/sign: compare pairwise distances.
  for (Index i = 0; i < X.rows(); i += 7)
    for (Index j = 0; j < X.rows(); j += 11) {
      const Real dp = squared_row_distance(Zp, i, j);
      const Real dk = squared_row_distance(Zk, i, j);
      EML_CHECK_NEAR(dk, dp, 1e-6 * (1 + dp));
    }
}

EML_TEST(kernel_pca_whiten) {
  Rng rng(33);
  Mat X(200, 4);
  for (Index i = 0; i < 200; ++i)
    for (Index j = 0; j < 4; ++j) X(i, j) = rng.normal();

  KernelPCA plain(3, "rbf", 0.5);
  const Mat Z = plain.fit_transform(X);
  for (Index c = 0; c < 3; ++c) {
    const Real expected = plain.eigenvalues()[static_cast<Size>(c)] / (X.rows() - 1);
    EML_CHECK_NEAR(column_variance(Z, c), expected, 1e-8);
  }

  KernelPCA whitened(3, "rbf", 0.5, 3, 1, true);
  const Mat Zw = whitened.fit_transform(X);
  for (Index c = 0; c < 3; ++c) EML_CHECK_NEAR(column_variance(Zw, c), 1.0, 1e-5);

  // Explained variance ratios are descending and sum to at most one.
  Real ratio_sum = 0;
  for (Size c = 0; c < 3; ++c) {
    ratio_sum += whitened.explained_variance_ratio()[c];
    if (c > 0)
      EML_CHECK(whitened.explained_variance_ratio()[c] <=
                whitened.explained_variance_ratio()[c - 1]);
  }
  EML_CHECK(ratio_sum > 0 && ratio_sum <= 1 + 1e-9);
}

EML_TEST(kernel_pca_save_load_and_params) {
  Rng rng(34);
  Mat X(80, 2);
  for (Index i = 0; i < 80; ++i)
    for (Index j = 0; j < 2; ++j) X(i, j) = rng.normal();
  KernelPCA kpca(2, "poly", 0.5, 2, 1.0);
  kpca.fit(X);
  const Mat Z = kpca.transform(X);

  const KernelPCA loaded = save_load_roundtrip(kpca);
  const Mat Zl = loaded.transform(X);
  EML_CHECK(Zl.rows() == Z.rows() && Zl.cols() == Z.cols());
  for (Index i = 0; i < Z.rows(); ++i)
    for (Index j = 0; j < Z.cols(); ++j) EML_CHECK_NEAR(Z(i, j), Zl(i, j), 1e-12);

  const ParamMap params = loaded.get_params();
  EML_CHECK(params.get_string("kernel", "") == "poly");
  EML_CHECK(params.get_int("degree", 0) == 2);
  EML_CHECK_NEAR(params.get_real("coef0", 0), 1.0, 1e-15);
  EML_CHECK_NEAR(params.get_real("gamma", 0), 0.5, 1e-15);
  EML_CHECK(params.get_int("n_components", 0) == 2);
  EML_CHECK(!params.get_bool("whiten", true));
  EML_CHECK_NEAR(loaded.gamma_resolved(), 0.5, 1e-15);

  EML_CHECK_THROWS(kpca.inverse_transform(Z), NotSupportedError);
  EML_CHECK_THROWS(kpca.set_param("nope", 1), ValueError);
  EML_CHECK_THROWS(kpca.set_param("gamma", -1.0), ValueError);
  EML_CHECK_THROWS(kpca.set_param("gamma", "nope"), ValueError);

  KernelPCA unfitted;
  EML_CHECK_THROWS(unfitted.transform(X), NotFittedError);

  KernelPCA bad_kernel;
  bad_kernel.set_param("kernel", "nope");
  EML_CHECK_THROWS(bad_kernel.fit(X), ValueError);
  KernelPCA empty;
  EML_CHECK_THROWS(empty.fit(Mat()), ValueError);
}

EML_TEST(kernel_pca_gamma_modes) {
  Rng rng(35);
  Mat X(50, 3);
  for (Index i = 0; i < 50; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
  KernelPCA auto_gamma;
  auto_gamma.set_param("gamma", "auto");
  auto_gamma.fit(X);
  EML_CHECK_NEAR(auto_gamma.gamma_resolved(), 1.0 / 3, 1e-12);
  EML_CHECK(auto_gamma.get_params().get_string("gamma", "") == "auto");

  KernelPCA scale_gamma;
  scale_gamma.fit(X);  // default "scale"
  EML_CHECK(scale_gamma.gamma_resolved() > 0);
  EML_CHECK(scale_gamma.get_params().get_string("gamma", "") == "scale");

  // n_components defaults to every component.
  EML_CHECK(scale_gamma.eigenvalues().size() == 50u);
  EML_CHECK(scale_gamma.eigenvectors().cols() == 50);
}

// ---------------------------------------------------------------------------
// OneClassSVM
// ---------------------------------------------------------------------------

EML_TEST(one_class_svm_flags_outliers) {
  Rng rng(41);
  Mat X(200, 2);
  for (Index i = 0; i < 200; ++i)
    for (Index j = 0; j < 2; ++j) X(i, j) = rng.normal();

  OneClassSVM model(0.1);
  model.set_param("gamma", 0.5);
  model.set_param("tol", 1e-8);
  model.fit(X);

  Mat probe{{1, 0}, {0, 1}, {-1, 0}, {0.7, 0.7}, {8, 8}, {-9, 7}};
  const Labels pred = model.predict(probe);
  for (Index i = 0; i < 4; ++i) EML_CHECK(pred[static_cast<Size>(i)] == 1);
  EML_CHECK(pred[4] == -1);
  EML_CHECK(pred[5] == -1);

  const Vec dec = model.decision_function(probe);
  for (Index i = 0; i < 4; ++i) EML_CHECK(dec[static_cast<Size>(i)] > 0);
  EML_CHECK(dec[4] < 0 && dec[5] < 0);

  // On the training set roughly nu of the samples are flagged.
  const int flagged = count_label(model.predict(X), -1);
  EML_CHECK(flagged <= 40);
  EML_CHECK(!model.support_vectors().empty());
  EML_CHECK(model.support_vectors().cols() == 2);
  EML_CHECK(model.dual_coef().size() == static_cast<Size>(model.support_vectors().rows()));
  EML_CHECK(model.n_iter() > 0);
}

EML_TEST(one_class_svm_nu_effect) {
  Rng rng(42);
  Mat X(200, 2);
  for (Index i = 0; i < 200; ++i)
    for (Index j = 0; j < 2; ++j) X(i, j) = rng.normal();

  OneClassSVM loose(0.05);
  loose.set_param("gamma", 0.5);
  loose.fit(X);
  OneClassSVM tight(0.5);
  tight.set_param("gamma", 0.5);
  tight.fit(X);

  const int n_loose = count_label(loose.predict(X), -1);
  const int n_tight = count_label(tight.predict(X), -1);
  EML_CHECK(n_tight > n_loose);
  EML_CHECK(n_tight >= 60);   // roughly nu * n
  EML_CHECK(n_loose <= 40);
  EML_CHECK(tight.support_vectors().rows() >= loose.support_vectors().rows());
}

EML_TEST(one_class_svm_decision_function_monotone) {
  Rng rng(43);
  Mat X(150, 2);
  for (Index i = 0; i < 150; ++i)
    for (Index j = 0; j < 2; ++j) X(i, j) = 0.5 * rng.normal();
  OneClassSVM model(0.2, "rbf", 1.0);
  model.fit(X);

  Real mean0 = 0, mean1 = 0;
  for (Index i = 0; i < X.rows(); ++i) {
    mean0 += X(i, 0);
    mean1 += X(i, 1);
  }
  mean0 /= X.rows();
  mean1 /= X.rows();
  Mat grid(4, 2);
  for (Index r = 0; r < 4; ++r) {
    grid(r, 0) = mean0 + 2 * static_cast<Real>(r);
    grid(r, 1) = mean1;
  }
  const Vec dec = model.decision_function(grid);
  for (Index r = 1; r < 4; ++r) EML_CHECK(dec[static_cast<Size>(r)] < dec[static_cast<Size>(r - 1)]);
  const Vec scores = model.score_samples(grid);
  for (Index r = 0; r < 4; ++r)
    EML_CHECK_NEAR(scores[static_cast<Size>(r)] - model.offset(), dec[static_cast<Size>(r)], 1e-12);
  EML_CHECK(model.predict(Mat{{mean0, mean1}})[0] == 1);
  EML_CHECK(model.predict(Mat{{mean0 + 50, mean1}})[0] == -1);
}

EML_TEST(one_class_svm_save_load) {
  Rng rng(44);
  Mat X(120, 2);
  for (Index i = 0; i < 120; ++i)
    for (Index j = 0; j < 2; ++j) X(i, j) = rng.normal();
  OneClassSVM model(0.2, "rbf", 0.7);
  model.fit(X);

  const OneClassSVM loaded = save_load_roundtrip(model);
  const Vec a = model.decision_function(X);
  const Vec b = loaded.decision_function(X);
  for (Size i = 0; i < a.size(); ++i) EML_CHECK_NEAR(a[i], b[i], 1e-12);
  EML_CHECK(loaded.predict(X) == model.predict(X));
  EML_CHECK_NEAR(loaded.offset(), model.offset(), 1e-12);
  EML_CHECK_NEAR(loaded.gamma_resolved(), 0.7, 1e-15);
  EML_CHECK(loaded.support_vectors().rows() == model.support_vectors().rows());
  EML_CHECK(loaded.get_params().get_string("kernel", "") == "rbf");
  EML_CHECK_NEAR(loaded.get_params().get_real("nu", 0), 0.2, 1e-15);
}

EML_TEST(one_class_svm_parameter_validation) {
  OneClassSVM model;
  EML_CHECK(model.name() == "one_class_svm");
  EML_CHECK_THROWS(model.set_param("nope", 1), ValueError);

  Mat X{{0, 0}, {1, 1}, {2, 2}, {1, 0}};
  model.set_param("nu", 0.0);
  EML_CHECK_THROWS(model.fit(X), ValueError);
  model.set_param("nu", 1.5);
  EML_CHECK_THROWS(model.fit(X), ValueError);
  model.set_param("nu", 0.5);
  model.set_param("kernel", "nope");
  EML_CHECK_THROWS(model.fit(X), ValueError);
  model.set_param("kernel", "rbf");
  EML_CHECK_THROWS(model.set_param("gamma", -1.0), ValueError);
  EML_CHECK_THROWS(model.set_param("gamma", "nope"), ValueError);
  model.set_param("gamma", "auto");
  model.set_param("tol", 0.0);
  EML_CHECK_THROWS(model.fit(X), ValueError);
  model.set_param("tol", 1e-3);

  EML_CHECK_THROWS(model.predict(X), NotFittedError);
  EML_CHECK_THROWS(model.decision_function(X), NotFittedError);
  EML_CHECK_THROWS(model.score_samples(X), NotFittedError);

  model.fit(X);
  Mat bad(1, 3);
  EML_CHECK_THROWS(model.predict(bad), ShapeError);

  const std::unique_ptr<Configurable> cloned = model.clone();
  EML_CHECK(cloned->name() == "one_class_svm");
  EML_CHECK_NEAR(cloned->get_params().get_real("nu", 0), 0.5, 1e-15);
}
