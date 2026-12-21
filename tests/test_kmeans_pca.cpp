#include <cmath>

#include "eml/cluster/kmeans.hpp"
#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/decomposition/pca.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

void make_blobs(Index n, int k, Mat& X, Labels& y, std::uint64_t seed) {
  Rng rng(seed);
  X = Mat(n, 2);
  y.resize(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    const int c = static_cast<int>(i % k);
    const Real angle = 6.2831853 * c / k;
    X(i, 0) = 5 * std::cos(angle) + rng.normal();
    X(i, 1) = 5 * std::sin(angle) + rng.normal();
    y[static_cast<Size>(i)] = c;
  }
}

}  // namespace

EML_TEST(kmeans_recovers_blobs) {
  Mat X;
  Labels y;
  make_blobs(300, 3, X, y, 1);
  KMeans kmeans(3);
  kmeans.set_param("random_state", 0);
  kmeans.set_param("n_init", 3);
  const Labels labels = kmeans.fit_predict(X);
  EML_CHECK(metrics::adjusted_rand_score(y, labels) > 0.95);
  EML_CHECK(kmeans.inertia() > 0);
  EML_CHECK(kmeans.cluster_centers().rows() == 3);
  EML_CHECK(kmeans.n_iter() > 0);
  // predict agrees with fit labels
  const Labels again = kmeans.predict(X);
  EML_CHECK(metrics::adjusted_rand_score(labels, again) == 1.0);
  // transform gives k distances per sample
  const Mat dist = kmeans.transform(X);
  EML_CHECK(dist.rows() == 300 && dist.cols() == 3);
}

EML_TEST(kmeans_inertia_decreases_with_more_clusters) {
  Mat X;
  Labels y;
  make_blobs(200, 2, X, y, 2);
  KMeans k2(2);
  KMeans k5(5);
  k2.set_param("random_state", 0);
  k5.set_param("random_state", 0);
  k2.fit(X);
  k5.fit(X);
  EML_CHECK(k5.inertia() <= k2.inertia() * 1.05);
}

EML_TEST(kmeans_save_load) {
  Mat X;
  Labels y;
  make_blobs(100, 2, X, y, 3);
  KMeans kmeans(2);
  kmeans.set_param("random_state", 0);
  kmeans.fit(X);
  const std::string path = "/tmp/opencode/kmeans.eml";
  {
    BinaryWriter w(path);
    kmeans.save(w);
  }
  KMeans loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  const Labels a = kmeans.predict(X);
  const Labels b = loaded.predict(X);
  EML_CHECK(a == b);
  EML_CHECK_NEAR(kmeans.inertia(), loaded.inertia(), 1e-12);
}

EML_TEST(pca_variance_and_reconstruction) {
  Rng rng(4);
  Mat X(500, 3);
  for (Index i = 0; i < 500; ++i) {
    const Real a = rng.normal(), b = rng.normal(), c = rng.normal();
    X(i, 0) = 3 * a + 0.1 * c;
    X(i, 1) = 2 * a + b;
    X(i, 2) = 1 * a + 0.5 * c;
  }
  PCA pca(2);
  const Mat Z = pca.fit_transform(X);
  EML_CHECK(Z.cols() == 2);
  EML_CHECK(pca.explained_variance().size() == 2u);
  EML_CHECK(pca.explained_variance_ratio()[0] >= pca.explained_variance_ratio()[1]);
  EML_CHECK(pca.explained_variance_ratio()[0] > 0.8);
  // Reconstruct: only the top-2 subspace, error should be small.
  const Mat back = pca.inverse_transform(Z);
  EML_CHECK(metrics::r2_score(Vec(X.data(), X.data() + X.size()),
                              Vec(back.data(), back.data() + back.size())) > 0.95);
}

EML_TEST(pca_whiten) {
  Rng rng(5);
  Mat X(300, 4);
  for (Index i = 0; i < 300; ++i)
    for (Index j = 0; j < 4; ++j) X(i, j) = rng.normal() * (j + 1);
  PCA pca(3, true);
  const Mat Z = pca.fit_transform(X);
  for (Index c = 0; c < Z.cols(); ++c) {
    Real m = 0, v = 0;
    for (Index i = 0; i < Z.rows(); ++i) m += Z(i, c);
    m /= Z.rows();
    for (Index i = 0; i < Z.rows(); ++i) v += (Z(i, c) - m) * (Z(i, c) - m);
    v /= Z.rows();
    EML_CHECK_NEAR(v, 1.0, 0.1);
  }
}

EML_TEST(pca_save_load) {
  Rng rng(6);
  Mat X(100, 3);
  for (Index i = 0; i < 100; ++i)
    for (Index j = 0; j < 3; ++j) X(i, j) = rng.normal();
  PCA pca(2);
  pca.fit(X);
  const std::string path = "/tmp/opencode/pca.eml";
  {
    BinaryWriter w(path);
    pca.save(w);
  }
  PCA loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  const Mat a = pca.transform(X);
  const Mat b = loaded.transform(X);
  for (Index i = 0; i < a.rows(); ++i)
    for (Index j = 0; j < a.cols(); ++j) EML_CHECK_NEAR(a(i, j), b(i, j), 1e-12);
}
