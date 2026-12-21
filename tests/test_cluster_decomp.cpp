#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "eml/cluster/agglomerative.hpp"
#include "eml/cluster/dbscan.hpp"
#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/decomposition/nmf.hpp"
#include "eml/decomposition/truncated_svd.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

struct Blobs {
  Mat X;
  Labels y;
};

Blobs make_blobs(const std::vector<int>& counts, const std::vector<std::array<Real, 2>>& centers,
                 Real spread, std::uint64_t seed) {
  Rng rng(seed);
  Index n = 0;
  for (int c : counts) n += c;
  Blobs blobs;
  blobs.X = Mat(n, 2);
  blobs.y.resize(static_cast<Size>(n));
  Index row = 0;
  for (Size c = 0; c < counts.size(); ++c) {
    for (int i = 0; i < counts[c]; ++i, ++row) {
      blobs.X(row, 0) = centers[c][0] + spread * rng.normal();
      blobs.X(row, 1) = centers[c][1] + spread * rng.normal();
      blobs.y[static_cast<Size>(row)] = static_cast<Label>(c);
    }
  }
  return blobs;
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

Real relative_frobenius(const Mat& A, const Mat& B) {
  Real diff = 0, norm = 0;
  for (Index i = 0; i < A.size(); ++i) {
    const Real d = A[i] - B[i];
    diff += d * d;
    norm += A[i] * A[i];
  }
  return norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

}  // namespace

EML_TEST(dbscan_blobs_and_noise) {
  const Blobs blobs = make_blobs({40, 40, 40}, {{0, 0}, {6, 0}, {0, 6}}, 0.3, 7);
  const Index n = blobs.X.rows();
  Mat X(n + 2, 2);
  for (Index i = 0; i < n; ++i) {
    X(i, 0) = blobs.X(i, 0);
    X(i, 1) = blobs.X(i, 1);
  }
  X(n, 0) = 50;
  X(n, 1) = 50;
  X(n + 1, 0) = -40;
  X(n + 1, 1) = 30;

  DBSCAN model(1.0, 5);
  const Labels pred = model.fit_predict(X);
  EML_CHECK(pred.size() == static_cast<Size>(X.rows()));
  EML_CHECK(pred[static_cast<Size>(n)] == -1);
  EML_CHECK(pred[static_cast<Size>(n + 1)] == -1);
  EML_CHECK(model.n_clusters() == 3);

  const Labels head(pred.begin(), pred.begin() + n);
  EML_CHECK_NEAR(metrics::adjusted_rand_score(blobs.y, head), 1.0, 1e-12);
  EML_CHECK(!model.core_sample_indices().empty());
  for (Label idx : model.core_sample_indices()) EML_CHECK(pred[static_cast<Size>(idx)] >= 0);

  const DBSCAN loaded = save_load_roundtrip(model);
  EML_CHECK(loaded.labels() == model.labels());
  EML_CHECK(loaded.core_sample_indices() == model.core_sample_indices());
  EML_CHECK(loaded.n_clusters() == model.n_clusters());
  EML_CHECK_NEAR(loaded.get_params().get_real("eps", 0), 1.0, 1e-15);
  EML_CHECK(loaded.get_params().get_int("min_samples", 0) == 5);
}

EML_TEST(agglomerative_recovers_blobs) {
  const Blobs blobs = make_blobs({30, 30, 30}, {{0, 0}, {8, 0}, {0, 8}}, 0.4, 11);
  for (const std::string linkage : {"ward", "complete", "average", "single"}) {
    AgglomerativeClustering model(3, linkage);
    const Labels pred = model.fit_predict(blobs.X);
    EML_CHECK(pred.size() == blobs.X.rows());
    EML_CHECK_NEAR(metrics::adjusted_rand_score(blobs.y, pred), 1.0, 1e-12);
    EML_CHECK(model.children().rows() == blobs.X.rows() - 3);
    EML_CHECK(model.merge_distances().size() == static_cast<Size>(blobs.X.rows() - 3));
    for (Label l : pred) EML_CHECK(l >= 0 && l < 3);
  }
}

EML_TEST(agglomerative_edges_and_persistence) {
  const Blobs blobs = make_blobs({20, 20}, {{0, 0}, {5, 5}}, 0.3, 12);

  AgglomerativeClustering one(1);
  const Labels all = one.fit_predict(blobs.X);
  for (Label l : all) EML_CHECK(l == 0);

  AgglomerativeClustering every(static_cast<int>(blobs.X.rows()));
  const Labels distinct = every.fit_predict(blobs.X);
  for (Index i = 0; i < blobs.X.rows(); ++i)
    EML_CHECK(distinct[static_cast<Size>(i)] == static_cast<Label>(i));

  AgglomerativeClustering model(2, "average");
  model.fit(blobs.X);
  const AgglomerativeClustering loaded = save_load_roundtrip(model);
  EML_CHECK(loaded.labels() == model.labels());
  EML_CHECK(loaded.get_params().get_string("linkage", "") == "average");
  EML_CHECK(loaded.children().rows() == model.children().rows());
  for (Index i = 0; i < model.children().size(); ++i)
    EML_CHECK(loaded.children()[i] == model.children()[i]);
}

EML_TEST(nmf_low_rank_reconstruction) {
  Rng rng(3);
  const Index n = 60, p = 40, k = 2;
  Mat Wt(n, k), Ht(k, p);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < k; ++j) Wt(i, j) = rng.uniform(0.5, 1.5);
  for (Index i = 0; i < k; ++i)
    for (Index j = 0; j < p; ++j) Ht(i, j) = rng.uniform(0.5, 1.5);
  Mat X;
  linalg::gemm(Wt, Ht, X);
  Real x_norm = 0;
  for (Index i = 0; i < X.size(); ++i) x_norm += X[i] * X[i];
  x_norm = std::sqrt(x_norm);

  NMF model(k, "nndsvd", 500, 1e-8, 0, 42);
  model.fit(X);
  EML_CHECK(model.fitted());
  EML_CHECK(model.components().rows() == k && model.components().cols() == p);
  EML_CHECK(model.reconstruction_err() / x_norm < 0.02);
  for (Index i = 0; i < model.components().size(); ++i) EML_CHECK(model.components()[i] >= 0);

  // More iterations of the multiplicative updates never increase the error.
  NMF short_model(k, "random", 3, 0, 0, 42);
  short_model.fit(X);
  EML_CHECK(model.reconstruction_err() <= short_model.reconstruction_err());

  const Mat W = model.transform(X);
  EML_CHECK(W.rows() == n && W.cols() == k);
  for (Index i = 0; i < W.size(); ++i) EML_CHECK(W[i] >= 0);
  const Mat Xhat = model.inverse_transform(W);
  EML_CHECK(relative_frobenius(X, Xhat) < 0.05);

  const NMF loaded = save_load_roundtrip(model);
  EML_CHECK(loaded.fitted());
  for (Index i = 0; i < model.components().size(); ++i)
    EML_CHECK_NEAR(loaded.components()[i], model.components()[i], 1e-12);
  const Mat W2 = loaded.transform(X);
  for (Index i = 0; i < W.size(); ++i) EML_CHECK_NEAR(W2[i], W[i], 1e-12);

  // L2-regularized variant still runs and produces a finite fit.
  NMF regularized(k, "random", 50, 0, 0.1, 42);
  regularized.fit(X);
  EML_CHECK(regularized.fitted());
  EML_CHECK(std::isfinite(regularized.reconstruction_err()));
}

EML_TEST(truncated_svd_low_rank_reconstruction) {
  Rng rng(5);
  const Index n = 50, p = 20, r = 3;
  Mat A(n, r), B(r, p);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < r; ++j) A(i, j) = rng.normal();
  for (Index i = 0; i < r; ++i)
    for (Index j = 0; j < p; ++j) B(i, j) = rng.normal();
  Mat X;
  linalg::gemm(A, B, X);

  TruncatedSVD exact(r, "arpack");
  const Mat Z = exact.fit_transform(X);
  EML_CHECK(Z.rows() == n && Z.cols() == r);
  EML_CHECK(exact.components().rows() == r && exact.components().cols() == p);
  EML_CHECK(exact.singular_values().size() == static_cast<Size>(r));
  EML_CHECK(relative_frobenius(X, exact.inverse_transform(Z)) < 1e-10);

  TruncatedSVD randomized(r, "randomized", 42);
  randomized.fit(X);
  for (Size c = 0; c < static_cast<Size>(r); ++c)
    EML_CHECK_NEAR(randomized.singular_values()[c], exact.singular_values()[c], 1e-6);
  EML_CHECK(relative_frobenius(X, randomized.inverse_transform(randomized.transform(X))) < 1e-6);

  // Using every component reconstructs the data exactly.
  TruncatedSVD full(std::min(n, p), "arpack");
  const Mat Zf = full.fit_transform(X);
  EML_CHECK(relative_frobenius(X, full.inverse_transform(Zf)) < 1e-10);

  const TruncatedSVD loaded = save_load_roundtrip(exact);
  const Mat Z2 = loaded.transform(X);
  for (Index i = 0; i < Z.size(); ++i) EML_CHECK_NEAR(Z2[i], Z[i], 1e-12);
  EML_CHECK(loaded.get_params().get_string("algorithm", "") == "arpack");
}

EML_TEST(dbscan_multi_block) {
  // Enough samples that the blocked distance computation spans many blocks.
  const Blobs blobs = make_blobs({1000, 1000, 1000}, {{0, 0}, {8, 0}, {0, 8}}, 0.35, 21);
  DBSCAN model(1.2, 5);
  const Labels pred = model.fit_predict(blobs.X);
  EML_CHECK(model.n_clusters() == 3);
  EML_CHECK_NEAR(metrics::adjusted_rand_score(blobs.y, pred), 1.0, 1e-12);
}

EML_TEST(cluster_decomp_defaults) {
  DBSCAN db;
  EML_CHECK_NEAR(db.get_params().get_real("eps", 0), 0.5, 1e-15);
  EML_CHECK(db.get_params().get_int("min_samples", 0) == 5);
  AgglomerativeClustering agg;
  EML_CHECK(agg.get_params().get_int("n_clusters", 0) == 2);
  EML_CHECK(agg.get_params().get_string("linkage", "") == "ward");
  EML_CHECK(agg.get_params().get_string("metric", "") == "euclidean");
  NMF nmf;
  EML_CHECK(nmf.get_params().get_int("n_components", 0) == -1);
  EML_CHECK(nmf.get_params().get_string("init", "") == "random");
  TruncatedSVD tsvd;
  EML_CHECK(tsvd.get_params().get_int("n_components", 0) == 2);
}

EML_TEST(cluster_decomp_errors) {
  NMF nmf;
  EML_CHECK_THROWS(nmf.transform(Mat(3, 3, Real(1))), NotFittedError);
  TruncatedSVD tsvd;
  EML_CHECK_THROWS(tsvd.transform(Mat(3, 3, Real(1))), NotFittedError);
  EML_CHECK_THROWS(nmf.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(tsvd.set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(DBSCAN().set_param("bogus", 1), ValueError);
  EML_CHECK_THROWS(AgglomerativeClustering(2, "bogus").fit(Mat{{0, 0}, {1, 1}}), ValueError);
  EML_CHECK_THROWS(AgglomerativeClustering(3).fit(Mat{{0, 0}, {1, 1}}), ValueError);
  EML_CHECK_THROWS(AgglomerativeClustering(2, "ward", "manhattan").fit(Mat{{0, 0}, {1, 1}}),
                   ValueError);
  EML_CHECK_THROWS(DBSCAN().fit(Mat()), ValueError);
  EML_CHECK_THROWS(NMF(5).fit(Mat(3, 3, Real(1))), ValueError);
  EML_CHECK_THROWS(NMF(2, "bogus").fit(Mat{{0, 0}, {1, 1}}), ValueError);
  EML_CHECK_THROWS(TruncatedSVD(9).fit(Mat(3, 3, Real(1))), ValueError);
  EML_CHECK_THROWS(TruncatedSVD(2, "bogus").fit(Mat{{0, 0}, {1, 1}}), ValueError);
}
