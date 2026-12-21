#include "eml/cluster/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"

namespace eml {
namespace {

constexpr Index kAssignChunk = 8192;

Vec row_norms(const Mat& X) {
  Vec norms(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    const Real* row = X.data() + i * X.cols();
    norms[static_cast<Size>(i)] = simd::dot(row, row, static_cast<Size>(X.cols()));
  }
  return norms;
}

// Assigns every sample to its nearest center using chunked gemm.
void nearest_centers(const Mat& X, const Mat& centers, const Vec& x_norms, Labels& labels,
                     Vec& min_dist) {
  const Index n = X.rows();
  const Index k = centers.rows();
  const Index d = X.cols();
  labels.resize(static_cast<Size>(n));
  min_dist.resize(static_cast<Size>(n));

  Vec center_sq(static_cast<Size>(k));
  for (Index j = 0; j < k; ++j) {
    const Real* row = centers.data() + j * d;
    center_sq[static_cast<Size>(j)] = simd::dot(row, row, static_cast<Size>(d));
  }

  const Index n_chunks = (n + kAssignChunk - 1) / kAssignChunk;
  parallel_for(n_chunks, [&](Index begin, Index end) {
    for (Index chunk = begin; chunk < end; ++chunk) {
      const Index i0 = chunk * kAssignChunk;
      const Index i1 = std::min(n, i0 + kAssignChunk);
      const Mat block = X.block(i0, 0, i1 - i0, d);
      Mat prod;
      linalg::gemm(block, centers.transpose(), prod);
      for (Index i = i0; i < i1; ++i) {
        Real best = std::numeric_limits<Real>::infinity();
        int best_c = 0;
        const Real xsq = x_norms[static_cast<Size>(i)];
        for (Index j = 0; j < k; ++j) {
          const Real dist = xsq + center_sq[static_cast<Size>(j)] - 2 * prod(i - i0, j);
          if (dist < best) {
            best = dist;
            best_c = static_cast<int>(j);
          }
        }
        labels[static_cast<Size>(i)] = best_c;
        min_dist[static_cast<Size>(i)] = std::max<Real>(0, best);
      }
    }
  });
}

Mat kmeans_plus_plus(const Mat& X, int k, Rng& rng) {
  const Index n = X.rows();
  const Index d = X.cols();
  Mat centers(k, d);
  const int first = rng.uniform_int(static_cast<int>(n));
  std::copy_n(X.row(first).begin(), static_cast<Size>(d), centers.row(0).begin());
  Vec closest(static_cast<Size>(n), std::numeric_limits<Real>::infinity());
  for (int c = 1; c < k; ++c) {
    const Real* last = centers.data() + (c - 1) * d;
    Real total = 0;
    for (Index i = 0; i < n; ++i) {
      const Real dist = simd::squared_distance(X.data() + i * d, last, static_cast<Size>(d));
      closest[static_cast<Size>(i)] = std::min(closest[static_cast<Size>(i)], dist);
      total += closest[static_cast<Size>(i)];
    }
    int chosen = 0;
    if (total > 0) {
      Real target = rng.uniform() * total;
      Real acc = 0;
      for (Index i = 0; i < n; ++i) {
        acc += closest[static_cast<Size>(i)];
        if (acc >= target) {
          chosen = static_cast<int>(i);
          break;
        }
      }
    } else {
      chosen = rng.uniform_int(static_cast<int>(n));
    }
    std::copy_n(X.row(chosen).begin(), static_cast<Size>(d), centers.row(c).begin());
  }
  return centers;
}

Mat random_init(const Mat& X, int k, Rng& rng) {
  const auto perm = rng.permutation(static_cast<int>(X.rows()));
  Mat centers(k, X.cols());
  for (int c = 0; c < k; ++c)
    std::copy_n(X.row(perm[static_cast<Size>(c)]).begin(), static_cast<Size>(X.cols()),
                centers.row(c).begin());
  return centers;
}

struct LloydResult {
  Mat centers;
  Labels labels;
  Real inertia = 0;
  int n_iter = 0;
};

LloydResult lloyd(const Mat& X, Mat centers, int max_iter, Real tol) {
  const Index n = X.rows();
  const Index k = centers.rows();
  const Index d = X.cols();
  const Vec x_norms = row_norms(X);
  LloydResult result;
  Labels labels;
  Vec min_dist;

  for (int iter = 0; iter < max_iter; ++iter) {
    nearest_centers(X, centers, x_norms, labels, min_dist);

    // Update centers with per-chunk accumulators (cache friendly, no races).
    const int threads = num_threads();
    const Index n_chunks = std::max<Index>(1, std::min<Index>(threads * 4, n));
    std::vector<Mat> sums(static_cast<Size>(n_chunks));
    std::vector<std::vector<Index>> counts(static_cast<Size>(n_chunks));
    parallel_for(n_chunks, [&](Index begin, Index end) {
      for (Index chunk = begin; chunk < end; ++chunk) {
        Mat& local = sums[static_cast<Size>(chunk)];
        local = Mat::zeros(k, d);
        auto& local_counts = counts[static_cast<Size>(chunk)];
        local_counts.assign(static_cast<Size>(k), 0);
        const Index i0 = chunk * n / n_chunks;
        const Index i1 = (chunk + 1) * n / n_chunks;
        for (Index i = i0; i < i1; ++i) {
          const int c = labels[static_cast<Size>(i)];
          const Real* row = X.data() + i * d;
          Real* target = local.data() + c * d;
          for (Index j = 0; j < d; ++j) target[j] += row[j];
          local_counts[static_cast<Size>(c)] += 1;
        }
      }
    });

    Mat new_centers = Mat::zeros(k, d);
    std::vector<Index> total_counts(static_cast<Size>(k), 0);
    for (Index chunk = 0; chunk < n_chunks; ++chunk) {
      const Mat& local = sums[static_cast<Size>(chunk)];
      for (Index c = 0; c < k; ++c) {
        total_counts[static_cast<Size>(c)] += counts[static_cast<Size>(chunk)][static_cast<Size>(c)];
        for (Index j = 0; j < d; ++j) new_centers(c, j) += local(c, j);
      }
    }
    for (Index c = 0; c < k; ++c) {
      if (total_counts[static_cast<Size>(c)] > 0) {
        const Real inv = 1 / static_cast<Real>(total_counts[static_cast<Size>(c)]);
        for (Index j = 0; j < d; ++j) new_centers(c, j) *= inv;
      } else {
        // Re-seed an empty cluster with the worst represented sample.
        Index worst = 0;
        for (Index i = 1; i < n; ++i)
          if (min_dist[static_cast<Size>(i)] > min_dist[static_cast<Size>(worst)]) worst = i;
        std::copy_n(X.row(worst).begin(), static_cast<Size>(d), new_centers.row(c).begin());
        min_dist[static_cast<Size>(worst)] = 0;
      }
    }

    Real shift = 0;
    for (Index c = 0; c < k; ++c)
      for (Index j = 0; j < d; ++j) {
        const Real delta = new_centers(c, j) - centers(c, j);
        shift += delta * delta;
      }
    centers = std::move(new_centers);
    result.n_iter = iter + 1;
    if (std::sqrt(shift) <= tol) break;
  }

  nearest_centers(X, centers, x_norms, labels, min_dist);
  Real inertia = 0;
  for (Real v : min_dist) inertia += v;
  result.centers = std::move(centers);
  result.labels = std::move(labels);
  result.inertia = inertia;
  return result;
}

}  // namespace

void KMeans::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("KMeans: empty input");
  if (n_clusters_ < 1) throw ValueError("KMeans: n_clusters must be >= 1");
  if (n_clusters_ > X.rows()) throw ValueError("KMeans: n_clusters larger than n_samples");
  if (n_init_ < 1) throw ValueError("KMeans: n_init must be >= 1");
  if (init_ != "k-means++" && init_ != "random")
    throw ValueError("KMeans: init must be 'k-means++' or 'random'");

  const std::uint64_t base_seed = resolve_seed(random_state_);
  std::vector<LloydResult> results(static_cast<Size>(n_init_));
  parallel_for(n_init_, [&](Index begin, Index end) {
    for (Index run = begin; run < end; ++run) {
      Rng rng(base_seed + static_cast<std::uint64_t>(run) * 0x9E3779B97F4A7C15ull);
      Mat init_centers = init_ == "k-means++" ? kmeans_plus_plus(X, n_clusters_, rng)
                                              : random_init(X, n_clusters_, rng);
      results[static_cast<Size>(run)] = lloyd(X, std::move(init_centers), max_iter_, tol_);
    }
  });

  Size best = 0;
  for (Size i = 1; i < results.size(); ++i)
    if (results[i].inertia < results[best].inertia) best = i;
  centers_ = std::move(results[best].centers);
  labels_ = std::move(results[best].labels);
  inertia_ = results[best].inertia;
  n_iter_ = results[best].n_iter;
  fitted_ = true;
}

Mat KMeans::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("KMeans: not fitted");
  check_features(X, centers_.cols(), "KMeans");
  const Index n = X.rows();
  const Index k = centers_.rows();
  const Index d = centers_.cols();
  Mat out(n, k);
  const Vec x_norms = row_norms(X);
  Vec center_sq(static_cast<Size>(k));
  for (Index j = 0; j < k; ++j) {
    const Real* row = centers_.data() + j * d;
    center_sq[static_cast<Size>(j)] = simd::dot(row, row, static_cast<Size>(d));
  }
  const Index n_chunks = (n + kAssignChunk - 1) / kAssignChunk;
  parallel_for(n_chunks, [&](Index begin, Index end) {
    for (Index chunk = begin; chunk < end; ++chunk) {
      const Index i0 = chunk * kAssignChunk;
      const Index i1 = std::min(n, i0 + kAssignChunk);
      const Mat block = X.block(i0, 0, i1 - i0, d);
      Mat prod;
      linalg::gemm(block, centers_.transpose(), prod);
      for (Index i = i0; i < i1; ++i)
        for (Index j = 0; j < k; ++j) {
          const Real sq = x_norms[static_cast<Size>(i)] + center_sq[static_cast<Size>(j)] - 2 * prod(i - i0, j);
          out(i, j) = std::sqrt(std::max<Real>(0, sq));
        }
    }
  });
  return out;
}

Labels KMeans::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("KMeans: not fitted");
  check_features(X, centers_.cols(), "KMeans");
  Labels labels;
  Vec dist;
  nearest_centers(X, centers_, row_norms(X), labels, dist);
  return labels;
}

ParamMap KMeans::get_params() const {
  ParamMap p;
  p.set("n_clusters", n_clusters_);
  p.set("n_init", n_init_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  p.set("init", init_);
  p.set("random_state", static_cast<int>(random_state_));
  return p;
}

void KMeans::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_clusters") n_clusters_ = as_int(value);
  else if (key == "n_init") n_init_ = as_int(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "init") init_ = as_string(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else throw ValueError("kmeans: unknown parameter '" + key + "'");
}

void KMeans::save(BinaryWriter& w) const {
  write_all(w, n_clusters_, n_init_, max_iter_, tol_, static_cast<int>(random_state_), init_,
            centers_, labels_, inertia_, n_iter_, fitted_);
}

void KMeans::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_clusters_, n_init_, max_iter_, tol_, random_state, init_, centers_, labels_,
           inertia_, n_iter_, fitted_);
  random_state_ = random_state;
}

}  // namespace eml
