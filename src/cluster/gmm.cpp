#include "eml/cluster/gmm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "eml/cluster/kmeans.hpp"
#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/core/simd.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {
namespace {

constexpr Real kLog2Pi = 1.8378770664093454836;  // log(2 * pi)
constexpr Real kEmptyComponent = 1e-3;           // below this effective count a component is re-seeded

void check_X(const Mat& X, const char* who) {
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (X.cols() == 0) throw ValueError(std::string(who) + ": no features");
}

bool valid_covariance_type(const std::string& type) {
  return type == "full" || type == "tied" || type == "diag" || type == "spherical";
}

bool needs_cholesky(const std::string& type) { return type == "full" || type == "tied"; }

Size covariance_count(const std::string& type, int k) {
  return type == "tied" ? 1 : static_cast<Size>(k);
}

const Mat& component_cov(const std::vector<Mat>& covariances, const std::string& type, int c) {
  return covariances[type == "tied" ? 0 : static_cast<Size>(c)];
}

const Mat& component_chol(const std::vector<Mat>& chols, const std::string& type, int c) {
  return chols[type == "tied" ? 0 : static_cast<Size>(c)];
}

/// Factorizes `cov` in place: adds jitter to the stored matrix until it is
/// positive definite, so the returned factor always matches `cov` exactly.
Mat factorize_with_jitter(Mat& cov, const char* who) {
  Mat L;
  if (linalg::cholesky(cov, L)) return L;
  Real scale = 0;
  for (Index i = 0; i < cov.rows(); ++i) scale += cov(i, i);
  scale = std::abs(scale) / static_cast<Real>(std::max<Index>(1, cov.rows()));
  if (!(scale > 0)) scale = 1;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const Real jitter = scale * 1e-10 * std::pow(Real(10), attempt);
    for (Index i = 0; i < cov.rows(); ++i) cov(i, i) += jitter;
    if (linalg::cholesky(cov, L)) return L;
  }
  throw ValueError(std::string(who) + ": covariance matrix is not positive definite");
}

void refresh_cholesky(const std::string& covariance_type, std::vector<Mat>& covariances,
                      std::vector<Mat>& chols) {
  if (!needs_cholesky(covariance_type)) {
    chols.clear();
    return;
  }
  const Size count = covariance_type == "tied" ? 1 : covariances.size();
  chols.resize(count);
  for (Size c = 0; c < count; ++c) chols[c] = factorize_with_jitter(covariances[c], "GaussianMixture");
}

Real log_sum_exp_row(const Mat& values, Index i) {
  Real max_v = -std::numeric_limits<Real>::infinity();
  for (Index c = 0; c < values.cols(); ++c) max_v = std::max(max_v, values(i, c));
  if (!std::isfinite(max_v)) return max_v;
  Real sum = 0;
  for (Index c = 0; c < values.cols(); ++c) sum += std::exp(values(i, c) - max_v);
  return max_v + std::log(sum);
}

/// Weighted log density log(pi_c) + log N(x | mu_c, Sigma_c) for components
/// [c0, c1). The full/tied case only needs ONE triangular solve per sample:
/// with Sigma = L L^T, mahalanobis = ||L^-1 (x - mu)||^2.
void component_log_prob_range(const Mat& X, const Vec& weights, const Mat& means,
                              const std::vector<Mat>& covariances,
                              const std::vector<Mat>& chols, const std::string& covariance_type,
                              Mat& out, Index c0, Index c1) {
  const Index n = X.rows();
  const Index d = X.cols();
  const Real cst = static_cast<Real>(d) * kLog2Pi;
  Vec z(static_cast<Size>(std::max<Index>(d, 1)));

  for (Index c = c0; c < c1; ++c) {
    const Real weight = weights[static_cast<Size>(c)];
    const Real log_w = weight > 0 ? std::log(weight) : -std::numeric_limits<Real>::infinity();
    if (covariance_type == "full" || covariance_type == "tied") {
      const Mat& L = component_chol(chols, covariance_type, static_cast<int>(c));
      Real log_det = 0;
      for (Index a = 0; a < d; ++a) log_det += 2 * std::log(L(a, a));
      const Real base = log_w - 0.5 * (cst + log_det);
      for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < d; ++j) z[static_cast<Size>(j)] = X(i, j) - means(c, j);
        for (Index a = 0; a < d; ++a) {
          const Real s = z[static_cast<Size>(a)] -
                         simd::dot(L.data() + a * d, z.data(), static_cast<Size>(a));
          z[static_cast<Size>(a)] = s / L(a, a);
        }
        out(i, c) = base - 0.5 * simd::dot(z.data(), z.data(), static_cast<Size>(d));
      }
    } else if (covariance_type == "diag") {
      const Mat& var = covariances[static_cast<Size>(c)];
      Real log_det = 0;
      for (Index j = 0; j < d; ++j) log_det += std::log(var(0, j));
      const Real base = log_w - 0.5 * (cst + log_det);
      for (Index i = 0; i < n; ++i) {
        Real maha = 0;
        for (Index j = 0; j < d; ++j) {
          const Real delta = X(i, j) - means(c, j);
          maha += delta * delta / var(0, j);
        }
        out(i, c) = base - 0.5 * maha;
      }
    } else {  // spherical
      const Real var = covariances[static_cast<Size>(c)](0, 0);
      const Real base = log_w - 0.5 * (cst + static_cast<Real>(d) * std::log(var));
      for (Index i = 0; i < n; ++i) {
        Real maha = 0;
        for (Index j = 0; j < d; ++j) {
          const Real delta = X(i, j) - means(c, j);
          maha += delta * delta;
        }
        out(i, c) = base - 0.5 * maha / var;
      }
    }
  }
}

Mat component_log_prob(const Mat& X, const Vec& weights, const Mat& means,
                       const std::vector<Mat>& covariances, const std::vector<Mat>& chols,
                       const std::string& covariance_type) {
  const int k = static_cast<int>(means.rows());
  Mat out(X.rows(), k);
  parallel_for(k, [&](Index begin, Index end) {
    component_log_prob_range(X, weights, means, covariances, chols, covariance_type, out, begin,
                             end);
  });
  return out;
}

/// E-step: fills responsibilities and returns the mean log likelihood.
Real e_step(const Mat& X, const Vec& weights, const Mat& means,
            const std::vector<Mat>& covariances, const std::vector<Mat>& chols,
            const std::string& covariance_type, Mat& responsibilities) {
  const Mat log_prob = component_log_prob(X, weights, means, covariances, chols, covariance_type);
  responsibilities = Mat(X.rows(), log_prob.cols());
  Real total = 0;
  for (Index i = 0; i < X.rows(); ++i) {
    const Real lse = log_sum_exp_row(log_prob, i);
    total += lse;
    if (!std::isfinite(lse)) {
      const Real uniform = 1 / static_cast<Real>(std::max<Index>(1, log_prob.cols()));
      for (Index c = 0; c < log_prob.cols(); ++c) responsibilities(i, c) = uniform;
      continue;
    }
    Real sum = 0;
    for (Index c = 0; c < log_prob.cols(); ++c) {
      responsibilities(i, c) = std::exp(log_prob(i, c) - lse);
      sum += responsibilities(i, c);
    }
    for (Index c = 0; c < log_prob.cols(); ++c) responsibilities(i, c) /= sum;
  }
  return total / static_cast<Real>(X.rows());
}

Mat global_covariance(const Mat& X, Real reg_covar) {
  const Index n = X.rows();
  const Index d = X.cols();
  Vec mean(static_cast<Size>(d), 0);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < d; ++j) mean[static_cast<Size>(j)] += X(i, j);
  for (auto& m : mean) m /= static_cast<Real>(n);
  Mat centered = X;
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < d; ++j) centered(i, j) -= mean[static_cast<Size>(j)];
  Mat cov(d, d, Real(0));
  linalg::gemm(true, false, 1.0 / static_cast<Real>(n), centered, centered, 0.0, cov);
  for (Index a = 0; a < d; ++a) cov(a, a) += reg_covar;
  return cov;
}

Vec global_variance(const Mat& X, Real reg_covar) {
  const Index n = X.rows();
  const Index d = X.cols();
  Vec mean(static_cast<Size>(d), 0);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < d; ++j) mean[static_cast<Size>(j)] += X(i, j);
  for (auto& m : mean) m /= static_cast<Real>(n);
  Vec var(static_cast<Size>(d), reg_covar);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < d; ++j) {
      const Real delta = X(i, j) - mean[static_cast<Size>(j)];
      var[static_cast<Size>(j)] += delta * delta;
    }
  for (auto& v : var) v /= static_cast<Real>(n);
  return var;
}

/// M-step. Components whose effective size is below `kEmptyComponent` are
/// re-seeded at the worst explained sample with the global covariance, so they
/// cannot stay inactive forever.
void m_step(const Mat& X, const Mat& responsibilities, const std::string& covariance_type,
            Real reg_covar, Vec& weights, Mat& means, std::vector<Mat>& covariances) {
  const Index n = X.rows();
  const Index d = X.cols();
  const int k = static_cast<int>(means.rows());

  Vec nk(static_cast<Size>(k), 0);
  for (Index i = 0; i < n; ++i)
    for (int c = 0; c < k; ++c) nk[static_cast<Size>(c)] += responsibilities(i, c);

  const Mat old_means = means;

  means = Mat(k, d, Real(0));
  for (Index i = 0; i < n; ++i)
    for (int c = 0; c < k; ++c) {
      const Real r = responsibilities(i, c);
      if (r == 0) continue;
      for (Index j = 0; j < d; ++j) means(c, j) += r * X(i, j);
    }
  for (int c = 0; c < k; ++c) {
    if (nk[static_cast<Size>(c)] > 1e-12) {
      const Real inv = 1 / nk[static_cast<Size>(c)];
      for (Index j = 0; j < d; ++j) means(c, j) *= inv;
    } else {
      for (Index j = 0; j < d; ++j) means(c, j) = old_means(c, j);
    }
  }

  // Re-seed empty components at the samples the current mixture explains worst.
  std::vector<char> used(static_cast<Size>(n), 0);
  for (int c = 0; c < k; ++c) {
    if (nk[static_cast<Size>(c)] >= kEmptyComponent) continue;
    Index worst = -1;
    Real worst_score = std::numeric_limits<Real>::infinity();
    for (Index i = 0; i < n; ++i) {
      if (used[static_cast<Size>(i)]) continue;
      Real best = 0;
      for (int c2 = 0; c2 < k; ++c2) best = std::max(best, responsibilities(i, c2));
      if (best < worst_score) {
        worst_score = best;
        worst = i;
      }
    }
    if (worst >= 0) {
      used[static_cast<Size>(worst)] = 1;
      for (Index j = 0; j < d; ++j) means(c, j) = X(worst, j);
      nk[static_cast<Size>(c)] = 1;
    }
  }

  const Mat global_cov = global_covariance(X, reg_covar);
  const Vec global_var = global_variance(X, reg_covar);

  covariances.assign(covariance_count(covariance_type, k), Mat());
  Mat weighted(n, d);

  if (covariance_type == "full" || covariance_type == "tied") {
    Mat tied(d, d, Real(0));
    for (int c = 0; c < k; ++c) {
      if (nk[static_cast<Size>(c)] < kEmptyComponent) {
        if (covariance_type == "full") covariances[static_cast<Size>(c)] = global_cov;
        continue;
      }
      for (Index i = 0; i < n; ++i) {
        const Real r = responsibilities(i, c);
        const Real s = r > 0 ? std::sqrt(r) : 0;
        for (Index j = 0; j < d; ++j) weighted(i, j) = s * (X(i, j) - means(c, j));
      }
      Mat cov(d, d, Real(0));
      linalg::gemm(true, false, 1.0, weighted, weighted, 0.0, cov);
      const Real inv = 1 / nk[static_cast<Size>(c)];
      for (Index a = 0; a < d; ++a)
        for (Index b = 0; b < d; ++b) cov(a, b) *= inv;
      for (Index a = 0; a < d; ++a) cov(a, a) += reg_covar;
      if (covariance_type == "tied") {
        const Real share = nk[static_cast<Size>(c)] / static_cast<Real>(n);
        for (Index a = 0; a < d; ++a)
          for (Index b = 0; b < d; ++b) tied(a, b) += share * cov(a, b);
      } else {
        covariances[static_cast<Size>(c)] = std::move(cov);
      }
    }
    if (covariance_type == "tied") {
      for (Index a = 0; a < d; ++a) tied(a, a) += reg_covar;
      covariances[0] = std::move(tied);
    }
  } else if (covariance_type == "diag") {
    for (int c = 0; c < k; ++c) {
      if (nk[static_cast<Size>(c)] < kEmptyComponent) {
        covariances[static_cast<Size>(c)] = Mat(1, d);
        for (Index j = 0; j < d; ++j) covariances[static_cast<Size>(c)](0, j) = global_var[static_cast<Size>(j)];
        continue;
      }
      Mat var(1, d, Real(0));
      for (Index i = 0; i < n; ++i) {
        const Real r = responsibilities(i, c);
        if (r == 0) continue;
        for (Index j = 0; j < d; ++j) {
          const Real delta = X(i, j) - means(c, j);
          var(0, j) += r * delta * delta;
        }
      }
      const Real inv = 1 / nk[static_cast<Size>(c)];
      for (Index j = 0; j < d; ++j) var(0, j) = var(0, j) * inv + reg_covar;
      covariances[static_cast<Size>(c)] = std::move(var);
    }
  } else {  // spherical
    for (int c = 0; c < k; ++c) {
      Mat var(1, 1, Real(0));
      if (nk[static_cast<Size>(c)] < kEmptyComponent) {
        Real m = 0;
        for (Index j = 0; j < d; ++j) m += global_var[static_cast<Size>(j)];
        var(0, 0) = m / static_cast<Real>(d);
      } else {
        Real total = 0;
        for (Index i = 0; i < n; ++i) {
          const Real r = responsibilities(i, c);
          if (r == 0) continue;
          for (Index j = 0; j < d; ++j) {
            const Real delta = X(i, j) - means(c, j);
            total += r * delta * delta;
          }
        }
        var(0, 0) = total / (nk[static_cast<Size>(c)] * static_cast<Real>(d)) + reg_covar;
      }
      covariances[static_cast<Size>(c)] = std::move(var);
    }
  }

  Real weight_sum = 0;
  weights.assign(static_cast<Size>(k), 0);
  for (int c = 0; c < k; ++c) {
    weights[static_cast<Size>(c)] = std::max(nk[static_cast<Size>(c)] / static_cast<Real>(n), Real(1e-12));
    weight_sum += weights[static_cast<Size>(c)];
  }
  for (int c = 0; c < k; ++c) weights[static_cast<Size>(c)] /= weight_sum;
}

struct GmmFitResult {
  Vec weights;
  Mat means;
  std::vector<Mat> covariances;
  std::vector<Mat> chols;
  Real lower_bound = -std::numeric_limits<Real>::infinity();
  int n_iter = 0;
  bool converged = false;
};

GmmFitResult init_kmeans(const Mat& X, int k, const std::string& covariance_type, Real reg_covar,
                         Rng& rng) {
  const Index n = X.rows();
  const Index d = X.cols();

  KMeans kmeans(k, 1, 100, 1e-4, static_cast<std::int64_t>(rng.next_u64() >> 1));
  kmeans.fit(X);
  const Mat& centers = kmeans.cluster_centers();
  const Labels& labels = kmeans.labels();

  GmmFitResult result;
  result.means = centers;
  std::vector<Index> counts(static_cast<Size>(k), 0);
  for (Label label : labels) counts[static_cast<Size>(label)] += 1;
  const Real smoothing = 1e-3;
  result.weights.assign(static_cast<Size>(k), 0);
  for (int c = 0; c < k; ++c)
    result.weights[static_cast<Size>(c)] =
        (static_cast<Real>(counts[static_cast<Size>(c)]) + smoothing) /
        (static_cast<Real>(n) + smoothing * static_cast<Real>(k));

  const Mat global_cov = global_covariance(X, reg_covar);
  const Vec global_var = global_variance(X, reg_covar);
  result.covariances.assign(covariance_count(covariance_type, k), Mat());

  for (int c = 0; c < k; ++c) {
    const Index count = counts[static_cast<Size>(c)];
    if (covariance_type == "tied") {
      if (c == 0) result.covariances[0] = global_cov;
      continue;
    }
    if (count <= 1) {
      if (covariance_type == "full") {
        result.covariances[static_cast<Size>(c)] = global_cov;
      } else if (covariance_type == "diag") {
        result.covariances[static_cast<Size>(c)] = Mat(1, d);
        for (Index j = 0; j < d; ++j)
          result.covariances[static_cast<Size>(c)](0, j) = global_var[static_cast<Size>(j)];
      } else {
        result.covariances[static_cast<Size>(c)] = Mat(1, 1, global_var[0]);
      }
      continue;
    }
    if (covariance_type == "full") {
      Mat cov(d, d, Real(0));
      for (Index i = 0; i < n; ++i) {
        if (labels[static_cast<Size>(i)] != c) continue;
        for (Index a = 0; a < d; ++a) {
          const Real da = X(i, a) - centers(c, a);
          for (Index b = 0; b <= a; ++b) cov(a, b) += da * (X(i, b) - centers(c, b));
        }
      }
      const Real inv = 1 / static_cast<Real>(count);
      for (Index a = 0; a < d; ++a)
        for (Index b = 0; b <= a; ++b) {
          cov(a, b) *= inv;
          cov(b, a) = cov(a, b);
        }
      for (Index a = 0; a < d; ++a) cov(a, a) += reg_covar;
      result.covariances[static_cast<Size>(c)] = std::move(cov);
    } else if (covariance_type == "diag") {
      Mat var(1, d, Real(0));
      for (Index i = 0; i < n; ++i) {
        if (labels[static_cast<Size>(i)] != c) continue;
        for (Index j = 0; j < d; ++j) {
          const Real delta = X(i, j) - centers(c, j);
          var(0, j) += delta * delta;
        }
      }
      for (Index j = 0; j < d; ++j) var(0, j) = var(0, j) / static_cast<Real>(count) + reg_covar;
      result.covariances[static_cast<Size>(c)] = std::move(var);
    } else {  // spherical
      Real total = 0;
      for (Index i = 0; i < n; ++i) {
        if (labels[static_cast<Size>(i)] != c) continue;
        for (Index j = 0; j < d; ++j) {
          const Real delta = X(i, j) - centers(c, j);
          total += delta * delta;
        }
      }
      result.covariances[static_cast<Size>(c)] = Mat(1, 1, total / (static_cast<Real>(count) * static_cast<Real>(d)) + reg_covar);
    }
  }
  refresh_cholesky(covariance_type, result.covariances, result.chols);
  return result;
}

GmmFitResult init_random(const Mat& X, int k, const std::string& covariance_type, Real reg_covar,
                         Rng& rng) {
  const Index n = X.rows();
  const Index d = X.cols();
  GmmFitResult result;
  result.means = Mat(k, d);
  const auto rows = rng.permutation(static_cast<int>(n));
  for (int c = 0; c < k; ++c)
    for (Index j = 0; j < d; ++j) result.means(c, j) = X(rows[static_cast<Size>(c)], j);
  result.weights.assign(static_cast<Size>(k), 1 / static_cast<Real>(k));
  result.covariances.assign(covariance_count(covariance_type, k), Mat());
  const Mat global_cov = global_covariance(X, reg_covar);
  const Vec global_var = global_variance(X, reg_covar);
  for (int c = 0; c < k; ++c) {
    if (covariance_type == "full") {
      result.covariances[static_cast<Size>(c)] = global_cov;
    } else if (covariance_type == "tied") {
      if (c == 0) result.covariances[0] = global_cov;
    } else if (covariance_type == "diag") {
      result.covariances[static_cast<Size>(c)] = Mat(1, d);
      for (Index j = 0; j < d; ++j)
        result.covariances[static_cast<Size>(c)](0, j) = global_var[static_cast<Size>(j)];
    } else {
      result.covariances[static_cast<Size>(c)] = Mat(1, 1, global_var[0]);
    }
  }
  refresh_cholesky(covariance_type, result.covariances, result.chols);
  return result;
}

GmmFitResult fit_single(const Mat& X, int k, const std::string& covariance_type, int max_iter,
                        Real tol, Real reg_covar, const std::string& init_params, Rng& rng,
                        const GmmFitResult* warm_start) {
  GmmFitResult result;
  if (warm_start) {
    result.weights = warm_start->weights;
    result.means = warm_start->means;
    result.covariances = warm_start->covariances;
    result.chols = warm_start->chols;
  } else if (init_params == "random") {
    result = init_random(X, k, covariance_type, reg_covar, rng);
  } else {
    result = init_kmeans(X, k, covariance_type, reg_covar, rng);
  }

  Mat responsibilities;
  Real previous = -std::numeric_limits<Real>::infinity();
  for (int iter = 0; iter < max_iter; ++iter) {
    const Real ll = e_step(X, result.weights, result.means, result.covariances, result.chols,
                           covariance_type, responsibilities);
    ++result.n_iter;
    if (std::isfinite(previous)) {
      if (std::abs(ll - previous) < tol) {
        result.converged = true;
        break;
      }
      // EM must not decrease the objective; a significant drop means the
      // covariance updates are no longer valid - stop.
      if (ll < previous - 1e-8 * std::max<Real>(1, std::abs(previous))) break;
    }
    previous = ll;
    m_step(X, responsibilities, covariance_type, reg_covar, result.weights, result.means,
           result.covariances);
    refresh_cholesky(covariance_type, result.covariances, result.chols);
  }
  result.lower_bound = e_step(X, result.weights, result.means, result.covariances, result.chols,
                              covariance_type, responsibilities);
  return result;
}

}  // namespace

void GaussianMixture::fit(const Mat& X) {
  check_X(X, "GaussianMixture");
  if (n_components_ < 1) throw ValueError("GaussianMixture: n_components must be >= 1");
  if (n_components_ > X.rows())
    throw ValueError("GaussianMixture: n_components larger than n_samples");
  if (!valid_covariance_type(covariance_type_))
    throw ValueError("GaussianMixture: covariance_type must be full, tied, diag or spherical");
  if (max_iter_ < 1) throw ValueError("GaussianMixture: max_iter must be >= 1");
  if (tol_ < 0) throw ValueError("GaussianMixture: tol must be >= 0");
  if (n_init_ < 1) throw ValueError("GaussianMixture: n_init must be >= 1");
  if (reg_covar_ < 0) throw ValueError("GaussianMixture: reg_covar must be >= 0");
  if (init_params_ != "kmeans" && init_params_ != "random")
    throw ValueError("GaussianMixture: init_params must be 'kmeans' or 'random'");

  const std::uint64_t base_seed = resolve_seed(random_state_);
  std::vector<GmmFitResult> results(static_cast<Size>(n_init_));
  const bool use_warm_start = warm_start_ && fitted_ && means_.rows() == n_components_;

  GmmFitResult warm;
  if (use_warm_start) {
    warm.weights = weights_;
    warm.means = means_;
    warm.covariances = covariances_;
    warm.chols = chols_;
  }

  parallel_for(n_init_, [&](Index begin, Index end) {
    for (Index run = begin; run < end; ++run) {
      Rng rng(base_seed + static_cast<std::uint64_t>(run) * 0x9E3779B97F4A7C15ULL);
      const GmmFitResult* warm_ptr = (use_warm_start && run == 0) ? &warm : nullptr;
      results[static_cast<Size>(run)] =
          fit_single(X, n_components_, covariance_type_, max_iter_, tol_, reg_covar_, init_params_,
                     rng, warm_ptr);
    }
  });

  Size best = 0;
  for (Size i = 1; i < results.size(); ++i)
    if (results[i].lower_bound > results[best].lower_bound) best = i;

  weights_ = std::move(results[best].weights);
  means_ = std::move(results[best].means);
  covariances_ = std::move(results[best].covariances);
  chols_ = std::move(results[best].chols);
  lower_bound_ = results[best].lower_bound;
  n_iter_ = results[best].n_iter;
  converged_ = results[best].converged;
  fitted_ = true;
}

Mat GaussianMixture::log_prob_matrix(const Mat& X) const {
  if (!fitted_) throw NotFittedError("GaussianMixture: not fitted");
  check_features(X, means_.cols(), "GaussianMixture");
  return component_log_prob(X, weights_, means_, covariances_, chols_, covariance_type_);
}

Vec GaussianMixture::score_samples(const Mat& X) const {
  const Mat log_prob = log_prob_matrix(X);
  Vec out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) out[static_cast<Size>(i)] = log_sum_exp_row(log_prob, i);
  return out;
}

Real GaussianMixture::score(const Mat& X) const {
  const Vec samples = score_samples(X);
  if (samples.empty()) throw ValueError("GaussianMixture: empty input");
  return linalg::mean(samples);
}

Mat GaussianMixture::predict_proba(const Mat& X) const {
  const Mat log_prob = log_prob_matrix(X);
  Mat out(log_prob.rows(), log_prob.cols());
  for (Index i = 0; i < log_prob.rows(); ++i) {
    const Real lse = log_sum_exp_row(log_prob, i);
    if (!std::isfinite(lse)) {
      const Real uniform = 1 / static_cast<Real>(std::max<Index>(1, log_prob.cols()));
      for (Index c = 0; c < log_prob.cols(); ++c) out(i, c) = uniform;
      continue;
    }
    Real sum = 0;
    for (Index c = 0; c < log_prob.cols(); ++c) {
      out(i, c) = std::exp(log_prob(i, c) - lse);
      sum += out(i, c);
    }
    for (Index c = 0; c < log_prob.cols(); ++c) out(i, c) /= sum;
  }
  return out;
}

Labels GaussianMixture::predict(const Mat& X) const {
  const Mat log_prob = log_prob_matrix(X);
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    int best = 0;
    for (Index c = 1; c < log_prob.cols(); ++c)
      if (log_prob(i, c) > log_prob(i, best)) best = static_cast<int>(c);
    out[static_cast<Size>(i)] = best;
  }
  return out;
}

Mat GaussianMixture::sample(int n_samples, Rng& rng) const {
  if (!fitted_) throw NotFittedError("GaussianMixture: not fitted");
  if (n_samples < 0) throw ValueError("GaussianMixture::sample: n_samples must be >= 0");
  const Index d = means_.cols();
  Mat out(n_samples, d);
  Vec cumulative = weights_;
  for (Size c = 1; c < cumulative.size(); ++c) cumulative[c] += cumulative[c - 1];
  Vec z(static_cast<Size>(d));
  for (int i = 0; i < n_samples; ++i) {
    const Real u = rng.uniform() * cumulative.back();
    int c = 0;
    while (c + 1 < static_cast<int>(cumulative.size()) && cumulative[static_cast<Size>(c)] < u) ++c;
    for (Index j = 0; j < d; ++j) z[static_cast<Size>(j)] = rng.normal();
    if (covariance_type_ == "full" || covariance_type_ == "tied") {
      const Mat& L = component_chol(chols_, covariance_type_, c);
      for (Index a = 0; a < d; ++a) {
        Real v = means_(c, a);
        for (Index b = 0; b <= a; ++b) v += L(a, b) * z[static_cast<Size>(b)];
        out(i, a) = v;
      }
    } else if (covariance_type_ == "diag") {
      for (Index j = 0; j < d; ++j)
        out(i, j) = means_(c, j) + std::sqrt(covariances_[static_cast<Size>(c)](0, j)) * z[static_cast<Size>(j)];
    } else {
      const Real sd = std::sqrt(covariances_[static_cast<Size>(c)](0, 0));
      for (Index j = 0; j < d; ++j) out(i, j) = means_(c, j) + sd * z[static_cast<Size>(j)];
    }
  }
  return out;
}

Mat GaussianMixture::sample(int n_samples, std::int64_t random_state) const {
  Rng rng(resolve_seed(random_state));
  return sample(n_samples, rng);
}

std::vector<Mat> GaussianMixture::precisions() const {
  if (!fitted_) throw NotFittedError("GaussianMixture: not fitted");
  std::vector<Mat> out(covariances_.size());
  for (Size c = 0; c < covariances_.size(); ++c) {
    if (covariance_type_ == "full" || covariance_type_ == "tied") out[c] = linalg::inverse(covariances_[c]);
    else {
      out[c] = Mat(covariances_[c].rows(), covariances_[c].cols());
      for (Index j = 0; j < covariances_[c].cols(); ++j) out[c](0, j) = 1 / covariances_[c](0, j);
    }
  }
  return out;
}

int GaussianMixture::n_parameters() const {
  const int k = static_cast<int>(means_.rows());
  const int d = static_cast<int>(means_.cols());
  int count = k * d + (k - 1);
  if (covariance_type_ == "full") count += k * d * (d + 1) / 2;
  else if (covariance_type_ == "tied") count += d * (d + 1) / 2;
  else if (covariance_type_ == "diag") count += k * d;
  else count += k;
  return count;
}

Real GaussianMixture::bic(const Mat& X) const {
  const Real log_likelihood = score(X) * static_cast<Real>(X.rows());
  return -2 * log_likelihood + static_cast<Real>(n_parameters()) * std::log(static_cast<Real>(X.rows()));
}

Real GaussianMixture::aic(const Mat& X) const {
  const Real log_likelihood = score(X) * static_cast<Real>(X.rows());
  return -2 * log_likelihood + 2 * static_cast<Real>(n_parameters());
}

void GaussianMixture::update_cholesky() { refresh_cholesky(covariance_type_, covariances_, chols_); }

ParamMap GaussianMixture::get_params() const {
  ParamMap p;
  p.set("n_components", n_components_);
  p.set("covariance_type", covariance_type_);
  p.set("max_iter", max_iter_);
  p.set("tol", tol_);
  p.set("n_init", n_init_);
  p.set("random_state", static_cast<int>(random_state_));
  p.set("reg_covar", reg_covar_);
  p.set("init_params", init_params_);
  p.set("warm_start", warm_start_);
  return p;
}

void GaussianMixture::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_components") n_components_ = as_int(value);
  else if (key == "covariance_type") covariance_type_ = as_string(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "n_init") n_init_ = as_int(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else if (key == "reg_covar") reg_covar_ = as_real(value);
  else if (key == "init_params") init_params_ = as_string(value);
  else if (key == "warm_start") warm_start_ = as_bool(value);
  else throw ValueError("gaussian_mixture: unknown parameter '" + key + "'");
}

void GaussianMixture::save(BinaryWriter& w) const {
  write_all(w, n_components_, covariance_type_, max_iter_, tol_, n_init_,
            static_cast<int>(random_state_), reg_covar_, init_params_, warm_start_, weights_,
            means_, covariances_, lower_bound_, n_iter_, converged_, fitted_);
}

void GaussianMixture::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_components_, covariance_type_, max_iter_, tol_, n_init_, random_state, reg_covar_,
           init_params_, warm_start_, weights_, means_, covariances_, lower_bound_, n_iter_,
           converged_, fitted_);
  random_state_ = random_state;
  if (fitted_) update_cholesky();
}

}  // namespace eml
