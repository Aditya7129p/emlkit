#include "eml/decomposition/pca.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/stats.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {

void PCA::fit(const Mat& X) {
  if (X.rows() < 2) throw ValueError("PCA: need at least 2 samples");
  const Index n = X.rows();
  const Index p = X.cols();

  mean_.assign(static_cast<Size>(p), 0);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) mean_[static_cast<Size>(j)] += X(i, j);
  for (auto& m : mean_) m /= static_cast<Real>(n);

  Mat Xc = X;
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) Xc(i, j) -= mean_[static_cast<Size>(j)];

  const Index max_components = std::min(n, p);
  const Index k = n_components_ < 0 ? max_components : std::clamp<Index>(n_components_, 1, max_components);

  Vec eigenvalues;
  Mat eigenvectors;
  Real total_variance = 0;

  if (p <= n) {
    Mat cov(p, p, Real(0));
    linalg::gemm(true, false, 1.0 / static_cast<Real>(n - 1), Xc, Xc, 0.0, cov);
    linalg::eigh(cov, eigenvalues, eigenvectors);  // ascending
    for (Real v : eigenvalues) total_variance += std::max<Real>(v, 0);
    components_ = Mat(k, p);
    explained_variance_.resize(static_cast<Size>(k));
    singular_values_.resize(static_cast<Size>(k));
    for (Index c = 0; c < k; ++c) {
      const Index src = p - 1 - c;  // largest first
      const Real lambda = std::max<Real>(eigenvalues[static_cast<Size>(src)], 0);
      explained_variance_[static_cast<Size>(c)] = lambda;
      singular_values_[static_cast<Size>(c)] = std::sqrt(lambda * static_cast<Real>(n - 1));
      for (Index j = 0; j < p; ++j) components_(c, j) = eigenvectors(j, src);
    }
  } else {
    Mat gram(n, n, Real(0));
    linalg::gemm(false, true, 1.0, Xc, Xc, 0.0, gram);
    linalg::eigh(gram, eigenvalues, eigenvectors);
    for (Real v : eigenvalues) total_variance += std::max<Real>(v, 0) / static_cast<Real>(n - 1);
    components_ = Mat(k, p);
    explained_variance_.resize(static_cast<Size>(k));
    singular_values_.resize(static_cast<Size>(k));
    for (Index c = 0; c < k; ++c) {
      const Index src = n - 1 - c;
      const Real mu = std::max<Real>(eigenvalues[static_cast<Size>(src)], 0);
      const Real s = std::sqrt(mu);
      singular_values_[static_cast<Size>(c)] = s;
      explained_variance_[static_cast<Size>(c)] = mu / static_cast<Real>(n - 1);
      if (s > 0) {
        for (Index j = 0; j < p; ++j) {
          Real acc = 0;
          for (Index i = 0; i < n; ++i) acc += Xc(i, j) * eigenvectors(i, src);
          components_(c, j) = acc / s;
        }
      }
    }
  }

  explained_variance_ratio_.resize(static_cast<Size>(k));
  for (Index c = 0; c < k; ++c)
    explained_variance_ratio_[static_cast<Size>(c)] =
        total_variance > 0 ? explained_variance_[static_cast<Size>(c)] / total_variance : 0;
  fitted_ = true;
}

Mat PCA::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("PCA: not fitted");
  check_features(X, static_cast<Index>(mean_.size()), "PCA");
  Mat centered = X;
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j) centered(i, j) -= mean_[static_cast<Size>(j)];
  Mat Z;
  linalg::gemm(centered, components_.transpose(), Z);
  if (whiten_) {
    for (Index c = 0; c < Z.cols(); ++c) {
      const Real s = std::sqrt(explained_variance_[static_cast<Size>(c)]);
      if (s > 0)
        for (Index i = 0; i < Z.rows(); ++i) Z(i, c) /= s;
    }
  }
  return Z;
}

Mat PCA::inverse_transform(const Mat& Z) const {
  if (!fitted_) throw NotFittedError("PCA: not fitted");
  Mat unwhitened = Z;
  if (whiten_) {
    for (Index c = 0; c < unwhitened.cols(); ++c) {
      const Real s = std::sqrt(explained_variance_[static_cast<Size>(c)]);
      if (s > 0)
        for (Index i = 0; i < unwhitened.rows(); ++i) unwhitened(i, c) *= s;
    }
  }
  Mat out;
  linalg::gemm(unwhitened, components_, out);
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j) out(i, j) += mean_[static_cast<Size>(j)];
  return out;
}

ParamMap PCA::get_params() const {
  ParamMap p;
  p.set("n_components", n_components_);
  p.set("whiten", whiten_);
  return p;
}

void PCA::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_components") n_components_ = as_int(value);
  else if (key == "whiten") whiten_ = as_bool(value);
  else throw ValueError("pca: unknown parameter '" + key + "'");
}

void PCA::save(BinaryWriter& w) const {
  write_all(w, n_components_, whiten_, components_, explained_variance_,
            explained_variance_ratio_, singular_values_, mean_, fitted_);
}

void PCA::load(BinaryReader& r) {
  read_all(r, n_components_, whiten_, components_, explained_variance_,
           explained_variance_ratio_, singular_values_, mean_, fitted_);
}

}  // namespace eml
