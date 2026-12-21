#include "eml/decomposition/kernel_pca.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {
namespace {

enum class KernelType { Linear, Rbf, Poly, Sigmoid };

KernelType parse_kernel(const std::string& name) {
  if (name == "linear") return KernelType::Linear;
  if (name == "rbf") return KernelType::Rbf;
  if (name == "poly") return KernelType::Poly;
  if (name == "sigmoid") return KernelType::Sigmoid;
  throw ValueError("KernelPCA: unknown kernel '" + name + "'");
}

struct KernelSpec {
  KernelType type = KernelType::Rbf;
  Real gamma = 0;
  int degree = 3;
  Real coef0 = 1;
};

Real resolve_gamma(const std::string& mode, Real value, const Mat& X) {
  if (mode == "value") return value;
  if (mode == "auto") return X.cols() > 0 ? Real(1) / static_cast<Real>(X.cols()) : Real(1);
  // "scale": 1 / (n_features * variance of X)
  if (X.rows() == 0 || X.cols() == 0) return 1;
  Real var = 0;
  for (Index j = 0; j < X.cols(); ++j) {
    Real mean = 0;
    for (Index i = 0; i < X.rows(); ++i) mean += X(i, j);
    mean /= static_cast<Real>(X.rows());
    Real s = 0;
    for (Index i = 0; i < X.rows(); ++i) {
      const Real diff = X(i, j) - mean;
      s += diff * diff;
    }
    var += s / static_cast<Real>(X.rows());
  }
  var /= static_cast<Real>(X.cols());
  return var > 0 ? 1 / (static_cast<Real>(X.cols()) * var) : 1;
}

ParamValue gamma_to_param(const std::string& mode, Real value) {
  if (mode == "value") return ParamValue(value);
  return ParamValue(mode);
}

void set_gamma_param(const ParamValue& value, std::string& mode, Real& gamma) {
  if (std::holds_alternative<std::string>(value)) {
    const std::string& s = as_string(value);
    if (s != "scale" && s != "auto")
      throw ValueError("kernel_pca: gamma must be 'scale', 'auto' or a positive number");
    mode = s;
  } else {
    const Real g = as_real(value);
    if (g <= 0) throw ValueError("kernel_pca: gamma must be > 0");
    mode = "value";
    gamma = g;
  }
}

void kernel_matrix(const Mat& A, const Mat& B, const KernelSpec& spec, Mat& out) {
  if (spec.type == KernelType::Rbf) {
    distance::pairwise_squared_euclidean(A, B, out);
    for (Index i = 0; i < out.size(); ++i) out[i] = std::exp(-spec.gamma * out[i]);
    return;
  }
  Mat dots;
  linalg::gemm(A, B.transpose(), dots);
  out = std::move(dots);
  switch (spec.type) {
    case KernelType::Linear:
      break;
    case KernelType::Poly:
      for (Index i = 0; i < out.size(); ++i)
        out[i] = std::pow(spec.gamma * out[i] + spec.coef0, static_cast<Real>(spec.degree));
      break;
    case KernelType::Sigmoid:
      for (Index i = 0; i < out.size(); ++i)
        out[i] = std::tanh(spec.gamma * out[i] + spec.coef0);
      break;
    case KernelType::Rbf:
      break;
  }
}

}  // namespace

void KernelPCA::fit(const Mat& X) {
  if (X.rows() < 2) throw ValueError("KernelPCA: need at least 2 samples");
  if (X.cols() == 0) throw ValueError("KernelPCA: empty input");
  const KernelSpec spec{parse_kernel(kernel_), resolve_gamma(gamma_mode_, gamma_, X), degree_,
                        coef0_};
  if (!(spec.gamma > 0)) throw ValueError("KernelPCA: gamma must be > 0");
  gamma_resolved_ = spec.gamma;
  X_train_ = X;

  const Index n = X.rows();
  Mat K;
  kernel_matrix(X, X, spec, K);

  // Center in feature space: K - 1n K - K 1n + 1n K 1n. For the square
  // training kernel the row and column means coincide.
  k_row_mean_.assign(static_cast<Size>(n), 0);
  for (Index i = 0; i < n; ++i) {
    Real s = 0;
    for (Index j = 0; j < n; ++j) s += K(i, j);
    k_row_mean_[static_cast<Size>(i)] = s / static_cast<Real>(n);
  }
  k_total_mean_ = 0;
  for (Real m : k_row_mean_) k_total_mean_ += m;
  k_total_mean_ /= static_cast<Real>(n);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j)
      K(i, j) -= k_row_mean_[static_cast<Size>(i)] + k_row_mean_[static_cast<Size>(j)] -
                 k_total_mean_;

  Vec eigenvalues;
  Mat eigenvectors;
  linalg::eigh(K, eigenvalues, eigenvectors);  // ascending

  const Index k = n_components_ < 0 ? n : std::clamp<Index>(n_components_, 1, n);
  eigenvalues_.resize(static_cast<Size>(k));
  eigenvectors_ = Mat(n, k);
  Real total = 0;
  for (Real v : eigenvalues) total += std::max<Real>(v, 0);
  explained_variance_ratio_.resize(static_cast<Size>(k));
  for (Index c = 0; c < k; ++c) {
    const Index src = n - 1 - c;  // largest first
    const Real lambda = std::max<Real>(eigenvalues[static_cast<Size>(src)], 0);
    eigenvalues_[static_cast<Size>(c)] = lambda;
    explained_variance_ratio_[static_cast<Size>(c)] = total > 0 ? lambda / total : 0;
    for (Index i = 0; i < n; ++i) eigenvectors_(i, c) = eigenvectors(i, src);
  }
  fitted_ = true;
}

Mat KernelPCA::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("KernelPCA: not fitted");
  check_features(X, X_train_.cols(), "KernelPCA");
  const KernelSpec spec{parse_kernel(kernel_), gamma_resolved_, degree_, coef0_};
  const Index n_train = X_train_.rows();
  Mat K;
  kernel_matrix(X, X_train_, spec, K);

  // Center with the training row/column means (KernelCenterer semantics).
  for (Index i = 0; i < K.rows(); ++i) {
    Real row_mean = 0;
    for (Index j = 0; j < n_train; ++j) row_mean += K(i, j);
    row_mean /= static_cast<Real>(n_train);
    for (Index j = 0; j < n_train; ++j)
      K(i, j) = K(i, j) - row_mean - k_row_mean_[static_cast<Size>(j)] + k_total_mean_;
  }

  Mat Z;
  linalg::gemm(K, eigenvectors_, Z);

  Real max_lambda = 0;
  for (Real v : eigenvalues_) max_lambda = std::max(max_lambda, v);
  const Real eps = 1e-12 * std::max<Real>(1, max_lambda);
  for (Index c = 0; c < Z.cols(); ++c) {
    const Real lambda = eigenvalues_[static_cast<Size>(c)];
    if (!(lambda > eps)) {
      for (Index i = 0; i < Z.rows(); ++i) Z(i, c) = 0;
      continue;
    }
    // Projection is Kc * v / sqrt(lambda); whitening rescales each component
    // to unit sample variance (variance of the plain projection is
    // lambda / (n_train - 1)).
    const Real scale = whiten_ ? std::sqrt(static_cast<Real>(n_train - 1)) / lambda
                               : 1 / std::sqrt(lambda);
    for (Index i = 0; i < Z.rows(); ++i) Z(i, c) *= scale;
  }
  return Z;
}

Mat KernelPCA::inverse_transform(const Mat& Z) const {
  (void)Z;
  throw NotSupportedError(
      "kernel_pca: inverse_transform is not supported because the kernel induces an implicit "
      "feature map whose preimage is not unique (and may not exist)");
}

ParamMap KernelPCA::get_params() const {
  ParamMap p;
  p.set("n_components", n_components_);
  p.set("kernel", kernel_);
  p.set("gamma", gamma_to_param(gamma_mode_, gamma_));
  p.set("degree", degree_);
  p.set("coef0", coef0_);
  p.set("whiten", whiten_);
  return p;
}

void KernelPCA::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_components") n_components_ = as_int(value);
  else if (key == "kernel") kernel_ = as_string(value);
  else if (key == "gamma") set_gamma_param(value, gamma_mode_, gamma_);
  else if (key == "degree") degree_ = as_int(value);
  else if (key == "coef0") coef0_ = as_real(value);
  else if (key == "whiten") whiten_ = as_bool(value);
  else throw ValueError("kernel_pca: unknown parameter '" + key + "'");
}

void KernelPCA::save(BinaryWriter& w) const {
  write_all(w, n_components_, kernel_, gamma_mode_, gamma_, degree_, coef0_, whiten_, X_train_,
            eigenvectors_, eigenvalues_, explained_variance_ratio_, k_row_mean_, k_total_mean_,
            gamma_resolved_, fitted_);
}

void KernelPCA::load(BinaryReader& r) {
  read_all(r, n_components_, kernel_, gamma_mode_, gamma_, degree_, coef0_, whiten_, X_train_,
           eigenvectors_, eigenvalues_, explained_variance_ratio_, k_row_mean_, k_total_mean_,
           gamma_resolved_, fitted_);
}

}  // namespace eml
