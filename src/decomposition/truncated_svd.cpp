#include "eml/decomposition/truncated_svd.hpp"

#include <algorithm>
#include <cmath>

#include "eml/core/rng.hpp"
#include "eml/linalg/blas.hpp"
#include "eml/linalg/decomposition.hpp"

namespace eml {
namespace {

/// Randomized range finder: X ~= Q (Q^T X), then an exact SVD of the small
/// matrix Q^T X. Power iterations sharpen the range estimate.
void randomized_svd(const Mat& X, Index k, int n_power_iter, std::uint64_t seed, Mat& U, Vec& S,
                    Mat& Vt) {
  const Index n = X.rows();
  const Index p = X.cols();
  const Index l = std::min(std::min(n, p), k + 10);

  Rng rng(seed);
  Mat Omega(p, l);
  for (Index i = 0; i < p; ++i)
    for (Index j = 0; j < l; ++j) Omega(i, j) = rng.normal();

  Mat Y(n, l, Real(0));
  linalg::gemm(X, Omega, Y);
  for (int it = 0; it < n_power_iter; ++it) {
    Mat Q, R;
    linalg::qr(Y, Q, R);
    Mat Z(p, l, Real(0));
    linalg::gemm(true, false, 1.0, X, Q, 0.0, Z);
    Mat next(n, l, Real(0));
    linalg::gemm(false, false, 1.0, X, Z, 0.0, next);
    Y = std::move(next);
  }

  Mat Q, R;
  linalg::qr(Y, Q, R);
  Mat B(l, p, Real(0));
  linalg::gemm(true, false, 1.0, Q, X, 0.0, B);
  Mat Ub, Vb;
  Vec Sb;
  linalg::svd(B, Ub, Sb, Vb);

  U = Mat(n, l, Real(0));
  linalg::gemm(Q, Ub, U);
  S = std::move(Sb);
  Vt = std::move(Vb);
}

}  // namespace

void TruncatedSVD::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("TruncatedSVD: empty input");
  if (algorithm_ != "arpack" && algorithm_ != "randomized")
    throw ValueError("TruncatedSVD: algorithm must be 'arpack' or 'randomized'");
  if (n_iter_ < 0) throw ValueError("TruncatedSVD: n_iter must be >= 0");
  const Index max_k = std::min(X.rows(), X.cols());
  if (n_components_ < 1 || n_components_ > max_k)
    throw ValueError("TruncatedSVD: n_components must be in [1, min(n_samples, n_features)]");

  Mat U, Vt;
  Vec S;
  if (algorithm_ == "randomized") {
    randomized_svd(X, n_components_, n_iter_, resolve_seed(random_state_), U, S, Vt);
  } else {
    linalg::svd(X, U, S, Vt);
  }

  const Index k = n_components_;
  components_ = Mat(k, X.cols());
  singular_values_.resize(static_cast<Size>(k));
  for (Index c = 0; c < k; ++c) {
    singular_values_[static_cast<Size>(c)] = S[static_cast<Size>(c)];
    for (Index j = 0; j < X.cols(); ++j)
      components_(c, j) = Vt(c, j);
  }

  Real total = 0;
  for (Index i = 0; i < X.size(); ++i) total += X[i] * X[i];
  explained_variance_.resize(static_cast<Size>(k));
  explained_variance_ratio_.resize(static_cast<Size>(k));
  for (Index c = 0; c < k; ++c) {
    const Real s2 = S[static_cast<Size>(c)] * S[static_cast<Size>(c)];
    explained_variance_[static_cast<Size>(c)] =
        X.rows() > 1 ? s2 / static_cast<Real>(X.rows() - 1) : s2;
    explained_variance_ratio_[static_cast<Size>(c)] = total > 0 ? s2 / total : 0;
  }
  fitted_ = true;
}

Mat TruncatedSVD::transform(const Mat& X) const {
  if (!fitted_) throw NotFittedError("TruncatedSVD: not fitted");
  check_features(X, components_.cols(), "TruncatedSVD");
  Mat Z;
  linalg::gemm(X, components_.transpose(), Z);
  return Z;
}

Mat TruncatedSVD::inverse_transform(const Mat& Z) const {
  if (!fitted_) throw NotFittedError("TruncatedSVD: not fitted");
  if (Z.cols() != components_.rows())
    throw ShapeError("TruncatedSVD::inverse_transform: expected " +
                     std::to_string(components_.rows()) + " columns, got " +
                     std::to_string(Z.cols()));
  Mat out;
  linalg::gemm(Z, components_, out);
  return out;
}

ParamMap TruncatedSVD::get_params() const {
  ParamMap p;
  p.set("n_components", n_components_);
  p.set("algorithm", algorithm_);
  p.set("random_state", static_cast<int>(random_state_));
  p.set("n_iter", n_iter_);
  return p;
}

void TruncatedSVD::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_components") n_components_ = as_int(value);
  else if (key == "algorithm") algorithm_ = as_string(value);
  else if (key == "random_state") random_state_ = as_int(value);
  else if (key == "n_iter") n_iter_ = as_int(value);
  else throw ValueError("truncated_svd: unknown parameter '" + key + "'");
}

void TruncatedSVD::save(BinaryWriter& w) const {
  write_all(w, n_components_, algorithm_, static_cast<int>(random_state_), n_iter_, components_,
            singular_values_, explained_variance_, explained_variance_ratio_, fitted_);
}

void TruncatedSVD::load(BinaryReader& r) {
  int random_state = -1;
  read_all(r, n_components_, algorithm_, random_state, n_iter_, components_, singular_values_,
           explained_variance_, explained_variance_ratio_, fitted_);
  random_state_ = random_state;
}

}  // namespace eml
