#pragma once

#include <cstdint>
#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// Dimensionality reduction with the truncated SVD of X (no centering):
/// X ~= U_k S_k V_k^T. transform(X) = X V_k^T and inverse_transform() maps the
/// embedding back to the input space.
///
/// `algorithm` selects the solver:
///   - "arpack"     exact thin SVD (one-sided Jacobi) - default, robust,
///                  expensive for very large matrices;
///   - "randomized" randomized range finder with power iterations - fast when
///                  only a few components of a large matrix are needed.
class TruncatedSVD : public Transformer {
 public:
  TruncatedSVD() = default;
  explicit TruncatedSVD(int n_components, std::string algorithm = "arpack",
                        std::int64_t random_state = -1, int n_iter = 5)
      : n_components_(n_components),
        algorithm_(std::move(algorithm)),
        random_state_(random_state),
        n_iter_(n_iter) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  /// Maps an embedding back to the input space: Z * components_.
  Mat inverse_transform(const Mat& Z) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "truncated_svd"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<TruncatedSVD>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Right singular vectors V^T, shape (n_components, n_features).
  const Mat& components() const { return components_; }
  /// Singular values of the fitted components (descending).
  const Vec& singular_values() const { return singular_values_; }
  const Vec& explained_variance() const { return explained_variance_; }
  const Vec& explained_variance_ratio() const { return explained_variance_ratio_; }

 private:
  int n_components_ = 2;
  std::string algorithm_ = "arpack";
  std::int64_t random_state_ = -1;
  int n_iter_ = 5;

  Mat components_;
  Vec singular_values_;
  Vec explained_variance_;
  Vec explained_variance_ratio_;
  bool fitted_ = false;
};

}  // namespace eml
