#pragma once

#include <string>
#include <utility>

#include "eml/model/model.hpp"

namespace eml {

/// Kernel principal component analysis (Scholkopf, Smola & Muller 1998).
///
/// The kernel matrix K(X, X) is centered in feature space
/// (K - 1n K - K 1n + 1n K 1n), eigendecomposed and the leading components are
/// kept. Out-of-sample projections center K(X, X_train) with the training
/// row/column means before applying the eigenvectors.
///
/// Parameters:
///   * n_components  number of components (-1 keeps all, default -1)
///   * kernel        "rbf" (default), "linear", "poly" or "sigmoid"
///   * gamma         "scale" (default), "auto" or a positive number
///   * degree        degree of the "poly" kernel (default 3)
///   * coef0         independent term of "poly"/"sigmoid" (default 1)
///   * whiten        scale the components to unit variance (default false)
class KernelPCA : public Transformer {
 public:
  KernelPCA() = default;
  explicit KernelPCA(int n_components, std::string kernel = "rbf",
                     ParamValue gamma = std::string("scale"), int degree = 3, Real coef0 = 1,
                     bool whiten = false)
      : n_components_(n_components),
        kernel_(std::move(kernel)),
        degree_(degree),
        coef0_(coef0),
        whiten_(whiten) {
    set_param("gamma", gamma);
  }

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  /// Always throws NotSupportedError: the kernel map goes into an implicit
  /// reproducing kernel Hilbert space where a preimage of a point is generally
  /// not unique (and may not exist), so there is no well-defined inverse.
  Mat inverse_transform(const Mat& Z) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "kernel_pca"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<KernelPCA>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Eigenvalues of the centered training kernel, descending, up to n_components.
  const Vec& eigenvalues() const { return eigenvalues_; }
  /// Eigenvectors of the centered training kernel as columns (n_train x k).
  const Mat& eigenvectors() const { return eigenvectors_; }
  const Vec& explained_variance_ratio() const { return explained_variance_ratio_; }
  Real gamma_resolved() const { return gamma_resolved_; }

 private:
  int n_components_ = -1;
  std::string kernel_ = "rbf";
  std::string gamma_mode_ = "scale";  // "scale", "auto" or "value"
  Real gamma_ = 0;                   // used when gamma_mode_ == "value"
  int degree_ = 3;
  Real coef0_ = 1;
  bool whiten_ = false;

  Mat X_train_;
  Mat eigenvectors_;  // n_train x k, unit norm columns
  Vec eigenvalues_;   // k, descending
  Vec explained_variance_ratio_;
  Vec k_row_mean_;    // training row means of the uncentered kernel
  Real k_total_mean_ = 0;
  Real gamma_resolved_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
