#pragma once

#include <cstdint>
#include <string>

#include "eml/model/model.hpp"

namespace eml {

/// Non-negative matrix factorization X ~= W H with W (n x k) and H (k x p)
/// non-negative.
///
/// The Frobenius loss is minimized with multiplicative updates, optionally
/// with an L2 penalty `alpha` on both factors. `components_` stores H (the
/// k x p basis); transform() estimates the encoding W of new samples with H
/// fixed. init can be "random" or "nndsvd".
class NMF : public Transformer {
 public:
  NMF() = default;
  explicit NMF(int n_components, std::string init = "random", int max_iter = 200,
               Real tol = 1e-4, Real alpha = 0, std::int64_t random_state = -1)
      : n_components_(n_components),
        init_(std::move(init)),
        max_iter_(max_iter),
        tol_(tol),
        alpha_(alpha),
        random_state_(random_state) {}

  void fit(const Mat& X) override;
  Mat transform(const Mat& X) const override;
  /// Rebuilds the samples from an encoding: W * components_.
  Mat inverse_transform(const Mat& W) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "nmf"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override { return std::make_unique<NMF>(*this); }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// H, the non-negative basis of shape (n_components, n_features).
  const Mat& components() const { return components_; }
  /// W from the last fit (n_samples, n_components).
  const Mat& encoding() const { return W_; }
  /// Frobenius norm of the residual X - W H after fit().
  Real reconstruction_err() const { return reconstruction_err_; }
  int n_iter() const { return n_iter_; }

 private:
  int n_components_ = -1;
  std::string init_ = "random";
  int max_iter_ = 200;
  Real tol_ = 1e-4;
  Real alpha_ = 0;
  std::int64_t random_state_ = -1;

  Mat components_;  // H (k x p)
  Mat W_;           // encoding of the training data (n x k)
  Real reconstruction_err_ = 0;
  int n_iter_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
