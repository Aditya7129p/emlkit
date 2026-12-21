#pragma once

#include <memory>
#include <string>
#include <vector>

#include "eml/core/matrix.hpp"
#include "eml/model/model.hpp"

namespace eml {

/// Base class for covariance functions used by GaussianProcessRegressor.
///
/// Hyperparameters are exposed in log space (`log_params` / `set_log_params`)
/// so that unconstrained optimizers can tune them while keeping every
/// parameter positive. `gradients` returns dK/dtheta for each log
/// hyperparameter, which is what the marginal likelihood optimization needs.
class Kernel {
 public:
  virtual ~Kernel() = default;

  /// Identifier, e.g. "rbf", "matern32" or "linear".
  virtual std::string name() const = 0;

  /// Covariance matrix K(X, X).
  virtual Mat evaluate(const Mat& X) const = 0;

  /// Cross covariance K(X, Y) between two row sets.
  virtual Mat cross(const Mat& X, const Mat& Y) const = 0;

  /// Diagonal k(x, x) for every row of X.
  virtual Vec diag(const Mat& X) const = 0;

  /// Log hyperparameters (the optimization variables).
  virtual Vec log_params() const = 0;

  /// Sets all hyperparameters from their log values.
  virtual void set_log_params(const Vec& theta) = 0;

  /// Gradient of K(X, X) with respect to every log hyperparameter.
  virtual std::vector<Mat> gradients(const Mat& X) const = 0;

  /// Deep copy.
  virtual std::unique_ptr<Kernel> clone() const = 0;
};

/// Squared exponential (RBF) kernel:
///   k(x, y) = constant * exp(-||x - y||^2 / (2 * length_scale^2))
class RbfKernel : public Kernel {
 public:
  explicit RbfKernel(Real length_scale = 1.0, Real constant = 1.0);

  std::string name() const override { return "rbf"; }
  Mat evaluate(const Mat& X) const override;
  Mat cross(const Mat& X, const Mat& Y) const override;
  Vec diag(const Mat& X) const override;
  Vec log_params() const override;
  void set_log_params(const Vec& theta) override;
  std::vector<Mat> gradients(const Mat& X) const override;
  std::unique_ptr<Kernel> clone() const override { return std::make_unique<RbfKernel>(*this); }

  Real length_scale() const { return length_scale_; }
  Real constant() const { return constant_; }

 private:
  Real length_scale_ = 1.0;
  Real constant_ = 1.0;
};

/// Matern kernel with nu = 1.5 or 2.5:
///   nu = 1.5: k = c (1 + a r) exp(-a r),                    a = sqrt(3)
///   nu = 2.5: k = c (1 + a r + a^2 r^2 / 3) exp(-a r),        a = sqrt(5)
/// where r = ||x - y|| / length_scale.
class MaternKernel : public Kernel {
 public:
  explicit MaternKernel(Real nu = 1.5, Real length_scale = 1.0, Real constant = 1.0);

  std::string name() const override;
  Mat evaluate(const Mat& X) const override;
  Mat cross(const Mat& X, const Mat& Y) const override;
  Vec diag(const Mat& X) const override;
  Vec log_params() const override;
  void set_log_params(const Vec& theta) override;
  std::vector<Mat> gradients(const Mat& X) const override;
  std::unique_ptr<Kernel> clone() const override { return std::make_unique<MaternKernel>(*this); }

  Real nu() const { return nu_; }
  Real length_scale() const { return length_scale_; }
  Real constant() const { return constant_; }

 private:
  Real nu_ = 1.5;
  Real length_scale_ = 1.0;
  Real constant_ = 1.0;
};

/// Dot product kernel: k(x, y) = constant * x . y
class LinearKernel : public Kernel {
 public:
  explicit LinearKernel(Real constant = 1.0);

  std::string name() const override { return "linear"; }
  Mat evaluate(const Mat& X) const override;
  Mat cross(const Mat& X, const Mat& Y) const override;
  Vec diag(const Mat& X) const override;
  Vec log_params() const override;
  void set_log_params(const Vec& theta) override;
  std::vector<Mat> gradients(const Mat& X) const override;
  std::unique_ptr<Kernel> clone() const override { return std::make_unique<LinearKernel>(*this); }

  Real constant() const { return constant_; }

 private:
  Real constant_ = 1.0;
};

/// White noise kernel: k(x, y) = noise_level when x == y, else 0.
class WhiteKernel : public Kernel {
 public:
  explicit WhiteKernel(Real noise_level = 1.0);

  std::string name() const override { return "white"; }
  Mat evaluate(const Mat& X) const override;
  Mat cross(const Mat& X, const Mat& Y) const override;
  Vec diag(const Mat& X) const override;
  Vec log_params() const override;
  void set_log_params(const Vec& theta) override;
  std::vector<Mat> gradients(const Mat& X) const override;
  std::unique_ptr<Kernel> clone() const override { return std::make_unique<WhiteKernel>(*this); }

  Real noise_level() const { return noise_level_; }

 private:
  Real noise_level_ = 1.0;
};

/// Creates a kernel by name: "rbf", "matern32", "matern52", "linear", "white".
/// Throws ValueError for unknown names.
std::unique_ptr<Kernel> make_kernel(const std::string& name);

/// Gaussian process regression with a squared-exponential (RBF) kernel by
/// default. The posterior mean is k_*^T (K + alpha I)^-1 y; hyperparameters can
/// be tuned by maximizing the log marginal likelihood with L-BFGS.
class GaussianProcessRegressor : public Regressor {
 public:
  GaussianProcessRegressor();
  GaussianProcessRegressor(const GaussianProcessRegressor& other);
  GaussianProcessRegressor& operator=(const GaussianProcessRegressor& other);

  void fit(const Mat& X, const Vec& y) override;
  Vec predict(const Mat& X) const override;
  /// Predictions plus the predictive standard deviation.
  Vec predict(const Mat& X, Vec& stddev) const;
  /// Predictions and standard deviations through output arguments.
  void predict(const Mat& X, Vec& mean, Vec& stddev) const;
  bool fitted() const override { return fitted_; }

  std::string name() const override { return "gaussian_process"; }
  ParamMap get_params() const override;
  void set_param(const std::string& key, const ParamValue& value) override;
  std::unique_ptr<Configurable> clone() const override {
    return std::make_unique<GaussianProcessRegressor>(*this);
  }
  void save(BinaryWriter& w) const override;
  void load(BinaryReader& r) override;

  /// Draws `n_samples` functions from the predictive distribution at X.
  /// Rows are samples, columns are test points.
  Mat sample_y(const Mat& X, int n_samples) const;

  /// Kernel in use (after fit: with optimized hyperparameters).
  const Kernel& kernel() const { return *kernel_; }

  /// Log marginal likelihood of the fitted model.
  Real log_marginal_likelihood() const;

  Real y_mean() const { return y_mean_; }
  Real y_std() const { return y_std_; }

 private:
  Vec predict_raw(const Mat& X, Vec* stddev) const;

  std::string kernel_name_ = "rbf";
  Real alpha_ = 1e-10;
  bool normalize_y_ = false;
  bool optimizer_ = true;
  int n_restarts_optimizer_ = 0;
  int random_state_ = -1;
  std::unique_ptr<Kernel> kernel_;

  Mat X_train_;
  Vec y_train_;
  Real y_mean_ = 0;
  Real y_std_ = 1;
  Vec coef_;
  Mat L_;
  Real log_likelihood_ = 0;
  bool fitted_ = false;
};

}  // namespace eml
