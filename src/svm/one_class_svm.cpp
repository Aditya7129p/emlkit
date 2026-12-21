#include "eml/svm/one_class_svm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace eml {
namespace {

enum class KernelType { Linear, Rbf, Poly, Sigmoid };

KernelType parse_kernel(const std::string& name) {
  if (name == "linear") return KernelType::Linear;
  if (name == "rbf") return KernelType::Rbf;
  if (name == "poly") return KernelType::Poly;
  if (name == "sigmoid") return KernelType::Sigmoid;
  throw ValueError("OneClassSVM: unknown kernel '" + name + "'");
}

struct KernelSpec {
  KernelType type = KernelType::Rbf;
  Real gamma = 0;
  int degree = 3;
  Real coef0 = 0;
};

Real kernel_value(const KernelSpec& spec, const Real* a, const Real* b, Index d) {
  Real dot = 0;
  switch (spec.type) {
    case KernelType::Rbf: {
      Real sq = 0;
      for (Index j = 0; j < d; ++j) {
        const Real diff = a[j] - b[j];
        sq += diff * diff;
      }
      return std::exp(-spec.gamma * sq);
    }
    case KernelType::Linear: {
      for (Index j = 0; j < d; ++j) dot += a[j] * b[j];
      return dot;
    }
    case KernelType::Poly: {
      for (Index j = 0; j < d; ++j) dot += a[j] * b[j];
      return std::pow(spec.gamma * dot + spec.coef0, static_cast<Real>(spec.degree));
    }
    case KernelType::Sigmoid: {
      for (Index j = 0; j < d; ++j) dot += a[j] * b[j];
      return std::tanh(spec.gamma * dot + spec.coef0);
    }
  }
  return 0;
}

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
      throw ValueError("one_class_svm: gamma must be 'scale', 'auto' or a positive number");
    mode = s;
  } else {
    const Real g = as_real(value);
    if (g <= 0) throw ValueError("one_class_svm: gamma must be > 0");
    mode = "value";
    gamma = g;
  }
}

/// Bounded LRU cache of Gram matrix rows (same scheme as the C-SVC solver).
class KernelCache {
 public:
  KernelCache(const Mat& X, const KernelSpec& spec, Size capacity)
      : X_(X),
        spec_(spec),
        capacity_(std::max<Size>(
            2, std::min<Size>(capacity, static_cast<Size>(std::max<Index>(X.rows(), 1))))) {
    rows_.resize(capacity_);
    row_id_.assign(capacity_, -1);
    stamp_.assign(capacity_, 0);
    slot_of_.assign(static_cast<Size>(X.rows()), -1);
  }

  Real diag(Index i) const {
    return kernel_value(spec_, X_.row(i).data(), X_.row(i).data(), X_.cols());
  }

  /// Returns the i-th Gram row. The reference is invalidated by the next call.
  const Vec& row(Index i) {
    const int id = static_cast<int>(i);
    int slot = slot_of_[static_cast<Size>(id)];
    if (slot >= 0) {
      stamp_[static_cast<Size>(slot)] = ++clock_;
      return rows_[static_cast<Size>(slot)];
    }
    Size victim = 0;
    for (Size s = 0; s < capacity_; ++s) {
      if (row_id_[s] < 0) {
        victim = s;
        break;
      }
      if (stamp_[s] < stamp_[victim]) victim = s;
    }
    if (row_id_[victim] >= 0) slot_of_[static_cast<Size>(row_id_[victim])] = -1;
    Vec& r = rows_[victim];
    r.resize(static_cast<Size>(X_.rows()));
    const Real* xi = X_.row(i).data();
    for (Index j = 0; j < X_.rows(); ++j)
      r[static_cast<Size>(j)] = kernel_value(spec_, xi, X_.row(j).data(), X_.cols());
    row_id_[victim] = id;
    slot_of_[static_cast<Size>(id)] = static_cast<int>(victim);
    stamp_[victim] = ++clock_;
    return r;
  }

 private:
  Mat X_;
  KernelSpec spec_;
  Size capacity_;
  std::vector<Vec> rows_;
  std::vector<int> row_id_;
  std::vector<std::uint64_t> stamp_;
  std::vector<int> slot_of_;
  std::uint64_t clock_ = 0;
};

Size cache_capacity(Index n_samples) {
  const Size row_bytes =
      std::max<Size>(sizeof(Real) * static_cast<Size>(std::max<Index>(n_samples, 1)), 1);
  constexpr Size kCacheBytes = Size(64) << 20;  // 64 MiB
  return std::max<Size>(4, kCacheBytes / row_bytes);
}

struct OneClassSmoResult {
  Vec alpha;
  Real rho = 0;
  int n_iter = 0;
  bool converged = false;
};

/// SMO for  min 1/2 a^T K a  s.t.  0 <= a <= upper, sum a = 1.
/// The equality constraint is preserved by moving mass between a pair
/// (i, j): a_i += delta, a_j -= delta.
OneClassSmoResult solve_one_class(const Mat& X, const KernelSpec& spec, Real nu, Real tol,
                                  int max_iter) {
  const Index n = X.rows();
  const Real upper = 1 / (nu * static_cast<Real>(n));
  KernelCache kernel(X, spec, cache_capacity(n));

  // Feasible start in the spirit of libsvm: fill the upper bound first.
  Vec alpha(static_cast<Size>(n), 0);
  const Real nu_n = nu * static_cast<Real>(n);
  const Index n_full = std::min<Index>(static_cast<Index>(nu_n), n);
  for (Index i = 0; i < n_full; ++i) alpha[static_cast<Size>(i)] = upper;
  if (n_full < n)
    alpha[static_cast<Size>(n_full)] = (nu_n - static_cast<Real>(n_full)) * upper;

  Vec G(static_cast<Size>(n), 0);  // G = K a
  for (Index t = 0; t < n; ++t) {
    const Real a = alpha[static_cast<Size>(t)];
    if (a == 0) continue;
    const Vec Kt = kernel.row(t);
    for (Index s = 0; s < n; ++s) G[static_cast<Size>(s)] += a * Kt[static_cast<Size>(s)];
  }

  const Real inf = std::numeric_limits<Real>::infinity();
  const int limit = max_iter > 0 ? max_iter : std::numeric_limits<int>::max() / 2;
  int iter = 0;
  bool converged = false;
  for (; iter < limit; ++iter) {
    // First order selection: i can increase (a_i < upper), j can decrease
    // (a_j > 0).
    Real Gmax = -inf;
    Index i = -1;
    Real Gmax2 = -inf;
    for (Index t = 0; t < n; ++t) {
      const Real a = alpha[static_cast<Size>(t)];
      const Real g = G[static_cast<Size>(t)];
      if (a < upper && -g > Gmax) {
        Gmax = -g;
        i = t;
      }
      if (a > 0) Gmax2 = std::max(Gmax2, g);
    }
    if (i < 0 || Gmax + Gmax2 < tol) {
      converged = true;
      break;
    }

    const Vec Ki = kernel.row(i);
    Real obj_min = inf;
    Index j = -1;
    const Real diag_i = kernel.diag(i);
    for (Index t = 0; t < n; ++t) {
      if (alpha[static_cast<Size>(t)] <= 0) continue;
      const Real grad_diff = Gmax + G[static_cast<Size>(t)];
      if (grad_diff <= 0) continue;
      Real quad = diag_i + kernel.diag(t) - 2 * Ki[static_cast<Size>(t)];
      if (quad <= 0) quad = 1e-12;
      const Real obj = -(grad_diff * grad_diff) / quad;
      if (obj < obj_min) {
        obj_min = obj;
        j = t;
      }
    }
    if (j < 0) {
      converged = true;
      break;
    }

    const Vec Kj = kernel.row(j);
    Real quad = diag_i + kernel.diag(j) - 2 * Ki[static_cast<Size>(j)];
    if (quad <= 0) quad = 1e-12;
    Real delta = (G[static_cast<Size>(j)] - G[static_cast<Size>(i)]) / quad;
    const Real lo =
        std::max(-alpha[static_cast<Size>(i)], alpha[static_cast<Size>(j)] - upper);
    const Real hi =
        std::min(upper - alpha[static_cast<Size>(i)], alpha[static_cast<Size>(j)]);
    delta = std::clamp(delta, lo, hi);
    if (delta == 0) break;  // numerical stall: keep the current solution

    alpha[static_cast<Size>(i)] += delta;
    alpha[static_cast<Size>(j)] -= delta;
    for (Index t = 0; t < n; ++t)
      G[static_cast<Size>(t)] +=
          delta * (Ki[static_cast<Size>(t)] - Kj[static_cast<Size>(t)]);
  }

  // rho is the multiplier of the equality constraint: G_t == rho at free
  // multipliers.
  Real ub = inf;
  Real lb = -inf;
  Real sum_free = 0;
  int nr_free = 0;
  for (Index t = 0; t < n; ++t) {
    const Real a = alpha[static_cast<Size>(t)];
    const Real g = G[static_cast<Size>(t)];
    if (a >= upper) {
      lb = std::max(lb, g);
    } else if (a <= 0) {
      ub = std::min(ub, g);
    } else {
      ++nr_free;
      sum_free += g;
    }
  }
  OneClassSmoResult out;
  out.alpha = std::move(alpha);
  if (nr_free > 0) out.rho = sum_free / static_cast<Real>(nr_free);
  else if (std::isfinite(ub) && std::isfinite(lb)) out.rho = (ub + lb) / 2;
  else if (std::isfinite(ub)) out.rho = ub;
  else if (std::isfinite(lb)) out.rho = lb;
  else out.rho = 0;
  out.n_iter = iter;
  out.converged = converged;
  return out;
}

}  // namespace

void OneClassSVM::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("OneClassSVM: empty input");
  if (!(nu_ > 0) || nu_ > 1) throw ValueError("OneClassSVM: nu must be in (0, 1]");
  if (tol_ <= 0) throw ValueError("OneClassSVM: tol must be > 0");
  const KernelSpec spec{parse_kernel(kernel_), resolve_gamma(gamma_mode_, gamma_, X), degree_,
                        coef0_};
  if (!(spec.gamma > 0)) throw ValueError("OneClassSVM: gamma must be > 0");
  gamma_resolved_ = spec.gamma;

  const OneClassSmoResult res = solve_one_class(X, spec, nu_, tol_, max_iter_);
  offset_ = res.rho;
  n_iter_ = res.n_iter;

  std::vector<Index> sv;
  for (Index t = 0; t < X.rows(); ++t)
    if (res.alpha[static_cast<Size>(t)] > 1e-12) sv.push_back(t);
  support_vectors_ = Mat(static_cast<Index>(sv.size()), X.cols());
  dual_coef_.resize(sv.size());
  for (Size r = 0; r < sv.size(); ++r) {
    std::copy_n(X.row(sv[r]).begin(), static_cast<Size>(X.cols()),
                support_vectors_.row(static_cast<Index>(r)).begin());
    dual_coef_[r] = res.alpha[static_cast<Size>(sv[r])];
  }
  fitted_ = true;
}

Vec OneClassSVM::score_samples(const Mat& X) const {
  if (!fitted_) throw NotFittedError("one_class_svm: not fitted");
  check_features(X, support_vectors_.cols(), "one_class_svm");
  const KernelSpec spec{parse_kernel(kernel_), gamma_resolved_, degree_, coef0_};
  Vec out(static_cast<Size>(X.rows()), 0);
  for (Index s = 0; s < X.rows(); ++s) {
    Real sum = 0;
    for (Index t = 0; t < support_vectors_.rows(); ++t) {
      const Real c = dual_coef_[static_cast<Size>(t)];
      if (c == 0) continue;
      sum +=
          c * kernel_value(spec, support_vectors_.row(t).data(), X.row(s).data(), X.cols());
    }
    out[static_cast<Size>(s)] = sum;
  }
  return out;
}

Vec OneClassSVM::decision_function(const Mat& X) const {
  Vec out = score_samples(X);
  for (Real& v : out) v -= offset_;
  return out;
}

Labels OneClassSVM::predict(const Mat& X) const {
  const Vec dec = decision_function(X);
  Labels out(dec.size());
  for (Size i = 0; i < dec.size(); ++i) out[i] = dec[i] > 0 ? 1 : -1;
  return out;
}

ParamMap OneClassSVM::get_params() const {
  ParamMap p;
  p.set("kernel", kernel_);
  p.set("nu", nu_);
  p.set("gamma", gamma_to_param(gamma_mode_, gamma_));
  p.set("degree", degree_);
  p.set("coef0", coef0_);
  p.set("tol", tol_);
  p.set("max_iter", max_iter_);
  return p;
}

void OneClassSVM::set_param(const std::string& key, const ParamValue& value) {
  if (key == "kernel") kernel_ = as_string(value);
  else if (key == "nu") nu_ = as_real(value);
  else if (key == "gamma") set_gamma_param(value, gamma_mode_, gamma_);
  else if (key == "degree") degree_ = as_int(value);
  else if (key == "coef0") coef0_ = as_real(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else throw ValueError("one_class_svm: unknown parameter '" + key + "'");
}

void OneClassSVM::save(BinaryWriter& w) const {
  write_all(w, nu_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_,
            support_vectors_, dual_coef_, offset_, gamma_resolved_, n_iter_, fitted_);
}

void OneClassSVM::load(BinaryReader& r) {
  read_all(r, nu_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_,
           support_vectors_, dual_coef_, offset_, gamma_resolved_, n_iter_, fitted_);
}

}  // namespace eml
