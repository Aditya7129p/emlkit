#include "eml/svm/svm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "eml/linalg/blas.hpp"

namespace eml {
namespace {

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

enum class KernelType { Linear, Rbf, Poly, Sigmoid };

KernelType parse_kernel(const std::string& name) {
  if (name == "linear") return KernelType::Linear;
  if (name == "rbf") return KernelType::Rbf;
  if (name == "poly") return KernelType::Poly;
  if (name == "sigmoid") return KernelType::Sigmoid;
  throw ValueError("SVM: unknown kernel '" + name + "'");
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

void set_gamma_param(const std::string& owner, const ParamValue& value, std::string& mode, Real& gamma) {
  if (std::holds_alternative<std::string>(value)) {
    const std::string& s = as_string(value);
    if (s != "scale" && s != "auto")
      throw ValueError(owner + ": gamma must be 'scale', 'auto' or a positive number");
    mode = s;
  } else {
    const Real g = as_real(value);
    if (g <= 0) throw ValueError(owner + ": gamma must be > 0");
    mode = "value";
    gamma = g;
  }
}

// ---------------------------------------------------------------------------
// Kernel cache (LRU rows of the Gram matrix)
// ---------------------------------------------------------------------------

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

  /// Returns the i-th row of the Gram matrix, computing and caching it if
  /// needed.
  const Real* row(Index i) {
    const int id = static_cast<int>(i);
    int slot = slot_of_[static_cast<Size>(id)];
    if (slot >= 0) {
      stamp_[static_cast<Size>(slot)] = ++clock_;
      return rows_[static_cast<Size>(slot)].data();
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
    for (Index j = 0; j < X_.rows(); ++j) r[static_cast<Size>(j)] = kernel_value(spec_, xi, X_.row(j).data(), X_.cols());
    row_id_[victim] = id;
    slot_of_[static_cast<Size>(id)] = static_cast<int>(victim);
    stamp_[victim] = ++clock_;
    return r.data();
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
  const Size row_bytes = std::max<Size>(sizeof(Real) * static_cast<Size>(std::max<Index>(n_samples, 1)), 1);
  constexpr Size kCacheBytes = Size(64) << 20;  // 64 MiB
  return std::max<Size>(4, kCacheBytes / row_bytes);
}

// ---------------------------------------------------------------------------
// Generic SMO solver
//
// Minimizes  1/2 a^T Q a + p^T a   subject to  0 <= a <= C, y^T a = 0,
// where Q_ts = y_t y_s K(x_t, x_s). Used for C-SVC (p = -1) and epsilon-SVR
// (2n variables, y = [+1 ... +1, -1 ... -1]).
// ---------------------------------------------------------------------------

struct SmoResult {
  Vec alpha;
  Real rho = 0;
  int n_iter = 0;
  bool converged = false;
};

SmoResult solve_smo(const Vec& y, const Vec& p, const std::vector<int>& sample_of, KernelCache& kernel,
                    Real C, Real tol, int max_iter) {
  const int n = static_cast<int>(y.size());
  const Real inf = std::numeric_limits<Real>::infinity();
  Vec alpha(static_cast<Size>(n), 0);
  Vec G = p;
  Vec QD(static_cast<Size>(n));
  for (int t = 0; t < n; ++t) QD[static_cast<Size>(t)] = kernel.diag(sample_of[static_cast<Size>(t)]);

  const int limit = max_iter > 0 ? max_iter : std::numeric_limits<int>::max() / 2;
  int iter = 0;
  bool converged = false;
  for (; iter < limit; ++iter) {
    // First order selection.
    Real Gmax = -inf;
    int i = -1;
    for (int t = 0; t < n; ++t) {
      const bool up = (y[static_cast<Size>(t)] > 0 && alpha[static_cast<Size>(t)] < C) ||
                      (y[static_cast<Size>(t)] < 0 && alpha[static_cast<Size>(t)] > 0);
      if (!up) continue;
      const Real v = -y[static_cast<Size>(t)] * G[static_cast<Size>(t)];
      if (v > Gmax) {
        Gmax = v;
        i = t;
      }
    }
    Real Gmax2 = -inf;
    for (int t = 0; t < n; ++t) {
      const bool low = (y[static_cast<Size>(t)] > 0 && alpha[static_cast<Size>(t)] > 0) ||
                       (y[static_cast<Size>(t)] < 0 && alpha[static_cast<Size>(t)] < C);
      if (!low) continue;
      Gmax2 = std::max(Gmax2, y[static_cast<Size>(t)] * G[static_cast<Size>(t)]);
    }
    if (i < 0 || Gmax + Gmax2 < tol) {
      converged = true;
      break;
    }

    const Real* Ki = kernel.row(sample_of[static_cast<Size>(i)]);

    // Second order working set selection.
    Real obj_min = inf;
    int j = -1;
    for (int t = 0; t < n; ++t) {
      const bool low = (y[static_cast<Size>(t)] > 0 && alpha[static_cast<Size>(t)] > 0) ||
                       (y[static_cast<Size>(t)] < 0 && alpha[static_cast<Size>(t)] < C);
      if (!low) continue;
      const Real grad_diff = Gmax + y[static_cast<Size>(t)] * G[static_cast<Size>(t)];
      if (grad_diff <= 0) continue;
      Real quad = QD[static_cast<Size>(i)] + QD[static_cast<Size>(t)] -
                  2 * Ki[sample_of[static_cast<Size>(t)]];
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

    const Real* Kj = kernel.row(sample_of[static_cast<Size>(j)]);
    Real quad = QD[static_cast<Size>(i)] + QD[static_cast<Size>(j)] - 2 * Ki[sample_of[static_cast<Size>(j)]];
    if (quad <= 0) quad = 1e-12;
    const Real grad_diff = Gmax + y[static_cast<Size>(j)] * G[static_cast<Size>(j)];
    Real delta = grad_diff / quad;

    // Direction (y_i, -y_j): clip so both multipliers stay inside [0, C].
    Real lo = -inf, hi = inf;
    if (y[static_cast<Size>(i)] > 0) {
      lo = std::max(lo, -alpha[static_cast<Size>(i)]);
      hi = std::min(hi, C - alpha[static_cast<Size>(i)]);
    } else {
      lo = std::max(lo, alpha[static_cast<Size>(i)] - C);
      hi = std::min(hi, alpha[static_cast<Size>(i)]);
    }
    if (y[static_cast<Size>(j)] > 0) {
      lo = std::max(lo, alpha[static_cast<Size>(j)] - C);
      hi = std::min(hi, alpha[static_cast<Size>(j)]);
    } else {
      lo = std::max(lo, -alpha[static_cast<Size>(j)]);
      hi = std::min(hi, C + alpha[static_cast<Size>(j)]);
    }
    delta = std::clamp(delta, lo, hi);
    if (delta == 0) continue;

    alpha[static_cast<Size>(i)] += delta * y[static_cast<Size>(i)];
    alpha[static_cast<Size>(j)] -= delta * y[static_cast<Size>(j)];
    for (int t = 0; t < n; ++t)
      G[static_cast<Size>(t)] +=
          delta * y[static_cast<Size>(t)] *
          (Ki[sample_of[static_cast<Size>(t)]] - Kj[sample_of[static_cast<Size>(t)]]);
  }

  // Recover rho (the offset of the decision function is -rho).
  Real ub = inf, lb = -inf, sum_free = 0;
  int nr_free = 0;
  for (int t = 0; t < n; ++t) {
    const Real yG = y[static_cast<Size>(t)] * G[static_cast<Size>(t)];
    if (alpha[static_cast<Size>(t)] >= C) {
      if (y[static_cast<Size>(t)] < 0) ub = std::min(ub, yG);
      else lb = std::max(lb, yG);
    } else if (alpha[static_cast<Size>(t)] <= 0) {
      if (y[static_cast<Size>(t)] > 0) ub = std::min(ub, yG);
      else lb = std::max(lb, yG);
    } else {
      ++nr_free;
      sum_free += yG;
    }
  }
  SmoResult out;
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

// ---------------------------------------------------------------------------
// Platt scaling: P(y = 1 | f) = 1 / (1 + exp(A f + B))
// ---------------------------------------------------------------------------

void platt_train(const Vec& f, const std::vector<int>& target, Real& A, Real& B) {
  const int n = static_cast<int>(f.size());
  int prior1 = 0;
  for (int t = 0; t < n; ++t) prior1 += target[static_cast<Size>(t)] ? 1 : 0;
  const int prior0 = n - prior1;
  const Real hi_target = (prior1 + 1.0) / (prior1 + 2.0);
  const Real lo_target = 1.0 / (prior0 + 2.0);
  Vec t(static_cast<Size>(n));
  for (int i = 0; i < n; ++i)
    t[static_cast<Size>(i)] = target[static_cast<Size>(i)] ? hi_target : lo_target;

  A = 0;
  B = std::log((prior0 + 1.0) / (prior1 + 1.0));

  auto loss_at = [&](Real a, Real b) {
    Real value = 0;
    for (int i = 0; i < n; ++i) {
      const Real f_ab = f[static_cast<Size>(i)] * a + b;
      if (f_ab >= 0) value += t[static_cast<Size>(i)] * f_ab + std::log1p(std::exp(-f_ab));
      else value += (t[static_cast<Size>(i)] - 1) * f_ab + std::log1p(std::exp(f_ab));
    }
    return value;
  };

  Real fval = loss_at(A, B);
  constexpr Real kSigma = 1e-12;
  constexpr Real kMinStep = 1e-10;
  for (int iter = 0; iter < 100; ++iter) {
    Real h11 = kSigma, h22 = kSigma, h21 = 0, g1 = 0, g2 = 0;
    for (int i = 0; i < n; ++i) {
      const Real f_ab = f[static_cast<Size>(i)] * A + B;
      Real p, q;
      if (f_ab >= 0) {
        const Real e = std::exp(-f_ab);
        p = e / (1 + e);
        q = 1 / (1 + e);
      } else {
        const Real e = std::exp(f_ab);
        p = 1 / (1 + e);
        q = e / (1 + e);
      }
      const Real d2 = p * q;
      h11 += f[static_cast<Size>(i)] * f[static_cast<Size>(i)] * d2;
      h22 += d2;
      h21 += f[static_cast<Size>(i)] * d2;
      const Real d1 = t[static_cast<Size>(i)] - p;
      g1 += f[static_cast<Size>(i)] * d1;
      g2 += d1;
    }
    if (std::abs(g1) < 1e-5 && std::abs(g2) < 1e-5) break;
    const Real det = h11 * h22 - h21 * h21;
    if (!(std::abs(det) > 0)) break;
    const Real dA = -(h22 * g1 - h21 * g2) / det;
    const Real dB = -(-h21 * g1 + h11 * g2) / det;
    const Real gd = g1 * dA + g2 * dB;
    Real step = 1;
    bool accepted = false;
    while (step >= kMinStep) {
      const Real new_a = A + step * dA;
      const Real new_b = B + step * dB;
      const Real new_f = loss_at(new_a, new_b);
      if (new_f < fval + 0.0001 * step * gd) {
        A = new_a;
        B = new_b;
        fval = new_f;
        accepted = true;
        break;
      }
      step /= 2;
    }
    if (!accepted) break;
  }
}

Real platt_prob(Real f, Real A, Real B) {
  const Real z = A * f + B;
  Real p;
  if (z >= 0) {
    const Real e = std::exp(-z);
    p = e / (1 + e);
  } else {
    const Real e = std::exp(z);
    p = 1 / (1 + e);
  }
  return std::clamp(p, Real(1e-7), 1 - Real(1e-7));
}

// Pairwise coupling (Wu, Lin & Weng 2004), the algorithm used by LIBSVM.
void multiclass_probability(int k, const Mat& r, Vec& p) {
  p.assign(static_cast<Size>(k), 1.0 / k);
  Mat Q(k, k, Real(0));
  for (int t = 0; t < k; ++t) {
    for (int j = 0; j < t; ++j) {
      Q(t, t) += r(j, t) * r(j, t);
      Q(t, j) = Q(j, t);
    }
    for (int j = t + 1; j < k; ++j) {
      Q(t, t) += r(j, t) * r(j, t);
      Q(t, j) = -r(j, t) * r(t, j);
    }
  }
  Vec Qp(static_cast<Size>(k));
  for (int iter = 0; iter < std::max(100, k); ++iter) {
    Real pQp = 0;
    for (int t = 0; t < k; ++t) {
      Qp[static_cast<Size>(t)] = 0;
      for (int j = 0; j < k; ++j) Qp[static_cast<Size>(t)] += Q(t, j) * p[static_cast<Size>(j)];
      pQp += p[static_cast<Size>(t)] * Qp[static_cast<Size>(t)];
    }
    Real max_error = 0;
    for (int t = 0; t < k; ++t)
      max_error = std::max(max_error, std::abs(Qp[static_cast<Size>(t)] - pQp));
    if (max_error < 0.005 / k) break;
    for (int t = 0; t < k; ++t) {
      const Real diff = (-Qp[static_cast<Size>(t)] + pQp) / Q(t, t);
      p[static_cast<Size>(t)] += diff;
      pQp = (pQp + diff * (diff * Q(t, t) + 2 * Qp[static_cast<Size>(t)])) / (1 + diff) / (1 + diff);
      for (int j = 0; j < k; ++j) {
        Qp[static_cast<Size>(j)] = (Qp[static_cast<Size>(j)] + diff * Q(t, j)) / (1 + diff);
        p[static_cast<Size>(j)] /= (1 + diff);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Linear SVM (dual coordinate descent)
// ---------------------------------------------------------------------------

struct LinearSvmResult {
  Vec w;
  Real b = 0;
  int n_iter = 0;
};

Real row_dot(const Mat& X, Index i, const Vec& w) {
  const Real* xi = X.row(i).data();
  Real s = 0;
  for (Index j = 0; j < X.cols(); ++j) s += xi[j] * w[static_cast<Size>(j)];
  return s;
}

LinearSvmResult train_linear_svm(const Mat& X, const Vec& y, Real C, bool squared_hinge,
                                 bool fit_intercept, int max_iter, Real tol) {
  const Index n = X.rows();
  const Index p = X.cols();
  Vec w(static_cast<Size>(p), 0);
  Real b = 0;
  Vec alpha(static_cast<Size>(n), 0);
  Vec norm2(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    Real s = fit_intercept ? 1 : 0;
    const Real* xi = X.row(i).data();
    for (Index j = 0; j < p; ++j) s += xi[j] * xi[j];
    norm2[static_cast<Size>(i)] = s;
  }

  const Real diag = squared_hinge ? Real(0.5) / C : Real(0);
  const Real upper = squared_hinge ? std::numeric_limits<Real>::infinity() : C;

  int iter = 0;
  for (; iter < max_iter; ++iter) {
    Real max_pg = 0;
    for (Index t = 0; t < n; ++t) {
      const Real dec = row_dot(X, t, w) + (fit_intercept ? b : 0);
      const Real G = y[static_cast<Size>(t)] * dec - 1 + diag * alpha[static_cast<Size>(t)];
      Real pg;
      if (alpha[static_cast<Size>(t)] <= 0) pg = std::min(G, Real(0));
      else if (alpha[static_cast<Size>(t)] >= upper) pg = std::max(G, Real(0));
      else pg = G;
      max_pg = std::max(max_pg, std::abs(pg));
      if (std::abs(pg) > 1e-15) {
        const Real d = norm2[static_cast<Size>(t)] + diag;
        const Real old = alpha[static_cast<Size>(t)];
        const Real neu = std::clamp(old - G / d, Real(0), upper);
        if (neu != old) {
          alpha[static_cast<Size>(t)] = neu;
          const Real delta = (neu - old) * y[static_cast<Size>(t)];
          const Real* xt = X.row(t).data();
          for (Index j = 0; j < p; ++j) w[static_cast<Size>(j)] += delta * xt[j];
          if (fit_intercept) b += delta;
        }
      }
    }
    if (max_pg < tol) {
      ++iter;
      break;
    }
  }
  LinearSvmResult out;
  out.w = std::move(w);
  out.b = b;
  out.n_iter = iter;
  return out;
}

void check_classification_input(const Mat& X, const Labels& y, const char* who) {
  if (X.rows() != static_cast<Index>(y.size()))
    throw ShapeError(std::string(who) + ": X/y length mismatch");
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
}

}  // namespace

// ===========================================================================
// LinearSVC
// ===========================================================================

void LinearSVC::fit(const Mat& X, const Labels& y) {
  check_classification_input(X, y, "LinearSVC");
  if (C_ <= 0) throw ValueError("LinearSVC: C must be > 0");
  if (tol_ <= 0) throw ValueError("LinearSVC: tol must be > 0");
  if (max_iter_ <= 0) throw ValueError("LinearSVC: max_iter must be > 0");
  bool squared_hinge;
  if (loss_ == "squared_hinge") squared_hinge = true;
  else if (loss_ == "hinge") squared_hinge = false;
  else throw ValueError("LinearSVC: unknown loss '" + loss_ + "'");

  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("LinearSVC: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const int n_models = k == 2 ? 1 : k;

  coef_ = Mat(n_models, X.cols());
  intercept_.assign(static_cast<Size>(n_models), 0);
  n_iter_ = 0;
  for (int m = 0; m < n_models; ++m) {
    Vec target(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) {
      const int cls = encoded[static_cast<Size>(i)];
      const bool positive = n_models == 1 ? cls == 1 : cls == m;
      target[static_cast<Size>(i)] = positive ? 1 : -1;
    }
    const LinearSvmResult res =
        train_linear_svm(X, target, C_, squared_hinge, fit_intercept_, max_iter_, tol_);
    for (Index j = 0; j < X.cols(); ++j) coef_(m, j) = res.w[static_cast<Size>(j)];
    intercept_[static_cast<Size>(m)] = res.b;
    n_iter_ = std::max(n_iter_, res.n_iter);
  }
  fitted_ = true;
}

Mat LinearSVC::decision_function(const Mat& X) const {
  if (!fitted_) throw NotFittedError("linear_svc: not fitted");
  if (X.cols() != coef_.cols()) throw ShapeError("linear_svc: feature count mismatch");
  Mat dec(X.rows(), coef_.rows());
  linalg::gemm(false, true, 1, X, coef_, 0, dec);  // X * coef^T
  for (Index i = 0; i < dec.rows(); ++i)
    for (Index m = 0; m < dec.cols(); ++m) dec(i, m) += intercept_[static_cast<Size>(m)];
  return dec;
}

Labels LinearSVC::predict(const Mat& X) const {
  const Mat dec = decision_function(X);
  Labels out(static_cast<Size>(X.rows()));
  if (dec.cols() == 1) {
    for (Index i = 0; i < dec.rows(); ++i)
      out[static_cast<Size>(i)] = dec(i, 0) > 0 ? classes_[1] : classes_[0];
  } else {
    for (Index i = 0; i < dec.rows(); ++i) {
      Index best = 0;
      for (Index m = 1; m < dec.cols(); ++m)
        if (dec(i, m) > dec(i, best)) best = m;
      out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
    }
  }
  return out;
}

ParamMap LinearSVC::get_params() const {
  ParamMap pm;
  pm.set("C", C_);
  pm.set("loss", loss_);
  pm.set("fit_intercept", fit_intercept_);
  pm.set("max_iter", max_iter_);
  pm.set("tol", tol_);
  return pm;
}

void LinearSVC::set_param(const std::string& key, const ParamValue& value) {
  if (key == "C") C_ = as_real(value);
  else if (key == "loss") loss_ = as_string(value);
  else if (key == "fit_intercept") fit_intercept_ = as_bool(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "tol") tol_ = as_real(value);
  else throw ValueError("linear_svc: unknown parameter '" + key + "'");
}

void LinearSVC::save(BinaryWriter& w) const {
  write_all(w, C_, loss_, fit_intercept_, max_iter_, tol_, coef_, intercept_, classes_, n_iter_);
}

void LinearSVC::load(BinaryReader& r) {
  read_all(r, C_, loss_, fit_intercept_, max_iter_, tol_, coef_, intercept_, classes_, n_iter_);
  fitted_ = true;
}

// ===========================================================================
// SVC
// ===========================================================================

void SVC::fit(const Mat& X, const Labels& y) {
  check_classification_input(X, y, "SVC");
  if (C_ <= 0) throw ValueError("SVC: C must be > 0");
  if (tol_ <= 0) throw ValueError("SVC: tol must be > 0");
  classes_ = unique_labels(y);
  if (classes_.size() < 2) throw ValueError("SVC: need at least 2 classes");
  const Labels encoded = encode_labels(y, classes_);
  const KernelSpec spec{parse_kernel(kernel_), resolve_gamma(gamma_mode_, gamma_, X), degree_, coef0_};
  if (spec.gamma <= 0) throw ValueError("SVC: gamma must be > 0");
  gamma_resolved_ = spec.gamma;
  X_train_ = X;

  KernelCache cache(X, spec, cache_capacity(X.rows()));
  const int k = static_cast<int>(classes_.size());
  pair_i_.clear();
  pair_j_.clear();
  pair_coef_.clear();
  pair_rho_.clear();
  pair_prob_a_.clear();
  pair_prob_b_.clear();
  n_iter_ = 0;

  for (int a = 0; a < k; ++a) {
    for (int b = a + 1; b < k; ++b) {
      std::vector<int> idx;
      idx.reserve(static_cast<Size>(X.rows()));
      for (Index t = 0; t < X.rows(); ++t)
        if (encoded[static_cast<Size>(t)] == a || encoded[static_cast<Size>(t)] == b) idx.push_back(static_cast<int>(t));
      const int m = static_cast<int>(idx.size());
      if (m < 2) throw ValueError("SVC: every pair of classes needs at least one sample");

      Vec yy(static_cast<Size>(m));
      Vec pp(static_cast<Size>(m), -1);
      std::vector<int> sample_of(static_cast<Size>(m));
      for (int t = 0; t < m; ++t) {
        yy[static_cast<Size>(t)] = encoded[static_cast<Size>(idx[static_cast<Size>(t)])] == a ? 1 : -1;
        sample_of[static_cast<Size>(t)] = idx[static_cast<Size>(t)];
      }
      const SmoResult res = solve_smo(yy, pp, sample_of, cache, C_, tol_, max_iter_);
      n_iter_ += res.n_iter;

      Vec coef(static_cast<Size>(X.rows()), 0);
      for (int t = 0; t < m; ++t)
        coef[static_cast<Size>(idx[static_cast<Size>(t)])] =
            res.alpha[static_cast<Size>(t)] * yy[static_cast<Size>(t)];
      pair_i_.push_back(a);
      pair_j_.push_back(b);
      pair_rho_.push_back(res.rho);

      // Platt scaling on the pairwise decision values.
      Vec f(static_cast<Size>(m), 0);
      for (int s = 0; s < m; ++s) {
        const Real cs = coef[static_cast<Size>(idx[static_cast<Size>(s)])];
        if (cs == 0) continue;
        const Real* Ks = cache.row(idx[static_cast<Size>(s)]);
        for (int t = 0; t < m; ++t) f[static_cast<Size>(t)] += cs * Ks[idx[static_cast<Size>(t)]];
      }
      for (auto& v : f) v -= res.rho;
      std::vector<int> target(static_cast<Size>(m));
      for (int t = 0; t < m; ++t) target[static_cast<Size>(t)] = yy[static_cast<Size>(t)] > 0 ? 1 : 0;
      Real A = 0, B = 0;
      platt_train(f, target, A, B);
      pair_prob_a_.push_back(A);
      pair_prob_b_.push_back(B);
      pair_coef_.push_back(std::move(coef));
    }
  }
  fitted_ = true;
}

Mat SVC::decision_function(const Mat& X) const {
  if (!fitted_) throw NotFittedError("svc: not fitted");
  if (X.cols() != X_train_.cols()) throw ShapeError("svc: feature count mismatch");
  const KernelSpec spec{parse_kernel(kernel_), gamma_resolved_, degree_, coef0_};
  const int np = static_cast<int>(pair_i_.size());
  Mat dec(X.rows(), np);
  for (Index s = 0; s < X.rows(); ++s) {
    for (int m = 0; m < np; ++m) {
      const Vec& coef = pair_coef_[static_cast<Size>(m)];
      Real sum = 0;
      for (Index t = 0; t < X_train_.rows(); ++t) {
        const Real c = coef[static_cast<Size>(t)];
        if (c == 0) continue;
        sum += c * kernel_value(spec, X_train_.row(t).data(), X.row(s).data(), X.cols());
      }
      dec(s, m) = sum - pair_rho_[static_cast<Size>(m)];
    }
  }
  return dec;
}

Labels SVC::predict(const Mat& X) const {
  const Mat dec = decision_function(X);
  const int k = static_cast<int>(classes_.size());
  Labels out(static_cast<Size>(X.rows()));
  if (k == 2) {
    for (Index i = 0; i < dec.rows(); ++i)
      out[static_cast<Size>(i)] = dec(i, 0) > 0 ? classes_[0] : classes_[1];
    return out;
  }
  std::vector<Real> scores(static_cast<Size>(k));
  for (Index i = 0; i < dec.rows(); ++i) {
    std::fill(scores.begin(), scores.end(), 0);
    std::vector<int> votes(static_cast<Size>(k), 0);
    for (int m = 0; m < static_cast<int>(pair_i_.size()); ++m) {
      const int a = pair_i_[static_cast<Size>(m)];
      const int b = pair_j_[static_cast<Size>(m)];
      if (dec(i, m) > 0) {
        ++votes[static_cast<Size>(a)];
        scores[static_cast<Size>(a)] += dec(i, m);
      } else {
        ++votes[static_cast<Size>(b)];
        scores[static_cast<Size>(b)] -= dec(i, m);
      }
    }
    int best = 0;
    for (int c = 1; c < k; ++c) {
      if (votes[static_cast<Size>(c)] > votes[static_cast<Size>(best)] ||
          (votes[static_cast<Size>(c)] == votes[static_cast<Size>(best)] &&
           scores[static_cast<Size>(c)] > scores[static_cast<Size>(best)]))
        best = c;
    }
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

Mat SVC::predict_proba(const Mat& X) const {
  if (!fitted_) throw NotFittedError("svc: not fitted");
  if (X.cols() != X_train_.cols()) throw ShapeError("svc: feature count mismatch");
  const Mat dec = decision_function(X);
  const int k = static_cast<int>(classes_.size());
  Mat proba(X.rows(), k);
  if (k == 2) {
    for (Index i = 0; i < dec.rows(); ++i) {
      const Real p = platt_prob(dec(i, 0), pair_prob_a_[0], pair_prob_b_[0]);
      proba(i, 0) = p;
      proba(i, 1) = 1 - p;
    }
    return proba;
  }
  Mat r(k, k, Real(0));
  Vec p;
  for (Index i = 0; i < dec.rows(); ++i) {
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b) r(a, b) = 0;
    for (int m = 0; m < static_cast<int>(pair_i_.size()); ++m) {
      const int a = pair_i_[static_cast<Size>(m)];
      const int b = pair_j_[static_cast<Size>(m)];
      const Real pab = platt_prob(dec(i, m), pair_prob_a_[static_cast<Size>(m)], pair_prob_b_[static_cast<Size>(m)]);
      r(a, b) = pab;
      r(b, a) = 1 - pab;
    }
    multiclass_probability(k, r, p);
    for (int c = 0; c < k; ++c) proba(i, c) = p[static_cast<Size>(c)];
  }
  return proba;
}

ParamMap SVC::get_params() const {
  ParamMap pm;
  pm.set("C", C_);
  pm.set("kernel", kernel_);
  pm.set("gamma", gamma_to_param(gamma_mode_, gamma_));
  pm.set("degree", degree_);
  pm.set("coef0", coef0_);
  pm.set("tol", tol_);
  pm.set("max_iter", max_iter_);
  return pm;
}

void SVC::set_param(const std::string& key, const ParamValue& value) {
  if (key == "C") C_ = as_real(value);
  else if (key == "kernel") kernel_ = as_string(value);
  else if (key == "gamma") set_gamma_param("svc", value, gamma_mode_, gamma_);
  else if (key == "degree") degree_ = as_int(value);
  else if (key == "coef0") coef0_ = as_real(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else throw ValueError("svc: unknown parameter '" + key + "'");
}

void SVC::save(BinaryWriter& w) const {
  write_all(w, C_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_, X_train_, classes_,
            pair_i_, pair_j_, pair_coef_, pair_rho_, pair_prob_a_, pair_prob_b_, gamma_resolved_,
            n_iter_);
}

void SVC::load(BinaryReader& r) {
  read_all(r, C_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_, X_train_, classes_,
           pair_i_, pair_j_, pair_coef_, pair_rho_, pair_prob_a_, pair_prob_b_, gamma_resolved_,
           n_iter_);
  fitted_ = true;
}

// ===========================================================================
// SVR
// ===========================================================================

void SVR::fit(const Mat& X, const Vec& y) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("SVR: X/y length mismatch");
  if (X.rows() == 0) throw ValueError("SVR: empty training data");
  if (C_ <= 0) throw ValueError("SVR: C must be > 0");
  if (epsilon_ < 0) throw ValueError("SVR: epsilon must be >= 0");
  if (tol_ <= 0) throw ValueError("SVR: tol must be > 0");
  const KernelSpec spec{parse_kernel(kernel_), resolve_gamma(gamma_mode_, gamma_, X), degree_, coef0_};
  if (spec.gamma <= 0) throw ValueError("SVR: gamma must be > 0");
  gamma_resolved_ = spec.gamma;
  X_train_ = X;

  const int n = static_cast<int>(X.rows());
  Vec yy(static_cast<Size>(2 * n));
  Vec p(static_cast<Size>(2 * n));
  std::vector<int> sample_of(static_cast<Size>(2 * n));
  for (int i = 0; i < n; ++i) {
    yy[static_cast<Size>(i)] = 1;
    yy[static_cast<Size>(n + i)] = -1;
    p[static_cast<Size>(i)] = epsilon_ - y[static_cast<Size>(i)];
    p[static_cast<Size>(n + i)] = epsilon_ + y[static_cast<Size>(i)];
    sample_of[static_cast<Size>(i)] = i;
    sample_of[static_cast<Size>(n + i)] = i;
  }

  KernelCache cache(X, spec, cache_capacity(X.rows()));
  const SmoResult res = solve_smo(yy, p, sample_of, cache, C_, tol_, max_iter_);

  dual_coef_.assign(static_cast<Size>(n), 0);
  for (int i = 0; i < n; ++i)
    dual_coef_[static_cast<Size>(i)] =
        res.alpha[static_cast<Size>(i)] - res.alpha[static_cast<Size>(n + i)];
  rho_ = res.rho;
  n_iter_ = res.n_iter;
  fitted_ = true;
}

Vec SVR::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("svr: not fitted");
  if (X.cols() != X_train_.cols()) throw ShapeError("svr: feature count mismatch");
  const KernelSpec spec{parse_kernel(kernel_), gamma_resolved_, degree_, coef0_};
  Vec out(static_cast<Size>(X.rows()), 0);
  for (Index s = 0; s < X.rows(); ++s) {
    Real sum = 0;
    for (Index t = 0; t < X_train_.rows(); ++t) {
      const Real c = dual_coef_[static_cast<Size>(t)];
      if (c == 0) continue;
      sum += c * kernel_value(spec, X_train_.row(t).data(), X.row(s).data(), X.cols());
    }
    out[static_cast<Size>(s)] = sum - rho_;
  }
  return out;
}

int SVR::n_support_vectors() const {
  int count = 0;
  for (Real c : dual_coef_)
    if (c != 0) ++count;
  return count;
}

ParamMap SVR::get_params() const {
  ParamMap pm;
  pm.set("C", C_);
  pm.set("epsilon", epsilon_);
  pm.set("kernel", kernel_);
  pm.set("gamma", gamma_to_param(gamma_mode_, gamma_));
  pm.set("degree", degree_);
  pm.set("coef0", coef0_);
  pm.set("tol", tol_);
  pm.set("max_iter", max_iter_);
  return pm;
}

void SVR::set_param(const std::string& key, const ParamValue& value) {
  if (key == "C") C_ = as_real(value);
  else if (key == "epsilon") epsilon_ = as_real(value);
  else if (key == "kernel") kernel_ = as_string(value);
  else if (key == "gamma") set_gamma_param("svr", value, gamma_mode_, gamma_);
  else if (key == "degree") degree_ = as_int(value);
  else if (key == "coef0") coef0_ = as_real(value);
  else if (key == "tol") tol_ = as_real(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else throw ValueError("svr: unknown parameter '" + key + "'");
}

void SVR::save(BinaryWriter& w) const {
  write_all(w, C_, epsilon_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_, X_train_,
            dual_coef_, rho_, gamma_resolved_, n_iter_);
}

void SVR::load(BinaryReader& r) {
  read_all(r, C_, epsilon_, kernel_, gamma_mode_, gamma_, degree_, coef0_, tol_, max_iter_, X_train_,
           dual_coef_, rho_, gamma_resolved_, n_iter_);
  fitted_ = true;
}

}  // namespace eml
