#include "eml/feature_selection/feature_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "eml/core/stats.hpp"

namespace eml {
namespace {

constexpr Real kCfEps = 3e-14;
constexpr Real kCfTiny = 1e-300;

// --- special functions (incomplete beta / gamma) ----------------------------

// Continued fraction for the incomplete beta function (modified Lentz).
Real beta_continued_fraction(Real a, Real b, Real x) {
  const Real qab = a + b, qap = a + 1, qam = a - 1;
  Real c = 1;
  Real d = 1 - qab * x / qap;
  if (std::abs(d) < kCfTiny) d = kCfTiny;
  d = 1 / d;
  Real h = d;
  for (int m = 1; m <= 300; ++m) {
    const Real m_r = static_cast<Real>(m);
    const Real m2 = 2 * m_r;
    Real aa = m_r * (b - m_r) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (std::abs(d) < kCfTiny) d = kCfTiny;
    c = 1 + aa / c;
    if (std::abs(c) < kCfTiny) c = kCfTiny;
    d = 1 / d;
    h *= d * c;
    aa = -(a + m_r) * (qab + m_r) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (std::abs(d) < kCfTiny) d = kCfTiny;
    c = 1 + aa / c;
    if (std::abs(c) < kCfTiny) c = kCfTiny;
    d = 1 / d;
    const Real delta = d * c;
    h *= delta;
    if (std::abs(delta - 1) < kCfEps) break;
  }
  return h;
}

/// Regularized incomplete beta function I_x(a, b).
Real regularized_beta(Real a, Real b, Real x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const Real front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                              a * std::log(x) + b * std::log1p(-x));
  if (x < (a + 1) / (a + b + 2)) return front * beta_continued_fraction(a, b, x) / a;
  return 1 - front * beta_continued_fraction(b, a, 1 - x) / b;
}

// Series representation of the regularized lower incomplete gamma P(a, x).
Real gamma_series(Real a, Real x) {
  Real ap = a;
  Real del = 1 / a;
  Real sum = del;
  for (int n = 1; n <= 500; ++n) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (std::abs(del) < std::abs(sum) * kCfEps) break;
  }
  return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

// Continued fraction for the regularized upper incomplete gamma Q(a, x).
Real gamma_continued_fraction(Real a, Real x) {
  Real b = x + 1 - a;
  Real c = 1 / kCfTiny;
  Real d = 1 / b;
  Real h = d;
  for (int i = 1; i <= 500; ++i) {
    const Real i_r = static_cast<Real>(i);
    const Real an = -i_r * (i_r - a);
    b += 2;
    d = an * d + b;
    if (std::abs(d) < kCfTiny) d = kCfTiny;
    c = b + an / c;
    if (std::abs(c) < kCfTiny) c = kCfTiny;
    d = 1 / d;
    const Real delta = d * c;
    h *= delta;
    if (std::abs(delta - 1) < kCfEps) break;
  }
  return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

/// Regularized upper incomplete gamma Q(a, x).
Real regularized_gamma_q(Real a, Real x) {
  if (x <= 0) return 1;
  if (x < a + 1) return 1 - gamma_series(a, x);
  return gamma_continued_fraction(a, x);
}

/// Upper tail probability of an F(d1, d2) distribution.
Real f_survival(Real f, Real d1, Real d2) {
  if (!(f > 0)) return 1;
  if (!is_finite(f)) return 0;
  return regularized_beta(d2 / 2, d1 / 2, d2 / (d1 * f + d2));
}

/// Upper tail probability of a chi-square distribution with `df` degrees of
/// freedom.
Real chi2_survival(Real x, Real df) {
  if (!(x > 0)) return 1;
  return regularized_gamma_q(df / 2, x / 2);
}

// --- scoring ----------------------------------------------------------------

struct ScorePair {
  Vec scores;
  Vec pvalues;
};

void check_target(const Mat& X, Size n, const char* who) {
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (static_cast<Size>(X.rows()) != n) throw ShapeError(std::string(who) + ": X/y length mismatch");
}

ScorePair f_classif_scores(const Mat& X, const Labels& y, const char* who) {
  check_target(X, y.size(), who);
  const Index n = X.rows();
  const Index p = X.cols();
  const Labels classes = unique_labels(y);
  const Index k = static_cast<Index>(classes.size());
  if (k < 2) throw ValueError(std::string(who) + ": f_classif needs at least 2 classes");
  if (n <= k) throw ValueError(std::string(who) + ": f_classif needs more samples than classes");
  const Labels encoded = encode_labels(y, classes);

  Vec counts(static_cast<Size>(k), 0);
  Mat group_mean(k, p, Real(0));
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    counts[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j) group_mean(c, j) += X(i, j);
  }
  for (Index c = 0; c < k; ++c)
    for (Index j = 0; j < p; ++j) group_mean(c, j) /= counts[static_cast<Size>(c)];

  Vec overall(static_cast<Size>(p), 0);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j) overall[static_cast<Size>(j)] += X(i, j);
  for (auto& v : overall) v /= static_cast<Real>(n);

  ScorePair out{Vec(static_cast<Size>(p)), Vec(static_cast<Size>(p))};
  const Real d1 = static_cast<Real>(k - 1);
  const Real d2 = static_cast<Real>(n - k);
  for (Index j = 0; j < p; ++j) {
    Real ss_between = 0, ss_within = 0;
    for (Index c = 0; c < k; ++c) {
      const Real diff = group_mean(c, j) - overall[static_cast<Size>(j)];
      ss_between += counts[static_cast<Size>(c)] * diff * diff;
    }
    for (Index i = 0; i < n; ++i) {
      const Real diff = X(i, j) - group_mean(encoded[static_cast<Size>(i)], j);
      ss_within += diff * diff;
    }
    Real f = 0;
    if (ss_within > 0)
      f = (ss_between / d1) / (ss_within / d2);
    else if (ss_between > 0)
      f = std::numeric_limits<Real>::infinity();
    out.scores[static_cast<Size>(j)] = f;
    out.pvalues[static_cast<Size>(j)] = f_survival(f, d1, d2);
  }
  return out;
}

ScorePair f_regression_scores(const Mat& X, const Vec& y, const char* who) {
  check_target(X, y.size(), who);
  const Index n = X.rows();
  const Index p = X.cols();
  if (n < 3) throw ValueError(std::string(who) + ": f_regression needs at least 3 samples");
  const Real n_r = static_cast<Real>(n);

  Real y_mean = 0;
  for (Real v : y) y_mean += v;
  y_mean /= n_r;
  Real sy = 0;
  for (Real v : y) sy += (v - y_mean) * (v - y_mean);

  ScorePair out{Vec(static_cast<Size>(p)), Vec(static_cast<Size>(p))};
  const Real d2 = n_r - 2;
  for (Index j = 0; j < p; ++j) {
    Real x_mean = 0;
    for (Index i = 0; i < n; ++i) x_mean += X(i, j);
    x_mean /= n_r;
    Real sx = 0, sxy = 0;
    for (Index i = 0; i < n; ++i) {
      const Real dx = X(i, j) - x_mean;
      sx += dx * dx;
      sxy += dx * (y[static_cast<Size>(i)] - y_mean);
    }
    Real r2 = 0;
    if (sx > 0 && sy > 0) {
      r2 = (sxy * sxy) / (sx * sy);
      r2 = std::min<Real>(1, std::max<Real>(0, r2));
    }
    const Real f = r2 >= 1 ? std::numeric_limits<Real>::infinity() : r2 * d2 / (1 - r2);
    out.scores[static_cast<Size>(j)] = f;
    out.pvalues[static_cast<Size>(j)] = f_survival(f, 1, d2);
  }
  return out;
}

ScorePair chi2_scores(const Mat& X, const Labels& y, const char* who) {
  check_target(X, y.size(), who);
  const Index n = X.rows();
  const Index p = X.cols();
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < p; ++j)
      if (X(i, j) < 0) throw ValueError(std::string(who) + ": chi2 requires non-negative features");

  const Labels classes = unique_labels(y);
  const Index k = static_cast<Index>(classes.size());
  if (k < 2) throw ValueError(std::string(who) + ": chi2 needs at least 2 classes");
  const Labels encoded = encode_labels(y, classes);

  Vec counts(static_cast<Size>(k), 0);
  Mat observed(k, p, Real(0));
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    counts[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j) observed(c, j) += X(i, j);
  }
  Vec feature_total(static_cast<Size>(p), 0);
  for (Index j = 0; j < p; ++j)
    for (Index c = 0; c < k; ++c) feature_total[static_cast<Size>(j)] += observed(c, j);

  ScorePair out{Vec(static_cast<Size>(p)), Vec(static_cast<Size>(p))};
  const Real df = static_cast<Real>(k - 1);
  for (Index j = 0; j < p; ++j) {
    Real chi = 0;
    for (Index c = 0; c < k; ++c) {
      const Real expected = counts[static_cast<Size>(c)] / static_cast<Real>(n) *
                            feature_total[static_cast<Size>(j)];
      if (expected > 0) {
        const Real diff = observed(c, j) - expected;
        chi += diff * diff / expected;
      }
    }
    out.scores[static_cast<Size>(j)] = chi;
    out.pvalues[static_cast<Size>(j)] = chi2_survival(chi, df);
  }
  return out;
}

/// Histogram based mutual information between a binned feature and the class
/// labels (equal-frequency bins).
ScorePair mutual_info_classif_scores(const Mat& X, const Labels& y, const char* who) {
  check_target(X, y.size(), who);
  const Index n = X.rows();
  const Index p = X.cols();
  const Labels classes = unique_labels(y);
  const Index k = static_cast<Index>(classes.size());
  if (k < 2) throw ValueError(std::string(who) + ": mutual_info_classif needs at least 2 classes");
  const Labels encoded = encode_labels(y, classes);
  Vec class_count(static_cast<Size>(k), 0);
  for (int c : encoded) class_count[static_cast<Size>(c)] += 1;

  const int n_bins = static_cast<int>(
      std::min<Index>(10, std::max<Index>(2, static_cast<Index>(std::sqrt(static_cast<Real>(n))))));
  ScorePair out{Vec(static_cast<Size>(p)), Vec(static_cast<Size>(p), kNaN)};
  std::vector<Index> order(static_cast<Size>(n));
  std::vector<int> bin(static_cast<Size>(n));
  Mat joint(n_bins, k, Real(0));
  const Real n_r = static_cast<Real>(n);

  for (Index j = 0; j < p; ++j) {
    std::iota(order.begin(), order.end(), Index(0));
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return X(a, j) < X(b, j); });
    for (Index r = 0; r < n; ++r)
      bin[static_cast<Size>(order[static_cast<Size>(r)])] =
          static_cast<int>(std::min<Index>(n_bins - 1, r * n_bins / n));
    joint.fill(0);
    for (Index i = 0; i < n; ++i) joint(bin[static_cast<Size>(i)], encoded[static_cast<Size>(i)]) += 1;

    Real mi = 0;
    for (int b = 0; b < n_bins; ++b) {
      Real px = 0;
      for (Index c = 0; c < k; ++c) px += joint(b, c);
      px /= n_r;
      if (px <= 0) continue;
      for (Index c = 0; c < k; ++c) {
        const Real pxy = joint(b, c) / n_r;
        if (pxy <= 0) continue;
        const Real py = class_count[static_cast<Size>(c)] / n_r;
        mi += pxy * std::log(pxy / (px * py));
      }
    }
    out.scores[static_cast<Size>(j)] = std::max<Real>(0, mi);
  }
  return out;
}

ScorePair compute_scores(const Mat& X, const Labels& y, const std::string& score_func,
                         const char* who) {
  if (score_func == "f_classif") return f_classif_scores(X, y, who);
  if (score_func == "chi2") return chi2_scores(X, y, who);
  if (score_func == "mutual_info_classif") return mutual_info_classif_scores(X, y, who);
  if (score_func == "f_regression") {
    Vec target(y.size());
    for (Size i = 0; i < y.size(); ++i) target[i] = static_cast<Real>(y[i]);
    return f_regression_scores(X, target, who);
  }
  throw ValueError(std::string(who) + ": unknown score function '" + score_func + "'");
}

ScorePair compute_scores(const Mat& X, const Vec& y, const std::string& score_func, const char* who) {
  if (score_func == "f_regression") return f_regression_scores(X, y, who);
  throw ValueError(std::string(who) + ": score function '" + score_func +
                   "' requires class labels (use fit(X, Labels))");
}

// --- masks / transforms ------------------------------------------------------

Mat transform_with_mask(const Mat& X, const SupportMask& support, Index expected_cols, bool fitted,
                        const char* who) {
  if (!fitted) throw NotFittedError(std::string(who) + ": not fitted");
  if (X.cols() != expected_cols)
    throw ShapeError(std::string(who) + ": expected " + std::to_string(expected_cols) +
                     " features, got " + std::to_string(X.cols()));
  Index out_cols = 0;
  for (bool keep : support) out_cols += keep ? 1 : 0;
  Mat out(X.rows(), out_cols);
  for (Index i = 0; i < X.rows(); ++i) {
    Index o = 0;
    for (Index j = 0; j < X.cols(); ++j)
      if (support[static_cast<Size>(j)]) out(i, o++) = X(i, j);
  }
  return out;
}

SupportMask top_k_mask(const Vec& scores, int k) {
  SupportMask mask(scores.size(), false);
  const Index p = static_cast<Index>(scores.size());
  if (k >= p) {
    std::fill(mask.begin(), mask.end(), true);
    return mask;
  }
  std::vector<Index> order(static_cast<Size>(p));
  std::iota(order.begin(), order.end(), Index(0));
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
    return scores[static_cast<Size>(a)] > scores[static_cast<Size>(b)];
  });
  for (Index t = 0; t < k; ++t) mask[static_cast<Size>(order[static_cast<Size>(t)])] = true;
  return mask;
}

SupportMask percentile_mask(const Vec& scores, int percentile) {
  if (percentile < 0 || percentile > 100)
    throw ValueError("select_percentile: percentile must be in [0, 100]");
  SupportMask mask(scores.size(), false);
  if (scores.empty()) return mask;
  const Real threshold = stats::quantile(scores, (100 - percentile) / 100.0);
  for (Size j = 0; j < scores.size(); ++j) mask[j] = scores[j] >= threshold;
  return mask;
}

void validate_score_func(const std::string& score_func, const char* who) {
  if (score_func != "f_classif" && score_func != "f_regression" && score_func != "chi2" &&
      score_func != "mutual_info_classif")
    throw ValueError(std::string(who) + ": unknown score function '" + score_func + "'");
}

void write_mask(BinaryWriter& w, const SupportMask& mask) {
  w.scalar<std::uint64_t>(mask.size());
  for (bool keep : mask) w.scalar<std::uint8_t>(keep ? 1 : 0);
}

void read_mask(BinaryReader& r, SupportMask& mask) {
  const auto n = r.scalar<std::uint64_t>();
  if (n > (1ull << 40)) throw ValueError("binary: mask too large");
  mask.assign(static_cast<Size>(n), false);
  for (Size i = 0; i < mask.size(); ++i) mask[i] = r.scalar<std::uint8_t>() != 0;
}

}  // namespace

// --- VarianceThreshold -------------------------------------------------------

void VarianceThreshold::fit(const Mat& X) {
  if (X.rows() == 0) throw ValueError("VarianceThreshold: empty input");
  const Index p = X.cols();
  variances_.assign(static_cast<Size>(p), 0);
  for (Index j = 0; j < p; ++j) {
    Vec column(static_cast<Size>(X.rows()));
    for (Index i = 0; i < X.rows(); ++i) column[static_cast<Size>(i)] = X(i, j);
    variances_[static_cast<Size>(j)] = stats::variance(column);
  }
  support_.assign(static_cast<Size>(p), false);
  for (Index j = 0; j < p; ++j)
    support_[static_cast<Size>(j)] = variances_[static_cast<Size>(j)] > threshold_;
  fitted_ = true;
}

Mat VarianceThreshold::transform(const Mat& X) const {
  return transform_with_mask(X, support_, static_cast<Index>(variances_.size()), fitted_,
                             "VarianceThreshold");
}

SupportMask VarianceThreshold::get_support_mask() const {
  if (!fitted_) throw NotFittedError("VarianceThreshold: not fitted");
  return support_;
}

ParamMap VarianceThreshold::get_params() const {
  ParamMap p;
  p.set("threshold", threshold_);
  return p;
}

void VarianceThreshold::set_param(const std::string& key, const ParamValue& value) {
  if (key == "threshold") threshold_ = as_real(value);
  else throw ValueError("variance_threshold: unknown parameter '" + key + "'");
}

void VarianceThreshold::save(BinaryWriter& w) const {
  write_all(w, threshold_, variances_, fitted_);
  write_mask(w, support_);
}

void VarianceThreshold::load(BinaryReader& r) {
  read_all(r, threshold_, variances_, fitted_);
  read_mask(r, support_);
}

// --- SelectKBest -------------------------------------------------------------

void SelectKBest::fit(const Mat& X) {
  (void)X;
  throw ValueError("SelectKBest: fit requires a target, use fit(X, y)");
}

void SelectKBest::fit(const Mat& X, const Labels& y) {
  const ScorePair result = compute_scores(X, y, score_func_, "SelectKBest");
  set_scores(result.scores, result.pvalues);
}

void SelectKBest::fit(const Mat& X, const Vec& y) {
  const ScorePair result = compute_scores(X, y, score_func_, "SelectKBest");
  set_scores(result.scores, result.pvalues);
}

void SelectKBest::set_scores(const Vec& scores, const Vec& pvalues) {
  scores_ = scores;
  pvalues_ = pvalues;
  support_ = select_all_ ? SupportMask(scores_.size(), true) : top_k_mask(scores_, k_);
  fitted_ = true;
}

Mat SelectKBest::transform(const Mat& X) const {
  return transform_with_mask(X, support_, static_cast<Index>(scores_.size()), fitted_, "SelectKBest");
}

SupportMask SelectKBest::get_support_mask() const {
  if (!fitted_) throw NotFittedError("SelectKBest: not fitted");
  return support_;
}

ParamMap SelectKBest::get_params() const {
  ParamMap p;
  p.set("k", select_all_ ? ParamValue(std::string("all")) : ParamValue(k_));
  p.set("score_func", score_func_);
  return p;
}

void SelectKBest::set_param(const std::string& key, const ParamValue& value) {
  if (key == "k") {
    if (const auto* s = std::get_if<std::string>(&value); s && *s == "all") {
      select_all_ = true;
      return;
    }
    const int k = as_int(value);
    if (k < 1) throw ValueError("select_k_best: k must be >= 1 or 'all'");
    k_ = k;
    select_all_ = false;
  } else if (key == "score_func") {
    score_func_ = as_string(value);
    validate_score_func(score_func_, "select_k_best");
  } else {
    throw ValueError("select_k_best: unknown parameter '" + key + "'");
  }
}

void SelectKBest::save(BinaryWriter& w) const {
  write_all(w, k_, select_all_, score_func_, scores_, pvalues_, fitted_);
  write_mask(w, support_);
}

void SelectKBest::load(BinaryReader& r) {
  read_all(r, k_, select_all_, score_func_, scores_, pvalues_, fitted_);
  read_mask(r, support_);
}

// --- SelectPercentile --------------------------------------------------------

void SelectPercentile::fit(const Mat& X) {
  (void)X;
  throw ValueError("SelectPercentile: fit requires a target, use fit(X, y)");
}

void SelectPercentile::fit(const Mat& X, const Labels& y) {
  const ScorePair result = compute_scores(X, y, score_func_, "SelectPercentile");
  set_scores(result.scores, result.pvalues);
}

void SelectPercentile::fit(const Mat& X, const Vec& y) {
  const ScorePair result = compute_scores(X, y, score_func_, "SelectPercentile");
  set_scores(result.scores, result.pvalues);
}

void SelectPercentile::set_scores(const Vec& scores, const Vec& pvalues) {
  scores_ = scores;
  pvalues_ = pvalues;
  support_ = percentile_mask(scores_, percentile_);
  fitted_ = true;
}

Mat SelectPercentile::transform(const Mat& X) const {
  return transform_with_mask(X, support_, static_cast<Index>(scores_.size()), fitted_,
                             "SelectPercentile");
}

SupportMask SelectPercentile::get_support_mask() const {
  if (!fitted_) throw NotFittedError("SelectPercentile: not fitted");
  return support_;
}

ParamMap SelectPercentile::get_params() const {
  ParamMap p;
  p.set("percentile", percentile_);
  p.set("score_func", score_func_);
  return p;
}

void SelectPercentile::set_param(const std::string& key, const ParamValue& value) {
  if (key == "percentile") {
    const int percentile = as_int(value);
    if (percentile < 0 || percentile > 100)
      throw ValueError("select_percentile: percentile must be in [0, 100]");
    percentile_ = percentile;
  } else if (key == "score_func") {
    score_func_ = as_string(value);
    validate_score_func(score_func_, "select_percentile");
  } else {
    throw ValueError("select_percentile: unknown parameter '" + key + "'");
  }
}

void SelectPercentile::save(BinaryWriter& w) const {
  write_all(w, percentile_, score_func_, scores_, pvalues_, fitted_);
  write_mask(w, support_);
}

void SelectPercentile::load(BinaryReader& r) {
  read_all(r, percentile_, score_func_, scores_, pvalues_, fitted_);
  read_mask(r, support_);
}

}  // namespace eml
