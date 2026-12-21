#include "eml/metrics/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "eml/core/stats.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {
namespace metrics {

Real accuracy_score(const Labels& y_true, const Labels& y_pred) {
  if (y_true.size() != y_pred.size()) throw ShapeError("accuracy_score: size mismatch");
  if (y_true.empty()) return 0;
  Size correct = 0;
  for (Size i = 0; i < y_true.size(); ++i)
    if (y_true[i] == y_pred[i]) ++correct;
  return static_cast<Real>(correct) / static_cast<Real>(y_true.size());
}

Mat confusion_matrix(const Labels& y_true, const Labels& y_pred, int n_classes) {
  if (y_true.size() != y_pred.size()) throw ShapeError("confusion_matrix: size mismatch");
  if (n_classes < 0) {
    n_classes = 0;
    for (Size i = 0; i < y_true.size(); ++i)
      n_classes = std::max({n_classes, y_true[i] + 1, y_pred[i] + 1});
  }
  Mat out(n_classes, n_classes, Real(0));
  for (Size i = 0; i < y_true.size(); ++i) {
    if (y_true[i] < 0 || y_true[i] >= n_classes || y_pred[i] < 0 || y_pred[i] >= n_classes)
      throw ValueError("confusion_matrix: label out of range");
    out(y_true[i], y_pred[i]) += 1;
  }
  return out;
}

ClassificationReport classification_report(const Labels& y_true, const Labels& y_pred,
                                           int n_classes) {
  const Mat cm = confusion_matrix(y_true, y_pred, n_classes);
  const int k = static_cast<int>(cm.rows());
  ClassificationReport report;
  report.n_classes = k;
  report.precision.resize(static_cast<Size>(k));
  report.recall.resize(static_cast<Size>(k));
  report.f1.resize(static_cast<Size>(k));
  report.support.resize(static_cast<Size>(k));
  Real total = 0;
  for (int c = 0; c < k; ++c) {
    Real tp = cm(c, c), fp = 0, fn = 0;
    for (int j = 0; j < k; ++j) {
      if (j != c) {
        fp += cm(j, c);
        fn += cm(c, j);
      }
    }
    const Real support = tp + fn;
    report.support[static_cast<Size>(c)] = support;
    report.precision[static_cast<Size>(c)] = tp + fp > 0 ? tp / (tp + fp) : 0;
    report.recall[static_cast<Size>(c)] = support > 0 ? tp / support : 0;
    const Real p = report.precision[static_cast<Size>(c)];
    const Real r = report.recall[static_cast<Size>(c)];
    report.f1[static_cast<Size>(c)] = p + r > 0 ? 2 * p * r / (p + r) : 0;
    total += support;
  }
  report.accuracy = total > 0 ? 0 : 0;
  {
    Real correct = 0;
    for (int c = 0; c < k; ++c) correct += cm(c, c);
    report.accuracy = total > 0 ? correct / total : 0;
  }
  Real macro_p = 0, macro_r = 0, macro_f = 0;
  Real weighted_p = 0, weighted_r = 0, weighted_f = 0;
  for (int c = 0; c < k; ++c) {
    const Real s = report.support[static_cast<Size>(c)];
    macro_p += report.precision[static_cast<Size>(c)];
    macro_r += report.recall[static_cast<Size>(c)];
    macro_f += report.f1[static_cast<Size>(c)];
    weighted_p += report.precision[static_cast<Size>(c)] * s;
    weighted_r += report.recall[static_cast<Size>(c)] * s;
    weighted_f += report.f1[static_cast<Size>(c)] * s;
  }
  if (k > 0) {
    report.macro_precision = macro_p / k;
    report.macro_recall = macro_r / k;
    report.macro_f1 = macro_f / k;
  }
  if (total > 0) {
    report.weighted_precision = weighted_p / total;
    report.weighted_recall = weighted_r / total;
    report.weighted_f1 = weighted_f / total;
  }
  return report;
}

Real roc_auc_score(const Labels& y_true, const Vec& y_score) {
  if (y_true.size() != y_score.size()) throw ShapeError("roc_auc_score: size mismatch");
  // Rank-based AUC with tie handling (Mann-Whitney U).
  std::vector<Size> order(y_true.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](Size a, Size b) { return y_score[a] < y_score[b]; });
  Vec ranks(y_true.size());
  Size i = 0;
  Real positive = 0, negative = 0;
  while (i < order.size()) {
    Size j = i;
    while (j + 1 < order.size() && y_score[order[j + 1]] == y_score[order[i]]) ++j;
    const Real rank = (static_cast<Real>(i) + static_cast<Real>(j)) / 2 + 1;
    for (Size k = i; k <= j; ++k) ranks[order[k]] = rank;
    i = j + 1;
  }
  Real rank_sum = 0;
  for (Size k = 0; k < y_true.size(); ++k) {
    if (y_true[k] == 1) {
      rank_sum += ranks[k];
      positive += 1;
    } else {
      negative += 1;
    }
  }
  if (positive == 0 || negative == 0) throw ValueError("roc_auc_score: needs both classes");
  return (rank_sum - positive * (positive + 1) / 2) / (positive * negative);
}

Real log_loss(const Labels& y_true, const Mat& y_prob) {
  if (static_cast<Index>(y_true.size()) != y_prob.rows())
    throw ShapeError("log_loss: size mismatch");
  const Real eps = 1e-15;
  Real loss = 0;
  for (Index i = 0; i < y_prob.rows(); ++i) {
    const int c = y_true[static_cast<Size>(i)];
    if (c < 0 || c >= y_prob.cols()) throw ValueError("log_loss: label out of range");
    const Real p = std::min(std::max(y_prob(i, c), eps), 1 - eps);
    loss -= std::log(p);
  }
  return y_prob.rows() > 0 ? loss / static_cast<Real>(y_prob.rows()) : 0;
}

Real mean_squared_error(const Vec& y_true, const Vec& y_pred) {
  if (y_true.size() != y_pred.size()) throw ShapeError("mean_squared_error: size mismatch");
  Real s = 0;
  for (Size i = 0; i < y_true.size(); ++i) {
    const Real d = y_true[i] - y_pred[i];
    s += d * d;
  }
  return y_true.empty() ? 0 : s / static_cast<Real>(y_true.size());
}

Real root_mean_squared_error(const Vec& y_true, const Vec& y_pred) {
  return std::sqrt(mean_squared_error(y_true, y_pred));
}

Real mean_absolute_error(const Vec& y_true, const Vec& y_pred) {
  if (y_true.size() != y_pred.size()) throw ShapeError("mean_absolute_error: size mismatch");
  Real s = 0;
  for (Size i = 0; i < y_true.size(); ++i) s += std::abs(y_true[i] - y_pred[i]);
  return y_true.empty() ? 0 : s / static_cast<Real>(y_true.size());
}

Real r2_score(const Vec& y_true, const Vec& y_pred) {
  if (y_true.size() != y_pred.size()) throw ShapeError("r2_score: size mismatch");
  const Real m = stats::mean(y_true);
  Real ss_res = 0, ss_tot = 0;
  for (Size i = 0; i < y_true.size(); ++i) {
    ss_res += (y_true[i] - y_pred[i]) * (y_true[i] - y_pred[i]);
    ss_tot += (y_true[i] - m) * (y_true[i] - m);
  }
  return ss_tot > 0 ? 1 - ss_res / ss_tot : 1;
}

Real mean_absolute_percentage_error(const Vec& y_true, const Vec& y_pred) {
  if (y_true.size() != y_pred.size()) throw ShapeError("mape: size mismatch");
  Real s = 0;
  Size n = 0;
  for (Size i = 0; i < y_true.size(); ++i) {
    if (y_true[i] == 0) continue;
    s += std::abs((y_true[i] - y_pred[i]) / y_true[i]);
    ++n;
  }
  return n ? s / static_cast<Real>(n) : 0;
}

Real silhouette_score(const Mat& X, const Labels& labels) {
  const Index n = X.rows();
  if (n < 2 || static_cast<Index>(labels.size()) != n) throw ValueError("silhouette_score: bad input");
  int max_label = -1;
  for (int l : labels) max_label = std::max(max_label, l);
  const int k = max_label + 1;
  if (k < 2) return 0;

  Real total = 0;
  std::vector<Real> dist(static_cast<Size>(n));
  for (Index i = 0; i < n; ++i) {
    std::vector<Real> sums(static_cast<Size>(k), 0);
    std::vector<Index> counts(static_cast<Size>(k), 0);
    for (Index j = 0; j < n; ++j) {
      if (i == j) continue;
      const Real d = distance::squared_euclidean(X.data() + i * X.cols(), X.data() + j * X.cols(),
                                                X.cols());
      sums[static_cast<Size>(labels[static_cast<Size>(j)])] += std::sqrt(d);
      counts[static_cast<Size>(labels[static_cast<Size>(j)])] += 1;
    }
    const int own = labels[static_cast<Size>(i)];
    const Real a = counts[static_cast<Size>(own)] > 0
                       ? sums[static_cast<Size>(own)] / counts[static_cast<Size>(own)]
                       : 0;
    Real b = std::numeric_limits<Real>::infinity();
    for (int c = 0; c < k; ++c) {
      if (c == own || counts[static_cast<Size>(c)] == 0) continue;
      b = std::min(b, sums[static_cast<Size>(c)] / counts[static_cast<Size>(c)]);
    }
    if (!std::isfinite(b)) b = 0;
    const Real denom = std::max(a, b);
    total += denom > 0 ? (b - a) / denom : 0;
  }
  return total / static_cast<Real>(n);
}

Real adjusted_rand_score(const Labels& a, const Labels& b) {
  if (a.size() != b.size()) throw ShapeError("adjusted_rand_score: size mismatch");
  std::map<std::pair<int, int>, Real> contingency;
  std::map<int, Real> rows, cols;
  for (Size i = 0; i < a.size(); ++i) {
    contingency[{a[i], b[i]}] += 1;
    rows[a[i]] += 1;
    cols[b[i]] += 1;
  }
  auto comb2 = [](Real n) { return n * (n - 1) / 2; };
  Real sum_comb = 0;
  for (const auto& [key, value] : contingency) sum_comb += comb2(value);
  Real sum_a = 0, sum_b = 0;
  for (const auto& [key, value] : rows) sum_a += comb2(value);
  for (const auto& [key, value] : cols) sum_b += comb2(value);
  const Real n = static_cast<Real>(a.size());
  const Real total = comb2(n);
  const Real expected = total > 0 ? sum_a * sum_b / total : 0;
  const Real max_index = (sum_a + sum_b) / 2;
  return (max_index - expected) != 0 ? (sum_comb - expected) / (max_index - expected) : 1;
}

}  // namespace metrics
}  // namespace eml
