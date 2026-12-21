#pragma once

#include <vector>

#include "eml/core/matrix.hpp"

namespace eml {
namespace metrics {

// --- classification ---

Real accuracy_score(const Labels& y_true, const Labels& y_pred);

/// Confusion matrix C[true][pred], shape (n_classes x n_classes).
Mat confusion_matrix(const Labels& y_true, const Labels& y_pred, int n_classes = -1);

struct ClassificationReport {
  Vec precision;   // per class
  Vec recall;      // per class
  Vec f1;          // per class
  Vec support;     // per class
  Real macro_precision = 0, macro_recall = 0, macro_f1 = 0;
  Real weighted_precision = 0, weighted_recall = 0, weighted_f1 = 0;
  Real accuracy = 0;
  int n_classes = 0;
};

ClassificationReport classification_report(const Labels& y_true, const Labels& y_pred,
                                           int n_classes = -1);

/// ROC AUC for binary problems (score = probability of the positive class).
Real roc_auc_score(const Labels& y_true, const Vec& y_score);

/// Multiclass log loss (y_prob is n_samples x n_classes).
Real log_loss(const Labels& y_true, const Mat& y_prob);

// --- regression ---

Real mean_squared_error(const Vec& y_true, const Vec& y_pred);
Real root_mean_squared_error(const Vec& y_true, const Vec& y_pred);
Real mean_absolute_error(const Vec& y_true, const Vec& y_pred);
Real r2_score(const Vec& y_true, const Vec& y_pred);
Real mean_absolute_percentage_error(const Vec& y_true, const Vec& y_pred);

// --- clustering ---

/// Mean silhouette coefficient (-1..1). O(n^2) distance computation.
Real silhouette_score(const Mat& X, const Labels& labels);

/// Adjusted Rand index between two labelings.
Real adjusted_rand_score(const Labels& a, const Labels& b);

}  // namespace metrics
}  // namespace eml
