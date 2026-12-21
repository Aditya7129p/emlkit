#include "eml/model_selection/model_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include "eml/core/parallel.hpp"
#include "eml/core/rng.hpp"
#include "eml/metrics/metrics.hpp"

namespace eml {

const std::vector<std::string>& classification_scorings() {
  static const std::vector<std::string> names = {"accuracy", "f1", "f1_macro", "f1_weighted",
                                                "precision", "recall", "roc_auc", "log_loss"};
  return names;
}

const std::vector<std::string>& regression_scorings() {
  static const std::vector<std::string> names = {"r2", "neg_mean_squared_error",
                                                "neg_root_mean_squared_error",
                                                "neg_mean_absolute_error", "mape"};
  return names;
}

Real score_classifier(const Classifier& estimator, const Mat& X, const Labels& y,
                      const std::string& scoring) {
  const Labels pred = estimator.predict(X);
  if (scoring == "accuracy") return metrics::accuracy_score(y, pred);
  if (scoring == "precision" || scoring == "recall" || scoring == "f1" || scoring == "f1_macro" ||
      scoring == "f1_weighted") {
    const auto report = metrics::classification_report(y, pred);
    if (scoring == "precision") return report.macro_precision;
    if (scoring == "recall") return report.macro_recall;
    if (scoring == "f1" || scoring == "f1_macro") return report.macro_f1;
    return report.weighted_f1;
  }
  if (scoring == "roc_auc") {
    const auto classes = unique_labels(y);
    if (classes.size() != 2) throw ValueError("roc_auc needs a binary classification target");
    const Labels encoded = encode_labels(y, classes);
    const Mat proba = estimator.predict_proba(X);
    Vec positive(static_cast<Size>(proba.rows()));
    for (Index i = 0; i < proba.rows(); ++i) positive[static_cast<Size>(i)] = proba(i, 1);
    return metrics::roc_auc_score(encoded, positive);
  }
  if (scoring == "log_loss") {
    const auto classes = unique_labels(y);
    const Labels encoded = encode_labels(y, classes);
    const Mat proba = estimator.predict_proba(X);
    return -metrics::log_loss(encoded, proba);
  }
  throw ValueError("unknown classification scoring '" + scoring + "'");
}

Real score_regressor(const Regressor& estimator, const Mat& X, const Vec& y,
                     const std::string& scoring) {
  const Vec pred = estimator.predict(X);
  if (scoring == "r2") return metrics::r2_score(y, pred);
  if (scoring == "neg_mean_squared_error") return -metrics::mean_squared_error(y, pred);
  if (scoring == "neg_root_mean_squared_error") return -metrics::root_mean_squared_error(y, pred);
  if (scoring == "neg_mean_absolute_error") return -metrics::mean_absolute_error(y, pred);
  if (scoring == "mape") return metrics::mean_absolute_percentage_error(y, pred);
  throw ValueError("unknown regression scoring '" + scoring + "'");
}

namespace {

Real mean_of(const Vec& v) {
  Real s = 0;
  for (Real x : v) s += x;
  return v.empty() ? 0 : s / static_cast<Real>(v.size());
}

Real std_of(const Vec& v) {
  if (v.size() < 2) return 0;
  const Real m = mean_of(v);
  Real s = 0;
  for (Real x : v) s += (x - m) * (x - m);
  return std::sqrt(s / static_cast<Real>(v.size()));
}

}  // namespace

CrossValidationResult cross_val_score(Classifier& estimator, const Mat& X, const Labels& y,
                                      int cv, const std::string& scoring,
                                      std::int64_t random_state) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("cross_val_score: X/y length mismatch");
  const auto folds = stratified_kfold_indices(y, cv, random_state);
  Vec scores(static_cast<Size>(folds.size()));
  parallel_for(static_cast<Index>(folds.size()), [&](Index begin, Index end) {
    for (Index f = begin; f < end; ++f) {
      const auto& fold = folds[static_cast<Size>(f)];
      auto cloned = estimator.clone();
      auto* model = dynamic_cast<Classifier*>(cloned.get());
      if (!model) throw Error("cross_val_score: clone is not a classifier");
      model->fit(take_rows(X, fold.train), take_labels(y, fold.train));
      scores[static_cast<Size>(f)] = score_classifier(*model, take_rows(X, fold.test),
                                                     take_labels(y, fold.test), scoring);
    }
  });
  CrossValidationResult result;
  result.scores = scores;
  result.mean = mean_of(scores);
  result.std = std_of(scores);
  return result;
}

CrossValidationResult cross_val_score(Regressor& estimator, const Mat& X, const Vec& y,
                                      int cv, const std::string& scoring,
                                      std::int64_t random_state) {
  if (X.rows() != static_cast<Index>(y.size())) throw ShapeError("cross_val_score: X/y length mismatch");
  const auto folds = kfold_indices(X.rows(), cv, true, random_state);
  Vec scores(static_cast<Size>(folds.size()));
  parallel_for(static_cast<Index>(folds.size()), [&](Index begin, Index end) {
    for (Index f = begin; f < end; ++f) {
      const auto& fold = folds[static_cast<Size>(f)];
      auto cloned = estimator.clone();
      auto* model = dynamic_cast<Regressor*>(cloned.get());
      if (!model) throw Error("cross_val_score: clone is not a regressor");
      model->fit(take_rows(X, fold.train), take_values(y, fold.train));
      scores[static_cast<Size>(f)] = score_regressor(*model, take_rows(X, fold.test),
                                                    take_values(y, fold.test), scoring);
    }
  });
  CrossValidationResult result;
  result.scores = scores;
  result.mean = mean_of(scores);
  result.std = std_of(scores);
  return result;
}

std::vector<ParamMap> expand_grid(const std::map<std::string, std::vector<ParamValue>>& grid) {
  std::vector<ParamMap> combos(1);
  for (const auto& [key, values] : grid) {
    if (values.empty()) throw ValueError("grid parameter '" + key + "' has no values");
    std::vector<ParamMap> next;
    next.reserve(combos.size() * values.size());
    for (const auto& combo : combos) {
      for (const auto& value : values) {
        ParamMap c = combo;
        c.set(key, value);
        next.push_back(std::move(c));
      }
    }
    combos = std::move(next);
  }
  return combos;
}

std::vector<ParamMap> sample_candidates(
    const std::map<std::string, std::vector<ParamValue>>& distributions, int n_iter,
    std::int64_t random_state) {
  const std::vector<ParamMap> all = expand_grid(distributions);
  if (n_iter >= static_cast<int>(all.size())) return all;
  Rng rng(resolve_seed(random_state));
  std::vector<ParamMap> out;
  std::set<std::string> seen;
  int attempts = 0;
  while (static_cast<int>(out.size()) < n_iter && attempts < n_iter * 100) {
    ++attempts;
    const auto index = static_cast<Size>(rng.uniform_int(static_cast<int>(all.size())));
    if (seen.insert(all[index].to_string()).second) out.push_back(all[index]);
  }
  return out;
}

RandomizedSearchCVClassifier::RandomizedSearchCVClassifier(
    std::unique_ptr<Classifier> estimator,
    std::map<std::string, std::vector<ParamValue>> distributions, int n_iter, int cv,
    std::string scoring, std::int64_t random_state)
    : GridSearchCVClassifier(std::move(estimator),
                             sample_candidates(distributions, n_iter, random_state), cv,
                             std::move(scoring), random_state) {}

RandomizedSearchCVRegressor::RandomizedSearchCVRegressor(
    std::unique_ptr<Regressor> estimator,
    std::map<std::string, std::vector<ParamValue>> distributions, int n_iter, int cv,
    std::string scoring, std::int64_t random_state)
    : GridSearchCVRegressor(std::move(estimator),
                            sample_candidates(distributions, n_iter, random_state), cv,
                            std::move(scoring), random_state) {}

GridSearchCVClassifier::GridSearchCVClassifier(std::unique_ptr<Classifier> estimator,
                                               std::map<std::string, std::vector<ParamValue>> grid,
                                               int cv, std::string scoring,
                                               std::int64_t random_state)
    : GridSearchCVClassifier(std::move(estimator), expand_grid(grid), cv, std::move(scoring),
                             random_state) {}

GridSearchCVClassifier::GridSearchCVClassifier(std::unique_ptr<Classifier> estimator,
                                               std::vector<ParamMap> candidates, int cv,
                                               std::string scoring, std::int64_t random_state)
    : estimator_(std::move(estimator)),
      candidates_(std::move(candidates)),
      cv_(cv),
      scoring_(std::move(scoring)),
      random_state_(random_state) {}

void GridSearchCVClassifier::fit(const Mat& X, const Labels& y) {
  const auto& combos = candidates_;
  results_.assign(combos.size(), {});
  parallel_for(static_cast<Index>(combos.size()), [&](Index begin, Index end) {
    for (Index c = begin; c < end; ++c) {
      auto cloned = estimator_->clone();
      auto* model = dynamic_cast<Classifier*>(cloned.get());
      if (!model) throw Error("grid_search: clone is not a classifier");
      for (const auto& [key, value] : combos[static_cast<Size>(c)].values()) model->set_param(key, value);
      const auto score = cross_val_score(*model, X, y, cv_, scoring_, random_state_);
      results_[static_cast<Size>(c)].params = combos[static_cast<Size>(c)];
      results_[static_cast<Size>(c)].mean_score = score.mean;
      results_[static_cast<Size>(c)].std_score = score.std;
    }
  });

  Size best_index = 0;
  for (Size i = 1; i < results_.size(); ++i)
    if (results_[i].mean_score > results_[best_index].mean_score) best_index = i;

  // Ranks (1 = best), stable on ties.
  std::vector<Size> order(results_.size());
  for (Size i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](Size a, Size b) { return results_[a].mean_score > results_[b].mean_score; });
  for (Size r = 0; r < order.size(); ++r) results_[order[r]].rank = static_cast<int>(r + 1);

  best_params_ = results_[best_index].params;
  best_score_ = results_[best_index].mean_score;
  auto cloned = estimator_->clone();
  best_ = std::unique_ptr<Classifier>(dynamic_cast<Classifier*>(cloned.release()));
  if (!best_) throw Error("grid_search: clone is not a classifier");
  for (const auto& [key, value] : best_params_.values()) best_->set_param(key, value);
  best_->fit(X, y);
}

const Classifier& GridSearchCVClassifier::best_estimator() const {
  if (!best_) throw NotFittedError("GridSearchCVClassifier: not fitted");
  return *best_;
}

std::unique_ptr<Classifier> GridSearchCVClassifier::take_best_estimator() {
  if (!best_) throw NotFittedError("GridSearchCVClassifier: not fitted");
  return std::move(best_);
}

GridSearchCVRegressor::GridSearchCVRegressor(std::unique_ptr<Regressor> estimator,
                                             std::map<std::string, std::vector<ParamValue>> grid,
                                             int cv, std::string scoring,
                                             std::int64_t random_state)
    : GridSearchCVRegressor(std::move(estimator), expand_grid(grid), cv, std::move(scoring),
                            random_state) {}

GridSearchCVRegressor::GridSearchCVRegressor(std::unique_ptr<Regressor> estimator,
                                             std::vector<ParamMap> candidates, int cv,
                                             std::string scoring, std::int64_t random_state)
    : estimator_(std::move(estimator)),
      candidates_(std::move(candidates)),
      cv_(cv),
      scoring_(std::move(scoring)),
      random_state_(random_state) {}

void GridSearchCVRegressor::fit(const Mat& X, const Vec& y) {
  const auto& combos = candidates_;
  results_.assign(combos.size(), {});
  parallel_for(static_cast<Index>(combos.size()), [&](Index begin, Index end) {
    for (Index c = begin; c < end; ++c) {
      auto cloned = estimator_->clone();
      auto* model = dynamic_cast<Regressor*>(cloned.get());
      if (!model) throw Error("grid_search: clone is not a regressor");
      for (const auto& [key, value] : combos[static_cast<Size>(c)].values()) model->set_param(key, value);
      const auto score = cross_val_score(*model, X, y, cv_, scoring_, random_state_);
      results_[static_cast<Size>(c)].params = combos[static_cast<Size>(c)];
      results_[static_cast<Size>(c)].mean_score = score.mean;
      results_[static_cast<Size>(c)].std_score = score.std;
    }
  });

  Size best_index = 0;
  for (Size i = 1; i < results_.size(); ++i)
    if (results_[i].mean_score > results_[best_index].mean_score) best_index = i;

  std::vector<Size> order(results_.size());
  for (Size i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](Size a, Size b) { return results_[a].mean_score > results_[b].mean_score; });
  for (Size r = 0; r < order.size(); ++r) results_[order[r]].rank = static_cast<int>(r + 1);

  best_params_ = results_[best_index].params;
  best_score_ = results_[best_index].mean_score;
  auto cloned = estimator_->clone();
  best_ = std::unique_ptr<Regressor>(dynamic_cast<Regressor*>(cloned.release()));
  if (!best_) throw Error("grid_search: clone is not a regressor");
  for (const auto& [key, value] : best_params_.values()) best_->set_param(key, value);
  best_->fit(X, y);
}

const Regressor& GridSearchCVRegressor::best_estimator() const {
  if (!best_) throw NotFittedError("GridSearchCVRegressor: not fitted");
  return *best_;
}

std::unique_ptr<Regressor> GridSearchCVRegressor::take_best_estimator() {
  if (!best_) throw NotFittedError("GridSearchCVRegressor: not fitted");
  return std::move(best_);
}

}  // namespace eml
