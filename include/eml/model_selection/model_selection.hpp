#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "eml/data/split.hpp"
#include "eml/model/model.hpp"

namespace eml {

struct CrossValidationResult {
  Vec scores;
  Real mean = 0;
  Real std = 0;
};

/// Available scoring names (for CLI help and validation).
const std::vector<std::string>& classification_scorings();
const std::vector<std::string>& regression_scorings();

/// Scores a fitted classifier. Supported: accuracy, f1, f1_macro,
/// f1_weighted, precision, recall, roc_auc (binary), log_loss (negated).
Real score_classifier(const Classifier& estimator, const Mat& X, const Labels& y,
                      const std::string& scoring = "accuracy");

/// Scores a fitted regressor. Supported: r2, neg_mean_squared_error,
/// neg_root_mean_squared_error, neg_mean_absolute_error, mape.
Real score_regressor(const Regressor& estimator, const Mat& X, const Vec& y,
                     const std::string& scoring = "r2");

CrossValidationResult cross_val_score(Classifier& estimator, const Mat& X, const Labels& y,
                                      int cv = 5, const std::string& scoring = "accuracy",
                                      std::int64_t random_state = -1);

CrossValidationResult cross_val_score(Regressor& estimator, const Mat& X, const Vec& y,
                                      int cv = 5, const std::string& scoring = "r2",
                                      std::int64_t random_state = -1);

struct GridSearchResult {
  ParamMap params;
  Real mean_score = 0;
  Real std_score = 0;
  int rank = 0;
};

/// Exhaustive grid search with cross validation for classifiers.
class GridSearchCVClassifier {
 public:
  GridSearchCVClassifier(std::unique_ptr<Classifier> estimator,
                         std::map<std::string, std::vector<ParamValue>> grid, int cv = 5,
                         std::string scoring = "accuracy", std::int64_t random_state = -1);

  void fit(const Mat& X, const Labels& y);

  const Classifier& best_estimator() const;
  std::unique_ptr<Classifier> take_best_estimator();
  const ParamMap& best_params() const { return best_params_; }
  Real best_score() const { return best_score_; }
  const std::vector<GridSearchResult>& results() const { return results_; }

 protected:
  GridSearchCVClassifier(std::unique_ptr<Classifier> estimator,
                         std::vector<ParamMap> candidates, int cv, std::string scoring,
                         std::int64_t random_state);

  std::unique_ptr<Classifier> estimator_;
  std::unique_ptr<Classifier> best_;
  std::vector<ParamMap> candidates_;
  int cv_;
  std::string scoring_;
  std::int64_t random_state_;
  std::vector<GridSearchResult> results_;
  ParamMap best_params_;
  Real best_score_ = -1e300;
};

/// Random search over parameter distributions (samples n_iter combinations).
class RandomizedSearchCVClassifier : public GridSearchCVClassifier {
 public:
  RandomizedSearchCVClassifier(std::unique_ptr<Classifier> estimator,
                               std::map<std::string, std::vector<ParamValue>> distributions,
                               int n_iter = 10, int cv = 5, std::string scoring = "accuracy",
                               std::int64_t random_state = -1);
};

/// Exhaustive grid search with cross validation for regressors.
class GridSearchCVRegressor {
 public:
  GridSearchCVRegressor(std::unique_ptr<Regressor> estimator,
                        std::map<std::string, std::vector<ParamValue>> grid, int cv = 5,
                        std::string scoring = "r2", std::int64_t random_state = -1);

  void fit(const Mat& X, const Vec& y);

  const Regressor& best_estimator() const;
  std::unique_ptr<Regressor> take_best_estimator();
  const ParamMap& best_params() const { return best_params_; }
  Real best_score() const { return best_score_; }
  const std::vector<GridSearchResult>& results() const { return results_; }

 protected:
  GridSearchCVRegressor(std::unique_ptr<Regressor> estimator,
                        std::vector<ParamMap> candidates, int cv, std::string scoring,
                        std::int64_t random_state);

  std::unique_ptr<Regressor> estimator_;
  std::unique_ptr<Regressor> best_;
  std::vector<ParamMap> candidates_;
  int cv_;
  std::string scoring_;
  std::int64_t random_state_;
  std::vector<GridSearchResult> results_;
  ParamMap best_params_;
  Real best_score_ = -1e300;
};

/// Random search over parameter distributions.
class RandomizedSearchCVRegressor : public GridSearchCVRegressor {
 public:
  RandomizedSearchCVRegressor(std::unique_ptr<Regressor> estimator,
                              std::map<std::string, std::vector<ParamValue>> distributions,
                              int n_iter = 10, int cv = 5, std::string scoring = "r2",
                              std::int64_t random_state = -1);
};

/// Cartesian expansion of a parameter grid.
std::vector<ParamMap> expand_grid(const std::map<std::string, std::vector<ParamValue>>& grid);

/// Samples up to n_iter distinct combinations from a parameter grid.
std::vector<ParamMap> sample_candidates(
    const std::map<std::string, std::vector<ParamValue>>& distributions, int n_iter,
    std::int64_t random_state);

}  // namespace eml
