// Diabetes progression regression: compares a regularized linear model with
// gradient boosted trees and tunes ridge's alpha by cross validation.
//
//   ./build/eml_example_real_diabetes [examples/data/diabetes.csv]

#include <iostream>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/ensemble/gradient_boosting.hpp"
#include "eml/linear_model/linear.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model_selection/model_selection.hpp"

using namespace eml;

namespace {

void report(const std::string& name, const Vec& y_true, const Vec& pred) {
  std::cout << "  " << name << ": r2 " << metrics::r2_score(y_true, pred) << "  rmse "
            << metrics::root_mean_squared_error(y_true, pred) << "  mae "
            << metrics::mean_absolute_error(y_true, pred) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "examples/data/diabetes.csv";
  const Dataset data = load_dataset(path, "progression");
  std::cout << "diabetes: " << data.n_samples() << " samples x " << data.n_features()
            << " features (target: disease progression)\n";

  const auto [train, test] = train_test_split(data, 0.25, true, 3);
  std::cout << "split: " << train.n_samples() << " train / " << test.n_samples() << " test\n\n";

  // --- alpha tuning by cross validation -------------------------------------
  Ridge probe;
  Real best_alpha = 0;
  Real best_score = -1e300;
  for (Real alpha : {0.0, 0.1, 1.0, 10.0, 100.0}) {
    probe.set_param("alpha", alpha);
    const auto cv = cross_val_score(probe, train.X, train.y, 5, "r2", 0);
    std::cout << "  ridge alpha=" << alpha << ": cv r2 " << cv.mean << " +/- " << cv.std << "\n";
    if (cv.mean > best_score) {
      best_score = cv.mean;
      best_alpha = alpha;
    }
  }
  std::cout << "  best alpha: " << best_alpha << "\n\n";

  Ridge ridge(best_alpha);
  ridge.fit(train.X, train.y);

  GradientBoostingRegressor gb;
  gb.set_param("n_estimators", 300);
  gb.set_param("learning_rate", 0.05);
  gb.set_param("max_depth", 3);
  gb.set_param("random_state", 0);
  gb.fit(train.X, train.y);

  std::cout << "holdout performance:\n";
  report("ridge", test.y, ridge.predict(test.X));
  report("gradient boosting", test.y, gb.predict(test.X));
  return 0;
}
