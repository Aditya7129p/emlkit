// Breast cancer diagnosis: shows supervised feature selection.
// A logistic regression on all 30 features is compared with the same model
// trained on the 10 features with the highest ANOVA F-score.
//
//   ./build/eml_example_real_cancer [examples/data/breast_cancer.csv]

#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/feature_selection/feature_selection.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/metrics/metrics.hpp"

using namespace eml;

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "examples/data/breast_cancer.csv";
  const Dataset data = load_dataset(path, "diagnosis");
  std::cout << "breast cancer: " << data.n_samples() << " samples x " << data.n_features()
            << " features\n";

  const auto [train, test] = train_test_split(data, 0.25, true, 11);

  LogisticRegression all_features;
  all_features.set_param("max_iter", 500);
  all_features.fit(train.X, train.y_class);
  const Real full_accuracy =
      metrics::accuracy_score(test.y_class, all_features.predict(test.X));
  std::cout << "\nlogistic regression, all " << data.n_features()
            << " features:     accuracy " << full_accuracy << "\n";

  // Rank features by ANOVA F-score against the binary diagnosis.
  SelectKBest selector(10, "f_classif");
  selector.fit(train.X, train.y_class);
  const Vec& scores = selector.scores();
  std::vector<Size> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](Size a, Size b) { return scores[a] > scores[b]; });

  std::cout << "top 10 features:";
  for (Size i = 0; i < 10 && i < order.size(); ++i)
    std::cout << (i ? ", " : " ") << data.feature_names[order[i]];
  std::cout << "\n";

  const Mat train_sel = selector.transform(train.X);
  const Mat test_sel = selector.transform(test.X);
  LogisticRegression reduced;
  reduced.set_param("max_iter", 500);
  reduced.fit(train_sel, train.y_class);
  const Real reduced_accuracy =
      metrics::accuracy_score(test.y_class, reduced.predict(test_sel));
  std::cout << "logistic regression, 10 selected features: accuracy " << reduced_accuracy
            << "\n";
  return 0;
}
