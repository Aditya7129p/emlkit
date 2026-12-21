// Iris classification end to end: load a real dataset, split, train a tree,
// evaluate it, then cross-validate a forest and inspect feature importances.
//
//   ./build/eml_example_real_iris [examples/data/iris.csv]
//
// Run from the repository root (or pass the CSV path explicitly).

#include <iostream>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/ensemble/forest.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model_selection/model_selection.hpp"
#include "eml/tree/tree.hpp"

using namespace eml;

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "examples/data/iris.csv";
  const Dataset data = load_dataset(path, "species");

  std::cout << "iris: " << data.n_samples() << " samples x " << data.n_features() << " features\n";
  std::cout << "classes:";
  for (const auto& name : data.classes) std::cout << " " << name;
  std::cout << "\n\n";

  // --- holdout evaluation of a small tree -----------------------------------
  const auto [train, test] = train_test_split(data, 0.3, true, 42);
  std::cout << "split: " << train.n_samples() << " train / " << test.n_samples() << " test\n";

  DecisionTreeClassifier tree;
  tree.set_param("max_depth", 3);
  tree.fit(train.X, train.y_class);
  const Labels tree_pred = tree.predict(test.X);
  const auto tree_report = metrics::classification_report(test.y_class, tree_pred);
  std::cout << "\ndecision tree (max_depth=3):\n";
  std::cout << "  accuracy: " << tree_report.accuracy << "  macro f1: " << tree_report.macro_f1
            << "\n";
  for (int c = 0; c < tree_report.n_classes; ++c) {
    std::cout << "  " << data.classes[static_cast<Size>(c)] << ": precision "
              << tree_report.precision[static_cast<Size>(c)] << "  recall "
              << tree_report.recall[static_cast<Size>(c)] << "  f1 "
              << tree_report.f1[static_cast<Size>(c)] << "\n";
  }

  // --- cross-validated forest ----------------------------------------------
  RandomForestClassifier forest;
  forest.set_param("n_estimators", 200);
  forest.set_param("random_state", 0);
  const auto cv = cross_val_score(forest, data.X, data.y_class, 5, "accuracy", 0);
  std::cout << "\nrandom forest 5-fold cv accuracy: " << cv.mean << " +/- " << cv.std << "\n";

  forest.fit(data.X, data.y_class);
  const Vec importance = forest.feature_importances();
  std::cout << "feature importances:\n";
  for (Size j = 0; j < importance.size(); ++j)
    std::cout << "  " << data.feature_names[j] << ": " << importance[j] << "\n";
  return 0;
}
