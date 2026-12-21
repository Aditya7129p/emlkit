// Full workflow: CSV -> train/test -> scaler+PCA+logistic pipeline -> save/load
// -> cross validation.
#include <fstream>
#include <iostream>

#include "eml/core/rng.hpp"
#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/decomposition/pca.hpp"
#include "eml/linear_model/logistic.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model_selection/model_selection.hpp"
#include "eml/pipeline/pipeline.hpp"
#include "eml/preprocessing/scalers.hpp"

using namespace eml;

int main() {
  // Build a small CSV file on the fly.
  const std::string csv_path = "/tmp/opencode/example_pipeline.csv";
  Rng rng(3);
  {
    std::ofstream out(csv_path);
    out << "a,b,label\n";
    for (int i = 0; i < 600; ++i) {
      const int c = i % 2;
      out << (c ? 2 : -2) + rng.normal() << "," << (c ? 1.5 : -1.5) + rng.normal() << ","
          << (c ? "pos" : "neg") << "\n";
    }
  }

  const Dataset data = load_dataset(csv_path, "label");
  std::cout << data.n_samples() << " samples, " << data.n_features() << " features\n";

  auto pipeline = std::make_unique<ClassifierPipeline>();
  pipeline->add(std::make_unique<StandardScaler>());
  pipeline->add(std::make_unique<PCA>(1));
  pipeline->set_final(std::make_unique<LogisticRegression>());

  const auto [train, test] = train_test_split(data, 0.3, true, 5);
  pipeline->fit(train.X, train.y_class);
  std::cout << "test accuracy: "
            << metrics::accuracy_score(test.y_class, pipeline->predict(test.X)) << "\n";

  const auto cv = cross_val_score(*pipeline, data.X, data.y_class, 5, "accuracy", 5);
  std::cout << "cv accuracy: " << cv.mean << " +/- " << cv.std << "\n";
  return 0;
}
