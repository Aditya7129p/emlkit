// Wine cultivar classification: shows why scaling matters for SVM, builds a
// scaler+SVC pipeline, and persists it as a deployment artifact that encodes
// new tables exactly like training.
//
//   ./build/eml_example_real_wine [examples/data/wine.csv]

#include <iostream>
#include <memory>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/data/split.hpp"
#include "eml/deploy/model_file.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/pipeline/pipeline.hpp"
#include "eml/preprocessing/scalers.hpp"
#include "eml/svm/svm.hpp"

using namespace eml;

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "examples/data/wine.csv";
  DataEncoder encoder;
  const Dataset data = encoder.fit_transform(read_csv(path), "cultivar");
  std::cout << "wine: " << data.n_samples() << " samples x " << data.n_features()
            << " features, " << data.classes.size() << " cultivars\n";

  const auto [train, test] = train_test_split(data, 0.3, true, 7);

  // --- why preprocessing matters -------------------------------------------
  SVC raw_svc;
  raw_svc.fit(train.X, train.y_class);
  std::cout << "\nSVC on raw features:        "
            << metrics::accuracy_score(test.y_class, raw_svc.predict(test.X)) << "\n";

  auto pipeline = std::make_unique<ClassifierPipeline>();
  pipeline->add(std::make_unique<StandardScaler>());
  pipeline->set_final(std::make_unique<SVC>());
  pipeline->set_param("final__C", 2.0);
  pipeline->fit(train.X, train.y_class);
  const Labels pred = pipeline->predict(test.X);
  const auto report = metrics::classification_report(test.y_class, pred);
  std::cout << "SVC after StandardScaler:   " << report.accuracy << "  (macro f1 "
            << report.macro_f1 << ")\n";

  // --- deployment ----------------------------------------------------------
  // SavedModel bundles the fitted pipeline with the column encoding learned
  // from the training table; loading it is all a server needs.
  const std::string model_path = "/tmp/opencode/wine_svc.eml";
  SavedModel("classification", encoder, std::move(pipeline)).save(model_path);
  const SavedModel loaded = SavedModel::load(model_path);
  std::cout << "\nreloaded '" << loaded.estimator().name() << "' from " << model_path << "\n";

  const DataFrame new_rows = read_csv(path);
  const Labels reloaded = loaded.predict_labels(new_rows);
  std::cout << "first 10 predictions:";
  for (Index i = 0; i < 10; ++i)
    std::cout << " " << encoder.classes()[static_cast<Size>(reloaded[static_cast<Size>(i)])];
  std::cout << "\n";
  return 0;
}
