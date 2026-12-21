// C++ side of the scikit-learn comparison (see scripts/compare_sklearn.py).
//
// Reads the shared CSVs produced by scripts/generate_datasets.py and writes
// one result row per (dataset, model): median fit time, median predict time,
// test metric and serialized model size over several repetitions.
//
// Usage: eml_example_compare_sklearn [data_dir] [output_csv] [repeats]

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "eml/backend/backend.hpp"
#include "eml/core/parallel.hpp"
#include "eml/data/dataset.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model/model.hpp"
#include "eml/profiling/profiler.hpp"

using namespace eml;

namespace {

struct DatasetSpec {
  std::string name;
  std::string target;
  bool classification;
};

struct RunSpec {
  std::string model;
  std::string params;
  bool classification;
};

std::vector<std::string> split(const std::string& text, char sep) {
  std::vector<std::string> parts;
  std::string part;
  std::istringstream is(text);
  while (std::getline(is, part, sep)) parts.push_back(part);
  return parts;
}

// Parses an all-numeric column into a Vec (used for regression targets).
Vec numeric_column(const DataFrame& df, const std::string& name) {
  const auto& column = df.column(df.index_of(name));
  Vec out(column.size());
  for (Size i = 0; i < column.size(); ++i) out[i] = static_cast<Real>(std::stod(column[i]));
  return out;
}

double median(std::vector<double> values) {
  if (values.empty()) return 0;
  std::sort(values.begin(), values.end());
  const Size mid = values.size() / 2;
  if (values.size() % 2 == 1) return values[mid];
  return (values[mid - 1] + values[mid]) / 2;
}

std::string join_observations(const std::vector<double>& values) {
  std::ostringstream os;
  os.precision(9);
  for (Size i = 0; i < values.size(); ++i) {
    if (i) os << ';';
    os << values[i];
  }
  return os.str();
}

// Rough per-run memory delta (RSS before/after), comparable with the Python side.
double memory_delta_mb(std::uint64_t before, std::uint64_t after) {
  if (after <= before) return 0;
  return static_cast<double>(after - before) / (1024.0 * 1024.0);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string data_dir = argc > 1 ? argv[1] : "compare_data";
  const std::string output = argc > 2 ? argv[2] : "compare_eml.csv";
  const int repeats = argc > 3 ? std::max(1, std::stoi(argv[3])) : 1;

  const std::vector<DatasetSpec> datasets = {
      {"blobs_clf", "label", true},
      {"regression", "target", false},
      {"highdim_clf", "label", true},
  };

  const std::vector<RunSpec> models = {
      {"logistic_regression", "", true},
      {"decision_tree_classifier", "random_state=0", true},
      {"random_forest_classifier", "n_estimators=100,random_state=0", true},
      {"gradient_boosting_classifier", "n_estimators=100,random_state=0", true},
      {"kneighbors_classifier", "n_neighbors=5", true},
      {"svc", "C=1.0", true},
      {"mlp_classifier", "hidden_layer_sizes=100,max_iter=300,random_state=0", true},
      {"linear_regression", "", false},
      {"ridge", "alpha=1.0", false},
      {"random_forest_regressor", "n_estimators=100,random_state=0", false},
      {"gradient_boosting_regressor", "n_estimators=100,random_state=0", false},
      {"kneighbors_regressor", "n_neighbors=5", false},
      {"svr", "C=1.0", false},
      {"mlp_regressor", "hidden_layer_sizes=100,max_iter=300,random_state=0", false},
  };

  const BackendInfo backend = active_backend().info();
  std::cerr << "eml comparison: threads=" << num_threads() << " repeats=" << repeats
            << " backend=" << backend.name << " isa=" << backend.isa
            << " cpu=" << backend.device_name << "\n";

  std::ofstream out(output);
  if (!out) {
    std::cerr << "cannot open " << output << " for writing\n";
    return 1;
  }
  out << "dataset,model,fit_s,predict_s,metric,model_kb,mem_mb,repeats,fit_obs,predict_obs\n";

  for (const auto& spec : datasets) {
    DataFrame train_df;
    DataFrame test_df;
    try {
      train_df = read_csv(data_dir + "/" + spec.name + "_train.csv");
      test_df = read_csv(data_dir + "/" + spec.name + "_test.csv");
    } catch (const std::exception& e) {
      std::cerr << "skip " << spec.name << ": " << e.what() << "\n";
      continue;
    }

    DataEncoder encoder;
    EncodeOptions encode_options;
    encode_options.force_classification = spec.classification;
    Dataset train = encoder.fit_transform(train_df, spec.target, encode_options);
    const Mat X_test = encoder.transform(test_df);

    std::cout << "== " << spec.name << " (" << train.n_samples() << " train, " << X_test.rows()
              << " test, " << train.n_features() << " features)\n";

    for (const auto& run : models) {
      if (run.classification != spec.classification) continue;
      try {
        std::vector<double> fit_times;
        std::vector<double> predict_times;
        std::vector<double> metric_values;
        double model_kb = 0;
        double mem_mb = 0;

        const ParamMap params = parse_params(run.params);

        // Warm-up run (untimed) so page faults / lazy init do not pollute the
        // first observation.
        if (repeats > 1) {
          auto warmup = create_model(run.model);
          for (const auto& kv : params.values()) warmup->set_param(kv.first, kv.second);
          if (auto* clf = dynamic_cast<Classifier*>(warmup.get())) {
            clf->fit(train.X, encoder.transform_labels(train_df));
          } else if (auto* reg = dynamic_cast<Regressor*>(warmup.get())) {
            reg->fit(train.X, numeric_column(train_df, spec.target));
          }
        }

        for (int rep = 0; rep < repeats; ++rep) {
          auto model = create_model(run.model);
          for (const auto& kv : params.values()) model->set_param(kv.first, kv.second);
          const std::uint64_t rss_before = current_rss_bytes();
          double fit_s = 0, predict_s = 0, metric = 0;

          if (auto* clf = dynamic_cast<Classifier*>(model.get())) {
            const Labels y_test = encoder.transform_labels(test_df);
            const Labels y_train = encoder.transform_labels(train_df);
            const auto t0 = std::chrono::steady_clock::now();
            clf->fit(train.X, y_train);
            fit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto t1 = std::chrono::steady_clock::now();
            const Labels pred = clf->predict(X_test);
            predict_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            metric = metrics::accuracy_score(y_test, pred);
          } else if (auto* reg = dynamic_cast<Regressor*>(model.get())) {
            const Vec y_train = numeric_column(train_df, spec.target);
            const Vec y_test = numeric_column(test_df, spec.target);
            const auto t0 = std::chrono::steady_clock::now();
            reg->fit(train.X, y_train);
            fit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto t1 = std::chrono::steady_clock::now();
            const Vec pred = reg->predict(X_test);
            predict_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            metric = metrics::r2_score(y_test, pred);
          } else {
            break;
          }
          fit_times.push_back(fit_s);
          predict_times.push_back(predict_s);
          metric_values.push_back(metric);
          model_kb = static_cast<double>(model_size_bytes(*model)) / 1024.0;
          mem_mb = std::max(mem_mb, memory_delta_mb(rss_before, current_rss_bytes()));
        }

        if (fit_times.empty()) continue;
        out << spec.name << "," << run.model << "," << median(fit_times) << ","
            << median(predict_times) << "," << median(metric_values) << "," << model_kb << ","
            << mem_mb << "," << repeats << "," << join_observations(fit_times) << ","
            << join_observations(predict_times) << "\n";
        out.flush();
        std::cout << "  " << run.model << ": fit " << median(fit_times) << "s, metric "
                  << median(metric_values) << "\n";
      } catch (const std::exception& e) {
        std::cerr << "  " << run.model << " failed: " << e.what() << "\n";
      }
    }
  }
  std::cout << "wrote " << output << "\n";
  return 0;
}
