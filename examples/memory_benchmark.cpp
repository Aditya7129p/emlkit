// Fresh-process memory measurement for one (dataset, model) pair.
//
// Each invocation trains and predicts a single model, so peak RSS (VmHWM) is
// attributable to that model alone. The driver (scripts/run_memory_benchmark.sh)
// runs it once per model and appends to a CSV.
//
// usage: eml_example_memory_benchmark <data_csv> <target> <task> <model> [params]
//   task: classification | regression

#include <iostream>
#include <string>

#include "eml/core/types.hpp"
#include "eml/data/dataset.hpp"
#include "eml/model/model.hpp"
#include "eml/profiling/profiler.hpp"

using namespace eml;

namespace {

double to_mb(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

std::string dataset_name(const std::string& path) {
  std::string base = path.substr(path.find_last_of('/') + 1);
  const std::string suffix = "_train.csv";
  if (base.size() > suffix.size() &&
      base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0)
    base = base.substr(0, base.size() - suffix.size());
  return base;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0] << " <data_csv> <target> <task> <model> [params]\n";
    return 2;
  }
  try {
    const std::string data_path = argv[1];
    const std::string target = argv[2];
    const std::string task = argv[3];
    const std::string model_name = argv[4];
    const std::string params = argc > 5 ? argv[5] : "";

    const DataFrame table = read_csv(data_path);
    DataEncoder encoder;
    EncodeOptions options;
    options.force_classification = task == "classification";
    const Dataset data = encoder.fit_transform(table, target, options);

    auto model = create_model(model_name);
    const ParamMap param_map = parse_params(params);
    for (const auto& [key, value] : param_map.values()) model->set_param(key, value);

    const std::uint64_t rss_start = current_rss_bytes();
    if (auto* clf = dynamic_cast<Classifier*>(model.get())) {
      clf->fit(data.X, data.y_class);
    } else if (auto* reg = dynamic_cast<Regressor*>(model.get())) {
      reg->fit(data.X, data.y);
    } else {
      throw ValueError("memory benchmark supports supervised models only");
    }
    const std::uint64_t rss_fit = current_rss_bytes();

    if (auto* clf = dynamic_cast<Classifier*>(model.get())) {
      (void)clf->predict(data.X);
    } else if (auto* reg = dynamic_cast<Regressor*>(model.get())) {
      (void)reg->predict(data.X);
    }
    const std::uint64_t rss_predict = current_rss_bytes();
    const std::uint64_t peak = peak_rss_bytes();

    std::cout << dataset_name(data_path) << ","
              << model_name << ","
              << to_mb(peak) << ","
              << to_mb(rss_fit > rss_start ? rss_fit - rss_start : 0) << ","
              << to_mb(rss_predict > rss_fit ? rss_predict - rss_fit : 0) << ","
              << static_cast<double>(model_size_bytes(*model)) / 1024.0 << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
