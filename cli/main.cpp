// Easy Mlearning command line interface.
//
//   eml list-models
//   eml backends
//   eml info --model ridge
//   eml train --data data.csv --target y --model random_forest_classifier \
//             --params "n_estimators=200" --output model.eml
//   eml predict --model model.eml --data new.csv --output preds.csv
//   eml eval --model model.eml --data test.csv
//   eml crossval --data data.csv --target y --model ridge --cv 5
//   eml gridsearch --data data.csv --target y --model ridge --grid "alpha=0.1,1,10"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "eml/backend/backend.hpp"
#include "eml/core/parallel.hpp"
#include "eml/data/dataset.hpp"
#include "eml/data/parquet.hpp"
#include "eml/data/split.hpp"
#include "eml/deploy/model_file.hpp"
#include "eml/metrics/metrics.hpp"
#include "eml/model/model.hpp"
#include "eml/model_selection/model_selection.hpp"
#include "eml/profiling/profiler.hpp"

using namespace eml;

namespace {

// --- argument parsing -------------------------------------------------------

class Args {
 public:
  std::string command;
  std::map<std::string, std::string> options;
  std::set<std::string> flags;

  bool has(const std::string& key) const { return options.count(key) > 0 || flags.count(key) > 0; }
  std::string get(const std::string& key, const std::string& fallback = "") const {
    const auto it = options.find(key);
    return it == options.end() ? fallback : it->second;
  }
  int get_int(const std::string& key, int fallback) const {
    const auto it = options.find(key);
    return it == options.end() ? fallback : std::stoi(it->second);
  }
  Real get_real(const std::string& key, Real fallback) const {
    const auto it = options.find(key);
    return it == options.end() ? fallback : static_cast<Real>(std::stod(it->second));
  }
};

Args parse_args(int argc, char** argv) {
  Args args;
  if (argc < 2) return args;
  args.command = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string token = argv[i];
    if (token.rfind("--", 0) != 0) throw ValueError("unexpected argument '" + token + "'");
    std::string key = token.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
      args.options[key] = argv[++i];
    } else {
      args.flags.insert(key);
    }
  }
  return args;
}

// --- io helpers -------------------------------------------------------------

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

DataFrame read_table(const std::string& path) {
  if (ends_with(path, ".parquet") || ends_with(path, ".pq")) return read_parquet(path);
  CsvOptions options;
  if (ends_with(path, ".tsv") || ends_with(path, ".tab")) options.delimiter = '\t';
  return read_csv(path, options);
}

std::string format_real(Real value) {
  std::ostringstream os;
  os.precision(6);
  os << value;
  return os.str();
}

std::string dataset_summary(const Dataset& data) {
  std::ostringstream os;
  os << data.n_samples() << " samples, " << data.n_features() << " features";
  if (data.is_classification()) os << ", " << data.classes.size() << " classes";
  return os.str();
}

double seconds_since(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::unique_ptr<Configurable> make_configured(const std::string& name, const std::string& params) {
  auto model = create_model(name);
  const ParamMap p = parse_params(params);
  for (const auto& [key, value] : p.values()) model->set_param(key, value);
  return model;
}

// --- metrics ----------------------------------------------------------------

void print_classification_metrics(const Labels& y_true, const Labels& y_pred,
                                  const Mat& proba, const std::vector<std::string>& classes) {
  const auto report = metrics::classification_report(y_true, y_pred);
  std::cout << "accuracy:  " << format_real(report.accuracy) << "\n";
  std::cout << "precision: " << format_real(report.macro_precision) << " (macro)\n";
  std::cout << "recall:    " << format_real(report.macro_recall) << " (macro)\n";
  std::cout << "f1:        " << format_real(report.macro_f1) << " (macro)\n";
  if (proba.rows() > 0) {
    try {
      std::cout << "log loss:  " << format_real(metrics::log_loss(y_true, proba)) << "\n";
    } catch (...) {
    }
    try {
      const auto uniq = unique_labels(y_true);
      if (uniq.size() == 2 && proba.cols() == 2) {
        Vec positive(static_cast<Size>(proba.rows()));
        for (Index i = 0; i < proba.rows(); ++i) positive[static_cast<Size>(i)] = proba(i, 1);
        std::cout << "roc auc:   "
                  << format_real(metrics::roc_auc_score(encode_labels(y_true, uniq), positive))
                  << "\n";
      }
    } catch (...) {
    }
  }
  const Mat cm = metrics::confusion_matrix(y_true, y_pred);
  std::cout << "confusion matrix (rows = true, cols = predicted):\n";
  if (!classes.empty()) {
    std::cout << "        ";
    for (const auto& c : classes) std::cout << c.substr(0, 8) << " ";
    std::cout << "\n";
  }
  for (Index i = 0; i < cm.rows(); ++i) {
    if (!classes.empty()) std::cout << classes[static_cast<Size>(i)].substr(0, 8) << " ";
    std::cout << "  ";
    for (Index j = 0; j < cm.cols(); ++j) std::cout << static_cast<long>(cm(i, j)) << " ";
    std::cout << "\n";
  }
}

void print_regression_metrics(const Vec& y_true, const Vec& y_pred) {
  std::cout << "r2:    " << format_real(metrics::r2_score(y_true, y_pred)) << "\n";
  std::cout << "mse:   " << format_real(metrics::mean_squared_error(y_true, y_pred)) << "\n";
  std::cout << "rmse:  " << format_real(metrics::root_mean_squared_error(y_true, y_pred)) << "\n";
  std::cout << "mae:   " << format_real(metrics::mean_absolute_error(y_true, y_pred)) << "\n";
}

void print_cv(const CrossValidationResult& result, const std::string& scoring) {
  std::cout << "cross-validation (" << scoring << "): ";
  for (Real s : result.scores) std::cout << format_real(s) << " ";
  std::cout << "\n  mean: " << format_real(result.mean) << " +/- " << format_real(result.std) << "\n";
}

std::string task_of(const Dataset& data) {
  return data.is_classification() ? "classification" : "regression";
}

std::string scoring_of(const Dataset& data, const std::string& requested) {
  if (!requested.empty()) return requested;
  return data.is_classification() ? "accuracy" : "r2";
}

std::string backend_summary() {
  const auto& info = active_backend().info();
  return info.name + " (" + info.device_name + (info.isa.empty() ? "" : ", " + info.isa) + ")";
}

void print_profile(const Configurable& model, const Dataset& data, double fit_seconds,
                   double predict_seconds, Index n_predicted) {
  ModelProfile profile;
  profile.model = model.name();
  profile.n_samples = data.n_samples();
  profile.n_features = data.n_features();
  profile.fit_seconds = fit_seconds;
  profile.predict_seconds = predict_seconds;
  profile.predict_us_per_sample =
      n_predicted > 0 ? predict_seconds * 1e6 / static_cast<double>(n_predicted) : 0;
  profile.throughput_samples_per_sec =
      predict_seconds > 0 ? static_cast<double>(n_predicted) / predict_seconds : 0;
  profile.model_bytes = model_size_bytes(model);
  profile.peak_rss = peak_rss_bytes();
  profile.complexity = complexity_note(model.name());
  std::cout << format_profile(profile);
}

// --- commands ---------------------------------------------------------------

std::string help_text() {
  return R"(Easy Mlearning - fast C++ machine learning

usage: eml <command> [options]

commands:
  list-models                 list every registered model
  backends                    show execution backends and hardware
  info --model NAME           show parameters of a model
  train --data FILE --target COL --model NAME [options]
      --params "k=v,k=v"      hyperparameters
      --output FILE          model file (default model.eml)
      --test-size 0.25       holdout fraction (0 disables evaluation)
      --cv N                 cross-validation folds (default 0)
      --scoring NAME         metric used for cv (default accuracy / r2)
      --seed N               random seed
      --task TYPE            classification or regression (auto detected)
      --backend NAME         cpu, cuda or opencl
      --no-save              do not write a model file
  predict --model FILE --data FILE [--output FILE] [--proba]
  eval --model FILE --data FILE
  inspect --model FILE        show what a saved model contains
  crossval --data FILE --target COL --model NAME [--cv 5] [--params ...] [--scoring ...]
  gridsearch --data FILE --target COL --model NAME --grid "k=v1,v2;..." [--cv 5]
      --output FILE          saves the best model (default best_model.eml)
  randomsearch --data FILE --target COL --model NAME --grid "k=v1,v2;..." [--n-iter 10]
      same options as gridsearch, samples n-iter combinations

data files: .csv (comma), .tsv (tab), .parquet
)";
}

int run_list_models() {
  for (const auto& name : registered_models()) {
    const auto model = create_model(name);
    std::cout << name << "\n    " << model->get_params().to_string() << "\n";
  }
  return 0;
}

int run_backends() {
  for (Backend* backend : all_backends()) {
    const BackendInfo info = backend->info();
    std::cout << (info.name + std::string(8 - std::min<Size>(info.name.size(), 8), ' '))
              << info.device_name << "  [" << (info.isa.empty() ? "n/a" : info.isa) << "]  "
              << (info.available ? "available" : "unavailable") << "\n";
  }
  std::cout << "active backend: " << active_backend().info().name << "\n";
  std::cout << "threads: " << num_threads() << "\n";
  return 0;
}

int run_info(const Args& args) {
  const std::string name = args.get("model");
  if (name.empty()) throw ValueError("info: --model is required");
  const auto model = create_model(name);
  std::cout << "model: " << name << "\n";
  if (dynamic_cast<Classifier*>(model.get())) std::cout << "type: classifier\n";
  else if (dynamic_cast<Regressor*>(model.get())) std::cout << "type: regressor\n";
  else if (dynamic_cast<Transformer*>(model.get())) std::cout << "type: transformer\n";
  else std::cout << "type: unsupervised\n";
  std::cout << "complexity: " << complexity_note(name) << "\n";
  std::cout << "parameters:\n";
  const ParamMap params = model->get_params();
  for (const auto& [key, value] : params.values())
    std::cout << "  " << key << " = " << param_value_to_string(value) << "\n";
  return 0;
}

int run_train(const Args& args) {
  const std::string data_path = args.get("data");
  const std::string target = args.get("target");
  const std::string model_name = args.get("model");
  if (data_path.empty() || target.empty() || model_name.empty())
    throw ValueError("train: --data, --target and --model are required");

  const DataFrame table = read_table(data_path);
  EncodeOptions encode_options;
  const std::string requested_task = args.get("task");
  if (requested_task == "classification") encode_options.force_classification = true;
  else if (!requested_task.empty() && requested_task != "regression")
    throw ValueError("train: --task must be classification or regression");
  DataEncoder encoder;
  const Dataset data = encoder.fit_transform(table, target, encode_options);
  std::cout << "dataset:  " << dataset_summary(data) << " (target '" << target << "')\n";
  std::cout << "backend:  " << backend_summary() << "\n";

  auto model = make_configured(model_name, args.get("params"));
  const Real test_size = args.get_real("test-size", 0.25);
  const int cv = args.get_int("cv", 0);
  const int seed = args.get_int("seed", -1);
  const std::string scoring = scoring_of(data, args.get("scoring"));

  double fit_seconds = 0, predict_seconds = 0;
  Index n_predicted = 0;

  if (auto* clf = dynamic_cast<Classifier*>(model.get())) {
    if (!data.is_classification())
      throw ValueError("model '" + model_name + "' is a classifier but the target is numeric");
    if (test_size > 0) {
      const Split split = train_test_indices(data.n_samples(), test_size, true, seed);
      const Mat x_train = take_rows(data.X, split.train), x_test = take_rows(data.X, split.test);
      const Labels y_train = take_labels(data.y_class, split.train),
                   y_test = take_labels(data.y_class, split.test);
      auto t0 = std::chrono::steady_clock::now();
      clf->fit(x_train, y_train);
      fit_seconds = seconds_since(t0);
      std::cout << "fit:      " << format_real(fit_seconds) << " s on " << x_train.rows()
                << " samples\n";
      t0 = std::chrono::steady_clock::now();
      const Labels pred = clf->predict(x_test);
      predict_seconds = seconds_since(t0);
      n_predicted = x_test.rows();
      Mat proba;
      try {
        proba = clf->predict_proba(x_test);
      } catch (...) {
      }
      std::cout << "holdout evaluation (" << x_test.rows() << " samples):\n";
      print_classification_metrics(y_test, pred, proba, encoder.classes());
    } else {
      auto t0 = std::chrono::steady_clock::now();
      clf->fit(data.X, data.y_class);
      fit_seconds = seconds_since(t0);
      auto t1 = std::chrono::steady_clock::now();
      (void)clf->predict(data.X);
      predict_seconds = seconds_since(t1);
      n_predicted = data.n_samples();
    }
    if (cv > 0) print_cv(cross_val_score(*clf, data.X, data.y_class, cv, scoring, seed), scoring);
  } else if (auto* reg = dynamic_cast<Regressor*>(model.get())) {
    if (data.is_classification())
      throw ValueError("model '" + model_name + "' is a regressor but the target is categorical");
    if (test_size > 0) {
      const Split split = train_test_indices(data.n_samples(), test_size, true, seed);
      const Mat x_train = take_rows(data.X, split.train), x_test = take_rows(data.X, split.test);
      const Vec y_train = take_values(data.y, split.train), y_test = take_values(data.y, split.test);
      auto t0 = std::chrono::steady_clock::now();
      reg->fit(x_train, y_train);
      fit_seconds = seconds_since(t0);
      std::cout << "fit:      " << format_real(fit_seconds) << " s on " << x_train.rows()
                << " samples\n";
      t0 = std::chrono::steady_clock::now();
      const Vec pred = reg->predict(x_test);
      predict_seconds = seconds_since(t0);
      n_predicted = x_test.rows();
      std::cout << "holdout evaluation (" << x_test.rows() << " samples):\n";
      print_regression_metrics(y_test, pred);
    } else {
      auto t0 = std::chrono::steady_clock::now();
      reg->fit(data.X, data.y);
      fit_seconds = seconds_since(t0);
      auto t1 = std::chrono::steady_clock::now();
      (void)reg->predict(data.X);
      predict_seconds = seconds_since(t1);
      n_predicted = data.n_samples();
    }
    if (cv > 0) print_cv(cross_val_score(*reg, data.X, data.y, cv, scoring, seed), scoring);
  } else {
    throw ValueError("model '" + model_name +
                     "' is not a classifier or regressor; the CLI trains supervised models only");
  }

  print_profile(*model, data, fit_seconds, predict_seconds, n_predicted);

  if (!args.has("no-save")) {
    const std::string output = args.get("output", "model.eml");
    SavedModel(task_of(data), encoder, std::move(model)).save(output);
    std::cout << "saved:    " << output << "\n";
  }
  return 0;
}

int run_predict(const Args& args, bool evaluate) {
  const std::string model_path = args.get("model");
  const std::string data_path = args.get("data");
  if (model_path.empty() || data_path.empty())
    throw ValueError("predict: --model and --data are required");

  const SavedModel loaded = SavedModel::load(model_path);
  const DataFrame table = read_table(data_path);
  const Mat X = loaded.encoder().transform(table);

  DataFrame out;
  const bool with_proba = args.has("proba");

  if (loaded.is_classifier()) {
    const Labels pred = loaded.predict_labels(table);
    out.column_names.push_back("prediction");
    out.columns.emplace_back();
    for (int p : pred) {
      const auto& classes = loaded.encoder().classes();
      out.columns.back().push_back(p >= 0 && p < static_cast<int>(classes.size())
                                      ? classes[static_cast<Size>(p)]
                                      : std::to_string(p));
    }
    if (with_proba) {
      const Mat proba = loaded.predict_proba(table);
      for (Index c = 0; c < proba.cols(); ++c) {
        out.column_names.push_back("proba_" + loaded.encoder().classes()[static_cast<Size>(c)]);
        out.columns.emplace_back();
        for (Index i = 0; i < proba.rows(); ++i)
          out.columns.back().push_back(format_real(proba(i, c)));
      }
    }
    if (evaluate) {
      const Labels y_true = loaded.encoder().transform_labels(table);
      std::cout << "evaluation on " << X.rows() << " samples:\n";
      Mat proba;
      try {
        proba = loaded.predict_proba(table);
      } catch (...) {
      }
      print_classification_metrics(y_true, pred, proba, loaded.encoder().classes());
      return 0;
    }
  } else if (loaded.is_regressor()) {
    const Vec pred = loaded.predict_values(table);
    out.column_names.push_back("prediction");
    out.columns.emplace_back();
    for (Real p : pred) out.columns.back().push_back(format_real(p));
    if (evaluate) {
      const Index target_col = table.index_of(loaded.encoder().target_name());
      Vec y_true(static_cast<Size>(table.n_rows()));
      for (Index i = 0; i < table.n_rows(); ++i)
        y_true[static_cast<Size>(i)] =
            static_cast<Real>(std::stod(table.column(target_col)[static_cast<Size>(i)]));
      std::cout << "evaluation on " << X.rows() << " samples:\n";
      print_regression_metrics(y_true, pred);
      return 0;
    }
  } else {
    throw ValueError("model file does not contain a classifier or regressor");
  }

  const std::string output = args.get("output");
  if (output.empty()) {
    write_csv(std::cout, out);
  } else {
    write_csv(output, out);
    std::cout << "wrote " << out.n_rows() << " predictions to " << output << "\n";
  }
  return 0;
}

std::map<std::string, std::vector<ParamValue>> parse_grid(const std::string& text) {
  std::map<std::string, std::vector<ParamValue>> grid;
  std::stringstream groups(text);
  std::string group;
  while (std::getline(groups, group, ';')) {
    if (group.empty()) continue;
    const auto eq = group.find('=');
    if (eq == std::string::npos) throw ValueError("grid: expected key=v1,v2 in '" + group + "'");
    std::string key = group.substr(0, eq);
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.front()))) key.erase(key.begin());
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
    std::stringstream values(group.substr(eq + 1));
    std::string value;
    while (std::getline(values, value, ',')) grid[key].push_back(parse_param_value(value));
  }
  if (grid.empty()) throw ValueError("grid: no parameters");
  return grid;
}

int run_crossval(const Args& args) {
  const std::string data_path = args.get("data");
  const std::string target = args.get("target");
  const std::string model_name = args.get("model");
  if (data_path.empty() || target.empty() || model_name.empty())
    throw ValueError("crossval: --data, --target and --model are required");

  DataEncoder encoder;
  const Dataset data = encoder.fit_transform(read_table(data_path), target);
  auto model = make_configured(model_name, args.get("params"));
  const int cv = args.get_int("cv", 5);
  const int seed = args.get_int("seed", -1);
  const std::string scoring = scoring_of(data, args.get("scoring"));
  if (auto* clf = dynamic_cast<Classifier*>(model.get())) {
    if (!data.is_classification()) throw ValueError("classifier needs a categorical target");
    print_cv(cross_val_score(*clf, data.X, data.y_class, cv, scoring, seed), scoring);
  } else if (auto* reg = dynamic_cast<Regressor*>(model.get())) {
    if (data.is_classification()) throw ValueError("regressor needs a numeric target");
    print_cv(cross_val_score(*reg, data.X, data.y, cv, scoring, seed), scoring);
  } else {
    throw ValueError("model '" + model_name + "' is not a classifier or regressor");
  }
  return 0;
}

int run_search(const Args& args, bool randomized);

int run_gridsearch(const Args& args) { return run_search(args, false); }
int run_randomsearch(const Args& args) { return run_search(args, true); }

int run_search(const Args& args, bool randomized) {
  const std::string data_path = args.get("data");
  const std::string target = args.get("target");
  const std::string model_name = args.get("model");
  const std::string grid_text = args.get("grid");
  if (data_path.empty() || target.empty() || model_name.empty() || grid_text.empty())
    throw ValueError(std::string(randomized ? "randomsearch" : "gridsearch") +
                     ": --data, --target, --model and --grid are required");

  DataEncoder encoder;
  const Dataset data = encoder.fit_transform(read_table(data_path), target);
  auto base = make_configured(model_name, args.get("params"));
  const auto grid = parse_grid(grid_text);
  const int cv = args.get_int("cv", 5);
  const int n_iter = args.get_int("n-iter", 10);
  const int seed = args.get_int("seed", -1);
  const std::string scoring = scoring_of(data, args.get("scoring"));

  std::unique_ptr<Configurable> best;
  ParamMap best_params;
  Real best_score = 0;
  std::vector<GridSearchResult> all_results;

  if (dynamic_cast<Classifier*>(base.get())) {
    if (!data.is_classification()) throw ValueError("classifier needs a categorical target");
    std::unique_ptr<Classifier> estimator(static_cast<Classifier*>(base.release()));
    std::unique_ptr<GridSearchCVClassifier> search;
    if (randomized)
      search = std::make_unique<RandomizedSearchCVClassifier>(std::move(estimator), grid, n_iter, cv,
                                                              scoring, seed);
    else
      search = std::make_unique<GridSearchCVClassifier>(std::move(estimator), grid, cv, scoring, seed);
    search->fit(data.X, data.y_class);
    best = search->take_best_estimator();
    best_params = search->best_params();
    best_score = search->best_score();
    all_results = search->results();
  } else if (dynamic_cast<Regressor*>(base.get())) {
    if (data.is_classification()) throw ValueError("regressor needs a numeric target");
    std::unique_ptr<Regressor> estimator(static_cast<Regressor*>(base.release()));
    std::unique_ptr<GridSearchCVRegressor> search;
    if (randomized)
      search = std::make_unique<RandomizedSearchCVRegressor>(std::move(estimator), grid, n_iter, cv,
                                                             scoring, seed);
    else
      search = std::make_unique<GridSearchCVRegressor>(std::move(estimator), grid, cv, scoring, seed);
    search->fit(data.X, data.y);
    best = search->take_best_estimator();
    best_params = search->best_params();
    best_score = search->best_score();
    all_results = search->results();
  } else {
    throw ValueError("model '" + model_name + "' is not a classifier or regressor");
  }

  std::sort(all_results.begin(), all_results.end(),
            [](const GridSearchResult& a, const GridSearchResult& b) {
              return a.mean_score > b.mean_score;
            });
  std::cout << (randomized ? "random search" : "grid search") << " (" << scoring << ", " << cv
            << " folds):\n";
  const int shown = std::min<int>(10, static_cast<int>(all_results.size()));
  for (int i = 0; i < shown; ++i)
    std::cout << "  #" << i + 1 << "  " << format_real(all_results[static_cast<Size>(i)].mean_score)
              << " +/- " << format_real(all_results[static_cast<Size>(i)].std_score) << "  "
              << all_results[static_cast<Size>(i)].params.to_string() << "\n";
  std::cout << "best params: " << best_params.to_string() << "\n";
  std::cout << "best cv score: " << format_real(best_score) << "\n";

  const std::string output = args.get("output", "best_model.eml");
  SavedModel(task_of(data), encoder, std::move(best)).save(output);
  std::cout << "saved best model to " << output << "\n";
  return 0;
}

int run_inspect(const Args& args) {
  const std::string path = args.get("model");
  if (path.empty()) throw ValueError("inspect: --model is required");
  const SavedModel model = SavedModel::load(path);
  std::cout << "file:      " << path << "\n";
  std::cout << "estimator: " << model.estimator().name() << "\n";
  std::cout << "task:      " << model.task() << "\n";
  std::cout << "target:    " << model.encoder().target_name() << "\n";
  const auto& features = model.encoder().feature_names();
  std::cout << "features:  " << features.size() << "\n";
  for (const auto& f : features) std::cout << "  - " << f << "\n";
  const auto& classes = model.encoder().classes();
  if (!classes.empty()) {
    std::cout << "classes:   ";
    for (Size i = 0; i < classes.size(); ++i) std::cout << (i ? ", " : "") << classes[i];
    std::cout << "\n";
  }
  std::cout << "params:    " << model.estimator().get_params().to_string() << "\n";
  std::cout << "complexity: " << complexity_note(model.estimator().name()) << "\n";
  return 0;
}

int dispatch(const Args& args) {
  if (args.command.empty() || args.command == "help" || args.flags.count("help")) {
    std::cout << help_text();
    return 0;
  }
  if (args.command == "version" || args.command == "--version") {
    std::cout << "eml 0.1.0 (" << active_backend().info().name << ", "
              << active_backend().info().isa << ", " << num_threads() << " threads)\n";
    return 0;
  }

  std::unique_ptr<BackendGuard> guard;
  if (args.has("backend")) guard = std::make_unique<BackendGuard>(parse_backend(args.get("backend")));

  if (args.command == "list-models") return run_list_models();
  if (args.command == "backends") return run_backends();
  if (args.command == "info") return run_info(args);
  if (args.command == "inspect") return run_inspect(args);
  if (args.command == "train") return run_train(args);
  if (args.command == "predict") return run_predict(args, false);
  if (args.command == "eval") return run_predict(args, true);
  if (args.command == "crossval") return run_crossval(args);
  if (args.command == "gridsearch") return run_gridsearch(args);
  if (args.command == "randomsearch") return run_randomsearch(args);
  throw ValueError("unknown command '" + args.command + "' (try: eml help)");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    return dispatch(args);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
