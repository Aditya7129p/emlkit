#include "eml/c_api.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "eml/backend/backend.hpp"
#include "eml/core/parallel.hpp"
#include "eml/data/binary.hpp"
#include "eml/model/model.hpp"

struct eml_model {
  std::unique_ptr<eml::Configurable> model;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& message) { g_last_error = message; }

template <class F>
int guard(F&& f) {
  try {
    f();
    g_last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  } catch (...) {
    set_error("unknown error");
    return -1;
  }
}

eml::Mat to_matrix(const double* X, std::int64_t n, std::int64_t p) {
  if (n < 0 || p < 0) throw eml::ShapeError("negative matrix dimensions");
  if (n > 0 && p > 0 && X == nullptr) throw eml::ValueError("null matrix pointer");
  eml::Mat m(n, p);
  for (eml::Index i = 0; i < n; ++i)
    for (eml::Index j = 0; j < p; ++j) m(i, j) = static_cast<eml::Real>(X[i * p + j]);
  return m;
}

eml::Labels to_labels(const double* y, std::int64_t n) {
  if (n > 0 && y == nullptr) throw eml::ValueError("null label pointer");
  eml::Labels labels(static_cast<eml::Size>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    const double v = y[i];
    if (!std::isfinite(v) || std::floor(v) != v)
      throw eml::ValueError("classifier labels must be finite integers");
    labels[static_cast<eml::Size>(i)] = static_cast<int>(v);
  }
  return labels;
}

eml::Vec to_values(const double* y, std::int64_t n) {
  if (n > 0 && y == nullptr) throw eml::ValueError("null target pointer");
  eml::Vec values(static_cast<eml::Size>(n));
  for (std::int64_t i = 0; i < n; ++i) values[static_cast<eml::Size>(i)] = static_cast<eml::Real>(y[i]);
  return values;
}

constexpr const char* kModelMagic = "EML_ESTIMATOR";
constexpr int kModelVersion = 1;

}  // namespace

extern "C" {

const char* eml_last_error(void) { return g_last_error.c_str(); }

int eml_num_threads(void) { return eml::num_threads(); }

void eml_set_num_threads(int n_threads) { eml::set_num_threads(n_threads); }

const char* eml_backend_name(void) {
  static thread_local std::string name;
  name = eml::active_backend().info().name;
  return name.c_str();
}

int eml_backend_count(void) { return static_cast<int>(eml::all_backends().size()); }

const char* eml_backend_info(int index) {
  static thread_local std::string line;
  const auto backends = eml::all_backends();
  if (index < 0 || index >= static_cast<int>(backends.size())) return nullptr;
  const auto info = backends[static_cast<std::size_t>(index)]->info();
  line = info.name + "|" + info.device_name + "|" + info.isa + "|" + (info.available ? "1" : "0");
  return line.c_str();
}

const char* eml_version(void) { return "0.1.0"; }

eml_model* eml_model_create(const char* name) {
  try {
    if (name == nullptr) throw eml::ValueError("null model name");
    auto model = std::make_unique<eml_model>();
    model->model = eml::create_model(name);
    return model.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void eml_model_free(eml_model* model) { delete model; }

int eml_model_set_param(eml_model* model, const char* key, const char* value) {
  return guard([&] {
    if (!model || !model->model) throw eml::ValueError("null model");
    if (!key || !value) throw eml::ValueError("null parameter");
    model->model->set_param(key, eml::parse_param_value(value));
  });
}

int eml_model_is_classifier(const eml_model* model) {
  return model && model->model && dynamic_cast<const eml::Classifier*>(model->model.get()) ? 1 : 0;
}

int eml_model_is_regressor(const eml_model* model) {
  return model && model->model && dynamic_cast<const eml::Regressor*>(model->model.get()) ? 1 : 0;
}

const char* eml_model_name(const eml_model* model) {
  static thread_local std::string name;
  if (!model || !model->model) return "";
  name = model->model->name();
  return name.c_str();
}

int eml_model_fit(eml_model* model, const double* X, int64_t n, int64_t p, const double* y) {
  return guard([&] {
    if (!model || !model->model) throw eml::ValueError("null model");
    const eml::Mat matrix = to_matrix(X, n, p);
    if (auto* clf = dynamic_cast<eml::Classifier*>(model->model.get())) {
      clf->fit(matrix, to_labels(y, n));
    } else if (auto* reg = dynamic_cast<eml::Regressor*>(model->model.get())) {
      reg->fit(matrix, to_values(y, n));
    } else {
      throw eml::NotSupportedError("model '" + model->model->name() +
                                  "' cannot be trained through the C API (not supervised)");
    }
  });
}

int eml_model_predict(const eml_model* model, const double* X, int64_t n, int64_t p,
                      double* out) {
  return guard([&] {
    if (!model || !model->model) throw eml::ValueError("null model");
    if (!out && n > 0) throw eml::ValueError("null output pointer");
    const eml::Mat matrix = to_matrix(X, n, p);
    if (const auto* clf = dynamic_cast<const eml::Classifier*>(model->model.get())) {
      const eml::Labels labels = clf->predict(matrix);
      for (std::int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(labels[static_cast<std::size_t>(i)]);
    } else if (const auto* reg = dynamic_cast<const eml::Regressor*>(model->model.get())) {
      const eml::Vec values = reg->predict(matrix);
      for (std::int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(values[static_cast<std::size_t>(i)]);
    } else {
      throw eml::NotSupportedError("model is not a classifier or regressor");
    }
  });
}

int eml_model_predict_proba(const eml_model* model, const double* X, int64_t n, int64_t p,
                            double** out, int64_t* out_cols) {
  return guard([&] {
    if (!model || !model->model) throw eml::ValueError("null model");
    if (!out || !out_cols) throw eml::ValueError("null output pointer");
    const auto* clf = dynamic_cast<const eml::Classifier*>(model->model.get());
    if (!clf) throw eml::NotSupportedError("model is not a classifier");
    const eml::Mat matrix = to_matrix(X, n, p);
    const eml::Mat proba = clf->predict_proba(matrix);
    auto* buffer = static_cast<double*>(std::malloc(
        static_cast<std::size_t>(proba.size()) * sizeof(double)));
    if (!buffer) throw std::bad_alloc();
    for (eml::Index i = 0; i < proba.size(); ++i) buffer[i] = static_cast<double>(proba[i]);
    *out = buffer;
    *out_cols = proba.cols();
  });
}

void eml_free(void* pointer) { std::free(pointer); }

int eml_model_save(const eml_model* model, const char* path) {
  return guard([&] {
    if (!model || !model->model) throw eml::ValueError("null model");
    if (!path) throw eml::ValueError("null path");
    eml::BinaryWriter writer(path);
    writer.string(kModelMagic);
    writer.scalar<int>(kModelVersion);
    writer.string(model->model->name());
    model->model->save(writer);
  });
}

eml_model* eml_model_load(const char* path) {
  try {
    if (!path) throw eml::ValueError("null path");
    eml::BinaryReader reader(path);
    if (reader.string() != kModelMagic) throw eml::ValueError("not an EML estimator file");
    const int version = reader.scalar<int>();
    if (version != kModelVersion) throw eml::ValueError("unsupported EML estimator version");
    const std::string name = reader.string();
    auto model = std::make_unique<eml_model>();
    model->model = eml::create_model(name);
    model->model->load(reader);
    return model.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

}  // extern "C"
