#pragma once

#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "eml/core/matrix.hpp"
#include "eml/data/binary.hpp"

namespace eml {

/// A hyperparameter value.
using ParamValue = std::variant<std::monostate, bool, int, double, std::string>;

/// Ordered (name -> value) bag of hyperparameters.
class ParamMap {
 public:
  ParamMap() = default;

  void set(const std::string& key, ParamValue value);
  bool has(const std::string& key) const;
  const ParamValue& get(const std::string& key) const;

  bool get_bool(const std::string& key, bool fallback) const;
  int get_int(const std::string& key, int fallback) const;
  double get_real(const std::string& key, double fallback) const;
  std::string get_string(const std::string& key, const std::string& fallback) const;

  const std::map<std::string, ParamValue>& values() const { return values_; }
  bool empty() const { return values_.empty(); }
  std::string to_string() const;

 private:
  std::map<std::string, ParamValue> values_;
};

/// Converts a parameter value to the requested type, throwing ValueError on
/// mismatch. Numeric values convert safely (double 3.0 -> int 3).
bool as_bool(const ParamValue& value);
int as_int(const ParamValue& value);
double as_real(const ParamValue& value);
const std::string& as_string(const ParamValue& value);

/// Parses "key=value,key2=value2" into a ParamMap. Values are auto typed:
/// true/false -> bool, integers -> int, decimals -> double, rest -> string.
ParamMap parse_params(const std::string& text);

/// Parses a single raw string into a typed parameter value.
ParamValue parse_param_value(const std::string& text);

/// Human readable rendering of a parameter value.
std::string param_value_to_string(const ParamValue& value);

/// Registers every estimator shipped with the library (idempotent).
void register_builtin_models();

/// Base class for estimators and transformers.
class Configurable {
 public:
  virtual ~Configurable() = default;

  /// Identifier used by the CLI/registry, e.g. "random_forest".
  virtual std::string name() const = 0;

  /// Current hyperparameters.
  virtual ParamMap get_params() const = 0;

  /// Sets a hyperparameter by name (throws ValueError when unknown).
  virtual void set_param(const std::string& key, const ParamValue& value) = 0;

  /// Deep copy (needed by grid search / cross validation).
  virtual std::unique_ptr<Configurable> clone() const = 0;

  /// Serializes hyperparameters and fitted state.
  virtual void save(BinaryWriter& writer) const {
    (void)writer;
    throw NotSupportedError(name() + ": persistence not supported");
  }

  /// Restores state written by save().
  virtual void load(BinaryReader& reader) {
    (void)reader;
    throw NotSupportedError(name() + ": persistence not supported");
  }
};

/// Supervised classifier over integer labels [0, n_classes).
class Classifier : public Configurable {
 public:
  virtual void fit(const Mat& X, const Labels& y) = 0;
  virtual Labels predict(const Mat& X) const = 0;
  virtual Mat predict_proba(const Mat& X) const {
    (void)X;
    throw NotSupportedError(name() + " does not support predict_proba");
  }
  virtual bool fitted() const = 0;
};

/// Supervised regressor.
class Regressor : public Configurable {
 public:
  virtual void fit(const Mat& X, const Vec& y) = 0;
  virtual Vec predict(const Mat& X) const = 0;
  virtual bool fitted() const = 0;
};

/// Unsupervised feature transformer.
class Transformer : public Configurable {
 public:
  virtual void fit(const Mat& X) = 0;
  virtual Mat transform(const Mat& X) const = 0;
  virtual bool fitted() const = 0;

  Mat fit_transform(const Mat& X) {
    fit(X);
    return transform(X);
  }
};

// --- field (de)serialization helpers used by save()/load() implementations ---

inline void write_field(BinaryWriter& w, bool v) { w.scalar<std::uint8_t>(v ? 1 : 0); }
inline void write_field(BinaryWriter& w, int v) { w.scalar(v); }
inline void write_field(BinaryWriter& w, std::uint64_t v) { w.scalar(v); }
inline void write_field(BinaryWriter& w, Real v) { w.scalar(v); }
inline void write_field(BinaryWriter& w, const std::string& v) { w.string(v); }
inline void write_field(BinaryWriter& w, const Vec& v) { w.reals(v); }
inline void write_field(BinaryWriter& w, const Labels& v) { w.labels(v); }
inline void write_field(BinaryWriter& w, const Mat& v) { w.matrix(v); }
inline void write_field(BinaryWriter& w, const std::vector<std::string>& v) {
  w.scalar<std::uint64_t>(v.size());
  for (const auto& s : v) w.string(s);
}
template <class T>
void write_field(BinaryWriter& w, const std::vector<T>& v) {
  w.scalar<std::uint64_t>(v.size());
  for (const auto& x : v) write_field(w, x);
}

inline void read_field(BinaryReader& r, bool& v) { v = r.scalar<std::uint8_t>() != 0; }
inline void read_field(BinaryReader& r, int& v) { v = r.scalar<int>(); }
inline void read_field(BinaryReader& r, std::uint64_t& v) { v = r.scalar<std::uint64_t>(); }
inline void read_field(BinaryReader& r, Real& v) { v = r.scalar<Real>(); }
inline void read_field(BinaryReader& r, std::string& v) { v = r.string(); }
inline void read_field(BinaryReader& r, Vec& v) { v = r.reals(); }
inline void read_field(BinaryReader& r, Labels& v) { v = r.labels(); }
inline void read_field(BinaryReader& r, Mat& v) { v = r.matrix(); }
inline void read_field(BinaryReader& r, std::vector<std::string>& v) {
  const auto n = r.scalar<std::uint64_t>();
  v.resize(static_cast<Size>(n));
  for (auto& s : v) s = r.string();
}
template <class T>
void read_field(BinaryReader& r, std::vector<T>& v) {
  const auto n = r.scalar<std::uint64_t>();
  v.resize(static_cast<Size>(n));
  for (auto& x : v) read_field(r, x);
}

template <class... Ts>
void write_all(BinaryWriter& w, const Ts&... xs) {
  (write_field(w, xs), ...);
}
template <class... Ts>
void read_all(BinaryReader& r, Ts&... xs) {
  (read_field(r, xs), ...);
}

// --- model registry (used by the CLI and pipelines) ---

using ModelFactory = std::unique_ptr<Configurable> (*)();

void register_model(const std::string& name, ModelFactory factory);
std::unique_ptr<Configurable> create_model(const std::string& name);
std::vector<std::string> registered_models();

/// Sorted unique labels of y.
std::vector<int> unique_labels(const Labels& y);

/// Maps original labels to 0..k-1 using `classes` (from unique_labels).
Labels encode_labels(const Labels& y, const std::vector<int>& classes);

/// Maps internal 0..k-1 labels back to the original label values.
Labels decode_labels(const Labels& encoded, const std::vector<int>& classes);

/// Validates that X has `expected` columns (throws ShapeError otherwise).
inline void check_features(const Mat& X, Index expected, const std::string& who) {
  if (X.cols() != expected)
    throw ShapeError(who + ": expected " + std::to_string(expected) + " features, got " +
                     std::to_string(X.cols()));
}

/// RAII helper for static registration.
struct ModelRegistration {
  ModelRegistration(const std::string& name, ModelFactory factory) { register_model(name, factory); }
};

template <class T>
std::unique_ptr<Configurable> make_model() {
  return std::unique_ptr<Configurable>(new T());
}

}  // namespace eml
