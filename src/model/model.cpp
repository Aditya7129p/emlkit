#include "eml/model/model.hpp"

#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace eml {
namespace {

std::string value_to_string_impl(const ParamValue& value) {
  if (std::holds_alternative<bool>(value)) return std::get<bool>(value) ? "true" : "false";
  if (std::holds_alternative<int>(value)) return std::to_string(std::get<int>(value));
  if (std::holds_alternative<double>(value)) {
    std::ostringstream os;
    os << std::get<double>(value);
    return os.str();
  }
  if (std::holds_alternative<std::string>(value)) return std::get<std::string>(value);
  return "none";
}

}  // namespace

std::string param_value_to_string(const ParamValue& value) { return value_to_string_impl(value); }

std::string value_to_string(const ParamValue& value) { return value_to_string_impl(value); }

void ParamMap::set(const std::string& key, ParamValue value) { values_[key] = std::move(value); }

bool ParamMap::has(const std::string& key) const { return values_.count(key) != 0; }

const ParamValue& ParamMap::get(const std::string& key) const {
  auto it = values_.find(key);
  if (it == values_.end()) throw ValueError("unknown parameter '" + key + "'");
  return it->second;
}

bool ParamMap::get_bool(const std::string& key, bool fallback) const {
  return has(key) ? as_bool(get(key)) : fallback;
}

int ParamMap::get_int(const std::string& key, int fallback) const {
  return has(key) ? as_int(get(key)) : fallback;
}

double ParamMap::get_real(const std::string& key, double fallback) const {
  return has(key) ? as_real(get(key)) : fallback;
}

std::string ParamMap::get_string(const std::string& key, const std::string& fallback) const {
  return has(key) ? as_string(get(key)) : fallback;
}

std::string ParamMap::to_string() const {
  std::ostringstream os;
  bool first = true;
  for (const auto& [key, value] : values_) {
    if (!first) os << ", ";
    first = false;
    os << key << "=" << value_to_string(value);
  }
  return os.str();
}

bool as_bool(const ParamValue& value) {
  if (const auto* v = std::get_if<bool>(&value)) return *v;
  if (const auto* v = std::get_if<int>(&value)) return *v != 0;
  if (const auto* v = std::get_if<double>(&value)) return *v != 0;
  if (const auto* v = std::get_if<std::string>(&value)) {
    if (*v == "true" || *v == "1") return true;
    if (*v == "false" || *v == "0") return false;
  }
  throw ValueError("parameter is not a bool");
}

int as_int(const ParamValue& value) {
  if (const auto* v = std::get_if<int>(&value)) return *v;
  if (const auto* v = std::get_if<double>(&value)) {
    if (!std::isfinite(*v) || std::floor(*v) != *v) throw ValueError("parameter is not an integer");
    return static_cast<int>(*v);
  }
  if (const auto* v = std::get_if<bool>(&value)) return *v ? 1 : 0;
  if (const auto* v = std::get_if<std::string>(&value)) {
    try {
      Size pos = 0;
      const int i = std::stoi(*v, &pos);
      if (pos == v->size()) return i;
    } catch (...) {
    }
  }
  throw ValueError("parameter is not an int");
}

double as_real(const ParamValue& value) {
  if (const auto* v = std::get_if<double>(&value)) return *v;
  if (const auto* v = std::get_if<int>(&value)) return static_cast<double>(*v);
  if (const auto* v = std::get_if<bool>(&value)) return *v ? 1.0 : 0.0;
  if (const auto* v = std::get_if<std::string>(&value)) {
    try {
      Size pos = 0;
      const double d = std::stod(*v, &pos);
      if (pos == v->size()) return d;
    } catch (...) {
    }
  }
  throw ValueError("parameter is not a number");
}

const std::string& as_string(const ParamValue& value) {
  if (const auto* v = std::get_if<std::string>(&value)) return *v;
  throw ValueError("parameter is not a string");
}

ParamMap parse_params(const std::string& text) {
  ParamMap map;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto eq = item.find('=');
    if (eq == std::string::npos) throw ValueError("invalid parameter (expected key=value): '" + item + "'");
    std::string key = item.substr(0, eq);
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.front()))) key.erase(key.begin());
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
    map.set(key, parse_param_value(item.substr(eq + 1)));
  }
  return map;
}

ParamValue parse_param_value(const std::string& raw) {
  std::string s = raw;
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  if (s == "true") return true;
  if (s == "false") return false;
  try {
    Size pos = 0;
    const int i = std::stoi(s, &pos);
    if (pos == s.size()) return i;
  } catch (...) {
  }
  try {
    Size pos = 0;
    const double d = std::stod(s, &pos);
    if (pos == s.size()) return d;
  } catch (...) {
  }
  return s;
}

// --- registry ---

namespace {

std::map<std::string, ModelFactory>& model_registry() {
  static std::map<std::string, ModelFactory> registry;
  return registry;
}

}  // namespace

void register_model(const std::string& name, ModelFactory factory) {
  model_registry()[name] = factory;
}

std::unique_ptr<Configurable> create_model(const std::string& name) {
  register_builtin_models();
  const auto it = model_registry().find(name);
  if (it == model_registry().end()) throw ValueError("unknown model '" + name + "'");
  return it->second();
}

std::vector<std::string> registered_models() {
  register_builtin_models();
  std::vector<std::string> names;
  names.reserve(model_registry().size());
  for (const auto& [name, factory] : model_registry()) names.push_back(name);
  return names;
}

std::vector<int> unique_labels(const Labels& y) {
  std::vector<int> classes = y;
  std::sort(classes.begin(), classes.end());
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  return classes;
}

Labels encode_labels(const Labels& y, const std::vector<int>& classes) {
  Labels out(y.size());
  for (Size i = 0; i < y.size(); ++i) {
    const auto it = std::lower_bound(classes.begin(), classes.end(), y[i]);
    if (it == classes.end() || *it != y[i]) throw ValueError("unknown label " + std::to_string(y[i]));
    out[i] = static_cast<int>(it - classes.begin());
  }
  return out;
}

Labels decode_labels(const Labels& encoded, const std::vector<int>& classes) {
  Labels out(encoded.size());
  for (Size i = 0; i < encoded.size(); ++i) {
    if (encoded[i] < 0 || encoded[i] >= static_cast<int>(classes.size()))
      throw ValueError("encoded label out of range");
    out[i] = classes[static_cast<Size>(encoded[i])];
  }
  return out;
}

}  // namespace eml
