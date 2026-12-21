#include "eml/data/dataset.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#include "eml/data/binary.hpp"

namespace eml {
namespace {

std::string trim(const std::string& s) {
  Size b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

bool parse_real(const std::string& text, Real& out) {
  const std::string s = trim(text);
  if (s.empty()) return false;
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str()) return false;
  while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
  if (*end != '\0') return false;
  out = static_cast<Real>(v);
  return true;
}

bool is_missing(const std::string& s, const EncodeOptions& options) {
  for (const auto& token : options.missing_tokens)
    if (s == token) return true;
  return false;
}

// Returns true if every value in the column parses as a number (or missing).
bool column_is_numeric(const std::vector<std::string>& column, const EncodeOptions& options) {
  bool any = false;
  for (const auto& value : column) {
    if (is_missing(value, options)) continue;
    Real tmp = 0;
    if (!parse_real(value, tmp)) return false;
    any = true;
  }
  return any || !column.empty();
}

void write_strings(BinaryWriter& w, const std::vector<std::string>& values) {
  w.scalar<std::uint64_t>(values.size());
  for (const auto& v : values) w.string(v);
}

std::vector<std::string> read_strings(BinaryReader& r) {
  const auto n = r.scalar<std::uint64_t>();
  std::vector<std::string> values(static_cast<Size>(n));
  for (auto& v : values) v = r.string();
  return values;
}

}  // namespace

Index DataFrame::index_of(const std::string& name) const {
  const Index j = index_of_or_minus(name);
  if (j < 0) throw ValueError("DataFrame: unknown column '" + name + "'");
  return j;
}

Index DataFrame::index_of_or_minus(const std::string& name) const {
  for (Index j = 0; j < n_cols(); ++j)
    if (column_names[static_cast<Size>(j)] == name) return j;
  return -1;
}

// --- DataEncoder ------------------------------------------------------------

Dataset DataEncoder::fit_transform(const DataFrame& df, const std::string& target,
                                   const EncodeOptions& options) {
  if (df.columns.empty()) throw ValueError("DataEncoder: empty table");
  const Index target_col = df.index_of(target);
  target_name_ = target;
  features_.clear();
  feature_names_.clear();
  classes_.clear();

  for (Index j = 0; j < df.n_cols(); ++j) {
    if (j == target_col) continue;
    const auto& column = df.column(j);
    const std::string& name = df.column_names[static_cast<Size>(j)];
    FeatureEncoding enc;
    enc.source = name;
    if (column_is_numeric(column, options)) {
      enc.one_hot = false;
      enc.output_begin = static_cast<Index>(feature_names_.size());
      enc.output_count = 1;
      feature_names_.push_back(name);
    } else {
      enc.one_hot = true;
      std::vector<std::string> categories;
      categories.reserve(column.size());
      for (const auto& v : column) categories.push_back(v.empty() ? "nan" : v);
      std::sort(categories.begin(), categories.end());
      categories.erase(std::unique(categories.begin(), categories.end()), categories.end());
      if (options.drop_first && !categories.empty()) categories.erase(categories.begin());
      enc.categories = categories;
      enc.output_begin = static_cast<Index>(feature_names_.size());
      enc.output_count = static_cast<Index>(categories.size());
      for (const auto& c : categories) feature_names_.push_back(name + "=" + c);
    }
    features_.push_back(std::move(enc));
  }
  if (feature_names_.empty()) throw ValueError("DataEncoder: no feature columns");

  Dataset out;
  out.X = transform(df);
  out.feature_names = feature_names_;
  out.target_name = target;

  const auto& target_values = df.column(target_col);
  const Index n = df.n_rows();
  Vec numeric_target(static_cast<Size>(n));
  bool numeric = true;
  for (Index i = 0; i < n && numeric; ++i) {
    const auto& raw = target_values[static_cast<Size>(i)];
    if (is_missing(raw, options)) {
      numeric_target[static_cast<Size>(i)] = kNaN;
    } else if (!parse_real(raw, numeric_target[static_cast<Size>(i)])) {
      numeric = false;
    }
  }

  if (numeric && !options.force_classification) {
    out.y = std::move(numeric_target);
  } else {
    std::vector<std::string> classes(target_values.begin(), target_values.end());
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    classes_ = classes;
    out.classes = classes;
    out.y_class = transform_labels(df);
    out.y.resize(static_cast<Size>(n));
    for (Index i = 0; i < n; ++i) out.y[static_cast<Size>(i)] = static_cast<Real>(out.y_class[static_cast<Size>(i)]);
  }
  return out;
}

Mat DataEncoder::transform(const DataFrame& df) const {
  if (feature_names_.empty()) throw ValueError("DataEncoder: not fitted");
  const Index n = df.n_rows();
  Mat X(n, static_cast<Index>(feature_names_.size()));
  for (const auto& enc : features_) {
    const Index col = df.index_of(enc.source);
    const auto& values = df.column(col);
    if (static_cast<Index>(values.size()) != n) throw ShapeError("DataEncoder: ragged column");
    if (!enc.one_hot) {
      for (Index i = 0; i < n; ++i) {
        Real v = kNaN;
        const auto& raw = values[static_cast<Size>(i)];
        if (!is_missing(raw, EncodeOptions{})) {
          if (!parse_real(raw, v))
            throw ValueError("DataEncoder: cannot parse '" + raw + "' as a number in column '" +
                             enc.source + "'");
        }
        X(i, enc.output_begin) = v;
      }
    } else {
      std::unordered_map<std::string, Index> lookup;
      for (Index c = 0; c < enc.output_count; ++c)
        lookup[enc.categories[static_cast<Size>(c)]] = c;
      for (Index i = 0; i < n; ++i) {
        const std::string& raw = values[static_cast<Size>(i)];
        const std::string v = raw.empty() ? "nan" : raw;
        for (Index c = 0; c < enc.output_count; ++c) X(i, enc.output_begin + c) = 0;
        const auto it = lookup.find(v);
        if (it != lookup.end()) X(i, enc.output_begin + it->second) = 1;
      }
    }
  }
  return X;
}

Labels DataEncoder::transform_labels(const DataFrame& df) const {
  if (classes_.empty()) throw NotSupportedError("DataEncoder: target is not categorical");
  const Index col = df.index_of(target_name_);
  const auto& values = df.column(col);
  Labels out(static_cast<Size>(values.size()));
  for (Size i = 0; i < values.size(); ++i) {
    const auto it = std::lower_bound(classes_.begin(), classes_.end(), values[i]);
    if (it == classes_.end() || *it != values[i])
      throw ValueError("DataEncoder: unknown class '" + values[i] + "'");
    out[i] = static_cast<int>(it - classes_.begin());
  }
  return out;
}

void DataEncoder::save(BinaryWriter& w) const {
  w.string(target_name_);
  w.scalar<std::uint64_t>(features_.size());
  for (const auto& f : features_) {
    w.string(f.source);
    w.scalar<std::uint8_t>(f.one_hot ? 1 : 0);
    write_strings(w, f.categories);
    w.scalar(f.output_begin);
    w.scalar(f.output_count);
  }
  write_strings(w, feature_names_);
  write_strings(w, classes_);
}

void DataEncoder::load(BinaryReader& r) {
  target_name_ = r.string();
  const auto count = r.scalar<std::uint64_t>();
  features_.resize(static_cast<Size>(count));
  for (auto& f : features_) {
    f.source = r.string();
    f.one_hot = r.scalar<std::uint8_t>() != 0;
    f.categories = read_strings(r);
    f.output_begin = r.scalar<Index>();
    f.output_count = r.scalar<Index>();
  }
  feature_names_ = read_strings(r);
  classes_ = read_strings(r);
}

Dataset encode_dataframe(const DataFrame& df, const std::string& target,
                          const EncodeOptions& options) {
  DataEncoder encoder;
  return encoder.fit_transform(df, target, options);
}

Dataset load_dataset(const std::string& csv_path, const std::string& target,
                     const EncodeOptions& options) {
  return encode_dataframe(read_csv(csv_path), target, options);
}

void write_matrix_csv(const std::string& path, const Mat& data,
                      const std::vector<std::string>& column_names) {
  std::ofstream out(path);
  if (!out) throw Error("cannot open file for writing: " + path);
  for (Index j = 0; j < static_cast<Index>(column_names.size()); ++j) {
    if (j) out << ',';
    out << column_names[static_cast<Size>(j)];
  }
  out << '\n';
  for (Index i = 0; i < data.rows(); ++i) {
    for (Index j = 0; j < data.cols(); ++j) {
      if (j) out << ',';
      out << data(i, j);
    }
    out << '\n';
  }
}

}  // namespace eml
