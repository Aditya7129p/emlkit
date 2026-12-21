#pragma once

#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "eml/core/matrix.hpp"

namespace eml {

class BinaryWriter;
class BinaryReader;

/// String table of tabular data stored column-major (each column owns its
/// values as text). Produced by the CSV/Parquet readers and consumed by
/// DataEncoder.
class DataFrame {
 public:
  std::vector<std::string> column_names;
  std::vector<std::vector<std::string>> columns;

  Index n_rows() const {
    return columns.empty() ? 0 : static_cast<Index>(columns.front().size());
  }
  Index n_cols() const { return static_cast<Index>(columns.size()); }

  Index index_of(const std::string& name) const;
  bool has_column(const std::string& name) const { return index_of_or_minus(name) >= 0; }
  const std::vector<std::string>& column(Index j) const { return columns[static_cast<Size>(j)]; }
  std::vector<std::string>& column(Index j) { return columns[static_cast<Size>(j)]; }

 private:
  Index index_of_or_minus(const std::string& name) const;
};

struct CsvOptions {
  char delimiter = ',';
  bool header = true;
  std::string comment = "#";
};

DataFrame read_csv(const std::string& path, const CsvOptions& options = {});
DataFrame read_csv(std::istream& in, const CsvOptions& options = {});

void write_csv(const std::string& path, const DataFrame& df);
void write_csv(std::ostream& out, const DataFrame& df);
std::string to_csv(const DataFrame& df);

struct EncodeOptions {
  /// One-hot encode categorical feature columns (otherwise ordinal codes).
  bool one_hot = true;
  bool drop_first = false;
  /// Treat a numeric-looking target as class labels (e.g. 0/1/2 columns).
  bool force_classification = false;
  /// Strings treated as missing values for numeric columns.
  std::vector<std::string> missing_tokens = {"", "nan", "NaN", "NA", "N/A", "null", "NULL"};
};

/// One fully materialized supervised dataset.
struct Dataset {
  Mat X;
  Vec y;                            // numeric target (regression)
  Labels y_class;                   // class ids (classification)
  std::vector<std::string> classes;  // class names, empty for regression
  std::vector<std::string> feature_names;
  std::string target_name;

  bool is_classification() const { return !classes.empty(); }
  Index n_samples() const { return X.rows(); }
  Index n_features() const { return X.cols(); }
};

/// Learned encoding of a single source column.
struct FeatureEncoding {
  std::string source;                  // column name in the DataFrame
  bool one_hot = false;                 // false: numeric passthrough
  std::vector<std::string> categories;  // output categories (one-hot only)
  Index output_begin = 0;              // first output column
  Index output_count = 0;              // number of output columns
};

/// Stateful table encoder. Fit it on the training table once, then reuse it to
/// encode new tables with exactly the same columns (the CLI persists it next
/// to the model).
class DataEncoder {
 public:
  Dataset fit_transform(const DataFrame& df, const std::string& target,
                        const EncodeOptions& options = {});

  /// Encodes feature columns only (target column may be absent).
  Mat transform(const DataFrame& df) const;

  /// Encodes the target column to class ids (classification only).
  Labels transform_labels(const DataFrame& df) const;

  void save(BinaryWriter& w) const;
  void load(BinaryReader& r);

  bool classification() const { return !classes_.empty(); }
  const std::string& target_name() const { return target_name_; }
  const std::vector<std::string>& feature_names() const { return feature_names_; }
  const std::vector<std::string>& classes() const { return classes_; }
  const std::vector<FeatureEncoding>& features() const { return features_; }

 private:
  std::string target_name_;
  std::vector<FeatureEncoding> features_;
  std::vector<std::string> feature_names_;
  std::vector<std::string> classes_;
};

/// One-shot convenience wrapper: DataEncoder().fit_transform(df, target).
Dataset encode_dataframe(const DataFrame& df, const std::string& target,
                          const EncodeOptions& options = {});

/// Reads a CSV file and encodes it.
Dataset load_dataset(const std::string& csv_path, const std::string& target,
                     const EncodeOptions& options = {});

/// Writes a matrix with column names to CSV.
void write_matrix_csv(const std::string& path, const Mat& data,
                      const std::vector<std::string>& column_names);

}  // namespace eml
