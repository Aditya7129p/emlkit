#include <fstream>
#include <sstream>

#include "eml/data/dataset.hpp"

namespace eml {
namespace {

// Splits a CSV record into fields, honoring quotes and escaped quotes ("").
void parse_record(const std::string& line, char delimiter, std::vector<std::string>& fields) {
  fields.clear();
  std::string field;
  bool in_quotes = false;
  for (Size i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (in_quotes) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          field.push_back('"');
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        field.push_back(c);
      }
    } else if (c == '"') {
      in_quotes = true;
    } else if (c == delimiter) {
      fields.push_back(std::move(field));
      field.clear();
    } else {
      field.push_back(c);
    }
  }
  fields.push_back(std::move(field));
}

std::string quote_field(const std::string& value, char delimiter) {
  const bool needs = value.find(delimiter) != std::string::npos || value.find('"') != std::string::npos ||
                     value.find('\n') != std::string::npos || value.find('\r') != std::string::npos;
  if (!needs) return value;
  std::string out = "\"";
  for (char c : value) {
    if (c == '"') out += "\"\"";
    else out += c;
  }
  out += '"';
  return out;
}

}  // namespace

DataFrame read_csv(const std::string& path, const CsvOptions& options) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("read_csv: cannot open '" + path + "'");
  return read_csv(in, options);
}

DataFrame read_csv(std::istream& in, const CsvOptions& options) {
  DataFrame df;
  std::string line;
  std::vector<std::string> fields;
  bool header_seen = false;
  Index expected = -1;
  Index line_no = 0;

  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (!options.comment.empty() && line.rfind(options.comment, 0) == 0) continue;

    parse_record(line, options.delimiter, fields);
    if (!header_seen) {
      header_seen = true;
      if (options.header) {
        df.column_names = fields;
      } else {
        for (Size j = 0; j < fields.size(); ++j) df.column_names.push_back("col" + std::to_string(j));
      }
      expected = static_cast<Index>(fields.size());
      df.columns.resize(fields.size());
      if (!options.header) {
        for (Size j = 0; j < fields.size(); ++j) df.columns[j].push_back(fields[j]);
      }
      continue;
    }
    if (static_cast<Index>(fields.size()) != expected)
      throw ValueError("read_csv: row " + std::to_string(line_no) + " has " +
                       std::to_string(fields.size()) + " fields, expected " + std::to_string(expected));
    for (Size j = 0; j < fields.size(); ++j) df.columns[j].push_back(fields[j]);
  }
  if (!header_seen) throw ValueError("read_csv: empty input");
  return df;
}

void write_csv(const std::string& path, const DataFrame& df) {
  std::ofstream out(path);
  if (!out) throw Error("write_csv: cannot open '" + path + "'");
  write_csv(out, df);
}

void write_csv(std::ostream& out, const DataFrame& df) {
  out << to_csv(df);
}

std::string to_csv(const DataFrame& df) {
  std::ostringstream out;
  const Index n_cols = df.n_cols();
  const Index n_rows = df.n_rows();
  for (Index j = 0; j < n_cols; ++j) {
    if (j) out << ',';
    out << quote_field(df.column_names[static_cast<Size>(j)], ',');
  }
  out << '\n';
  for (Index i = 0; i < n_rows; ++i) {
    for (Index j = 0; j < n_cols; ++j) {
      if (j) out << ',';
      out << quote_field(df.columns[static_cast<Size>(j)][static_cast<Size>(i)], ',');
    }
    out << '\n';
  }
  return out.str();
}

}  // namespace eml
