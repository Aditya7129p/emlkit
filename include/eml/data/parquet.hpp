#pragma once

#include <string>

#include "eml/data/dataset.hpp"

namespace eml {

/// Reads an Apache Parquet file into a DataFrame.
///
/// Supports flat (non-nested) schemas with required or optional columns,
/// uncompressed or Snappy-compressed pages, PLAIN and dictionary encodings
/// and the v1 data page format. Throws ValueError on corrupt input and
/// NotSupportedError for parquet features this reader does not implement
/// (nested/repeated columns, encrypted files, other compression codecs,
/// data page v2, ...).
DataFrame read_parquet(const std::string& path);

}  // namespace eml
