#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <type_traits>

#include "eml/core/matrix.hpp"

namespace eml {

struct Dataset;

/// Little-endian binary writer for models and datasets. The stream starts
/// with the "EML1" magic and a format version so files can evolve.
class BinaryWriter {
 public:
  explicit BinaryWriter(std::ostream& out);
  explicit BinaryWriter(const std::string& path);

  template <class T, class = std::enable_if_t<std::is_trivially_copyable_v<T>>>
  void scalar(const T& value) {
    raw(&value, sizeof(T));
  }

  void raw(const void* data, Size bytes);
  void string(const std::string& value);
  void reals(const Vec& values);
  void labels(const Labels& values);
  void ints(const std::vector<int>& values);
  void matrix(const Mat& value);

 private:
  std::ostream* out_;
  std::ofstream file_;
};

/// Counterpart of BinaryWriter. Every read checks bounds and rethrows
/// ValueError on corrupt files.
class BinaryReader {
 public:
  explicit BinaryReader(std::istream& in);
  explicit BinaryReader(const std::string& path);

  template <class T, class = std::enable_if_t<std::is_trivially_copyable_v<T>>>
  T scalar() {
    T value{};
    raw(&value, sizeof(T));
    return value;
  }

  void raw(void* data, Size bytes);
  std::string string();
  Vec reals();
  Labels labels();
  std::vector<int> ints();
  Mat matrix();

 private:
  std::istream* in_;
  std::ifstream file_;
};

/// Saves/loads a Dataset to the native binary format (fast, lossless).
void save_dataset(const std::string& path, const Dataset& dataset);
Dataset load_dataset_binary(const std::string& path);

}  // namespace eml
