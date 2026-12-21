#include "eml/data/binary.hpp"

#include <cstring>

#include "eml/data/dataset.hpp"

namespace eml {
namespace {

constexpr char kMagic[4] = {'E', 'M', 'L', '1'};
constexpr std::uint32_t kVersion = 1;

void write_magic(std::ostream& out) {
  out.write(kMagic, 4);
  std::uint32_t version = kVersion;
  out.write(reinterpret_cast<const char*>(&version), sizeof(version));
}

void read_magic(std::istream& in) {
  char magic[4];
  in.read(magic, 4);
  if (!in || std::memcmp(magic, kMagic, 4) != 0) throw ValueError("binary: bad magic (not an EML file)");
  std::uint32_t version = 0;
  in.read(reinterpret_cast<char*>(&version), sizeof(version));
  if (!in || version > kVersion) throw ValueError("binary: unsupported version");
}

}  // namespace

BinaryWriter::BinaryWriter(std::ostream& out) : out_(&out) { write_magic(*out_); }

BinaryWriter::BinaryWriter(const std::string& path) : file_(path, std::ios::binary) {
  if (!file_) throw Error("binary: cannot open '" + path + "' for writing");
  out_ = &file_;
  write_magic(*out_);
}

void BinaryWriter::raw(const void* data, Size bytes) {
  out_->write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  if (!*out_) throw Error("binary: write failed");
}

void BinaryWriter::string(const std::string& value) {
  const auto n = static_cast<std::uint64_t>(value.size());
  scalar(n);
  raw(value.data(), value.size());
}

void BinaryWriter::reals(const Vec& values) {
  const auto n = static_cast<std::uint64_t>(values.size());
  scalar(n);
  raw(values.data(), values.size() * sizeof(Real));
}

void BinaryWriter::labels(const Labels& values) {
  const auto n = static_cast<std::uint64_t>(values.size());
  scalar(n);
  raw(values.data(), values.size() * sizeof(Label));
}

void BinaryWriter::ints(const std::vector<int>& values) {
  const auto n = static_cast<std::uint64_t>(values.size());
  scalar(n);
  raw(values.data(), values.size() * sizeof(int));
}

void BinaryWriter::matrix(const Mat& value) {
  const auto r = static_cast<std::uint64_t>(value.rows());
  const auto c = static_cast<std::uint64_t>(value.cols());
  scalar(r);
  scalar(c);
  raw(value.data(), value.size() * sizeof(Real));
}

BinaryReader::BinaryReader(std::istream& in) : in_(&in) { read_magic(*in_); }

BinaryReader::BinaryReader(const std::string& path) : file_(path, std::ios::binary) {
  if (!file_) throw Error("binary: cannot open '" + path + "' for reading");
  in_ = &file_;
  read_magic(*in_);
}

void BinaryReader::raw(void* data, Size bytes) {
  in_->read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
  if (!*in_) throw ValueError("binary: unexpected end of file");
}

std::string BinaryReader::string() {
  const auto n = scalar<std::uint64_t>();
  if (n > (1ull << 32)) throw ValueError("binary: string too large");
  std::string value(static_cast<Size>(n), '\0');
  raw(value.data(), value.size());
  return value;
}

Vec BinaryReader::reals() {
  const auto n = scalar<std::uint64_t>();
  if (n > (1ull << 40)) throw ValueError("binary: vector too large");
  Vec values(static_cast<Size>(n));
  raw(values.data(), values.size() * sizeof(Real));
  return values;
}

Labels BinaryReader::labels() {
  const auto n = scalar<std::uint64_t>();
  if (n > (1ull << 40)) throw ValueError("binary: labels too large");
  Labels values(static_cast<Size>(n));
  raw(values.data(), values.size() * sizeof(Label));
  return values;
}

std::vector<int> BinaryReader::ints() {
  const auto n = scalar<std::uint64_t>();
  if (n > (1ull << 40)) throw ValueError("binary: vector too large");
  std::vector<int> values(static_cast<Size>(n));
  raw(values.data(), values.size() * sizeof(int));
  return values;
}

Mat BinaryReader::matrix() {
  const auto r = scalar<std::uint64_t>();
  const auto c = scalar<std::uint64_t>();
  if (r > (1ull << 32) || c > (1ull << 32)) throw ValueError("binary: matrix too large");
  Mat value(static_cast<Index>(r), static_cast<Index>(c));
  raw(value.data(), value.size() * sizeof(Real));
  return value;
}

void save_dataset(const std::string& path, const Dataset& dataset) {
  BinaryWriter w(path);
  w.matrix(dataset.X);
  w.reals(dataset.y);
  w.labels(dataset.y_class);
  const auto n_classes = static_cast<std::uint64_t>(dataset.classes.size());
  w.scalar(n_classes);
  for (const auto& c : dataset.classes) w.string(c);
  const auto n_features = static_cast<std::uint64_t>(dataset.feature_names.size());
  w.scalar(n_features);
  for (const auto& f : dataset.feature_names) w.string(f);
  w.string(dataset.target_name);
}

Dataset load_dataset_binary(const std::string& path) {
  BinaryReader r(path);
  Dataset dataset;
  dataset.X = r.matrix();
  dataset.y = r.reals();
  dataset.y_class = r.labels();
  const auto n_classes = r.scalar<std::uint64_t>();
  dataset.classes.reserve(static_cast<Size>(n_classes));
  for (std::uint64_t i = 0; i < n_classes; ++i) dataset.classes.push_back(r.string());
  const auto n_features = r.scalar<std::uint64_t>();
  dataset.feature_names.reserve(static_cast<Size>(n_features));
  for (std::uint64_t i = 0; i < n_features; ++i) dataset.feature_names.push_back(r.string());
  dataset.target_name = r.string();
  return dataset;
}

}  // namespace eml
