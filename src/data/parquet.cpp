#include "eml/data/parquet.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "eml/core/types.hpp"

namespace eml {
namespace {

// ---------------------------------------------------------------------------
// Little-endian helpers
// ---------------------------------------------------------------------------

std::uint32_t load_u32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t load_u64(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
  return v;
}

const std::uint8_t* as_bytes(const std::string& s) {
  return reinterpret_cast<const std::uint8_t*>(s.data());
}

// ---------------------------------------------------------------------------
// Thrift compact protocol reader
// ---------------------------------------------------------------------------

// Compact protocol type ids.
enum CompactType : std::uint8_t {
  ctStop = 0,
  ctBoolTrue = 1,
  ctBoolFalse = 2,
  ctByte = 3,
  ctI16 = 4,
  ctI32 = 5,
  ctI64 = 6,
  ctDouble = 7,
  ctBinary = 8,
  ctList = 9,
  ctSet = 10,
  ctMap = 11,
  ctStruct = 12,
};

/// Bounds-checked reader for the Thrift compact protocol. Every accessor
/// throws ValueError on truncated or malformed input.
class CompactReader {
 public:
  CompactReader(const std::uint8_t* data, Size size) : data_(data), size_(size) {}

  Size position() const { return pos_; }
  Size remaining() const { return size_ - pos_; }

  std::uint8_t byte() {
    if (pos_ >= size_) throw ValueError("parquet: truncated thrift data");
    return data_[pos_++];
  }

  std::uint64_t varint() {
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
      const std::uint8_t b = byte();
      value |= static_cast<std::uint64_t>(b & 0x7f) << shift;
      if ((b & 0x80) == 0) return value;
    }
    throw ValueError("parquet: invalid thrift varint");
  }

  std::int64_t zigzag() {
    const std::uint64_t raw = varint();
    return static_cast<std::int64_t>((raw >> 1) ^ (~(raw & 1) + 1));
  }

  std::int32_t i32() { return static_cast<std::int32_t>(zigzag()); }

  std::string binary() {
    const std::uint64_t n = varint();
    if (n > remaining()) throw ValueError("parquet: truncated thrift string");
    std::string out(reinterpret_cast<const char*>(data_ + pos_), static_cast<Size>(n));
    pos_ += static_cast<Size>(n);
    return out;
  }

  /// Reads a field header. Returns false at the STOP marker. `type` is a
  /// CompactType, field ids are delta encoded against `last`.
  bool field(std::int16_t& id, std::uint8_t& type, std::int16_t& last) {
    const std::uint8_t header = byte();
    type = header & 0x0f;
    if (type == ctStop) return false;
    const int delta = header >> 4;
    if (delta == 0) {
      id = static_cast<std::int16_t>(zigzag());
    } else {
      id = static_cast<std::int16_t>(last + delta);
    }
    last = id;
    return true;
  }

  void skip_list_elements(std::uint8_t elem_type, std::uint64_t count) {
    if (count > remaining() + 1) throw ValueError("parquet: invalid thrift list size");
    for (std::uint64_t i = 0; i < count; ++i) skip(elem_type);
  }

  void skip(std::uint8_t type) {
    switch (type) {
      case ctBoolTrue:
      case ctBoolFalse:
        return;  // value is carried by the type itself
      case ctByte:
        byte();
        return;
      case ctI16:
      case ctI32:
      case ctI64:
        varint();
        return;
      case ctDouble:
        for (int i = 0; i < 8; ++i) byte();
        return;
      case ctBinary:
        binary();
        return;
      case ctList:
      case ctSet: {
        const std::uint8_t header = byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = varint();
        skip_list_elements(elem, count);
        return;
      }
      case ctMap: {
        std::uint64_t count = varint();
        if (count == 0) return;
        const std::uint8_t types = byte();
        const std::uint8_t key_type = types >> 4;
        const std::uint8_t value_type = types & 0x0f;
        if (count > remaining() + 1) throw ValueError("parquet: invalid thrift map size");
        for (std::uint64_t i = 0; i < count; ++i) {
          skip(key_type);
          skip(value_type);
        }
        return;
      }
      case ctStruct: {
        std::int16_t last = 0;
        std::int16_t id = 0;
        std::uint8_t field_type = 0;
        while (field(id, field_type, last)) skip(field_type);
        return;
      }
      default:
        throw ValueError("parquet: unknown thrift type");
    }
  }

 private:
  const std::uint8_t* data_;
  Size size_;
  Size pos_ = 0;
};

// ---------------------------------------------------------------------------
// Parquet metadata structures (only the fields this reader needs)
// ---------------------------------------------------------------------------

// parquet::Type
enum PhysicalType : int {
  kBoolean = 0,
  kInt32 = 1,
  kInt64 = 2,
  kInt96 = 3,
  kFloat = 4,
  kDouble = 5,
  kByteArray = 6,
  kFixedLenByteArray = 7,
};

// parquet::FieldRepetitionType
enum Repetition : int { kRequired = 0, kOptional = 1, kRepeated = 2 };

// parquet::CompressionCodec
enum Codec : int { kUncompressed = 0, kSnappy = 1 };

// parquet::Encoding
enum Encoding : int {
  kPlain = 0,
  kPlainDictionary = 2,
  kRle = 3,
  kBitPacked = 4,
  kRleDictionary = 8,
};

// parquet::PageType
enum PageType : int { kDataPage = 0, kIndexPage = 1, kDictionaryPage = 2, kDataPageV2 = 3 };

// parquet::ConvertedType
enum ConvertedType : int {
  convUtf8 = 0,
  convMap = 1,
  convMapKeyValue = 2,
  convList = 3,
  convEnum = 4,
  convDecimal = 5,
  convDate = 6,
  convTimeMillis = 7,
  convTimeMicros = 8,
  convTimestampMillis = 9,
  convTimestampMicros = 10,
  convUint8 = 11,
  convUint16 = 12,
  convUint32 = 13,
  convUint64 = 14,
  convInt8 = 15,
  convInt16 = 16,
  convInt32 = 17,
  convInt64 = 18,
  convJson = 19,
  convBson = 20,
  convInterval = 21,
};

struct SchemaElement {
  int type = -1;
  int type_length = 0;
  int repetition = -1;
  std::string name;
  int num_children = 0;
  bool has_num_children = false;
  int converted_type = -1;
  bool logical_decimal = false;
  bool logical_date = false;
};

struct ColumnMetaData {
  int type = -1;
  std::vector<int> encodings;
  std::vector<std::string> path;
  int codec = 0;
  std::int64_t num_values = 0;
  std::int64_t total_uncompressed = 0;
  std::int64_t total_compressed = 0;
  std::int64_t data_page_offset = 0;
  std::int64_t dictionary_page_offset = -1;
  bool has_dictionary_page_offset = false;
};

struct ColumnChunk {
  std::int64_t file_offset = 0;
  bool has_meta_data = false;
  bool encrypted = false;
  ColumnMetaData meta;
};

struct RowGroup {
  std::vector<ColumnChunk> columns;
  std::int64_t total_byte_size = 0;
  std::int64_t num_rows = 0;
};

struct FileMetaData {
  int version = 0;
  std::vector<SchemaElement> schema;
  std::int64_t num_rows = 0;
  std::vector<RowGroup> row_groups;
  bool encrypted = false;
};

struct PageHeader {
  int type = -1;
  std::int32_t uncompressed_page_size = 0;
  std::int32_t compressed_page_size = 0;
  int num_values = 0;
  int encoding = 0;
  int definition_level_encoding = kRle;
  int repetition_level_encoding = kRle;
  int dictionary_num_values = 0;
  int dictionary_encoding = kPlain;
  bool has_data_page_header = false;
  bool has_dictionary_page_header = false;
  bool is_data_page_v2 = false;
};

// ---------------------------------------------------------------------------
// Metadata parsing
// ---------------------------------------------------------------------------

void parse_logical_type(CompactReader& in, SchemaElement& element) {
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    if (id == 5) element.logical_decimal = true;  // LogicalType::DECIMAL
    if (id == 6) element.logical_date = true;     // LogicalType::DATE
    in.skip(type);
  }
}

SchemaElement parse_schema_element(CompactReader& in) {
  SchemaElement element;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 1: element.type = in.i32(); break;
      case 2: element.type_length = in.i32(); break;
      case 3: element.repetition = in.i32(); break;
      case 4: element.name = in.binary(); break;
      case 5:
        element.num_children = in.i32();
        element.has_num_children = true;
        break;
      case 6: element.converted_type = in.i32(); break;
      case 10: parse_logical_type(in, element); break;
      default: in.skip(type);
    }
  }
  return element;
}

ColumnMetaData parse_column_meta_data(CompactReader& in) {
  ColumnMetaData meta;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 1:
        meta.type = in.i32();
        break;
      case 2: {
        const std::uint8_t header = in.byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = in.varint();
        if (elem != ctI32) {
          for (std::uint64_t i = 0; i < count; ++i) in.skip(elem);
        } else {
          for (std::uint64_t i = 0; i < count; ++i) meta.encodings.push_back(in.i32());
        }
        break;
      }
      case 3: {
        const std::uint8_t header = in.byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = in.varint();
        if (count > in.remaining()) throw ValueError("parquet: invalid thrift list size");
        for (std::uint64_t i = 0; i < count; ++i) {
          if (elem == ctBinary) {
            meta.path.push_back(in.binary());
          } else {
            in.skip(elem);
          }
        }
        break;
      }
      case 4: meta.codec = in.i32(); break;
      case 5: meta.num_values = in.zigzag(); break;
      case 6: meta.total_uncompressed = in.zigzag(); break;
      case 7: meta.total_compressed = in.zigzag(); break;
      case 9: meta.data_page_offset = in.zigzag(); break;
      case 11:
        meta.dictionary_page_offset = in.zigzag();
        meta.has_dictionary_page_offset = true;
        break;
      default: in.skip(type);
    }
  }
  return meta;
}

ColumnChunk parse_column_chunk(CompactReader& in) {
  ColumnChunk chunk;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 2: chunk.file_offset = in.zigzag(); break;
      case 3:
        chunk.meta = parse_column_meta_data(in);
        chunk.has_meta_data = true;
        break;
      case 8:
      case 9:
        chunk.encrypted = true;
        in.skip(type);
        break;
      default: in.skip(type);
    }
  }
  return chunk;
}

RowGroup parse_row_group(CompactReader& in) {
  RowGroup group;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 1: {
        const std::uint8_t header = in.byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = in.varint();
        if (elem != ctStruct) {
          in.skip_list_elements(elem, count);
        } else {
          if (count > in.remaining()) throw ValueError("parquet: invalid thrift list size");
          for (std::uint64_t i = 0; i < count; ++i) group.columns.push_back(parse_column_chunk(in));
        }
        break;
      }
      case 2: group.total_byte_size = in.zigzag(); break;
      case 3: group.num_rows = in.zigzag(); break;
      default: in.skip(type);
    }
  }
  return group;
}

FileMetaData parse_file_meta_data(CompactReader& in) {
  FileMetaData meta;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 1: meta.version = in.i32(); break;
      case 2: {
        const std::uint8_t header = in.byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = in.varint();
        if (elem != ctStruct) {
          in.skip_list_elements(elem, count);
        } else {
          if (count > in.remaining()) throw ValueError("parquet: invalid thrift list size");
          for (std::uint64_t i = 0; i < count; ++i) meta.schema.push_back(parse_schema_element(in));
        }
        break;
      }
      case 3: meta.num_rows = in.zigzag(); break;
      case 4: {
        const std::uint8_t header = in.byte();
        std::uint64_t count = header >> 4;
        const std::uint8_t elem = header & 0x0f;
        if (count == 15) count = in.varint();
        if (elem != ctStruct) {
          in.skip_list_elements(elem, count);
        } else {
          if (count > in.remaining()) throw ValueError("parquet: invalid thrift list size");
          for (std::uint64_t i = 0; i < count; ++i) meta.row_groups.push_back(parse_row_group(in));
        }
        break;
      }
      case 8:
        meta.encrypted = true;
        in.skip(type);
        break;
      default: in.skip(type);
    }
  }
  return meta;
}

PageHeader parse_page_header(CompactReader& in) {
  PageHeader header;
  std::int16_t last = 0;
  std::int16_t id = 0;
  std::uint8_t type = 0;
  while (in.field(id, type, last)) {
    switch (id) {
      case 1: header.type = in.i32(); break;
      case 2: header.uncompressed_page_size = in.i32(); break;
      case 3: header.compressed_page_size = in.i32(); break;
      case 5: {  // DataPageHeader
        std::int16_t dlast = 0;
        std::int16_t did = 0;
        std::uint8_t dtype = 0;
        header.has_data_page_header = true;
        while (in.field(did, dtype, dlast)) {
          switch (did) {
            case 1: header.num_values = in.i32(); break;
            case 2: header.encoding = in.i32(); break;
            case 3: header.definition_level_encoding = in.i32(); break;
            case 4: header.repetition_level_encoding = in.i32(); break;
            default: in.skip(dtype);
          }
        }
        break;
      }
      case 7: {  // DictionaryPageHeader
        std::int16_t dlast = 0;
        std::int16_t did = 0;
        std::uint8_t dtype = 0;
        header.has_dictionary_page_header = true;
        while (in.field(did, dtype, dlast)) {
          switch (did) {
            case 1: header.dictionary_num_values = in.i32(); break;
            case 2: header.dictionary_encoding = in.i32(); break;
            default: in.skip(dtype);
          }
        }
        break;
      }
      case 8:
        header.is_data_page_v2 = true;
        in.skip(type);
        break;
      default: in.skip(type);
    }
  }
  return header;
}

// ---------------------------------------------------------------------------
// Snappy raw decompression
// ---------------------------------------------------------------------------

std::string snappy_decompress(const std::uint8_t* data, Size size) {
  Size pos = 0;
  auto varint = [&]() -> std::uint64_t {
    std::uint64_t value = 0;
    int shift = 0;
    while (true) {
      if (pos >= size || shift > 63) throw ValueError("parquet: corrupt snappy stream");
      const std::uint8_t b = data[pos++];
      value |= static_cast<std::uint64_t>(b & 0x7f) << shift;
      shift += 7;
      if ((b & 0x80) == 0) return value;
    }
  };

  const std::uint64_t expected = varint();
  if (expected > (1ull << 40)) throw ValueError("parquet: snappy output too large");
  std::string out;
  out.reserve(static_cast<Size>(expected));

  while (pos < size) {
    const std::uint8_t tag = data[pos++];
    const int kind = tag & 0x03;
    if (kind == 0) {  // literal
      Size len = static_cast<Size>(tag >> 2);
      if (len < 60) {
        ++len;
      } else {
        const int extra = static_cast<int>(len) - 59;  // 1..4 length bytes
        if (pos + static_cast<Size>(extra) > size) throw ValueError("parquet: corrupt snappy literal");
        std::uint64_t l = 0;
        for (int i = 0; i < extra; ++i) l |= static_cast<std::uint64_t>(data[pos++]) << (8 * i);
        if (l >= (1ull << 32)) throw ValueError("parquet: corrupt snappy literal");
        len = static_cast<Size>(l) + 1;
      }
      if (pos + len > size) throw ValueError("parquet: corrupt snappy literal");
      out.append(reinterpret_cast<const char*>(data + pos), len);
      pos += len;
    } else {  // copy
      Size len = 0;
      Size offset = 0;
      if (kind == 1) {
        len = 4 + ((tag >> 2) & 0x07);
        if (pos >= size) throw ValueError("parquet: corrupt snappy copy");
        offset = (static_cast<Size>(tag >> 5) << 8) | data[pos++];
      } else if (kind == 2) {
        len = static_cast<Size>(tag >> 2) + 1;
        if (pos + 2 > size) throw ValueError("parquet: corrupt snappy copy");
        offset = static_cast<Size>(data[pos]) | (static_cast<Size>(data[pos + 1]) << 8);
        pos += 2;
      } else {
        len = static_cast<Size>(tag >> 2) + 1;
        if (pos + 4 > size) throw ValueError("parquet: corrupt snappy copy");
        offset = static_cast<Size>(load_u32(data + pos));
        pos += 4;
      }
      if (offset == 0 || offset > out.size()) throw ValueError("parquet: corrupt snappy copy offset");
      for (Size i = 0; i < len; ++i) out.push_back(out[out.size() - offset]);
    }
  }
  if (out.size() != expected) throw ValueError("parquet: snappy size mismatch");
  return out;
}

std::string decompress_page(int codec, const std::uint8_t* data, Size size,
                            std::int32_t uncompressed_size) {
  if (uncompressed_size < 0) throw ValueError("parquet: negative page size");
  if (codec == kUncompressed) return std::string(reinterpret_cast<const char*>(data), size);
  if (codec == kSnappy) {
    std::string out = snappy_decompress(data, size);
    if (out.size() != static_cast<Size>(uncompressed_size))
      throw ValueError("parquet: snappy page size mismatch");
    return out;
  }
  throw NotSupportedError("parquet: unsupported compression codec " + std::to_string(codec));
}

// ---------------------------------------------------------------------------
// RLE / bit-packed hybrid decoding
// ---------------------------------------------------------------------------

int bit_width_for(int max_level) {
  int width = 0;
  while ((1u << width) <= static_cast<unsigned>(max_level)) ++width;
  return width;
}

/// Decodes the parquet RLE/bit-packed hybrid encoding (used for definition
/// levels and dictionary indices), LSB-first bit packing.
std::vector<std::uint32_t> decode_hybrid(const std::uint8_t* data, Size size, int width,
                                        Size count) {
  std::vector<std::uint32_t> out;
  // Cap the reservation: RLE runs can describe more values than the input
  // bytes could ever hold, and a corrupt header must not trigger a huge
  // allocation up front.
  out.reserve(std::min<Size>(count, size * 8 + 8));
  if (width == 0) {
    out.assign(count, 0);
    return out;
  }
  const int width_bytes = (width + 7) / 8;
  Size pos = 0;
  auto read_varint = [&]() -> std::uint64_t {
    std::uint64_t value = 0;
    int shift = 0;
    while (true) {
      if (pos >= size || shift > 63) throw ValueError("parquet: corrupt RLE data");
      const std::uint8_t b = data[pos++];
      value |= static_cast<std::uint64_t>(b & 0x7f) << shift;
      shift += 7;
      if ((b & 0x80) == 0) return value;
    }
  };

  while (out.size() < count) {
    const std::uint64_t header = read_varint();
    if (header & 1) {  // RLE run
      const std::uint64_t run = header >> 1;
      if (pos + static_cast<Size>(width_bytes) > size)
        throw ValueError("parquet: corrupt RLE run");
      std::uint32_t value = 0;
      for (int i = 0; i < width_bytes; ++i) value |= static_cast<std::uint32_t>(data[pos++]) << (8 * i);
      const std::uint32_t mask = width >= 32 ? 0xffffffffu : ((1u << width) - 1u);
      value &= mask;
      for (std::uint64_t i = 0; i < run && out.size() < count; ++i) out.push_back(value);
    } else {  // bit-packed run: groups of 8 values
      const std::uint64_t groups = header >> 1;
      if (groups == 0) throw ValueError("parquet: corrupt bit-packed run");
      const std::uint64_t total = groups * 8;
      const std::uint64_t bytes = groups * static_cast<std::uint64_t>(width);
      if (bytes > size - pos) throw ValueError("parquet: truncated bit-packed run");
      std::uint64_t bit = 0;
      for (std::uint64_t i = 0; i < total && out.size() < count; ++i) {
        std::uint32_t value = 0;
        for (int b = 0; b < width; ++b) {
          const Size byte_index = pos + static_cast<Size>((bit + static_cast<std::uint64_t>(b)) >> 3);
          const int bit_index = static_cast<int>((bit + static_cast<std::uint64_t>(b)) & 7);
          value |= static_cast<std::uint32_t>((data[byte_index] >> bit_index) & 1u) << b;
        }
        bit += static_cast<std::uint64_t>(width);
        out.push_back(value);
      }
      pos += static_cast<Size>(bytes);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Value rendering
// ---------------------------------------------------------------------------

std::string format_float(float value) {
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec != std::errc()) throw ValueError("parquet: cannot format float");
  return std::string(buffer, result.ptr);
}

std::string format_double(double value) {
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec != std::errc()) throw ValueError("parquet: cannot format double");
  return std::string(buffer, result.ptr);
}

/// Days since the Unix epoch (1970-01-01) to an ISO yyyy-mm-dd date.
std::string format_date(std::int32_t days) {
  std::int64_t z = static_cast<std::int64_t>(days) + 719468;
  const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const std::uint64_t doe = static_cast<std::uint64_t>(z - era * 146097);
  const std::uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  std::int64_t year = static_cast<std::int64_t>(yoe) + era * 400;
  const std::uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const std::uint64_t mp = (5 * doy + 2) / 153;
  const std::uint64_t day = doy - (153 * mp + 2) / 5 + 1;
  const std::uint64_t month = mp < 10 ? mp + 3 : mp - 9;
  year += (month <= 2);

  std::string out;
  const std::string y = std::to_string(year);
  for (Size i = y.size(); i < 4; ++i) out.push_back('0');
  out += y;
  out.push_back('-');
  out.push_back(static_cast<char>('0' + (month / 10)));
  out.push_back(static_cast<char>('0' + (month % 10)));
  out.push_back('-');
  out.push_back(static_cast<char>('0' + (day / 10)));
  out.push_back(static_cast<char>('0' + (day % 10)));
  return out;
}

// ---------------------------------------------------------------------------
// Column reading
// ---------------------------------------------------------------------------

struct ColumnSchema {
  SchemaElement element;
  int max_definition_level = 0;
  bool is_date = false;
};

std::vector<std::string> decode_plain(const std::uint8_t* data, Size size, Size count,
                                     const ColumnSchema& column) {
  const int type = column.element.type;
  std::vector<std::string> out;
  // Bound the reservation by the page size so corrupt counts cannot request
  // absurd amounts of memory before the data is validated.
  out.reserve(std::min<Size>(count, size + 1));
  Size pos = 0;

  auto require = [&](Size bytes) {
    if (bytes > size - pos) throw ValueError("parquet: truncated PLAIN values");
  };

  switch (type) {
    case kBoolean:
      require((count + 7) / 8);
      for (Size i = 0; i < count; ++i) {
        const bool value = ((data[i / 8] >> (i % 8)) & 1u) != 0;
        out.push_back(value ? "true" : "false");
      }
      return out;
    case kInt32:
      require(count * 4);
      for (Size i = 0; i < count; ++i) {
        const std::int32_t value = static_cast<std::int32_t>(load_u32(data + pos));
        pos += 4;
        out.push_back(column.is_date ? format_date(value) : std::to_string(value));
      }
      return out;
    case kInt64:
      require(count * 8);
      for (Size i = 0; i < count; ++i) {
        const std::int64_t value = static_cast<std::int64_t>(load_u64(data + pos));
        pos += 8;
        out.push_back(std::to_string(value));
      }
      return out;
    case kInt96:
      throw NotSupportedError("parquet: INT96 columns are not supported");
    case kFloat:
      require(count * 4);
      for (Size i = 0; i < count; ++i) {
        std::uint32_t bits = load_u32(data + pos);
        pos += 4;
        float value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        out.push_back(format_float(value));
      }
      return out;
    case kDouble:
      require(count * 8);
      for (Size i = 0; i < count; ++i) {
        const std::uint64_t bits = load_u64(data + pos);
        pos += 8;
        double value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        out.push_back(format_double(value));
      }
      return out;
    case kByteArray:
      for (Size i = 0; i < count; ++i) {
        require(4);
        const std::uint32_t len = load_u32(data + pos);
        pos += 4;
        require(len);
        out.emplace_back(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
      }
      return out;
    case kFixedLenByteArray: {
      if (column.element.type_length <= 0)
        throw ValueError("parquet: FIXED_LEN_BYTE_ARRAY without type_length");
      const Size len = static_cast<Size>(column.element.type_length);
      require(count * len);
      for (Size i = 0; i < count; ++i) {
        out.emplace_back(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
      }
      return out;
    }
    default:
      throw ValueError("parquet: unknown physical type " + std::to_string(type));
  }
}

std::vector<std::string> decode_values(const std::uint8_t* data, Size size, Size count,
                                      const ColumnSchema& column, int encoding,
                                      const std::vector<std::string>& dictionary,
                                      bool has_dictionary) {
  if (encoding == kPlain) return decode_plain(data, size, count, column);
  if (encoding == kPlainDictionary || encoding == kRleDictionary) {
    if (!has_dictionary) throw ValueError("parquet: dictionary-encoded page without dictionary");
    if (count == 0) return {};
    if (size == 0) throw ValueError("parquet: truncated dictionary indices");
    const int width = data[0];
    if (width > 32) throw ValueError("parquet: invalid dictionary index bit width");
    const std::vector<std::uint32_t> indices = decode_hybrid(data + 1, size - 1, width, count);
    std::vector<std::string> out;
    out.reserve(count);
    for (const std::uint32_t index : indices) {
      if (index >= dictionary.size()) throw ValueError("parquet: dictionary index out of range");
      out.push_back(dictionary[index]);
    }
    return out;
  }
  throw NotSupportedError("parquet: unsupported encoding " + std::to_string(encoding));
}

void decode_data_page(const std::string& page, const PageHeader& header,
                      const ColumnSchema& column, const std::vector<std::string>& dictionary,
                      bool has_dictionary, std::vector<std::string>& out) {
  const std::uint8_t* data = as_bytes(page);
  const Size size = page.size();
  Size pos = 0;
  if (header.num_values < 0) throw ValueError("parquet: negative value count");
  const Size num_values = static_cast<Size>(header.num_values);

  // Flat columns only: max repetition level is 0, so no repetition levels.
  std::vector<std::uint32_t> definitions;
  if (column.max_definition_level > 0) {
    if (header.definition_level_encoding == kRle) {
      if (size - pos < 4) throw ValueError("parquet: truncated definition levels");
      const std::uint32_t len = load_u32(data + pos);
      pos += 4;
      if (len > size - pos) throw ValueError("parquet: truncated definition levels");
      definitions = decode_hybrid(data + pos, len, bit_width_for(column.max_definition_level),
                                  num_values);
      pos += len;
    } else if (header.definition_level_encoding == kBitPacked) {
      throw NotSupportedError("parquet: BIT_PACKED definition levels are not supported");
    } else {
      throw ValueError("parquet: unknown definition level encoding");
    }
  }

  Size present = num_values;
  if (column.max_definition_level > 0) {
    present = 0;
    for (const std::uint32_t level : definitions)
      if (static_cast<int>(level) == column.max_definition_level) ++present;
  }

  const std::vector<std::string> values =
      decode_values(data + pos, size - pos, present, column, header.encoding, dictionary,
                    has_dictionary);
  if (values.size() != present) throw ValueError("parquet: value count mismatch");

  Size next = 0;
  for (Size i = 0; i < num_values; ++i) {
    const bool is_present =
        column.max_definition_level == 0 ||
        static_cast<int>(definitions[i]) == column.max_definition_level;
    out.push_back(is_present ? values[next++] : std::string());
  }
}

void read_column_chunk(const std::string& file, const ColumnChunk& chunk,
                       const ColumnSchema& column, std::vector<std::string>& out) {
  if (chunk.encrypted) throw NotSupportedError("parquet: encrypted columns are not supported");
  if (!chunk.has_meta_data) throw NotSupportedError("parquet: encrypted column metadata is not supported");
  const ColumnMetaData& meta = chunk.meta;
  if (meta.codec != kUncompressed && meta.codec != kSnappy)
    throw NotSupportedError("parquet: unsupported compression codec " + std::to_string(meta.codec));
  if (meta.type != column.element.type) throw ValueError("parquet: column type mismatch");
  if (meta.path.size() != 1) throw NotSupportedError("parquet: nested columns are not supported");
  if (meta.num_values < 0) throw ValueError("parquet: negative value count");

  std::int64_t offset = meta.data_page_offset;
  if (meta.has_dictionary_page_offset && meta.dictionary_page_offset >= 0 &&
      meta.dictionary_page_offset < offset)
    offset = meta.dictionary_page_offset;
  if (offset < 4 || offset >= static_cast<std::int64_t>(file.size()))
    throw ValueError("parquet: column chunk offset out of range");

  std::vector<std::string> dictionary;
  bool has_dictionary = false;
  std::int64_t values_seen = 0;
  const std::uint8_t* bytes = as_bytes(file);

  while (values_seen < meta.num_values) {
    if (offset < 4 || offset >= static_cast<std::int64_t>(file.size()))
      throw ValueError("parquet: page offset out of range");
    CompactReader in(bytes + offset, file.size() - static_cast<Size>(offset));
    const PageHeader header = parse_page_header(in);
    const Size header_size = in.position();
    if (header.compressed_page_size < 0 || header.uncompressed_page_size < 0)
      throw ValueError("parquet: negative page size");
    const std::int64_t data_offset = offset + static_cast<std::int64_t>(header_size);
    if (data_offset + header.compressed_page_size > static_cast<std::int64_t>(file.size()))
      throw ValueError("parquet: truncated page");
    const std::string page = decompress_page(
        meta.codec, bytes + data_offset, static_cast<Size>(header.compressed_page_size),
        header.uncompressed_page_size);
    offset = data_offset + header.compressed_page_size;

    switch (header.type) {
      case kDictionaryPage:
        if (!header.has_dictionary_page_header)
          throw ValueError("parquet: dictionary page without header");
        if (header.dictionary_num_values < 0) throw ValueError("parquet: negative dictionary size");
        if (header.dictionary_encoding != kPlain &&
            header.dictionary_encoding != kPlainDictionary)
          throw NotSupportedError("parquet: unsupported dictionary page encoding");
        dictionary = decode_plain(as_bytes(page), page.size(),
                                  static_cast<Size>(header.dictionary_num_values), column);
        has_dictionary = true;
        break;
      case kDataPage: {
        if (!header.has_data_page_header) throw ValueError("parquet: data page without header");
        if (header.num_values < 0) throw ValueError("parquet: negative value count");
        values_seen += header.num_values;
        if (values_seen > meta.num_values) throw ValueError("parquet: too many values in column chunk");
        decode_data_page(page, header, column, dictionary, has_dictionary, out);
        break;
      }
      case kIndexPage:
        break;
      case kDataPageV2:
        throw NotSupportedError("parquet: data page v2 is not supported");
      default:
        throw ValueError("parquet: unknown page type " + std::to_string(header.type));
    }
  }
}

// ---------------------------------------------------------------------------
// File reading
// ---------------------------------------------------------------------------

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("parquet: cannot open '" + path + "' for reading");
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (in.bad()) throw Error("parquet: read failed for '" + path + "'");
  return bytes;
}

bool has_magic(const std::uint8_t* p, const char* magic) {
  return std::memcmp(p, magic, 4) == 0;
}

void validate_flat_schema(const FileMetaData& meta) {
  if (meta.schema.empty()) throw ValueError("parquet: missing schema");
  const SchemaElement& root = meta.schema.front();
  const Size num_columns = meta.schema.size() - 1;
  if (root.has_num_children && root.num_children >= 0 &&
      static_cast<Size>(root.num_children) != num_columns)
    throw NotSupportedError("parquet: nested columns are not supported");
  for (Size i = 1; i < meta.schema.size(); ++i) {
    const SchemaElement& element = meta.schema[i];
    if (element.repetition == kRepeated)
      throw NotSupportedError("parquet: repeated columns are not supported");
    if ((element.has_num_children && element.num_children > 0) || element.type < 0)
      throw NotSupportedError("parquet: nested columns are not supported");
    if (element.type == kInt96)
      throw NotSupportedError("parquet: INT96 columns are not supported");
    if (element.converted_type == convDecimal || element.logical_decimal)
      throw NotSupportedError("parquet: DECIMAL columns are not supported");
  }
}

DataFrame read_parquet_impl(const std::string& path) {
  const std::string file = read_file(path);
  const std::uint8_t* bytes = as_bytes(file);
  const Size size = file.size();
  if (size < 12) throw ValueError("parquet: file too small");

  if (!has_magic(bytes, "PAR1")) {
    if (has_magic(bytes, "PARE"))
      throw NotSupportedError("parquet: encrypted files are not supported");
    throw ValueError("parquet: bad magic (not a parquet file)");
  }
  if (!has_magic(bytes + size - 4, "PAR1")) {
    if (has_magic(bytes + size - 4, "PARE"))
      throw NotSupportedError("parquet: encrypted files are not supported");
    throw ValueError("parquet: bad trailing magic");
  }

  const std::uint32_t metadata_size = load_u32(bytes + size - 8);
  if (metadata_size > size - 12) throw ValueError("parquet: invalid metadata length");
  const Size metadata_start = size - 8 - metadata_size;
  CompactReader reader(bytes + metadata_start, metadata_size);
  const FileMetaData meta = parse_file_meta_data(reader);
  if (meta.encrypted) throw NotSupportedError("parquet: encrypted files are not supported");
  validate_flat_schema(meta);

  const Size num_columns = meta.schema.size() - 1;
  DataFrame out;
  out.column_names.reserve(num_columns);
  out.columns.resize(num_columns);
  std::vector<ColumnSchema> columns(num_columns);
  for (Size j = 0; j < num_columns; ++j) {
    const SchemaElement& element = meta.schema[j + 1];
    columns[j].element = element;
    columns[j].max_definition_level = element.repetition == kOptional ? 1 : 0;
    columns[j].is_date = element.converted_type == convDate || element.logical_date;
    out.column_names.push_back(element.name);
  }

  std::int64_t total_rows = 0;
  for (const RowGroup& group : meta.row_groups) {
    if (group.columns.size() != num_columns)
      throw ValueError("parquet: row group column count mismatch");
    if (group.num_rows < 0) throw ValueError("parquet: negative row count");
    total_rows += group.num_rows;
    for (Size j = 0; j < num_columns; ++j)
      read_column_chunk(file, group.columns[j], columns[j], out.columns[j]);
  }

  if (total_rows != meta.num_rows) throw ValueError("parquet: row count mismatch");
  for (const auto& column : out.columns)
    if (static_cast<std::int64_t>(column.size()) != meta.num_rows)
      throw ValueError("parquet: column length mismatch");
  return out;
}

}  // namespace

DataFrame read_parquet(const std::string& path) { return read_parquet_impl(path); }

}  // namespace eml
