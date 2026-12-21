#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "eml/data/parquet.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

// ---------------------------------------------------------------------------
// Little-endian byte helpers
// ---------------------------------------------------------------------------

std::string le16(std::uint16_t v) {
  std::string out(2, '\0');
  for (int i = 0; i < 2; ++i) out[static_cast<std::size_t>(i)] = static_cast<char>((v >> (8 * i)) & 0xff);
  return out;
}

std::string le32(std::uint32_t v) {
  std::string out(4, '\0');
  for (int i = 0; i < 4; ++i) out[static_cast<std::size_t>(i)] = static_cast<char>((v >> (8 * i)) & 0xff);
  return out;
}

std::string le64(std::uint64_t v) {
  std::string out(8, '\0');
  for (int i = 0; i < 8; ++i) out[static_cast<std::size_t>(i)] = static_cast<char>((v >> (8 * i)) & 0xff);
  return out;
}

std::string i32_bytes(std::int32_t v) { return le32(static_cast<std::uint32_t>(v)); }

std::string f32_bytes(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return le32(bits);
}

std::string f64_bytes(double v) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return le64(bits);
}

std::string byte_string(std::initializer_list<int> values) {
  std::string out;
  out.reserve(values.size());
  for (int v : values) out.push_back(static_cast<char>(static_cast<unsigned char>(v)));
  return out;
}

// ---------------------------------------------------------------------------
// Thrift compact protocol writer (enough to hand-build parquet metadata)
// ---------------------------------------------------------------------------

class ThriftWriter {
 public:
  std::string bytes;

  void byte(std::uint8_t b) { bytes.push_back(static_cast<char>(b)); }
  void raw(const std::string& s) { bytes += s; }

  void varint(std::uint64_t v) {
    while (v >= 0x80) {
      byte(static_cast<std::uint8_t>((v & 0x7f) | 0x80));
      v >>= 7;
    }
    byte(static_cast<std::uint8_t>(v));
  }

  void zigzag(std::int64_t v) {
    varint((static_cast<std::uint64_t>(v) << 1) ^ static_cast<std::uint64_t>(v >> 63));
  }

  void binary(const std::string& s) {
    varint(s.size());
    raw(s);
  }

  void list_header(std::uint64_t count, std::uint8_t elem) {
    if (count < 15) {
      byte(static_cast<std::uint8_t>((count << 4) | elem));
    } else {
      byte(static_cast<std::uint8_t>(0xf0 | elem));
      varint(count);
    }
  }
};

class StructWriter {
 public:
  explicit StructWriter(ThriftWriter& w) : w_(w) {}

  void header(int id, std::uint8_t type) {
    const int delta = id - last_;
    if (delta > 0 && delta <= 15) {
      w_.byte(static_cast<std::uint8_t>((delta << 4) | type));
    } else {
      w_.byte(type);
      w_.zigzag(id);
    }
    last_ = id;
  }

  void i32(int id, std::int32_t v) {
    header(id, 5);
    w_.zigzag(v);
  }

  void i64(int id, std::int64_t v) {
    header(id, 6);
    w_.zigzag(v);
  }

  void boolean(int id, bool v) { header(id, v ? 1 : 2); }

  void str(int id, const std::string& s) {
    header(id, 8);
    w_.binary(s);
  }

  void list(int id, std::uint64_t count, std::uint8_t elem) {
    header(id, 9);
    w_.list_header(count, elem);
  }

  void structure(int id, const std::string& nested) {
    header(id, 12);
    w_.raw(nested);
  }

  void stop() { w_.byte(0); }

 private:
  ThriftWriter& w_;
  int last_ = 0;
};

// ---------------------------------------------------------------------------
// Parquet metadata builders
// ---------------------------------------------------------------------------

std::string schema_root(int num_children) {
  ThriftWriter w;
  StructWriter s(w);
  s.str(4, "schema");
  s.i32(5, num_children);
  s.stop();
  return w.bytes;
}

std::string schema_leaf(const std::string& name, int type, int repetition, int converted_type = -1,
                        int type_length = 0) {
  ThriftWriter w;
  StructWriter s(w);
  s.i32(1, type);
  if (type_length > 0) s.i32(2, type_length);
  s.i32(3, repetition);
  s.str(4, name);
  if (converted_type >= 0) s.i32(6, converted_type);
  s.stop();
  return w.bytes;
}

std::string column_meta(int type, const std::vector<std::string>& path, int codec,
                        std::int64_t num_values, std::int64_t total_uncompressed,
                        std::int64_t total_compressed, std::int64_t data_page_offset,
                        std::int64_t dictionary_page_offset, const std::vector<int>& encodings,
                        bool quirky = false) {
  ThriftWriter w;
  StructWriter s(w);
  if (quirky) {
    // A high field id first, so the following field id needs the "delta == 0"
    // absolute encoding path.
    s.list(13, 0, 12);  // empty encoding_stats
  }
  s.i32(1, type);
  s.list(2, encodings.size(), 5);
  for (int e : encodings) w.zigzag(e);
  s.list(3, path.size(), 8);
  for (const auto& p : path) w.binary(p);
  s.i32(4, codec);
  s.i64(5, num_values);
  s.i64(6, total_uncompressed);
  s.i64(7, total_compressed);
  s.i64(9, data_page_offset);
  if (dictionary_page_offset >= 0) s.i64(11, dictionary_page_offset);
  s.stop();
  return w.bytes;
}

std::string column_chunk(std::int64_t file_offset, const std::string& meta) {
  ThriftWriter w;
  StructWriter s(w);
  s.i64(2, file_offset);
  s.structure(3, meta);
  s.stop();
  return w.bytes;
}

std::string row_group(const std::vector<std::string>& chunks, std::int64_t total_byte_size,
                      std::int64_t num_rows) {
  ThriftWriter w;
  StructWriter s(w);
  s.list(1, chunks.size(), 12);
  for (const auto& c : chunks) w.raw(c);
  s.i64(2, total_byte_size);
  s.i64(3, num_rows);
  s.stop();
  return w.bytes;
}

std::string file_metadata(const std::vector<std::string>& schema, std::int64_t num_rows,
                          const std::vector<std::string>& groups) {
  ThriftWriter w;
  StructWriter s(w);
  s.i32(1, 1);  // version
  s.list(2, schema.size(), 12);
  for (const auto& e : schema) w.raw(e);
  s.i64(3, num_rows);
  s.list(4, groups.size(), 12);
  for (const auto& g : groups) w.raw(g);
  s.stop();
  return w.bytes;
}

std::string data_page_header(int num_values, int encoding, int def_encoding = 3,
                             int rep_encoding = 3) {
  ThriftWriter w;
  StructWriter s(w);
  s.i32(1, num_values);
  s.i32(2, encoding);
  s.i32(3, def_encoding);
  s.i32(4, rep_encoding);
  s.stop();
  return w.bytes;
}

std::string dictionary_page_header(int num_values, int encoding = 0) {
  ThriftWriter w;
  StructWriter s(w);
  s.i32(1, num_values);
  s.i32(2, encoding);
  s.stop();
  return w.bytes;
}

std::string page_header(int type, int uncompressed, int compressed,
                        const std::string& data_header = {},
                        const std::string& dictionary_header = {}) {
  ThriftWriter w;
  StructWriter s(w);
  s.i32(1, type);
  s.i32(2, uncompressed);
  s.i32(3, compressed);
  if (!data_header.empty()) s.structure(5, data_header);
  if (!dictionary_header.empty()) s.structure(7, dictionary_header);
  s.stop();
  return w.bytes;
}

std::string make_page(int type, const std::string& payload, int uncompressed_size,
                      const std::string& data_header = {},
                      const std::string& dictionary_header = {}) {
  return page_header(type, uncompressed_size, static_cast<int>(payload.size()), data_header,
                     dictionary_header) +
         payload;
}

// ---------------------------------------------------------------------------
// File assembly
// ---------------------------------------------------------------------------

struct ColumnChunkSpec {
  std::string name;
  int type = 1;                // INT32
  int repetition = 0;          // REQUIRED
  int converted_type = -1;
  int type_length = 0;
  int codec = 0;               // UNCOMPRESSED
  std::int64_t num_values = 0;
  std::vector<std::string> pages;
  std::int64_t dictionary_page_index = -1;
  std::int64_t data_page_index = 0;
  std::vector<int> encodings = {0};
  bool quirky_thrift = false;
};

struct RowGroupSpec {
  std::vector<ColumnChunkSpec> columns;
  std::int64_t num_rows = 0;
};

std::string assemble(const std::string& body, const std::string& footer) {
  std::string file = "PAR1";
  file += body;
  file += footer;
  file += le32(static_cast<std::uint32_t>(footer.size()));
  file += "PAR1";
  return file;
}

std::string build_parquet_file(const std::vector<RowGroupSpec>& groups) {
  if (groups.empty()) throw std::runtime_error("fixture needs at least one row group");
  std::string body;
  std::vector<std::string> row_groups;
  std::int64_t total_rows = 0;

  for (const auto& group : groups) {
    std::vector<std::string> chunks;
    std::int64_t group_bytes = 0;
    for (const auto& col : group.columns) {
      const std::int64_t start = 4 + static_cast<std::int64_t>(body.size());
      std::int64_t offset = start;
      std::int64_t dictionary_offset = -1;
      std::int64_t data_offset = -1;
      for (std::size_t p = 0; p < col.pages.size(); ++p) {
        if (static_cast<std::int64_t>(p) == col.dictionary_page_index) dictionary_offset = offset;
        if (static_cast<std::int64_t>(p) == col.data_page_index) data_offset = offset;
        body += col.pages[p];
        offset += static_cast<std::int64_t>(col.pages[p].size());
      }
      if (data_offset < 0) data_offset = start;
      const std::int64_t total = offset - start;
      group_bytes += total;
      chunks.push_back(column_chunk(
          start, column_meta(col.type, {col.name}, col.codec, col.num_values, total, total,
                             data_offset, dictionary_offset, col.encodings, col.quirky_thrift)));
    }
    row_groups.push_back(row_group(chunks, group_bytes, group.num_rows));
    total_rows += group.num_rows;
  }

  std::vector<std::string> schema;
  schema.push_back(schema_root(static_cast<int>(groups.front().columns.size())));
  for (const auto& col : groups.front().columns)
    schema.push_back(schema_leaf(col.name, col.type, col.repetition, col.converted_type,
                                col.type_length));

  return assemble(body, file_metadata(schema, total_rows, row_groups));
}

void write_file(const std::string& path, const std::string& content) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

constexpr const char* kDir = "/tmp/opencode/";

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

std::string required_int32_file(const std::vector<std::int32_t>& values,
                                const std::string& name = "x") {
  std::string payload;
  for (std::int32_t v : values) payload += i32_bytes(v);
  RowGroupSpec group;
  group.num_rows = static_cast<std::int64_t>(values.size());
  ColumnChunkSpec col;
  col.name = name;
  col.type = 1;
  col.num_values = group.num_rows;
  col.pages = {make_page(0, payload, static_cast<int>(payload.size()),
                         data_page_header(static_cast<int>(values.size()), 0))};
  group.columns = {col};
  return build_parquet_file({group});
}

}  // namespace

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

EML_TEST(parquet_minimal_int32) {
  const std::string path = std::string(kDir) + "eml_parquet_int32.parquet";
  write_file(path, required_int32_file({1, 2, 3}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.n_cols() == 1);
  EML_CHECK(df.n_rows() == 3);
  EML_CHECK(df.column_names[0] == "x");
  EML_CHECK(df.column(0)[0] == "1");
  EML_CHECK(df.column(0)[1] == "2");
  EML_CHECK(df.column(0)[2] == "3");
}

EML_TEST(parquet_empty_table) {
  const std::string path = std::string(kDir) + "eml_parquet_empty.parquet";
  RowGroupSpec group;
  group.num_rows = 0;
  ColumnChunkSpec col;
  col.name = "empty";
  col.type = 1;
  col.num_values = 0;
  group.columns = {col};
  write_file(path, build_parquet_file({group}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.n_cols() == 1);
  EML_CHECK(df.n_rows() == 0);
  EML_CHECK(df.column_names[0] == "empty");
}

EML_TEST(parquet_optional_double_dictionary) {
  // Dictionary values 1.5, 2.5, 3.5.
  const std::string dictionary = f64_bytes(1.5) + f64_bytes(2.5) + f64_bytes(3.5);

  // Rows: 1.5, null, 2.5, 1.5, 3.5, null.
  // Definition levels (1,0,1,1,1,0) as RLE runs: 1x1, 1x0, 3x1, 1x0.
  const std::string levels = byte_string({0x03, 0x01, 0x03, 0x00, 0x07, 0x01, 0x03, 0x00});
  // Dictionary indices (0,1,0,2) bit-packed with width 2:
  // width=2, header=(1 group)<<1, then one group of 8 values (2 bytes):
  // 0 | 1<<2 | 0<<4 | 2<<6 = 0x84 and 0x00 for the padding values.
  const std::string indices = byte_string({0x02, 0x02, 0x84, 0x00});
  const std::string payload = le32(static_cast<std::uint32_t>(levels.size())) + levels + indices;

  ColumnChunkSpec col;
  col.name = "y";
  col.type = 5;        // DOUBLE
  col.repetition = 1;  // OPTIONAL
  col.num_values = 6;
  col.encodings = {0, 8};
  col.dictionary_page_index = 0;
  col.data_page_index = 1;
  col.pages = {
      make_page(2, dictionary, static_cast<int>(dictionary.size()), {},
                dictionary_page_header(3)),
      make_page(0, payload, static_cast<int>(payload.size()), data_page_header(6, 8)),
  };
  RowGroupSpec group;
  group.num_rows = 6;
  group.columns = {col};

  const std::string path = std::string(kDir) + "eml_parquet_double_dict.parquet";
  write_file(path, build_parquet_file({group}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.column_names[0] == "y");
  EML_CHECK(df.column(0).size() == 6);
  EML_CHECK(df.column(0)[0] == "1.5");
  EML_CHECK(df.column(0)[1] == "");
  EML_CHECK(df.column(0)[2] == "2.5");
  EML_CHECK(df.column(0)[3] == "1.5");
  EML_CHECK(df.column(0)[4] == "3.5");
  EML_CHECK(df.column(0)[5] == "");
}

EML_TEST(parquet_snappy_pages) {
  // Page 1: PLAIN BYTE_ARRAY "hello", compressed as one literal run.
  const std::string plain1 = le32(5) + "hello";
  std::string snappy1;
  snappy1 += byte_string({0x09});  // uncompressed length 9
  snappy1 += byte_string({0x20});  // literal tag, length 9
  snappy1 += plain1;

  // Page 2: PLAIN BYTE_ARRAY "abcabcabc" (length prefix + text), compressed
  // with a literal run followed by an overlapping copy.
  const std::string plain2 = le32(9) + "abcabcabc";
  std::string snappy2;
  snappy2 += byte_string({0x0d});  // uncompressed length 13
  snappy2 += byte_string({0x18});  // literal tag, length 7
  snappy2 += plain2.substr(0, 7);  // length prefix + "abc"
  snappy2 += byte_string({0x16, 0x03, 0x00});  // copy: length 6, offset 3

  ColumnChunkSpec col;
  col.name = "s";
  col.type = 6;     // BYTE_ARRAY
  col.codec = 1;    // SNAPPY
  col.num_values = 2;
  col.pages = {
      make_page(0, snappy1, static_cast<int>(plain1.size()), data_page_header(1, 0)),
      make_page(0, snappy2, static_cast<int>(plain2.size()), data_page_header(1, 0)),
  };
  RowGroupSpec group;
  group.num_rows = 2;
  group.columns = {col};

  const std::string path = std::string(kDir) + "eml_parquet_snappy.parquet";
  write_file(path, build_parquet_file({group}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.column(0)[0] == "hello");
  EML_CHECK(df.column(0)[1] == "abcabcabc");
}

EML_TEST(parquet_mixed_types_multiple_row_groups) {
  // Two row groups with INT32, DATE, DOUBLE, BOOLEAN, BYTE_ARRAY, FLOAT and
  // FIXED_LEN_BYTE_ARRAY columns.
  auto make_group = [](std::int32_t i0, std::int32_t i1, std::int32_t date0, std::int32_t date1,
                       double d0, double d1, std::uint8_t bool_bits, const std::string& s0,
                       const std::string& s1, float f0, float f1, const std::string& fixed) {
    RowGroupSpec group;
    group.num_rows = 2;

    ColumnChunkSpec i;
    i.name = "i";
    i.type = 1;
    i.num_values = 2;
    i.pages = {make_page(0, i32_bytes(i0) + i32_bytes(i1), 8, data_page_header(2, 0))};

    ColumnChunkSpec date;
    date.name = "date";
    date.type = 1;
    date.converted_type = 6;  // DATE
    date.num_values = 2;
    date.pages = {make_page(0, i32_bytes(date0) + i32_bytes(date1), 8, data_page_header(2, 0))};

    ColumnChunkSpec d;
    d.name = "d";
    d.type = 5;
    d.num_values = 2;
    d.pages = {make_page(0, f64_bytes(d0) + f64_bytes(d1), 16, data_page_header(2, 0))};

    ColumnChunkSpec b;
    b.name = "b";
    b.type = 0;  // BOOLEAN
    b.num_values = 2;
    b.pages = {make_page(0, std::string(1, static_cast<char>(bool_bits)), 1,
                         data_page_header(2, 0))};

    ColumnChunkSpec s;
    s.name = "s";
    s.type = 6;  // BYTE_ARRAY
    s.num_values = 2;
    s.pages = {make_page(0,
                         le32(static_cast<std::uint32_t>(s0.size())) + s0 +
                             le32(static_cast<std::uint32_t>(s1.size())) + s1,
                         0, data_page_header(2, 0))};

    ColumnChunkSpec f;
    f.name = "f";
    f.type = 4;  // FLOAT
    f.num_values = 2;
    f.pages = {make_page(0, f32_bytes(f0) + f32_bytes(f1), 8, data_page_header(2, 0))};

    ColumnChunkSpec fx;
    fx.name = "fx";
    fx.type = 7;  // FIXED_LEN_BYTE_ARRAY
    fx.type_length = 2;
    fx.num_values = 2;
    fx.pages = {make_page(0, fixed, 4, data_page_header(2, 0))};

    group.columns = {i, date, d, b, s, f, fx};
    return group;
  };

  // Boolean PLAIN values are bit-packed LSB first: true,false -> 0b01.
  const RowGroupSpec g1 =
      make_group(1, 2, 0, 31, 0.5, 1.25, 0x01, "one", "two", 1.5f, -2.0f, "abcd");
  // false,true -> 0b10.
  const RowGroupSpec g2 =
      make_group(3, 4, 18628, 18659, 2.0, -3.5, 0x02, "three", "", 0.25f, 100.0f, "efgh");

  const std::string path = std::string(kDir) + "eml_parquet_mixed.parquet";
  write_file(path, build_parquet_file({g1, g2}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.n_rows() == 4);
  EML_CHECK(df.n_cols() == 7);
  EML_CHECK(df.column_names[0] == "i");
  EML_CHECK(df.column_names[1] == "date");
  EML_CHECK(df.column_names[6] == "fx");

  const std::vector<std::string> expected_i = {"1", "2", "3", "4"};
  const std::vector<std::string> expected_date = {"1970-01-01", "1970-02-01", "2021-01-01",
                                                 "2021-02-01"};
  const std::vector<std::string> expected_d = {"0.5", "1.25", "2", "-3.5"};
  const std::vector<std::string> expected_b = {"true", "false", "false", "true"};
  const std::vector<std::string> expected_s = {"one", "two", "three", ""};
  const std::vector<std::string> expected_f = {"1.5", "-2", "0.25", "100"};
  const std::vector<std::string> expected_fx = {"ab", "cd", "ef", "gh"};

  for (std::size_t r = 0; r < 4; ++r) {
    EML_CHECK(df.column(0)[r] == expected_i[r]);
    EML_CHECK(df.column(1)[r] == expected_date[r]);
    EML_CHECK(df.column(2)[r] == expected_d[r]);
    EML_CHECK(df.column(3)[r] == expected_b[r]);
    EML_CHECK(df.column(4)[r] == expected_s[r]);
    EML_CHECK(df.column(5)[r] == expected_f[r]);
    EML_CHECK(df.column(6)[r] == expected_fx[r]);
  }
}

EML_TEST(parquet_thrift_compact_edge_cases) {
  // Long column name (multi-byte length varint), 16 encodings (extended list
  // header) and out-of-order fields (absolute field id encoding).
  const std::string name(200, 'x');
  ColumnChunkSpec col;
  col.name = name;
  col.type = 1;
  col.num_values = 2;
  col.encodings = std::vector<int>(16, 0);
  col.quirky_thrift = true;
  col.pages = {make_page(0, i32_bytes(7) + i32_bytes(8), 8, data_page_header(2, 0))};
  RowGroupSpec group;
  group.num_rows = 2;
  group.columns = {col};

  const std::string path = std::string(kDir) + "eml_parquet_thrift.parquet";
  write_file(path, build_parquet_file({group}));

  const DataFrame df = read_parquet(path);
  EML_CHECK(df.column_names[0] == name);
  EML_CHECK(df.column(0)[0] == "7");
  EML_CHECK(df.column(0)[1] == "8");
}

EML_TEST(parquet_corrupt_files) {
  const std::string bad_magic = std::string(kDir) + "eml_pq_bad_magic.parquet";
  write_file(bad_magic, "this is not a parquet file at all");
  EML_CHECK_THROWS(read_parquet(bad_magic), ValueError);

  const std::string short_file = std::string(kDir) + "eml_pq_short.parquet";
  write_file(short_file, "PAR1");
  EML_CHECK_THROWS(read_parquet(short_file), ValueError);

  const std::string bad_length = std::string(kDir) + "eml_pq_bad_len.parquet";
  write_file(bad_length, "PAR1" + std::string(8, '\0') + le32(9999) + "PAR1");
  EML_CHECK_THROWS(read_parquet(bad_length), ValueError);

  // Truncated page: the column chunk points past the end of the file.
  std::string bytes = required_int32_file({1, 2, 3});
  const std::string truncated = std::string(kDir) + "eml_pq_truncated.parquet";
  write_file(truncated, bytes.substr(0, 6));
  EML_CHECK_THROWS(read_parquet(truncated), ValueError);
}

EML_TEST(parquet_unsupported_features) {
  // Nested schema: root -> group "g" -> leaf "x".
  {
    std::vector<std::string> schema;
    schema.push_back(schema_root(1));
    ThriftWriter w;
    StructWriter s(w);
    s.i32(3, 0);
    s.str(4, "g");
    s.i32(5, 1);
    s.stop();
    schema.push_back(w.bytes);
    schema.push_back(schema_leaf("x", 1, 0));

    const std::string path = std::string(kDir) + "eml_pq_nested.parquet";
    write_file(path, assemble({}, file_metadata(schema, 0, {})));
    EML_CHECK_THROWS(read_parquet(path), NotSupportedError);
  }

  // Repeated column.
  {
    RowGroupSpec group;
    ColumnChunkSpec col;
    col.name = "r";
    col.type = 1;
    col.repetition = 2;  // REPEATED
    group.columns = {col};
    const std::string path = std::string(kDir) + "eml_pq_repeated.parquet";
    write_file(path, build_parquet_file({group}));
    EML_CHECK_THROWS(read_parquet(path), NotSupportedError);
  }

  // GZIP compression.
  {
    RowGroupSpec group;
    group.num_rows = 1;
    ColumnChunkSpec col;
    col.name = "z";
    col.type = 1;
    col.codec = 2;  // GZIP
    col.num_values = 1;
    col.pages = {make_page(0, i32_bytes(1), 4, data_page_header(1, 0))};
    group.columns = {col};
    const std::string path = std::string(kDir) + "eml_pq_gzip.parquet";
    write_file(path, build_parquet_file({group}));
    EML_CHECK_THROWS(read_parquet(path), NotSupportedError);
  }

  // DECIMAL converted type.
  {
    RowGroupSpec group;
    ColumnChunkSpec col;
    col.name = "dec";
    col.type = 1;
    col.converted_type = 5;  // DECIMAL
    group.columns = {col};
    const std::string path = std::string(kDir) + "eml_pq_decimal.parquet";
    write_file(path, build_parquet_file({group}));
    EML_CHECK_THROWS(read_parquet(path), NotSupportedError);
  }

  // Encrypted footer magic.
  {
    std::string bytes = required_int32_file({1});
    bytes.replace(bytes.size() - 4, 4, "PARE");
    const std::string path = std::string(kDir) + "eml_pq_encrypted.parquet";
    write_file(path, bytes);
    EML_CHECK_THROWS(read_parquet(path), NotSupportedError);
  }
}
