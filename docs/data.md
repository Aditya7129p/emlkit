# Data handling

Easy Mlearning keeps tabular data as text until it is explicitly encoded:

```
CSV / TSV / Parquet  ->  DataFrame (strings)  ->  DataEncoder  ->  Dataset (Mat + labels)
```

This page covers `DataFrame`, CSV and Parquet reading, the `DataEncoder`, the
binary dataset format, train/test and cross-validation splits, missing values and
categorical encoding.

## DataFrame

`eml::DataFrame` (`include/eml/data/dataset.hpp`) is a column-major string table:

```cpp
struct DataFrame {
  std::vector<std::string> column_names;
  std::vector<std::vector<std::string>> columns;

  Index n_rows() const;
  Index n_cols() const;
  Index index_of(const std::string& name) const;  // throws ValueError if absent
  bool has_column(const std::string& name) const;
  const std::vector<std::string>& column(Index j) const;
};
```

Every column must have the same length; readers enforce this.

## CSV

```cpp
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
```

```cpp
eml::DataFrame df = eml::read_csv("iris.csv");
std::cout << df.n_rows() << " rows, " << df.n_cols() << " columns\n";
std::cout << df.column_names[0] << ": " << df.column(0)[0] << "\n";
eml::write_csv("copy.csv", df);

eml::Mat X(2, 2, 1.5);
std::vector<std::string> feature_names{"a", "b"};
eml::write_matrix_csv("features.csv", X, feature_names);  // Mat + header names
```

Behaviour:

- Blank lines and lines starting with the comment prefix are skipped.
- Quoted fields and `""` escaped quotes are supported.
- A trailing `\r` (CRLF files) is stripped.
- Rows with a different field count than the header throw `ValueError`.
- Without a header, columns are named `col0`, `col1`, ...
- Writing quotes fields that contain the delimiter, quotes or newlines.

For TSV pass `CsvOptions{'\t'}`. The CLI does this automatically for `.tsv`/`.tab`.

## Parquet

```cpp
DataFrame read_parquet(const std::string& path);
```

The reader is implemented from scratch and supports a deliberately limited
subset:

| Supported | Not supported (throws `NotSupportedError`) |
|---|---|
| Flat (non-nested) schemas | nested or repeated columns |
| Required and optional columns | encrypted files |
| Uncompressed and Snappy pages | Gzip/Zstd/LZO/Brotli and other codecs |
| PLAIN and dictionary encoding | data page v2 |
| v1 data pages | `INT96` (legacy timestamp) columns |
| `BOOLEAN`, `INT32` (incl. `DATE`), `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY` | |

Corrupt input throws `ValueError`. The CLI reads `.parquet` and `.pq` through this
function (see `read_table` in `cli/main.cpp`); `load_dataset` only reads CSV.

Example:

```bash
./build/eml train --data table.parquet --target label --model logistic_regression
```

## Encoding options

```cpp
struct EncodeOptions {
  bool one_hot = true;
  bool drop_first = false;
  bool force_classification = false;
  std::vector<std::string> missing_tokens = {"", "nan", "NaN", "NA", "N/A", "null", "NULL"};
};
```

| Option | Effect |
|---|---|
| `drop_first` | drop the first category of every one-hot block (avoids collinearity) |
| `force_classification` | treat a numeric-looking target as class labels (CLI: `--task classification`) |
| `missing_tokens` | strings treated as missing in numeric columns |
| `one_hot` | reserved: categorical columns are currently always one-hot encoded |

`missing_tokens` matter for feature columns: a numeric column may contain empty
cells, which become `NaN` in `X`. Categorical columns treat an empty cell as the
literal category `"nan"`.

## DataEncoder

`DataEncoder` learns the column layout once on the training table and reuses it
on new tables:

```cpp
class DataEncoder {
 public:
  Dataset fit_transform(const DataFrame& df, const std::string& target,
                        const EncodeOptions& options = {});
  Mat transform(const DataFrame& df) const;              // features only
  Labels transform_labels(const DataFrame& df) const;    // target -> class ids

  void save(BinaryWriter& w) const;
  void load(BinaryReader& r);

  bool classification() const;
  const std::string& target_name() const;
  const std::vector<std::string>& feature_names() const;
  const std::vector<std::string>& classes() const;
  const std::vector<FeatureEncoding>& features() const;
};

Dataset encode_dataframe(const DataFrame& df, const std::string& target,
                         const EncodeOptions& options = {});
Dataset load_dataset(const std::string& csv_path, const std::string& target,
                     const EncodeOptions& options = {});
```

Feature columns are classified as follows:

- **Numeric** when every non-missing value parses as a floating point number:
  passed through as a single column (missing values become `NaN`).
- **Categorical** otherwise: every distinct value (sorted) becomes a one-hot
  column named `<column>=<category>`; a value not seen during fit produces an
  all-zero block. With `drop_first` the first category is dropped.

`transform` requires every source column seen during fit (a missing column
throws `ValueError`), and `transform_labels` throws `ValueError` for an unknown
class (or `NotSupportedError` when the target was numeric at fit time).

The target column is classified independently:

- All values parse as numbers and `force_classification` is false: regression.
  `Dataset::y` holds the values and `classes` stays empty.
- Otherwise (or with `force_classification`): classification. Distinct target
  strings are sorted and stored in `classes`; `Dataset::y_class` holds the
  indices and `Dataset::y` mirrors them as reals.

```cpp
// Fit on the training table, reuse on the test table.
eml::DataEncoder encoder;
eml::Dataset train = encoder.fit_transform(eml::read_csv("train.csv"), "species");
eml::Mat X_test = encoder.transform(eml::read_csv("test.csv"));
eml::Labels y_test = encoder.transform_labels(eml::read_csv("test.csv"));
```

`Dataset` bundles everything a supervised estimator needs:

```cpp
struct Dataset {
  Mat X;
  Vec y;                            // numeric target (regression)
  Labels y_class;                   // class ids (classification)
  std::vector<std::string> classes;  // class names, empty for regression
  std::vector<std::string> feature_names;
  std::string target_name;

  bool is_classification() const;
  Index n_samples() const;
  Index n_features() const;
};
```

## Binary dataset format

`save_dataset` / `load_dataset_binary` write a `Dataset` losslessly through
`BinaryWriter` (magic `EML1`, version 1) and are much faster than re-parsing CSV:

```cpp
eml::save_dataset("train.emlbin", train);
eml::Dataset again = eml::load_dataset_binary("train.emlbin");
```

Stored fields, in order: `X` matrix, `y` vector, `y_class` labels, class names,
feature names, target name. The file uses the same `Real` type as the build, so it
is tied to the precision setting (`EML_SINGLE_PRECISION`).

## Splits

```cpp
struct Split {
  std::vector<Index> train;
  std::vector<Index> test;
};

Split train_test_indices(Index n_samples, Real test_size = 0.25,
                         bool shuffle = true, std::int64_t random_state = -1);
std::vector<Split> kfold_indices(Index n_samples, int n_splits = 5,
                                bool shuffle = true, std::int64_t random_state = -1);
std::vector<Split> stratified_kfold_indices(const Labels& y, int n_splits = 5,
                                           std::int64_t random_state = -1);

Mat take_rows(const Mat& X, const std::vector<Index>& indices);
Vec take_values(const Vec& y, const std::vector<Index>& indices);
Labels take_labels(const Labels& y, const std::vector<Index>& indices);

std::pair<Dataset, Dataset> train_test_split(const Dataset& dataset,
                                            Real test_size = 0.25,
                                            bool shuffle = true,
                                            std::int64_t random_state = -1);
```

- `train_test_indices` computes `n_test = max(1, n * test_size)`; `test_size`
  must be in `(0, 1)`.
- `kfold_indices` requires `n_splits >= 2` and at least as many samples as folds.
- `stratified_kfold_indices` keeps each class's proportion per fold.
- `random_state < 0` means non-deterministic (seeded from the clock); pass a
  non-negative seed for reproducible splits.
- `take_rows`/`take_values`/`take_labels` accept `std::vector<Index>` or
  `std::vector<int>`.
- `train_test_split` keeps `classes`, `feature_names` and `target_name` in both
  halves.

```cpp
const auto [train, test] = eml::train_test_split(data, 0.25, true, 42);

eml::RandomForestClassifier forest;
const auto folds = eml::stratified_kfold_indices(data.y_class, 5, 0);
const auto& fold = folds.front();
forest.fit(eml::take_rows(data.X, fold.train),
           eml::take_labels(data.y_class, fold.train));
const eml::Labels pred = forest.predict(eml::take_rows(data.X, fold.test));
```

## Missing values

There is no `DataFrame`-level NA type: missing values are strings in the source
table and `NaN` (`eml::kNaN`) in `Mat`.

- `DataEncoder` maps the strings in `missing_tokens` to `NaN` for numeric
  feature columns.
- `GaussianNB` ignores `NaN` feature values while fitting and predicting;
  `StandardScaler` is NaN aware.
- `SimpleImputer` (mean, median, most frequent, constant) and `KNNImputer`
  replace `NaN` with estimated values - put one of them at the front of a
  pipeline.
- Most other estimators expect finite inputs and will propagate or reject `NaN`.

```cpp
auto pipeline = std::make_unique<eml::ClassifierPipeline>();
pipeline->add(std::make_unique<eml::SimpleImputer>(eml::ImputeStrategy::Median));
pipeline->add(std::make_unique<eml::StandardScaler>());
pipeline->set_final(std::make_unique<eml::LogisticRegression>());
```

## Categorical encoding

Three levels are available:

| Level | Tool | Notes |
|---|---|---|
| Table -> matrix | `DataEncoder` | numeric passthrough, one-hot categorical, target to classes |
| Matrix column encoders | `OneHotEncoder`, `OrdinalEncoder`, `KBinsDiscretizer` | operate on already numeric `Mat` columns |
| Label vectors | `LabelEncoder` | maps `Labels`/strings to `0..k-1` |

```cpp
// One-hot a column of integer codes inside a numeric matrix.
eml::Mat codes{{0}, {2}, {5}};
eml::OneHotEncoder one_hot;
eml::Mat expanded = one_hot.fit_transform(codes);   // 3 columns

// Ordinal encode instead.
eml::Mat raw{{30}, {10}, {20}};
eml::OrdinalEncoder ordinal;
ordinal.set_param("handle_unknown", std::string("use_encoded_value"));
ordinal.set_param("unknown_value", -1.0);
eml::Mat ranked = ordinal.fit_transform(raw);

// Encode a label vector.
eml::LabelEncoder labels;
labels.fit(eml::Labels{10, 20, 10, 5});
eml::Labels label_codes = labels.transform(eml::Labels{10, 20});  // {1, 2}
```

`OneHotEncoder` matches exact integer values, so non-contiguous codes are fine.
`OrdinalEncoder` treats `NaN` as a regular category sorted last.
`KBinsDiscretizer` turns continuous columns into bins (`uniform`, `quantile` or
`kmeans` edges) with `ordinal` or `onehot` output.

See [estimators.md](estimators.md) for the full parameter list of each encoder and
[quickstart.md](quickstart.md) for an end-to-end CSV example.
