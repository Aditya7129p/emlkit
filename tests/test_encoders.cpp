#include <cmath>
#include <string>
#include <vector>

#include "eml/core/rng.hpp"
#include "eml/data/binary.hpp"
#include "eml/preprocessing/discretize.hpp"
#include "eml/preprocessing/encoders.hpp"
#include "eml_test.hpp"

using namespace eml;

namespace {

template <class T>
T save_load_roundtrip(const T& obj, const std::string& path) {
  {
    BinaryWriter w(path);
    obj.save(w);
  }
  T loaded;
  {
    BinaryReader r(path);
    loaded.load(r);
  }
  return loaded;
}

void check_matrix_near(const Mat& a, const Mat& b, Real tol = 0) {
  EML_CHECK(a.rows() == b.rows() && a.cols() == b.cols());
  for (Index i = 0; i < a.rows(); ++i)
    for (Index j = 0; j < a.cols(); ++j) EML_CHECK_NEAR(a(i, j), b(i, j), tol);
}

}  // namespace

// --- LabelEncoder -----------------------------------------------------------

EML_TEST(label_encoder_int_roundtrip) {
  LabelEncoder enc;
  enc.fit(Labels{10, 20, 10, 5});
  EML_CHECK(enc.fitted());
  EML_CHECK(enc.name() == "label_encoder");
  EML_CHECK(enc.n_classes() == 3);
  EML_CHECK(!enc.string_labels());
  EML_CHECK((enc.classes() == std::vector<std::string>{"5", "10", "20"}));
  EML_CHECK((enc.int_classes() == Labels{5, 10, 20}));

  const Labels codes = enc.transform(Labels{10, 20, 5});
  EML_CHECK((codes == Labels{1, 2, 0}));
  EML_CHECK((enc.inverse_transform(codes) == Labels{10, 20, 5}));
  EML_CHECK((enc.inverse_transform_strings(codes) == std::vector<std::string>{"10", "20", "5"}));
  EML_CHECK_THROWS(enc.transform(Labels{7}), ValueError);
  EML_CHECK_THROWS(enc.inverse_transform(Labels{3}), ValueError);
  EML_CHECK_THROWS(enc.set_param("anything", 1), ValueError);
  EML_CHECK(enc.get_params().empty());
}

EML_TEST(label_encoder_string_roundtrip) {
  LabelEncoder enc;
  enc.fit(std::vector<std::string>{"dog", "cat", "dog", "bird"});
  EML_CHECK(enc.fitted());
  EML_CHECK(enc.string_labels());
  EML_CHECK((enc.classes() == std::vector<std::string>{"bird", "cat", "dog"}));

  const Labels codes = enc.transform(std::vector<std::string>{"dog", "bird", "cat"});
  EML_CHECK((codes == Labels{2, 0, 1}));
  EML_CHECK((enc.inverse_transform_strings(codes) == std::vector<std::string>{"dog", "bird", "cat"}));
  EML_CHECK_THROWS(enc.inverse_transform(codes), ValueError);
  EML_CHECK_THROWS(enc.transform(Labels{0}), ValueError);
  EML_CHECK_THROWS(enc.transform(std::vector<std::string>{"fish"}), ValueError);

  const LabelEncoder loaded =
      save_load_roundtrip(enc, "/tmp/opencode/enc_label_encoder.eml");
  EML_CHECK(loaded.string_labels());
  EML_CHECK((loaded.classes() == enc.classes()));
  EML_CHECK((loaded.transform(std::vector<std::string>{"cat", "dog"}) == Labels{1, 2}));
}

// --- OneHotEncoder ----------------------------------------------------------

EML_TEST(one_hot_encoder_values) {
  Mat X{{0, 1}, {1, 1}, {2, 0}};
  OneHotEncoder enc;
  const Mat out = enc.fit_transform(X);
  EML_CHECK(enc.fitted());
  EML_CHECK(enc.name() == "one_hot_encoder");
  EML_CHECK(out.rows() == 3 && out.cols() == 5);
  EML_CHECK(enc.n_features_out() == 5);
  EML_CHECK((enc.categories()[0] == std::vector<int>{0, 1, 2}));
  EML_CHECK((enc.categories()[1] == std::vector<int>{0, 1}));
  const Real expected[3][5] = {{1, 0, 0, 0, 1}, {0, 1, 0, 0, 1}, {0, 0, 1, 1, 0}};
  for (Index i = 0; i < 3; ++i)
    for (Index j = 0; j < 5; ++j) EML_CHECK_NEAR(out(i, j), expected[i][j], 0);

  const auto names = enc.get_feature_names_out({"a", "b"});
  EML_CHECK((names == std::vector<std::string>{"a_0", "a_1", "a_2", "b_0", "b_1"}));
  EML_CHECK_THROWS(enc.get_feature_names_out({"only_one"}), ValueError);
}

EML_TEST(one_hot_encoder_non_contiguous_categories) {
  Mat X{{5}, {0}, {2}, {5}};
  OneHotEncoder enc;
  const Mat out = enc.fit_transform(X);
  EML_CHECK((enc.categories()[0] == std::vector<int>{0, 2, 5}));
  EML_CHECK(out.cols() == 3);
  EML_CHECK_NEAR(out(0, 2), 1, 0);  // 5 -> third column
  EML_CHECK_NEAR(out(1, 0), 1, 0);  // 0 -> first column
  EML_CHECK_NEAR(out(2, 1), 1, 0);  // 2 -> second column
}

EML_TEST(one_hot_encoder_drop_and_unknown) {
  Mat X{{0, 1}, {1, 1}, {2, 0}};
  OneHotEncoder dropped("first", "ignore");
  const Mat out = dropped.fit_transform(X);
  // col0 {0,1,2} minus 0 -> columns for 1,2; col1 {0,1} minus 0 -> column for 1.
  EML_CHECK(out.cols() == 3);
  EML_CHECK_NEAR(out(0, 0), 0, 0);
  EML_CHECK_NEAR(out(0, 2), 1, 0);
  EML_CHECK_NEAR(out(1, 0), 1, 0);
  EML_CHECK_NEAR(out(2, 1), 1, 0);

  const Mat unseen{{7, 1}};
  const Mat ignored = dropped.transform(unseen);
  EML_CHECK_NEAR(ignored(0, 0), 0, 0);
  EML_CHECK_NEAR(ignored(0, 2), 1, 0);

  OneHotEncoder strict;
  strict.fit(X);
  EML_CHECK_THROWS(strict.transform(unseen), ValueError);
}

EML_TEST(one_hot_encoder_validation) {
  OneHotEncoder enc;
  EML_CHECK_THROWS(enc.transform(Mat{{0}}), NotFittedError);
  EML_CHECK_THROWS(enc.set_param("bogus", 1), ValueError);

  OneHotEncoder bad_drop("middle", "error");
  EML_CHECK_THROWS(bad_drop.fit(Mat{{0}}), ValueError);
  OneHotEncoder bad_unknown("none", "explode");
  EML_CHECK_THROWS(bad_unknown.fit(Mat{{0}}), ValueError);

  OneHotEncoder fitted;
  fitted.fit(Mat{{0}, {1}});
  EML_CHECK_THROWS(fitted.transform(Mat{{0, 1}}), ShapeError);
  EML_CHECK_THROWS(fitted.transform(Mat{{1.5}}), ValueError);
  EML_CHECK_THROWS(fitted.fit(Mat()), ValueError);

  fitted.set_param("drop", std::string("first"));
  EML_CHECK(fitted.get_params().get_string("drop", "") == "first");
  EML_CHECK(fitted.get_params().get_string("handle_unknown", "") == "error");
}

EML_TEST(one_hot_encoder_save_load) {
  Mat X{{0, 5}, {2, 5}, {0, 7}};
  OneHotEncoder enc("first", "ignore");
  enc.fit(X);
  const OneHotEncoder loaded =
      save_load_roundtrip(enc, "/tmp/opencode/enc_one_hot_encoder.eml");
  check_matrix_near(enc.transform(X), loaded.transform(X));
  EML_CHECK((loaded.categories() == enc.categories()));
  EML_CHECK(loaded.get_params().get_string("drop", "") == "first");
}

// --- OrdinalEncoder ---------------------------------------------------------

EML_TEST(ordinal_encoder_ordering) {
  Mat X{{30, 2}, {10, 1}, {20, 2}, {10, 1}};
  OrdinalEncoder enc;
  const Mat out = enc.fit_transform(X);
  EML_CHECK(enc.fitted());
  EML_CHECK(enc.name() == "ordinal_encoder");
  EML_CHECK((enc.categories()[0] == std::vector<Real>{10, 20, 30}));
  EML_CHECK((enc.categories()[1] == std::vector<Real>{1, 2}));
  EML_CHECK_NEAR(out(0, 0), 2, 0);
  EML_CHECK_NEAR(out(0, 1), 1, 0);
  EML_CHECK_NEAR(out(1, 0), 0, 0);
  EML_CHECK_NEAR(out(1, 1), 0, 0);
  EML_CHECK_NEAR(out(2, 0), 1, 0);
  EML_CHECK_NEAR(out(3, 0), 0, 0);
}

EML_TEST(ordinal_encoder_unknown_handling) {
  Mat X{{1}, {2}, {3}};
  OrdinalEncoder strict;
  strict.fit(X);
  EML_CHECK_THROWS(strict.transform(Mat{{9}}), ValueError);

  OrdinalEncoder tolerant;
  tolerant.set_param("handle_unknown", std::string("use_encoded_value"));
  tolerant.set_param("unknown_value", -1.0);
  tolerant.fit(X);
  const Mat out = tolerant.transform(Mat{{9}, {2}});
  EML_CHECK_NEAR(out(0, 0), -1.0, 0);
  EML_CHECK_NEAR(out(1, 0), 1.0, 0);

  OrdinalEncoder nan_default;
  nan_default.set_param("handle_unknown", std::string("use_encoded_value"));
  nan_default.fit(X);
  const Mat out2 = nan_default.transform(Mat{{9}});
  EML_CHECK(is_nan(out2(0, 0)));

  EML_CHECK_THROWS(tolerant.set_param("nope", 1), ValueError);
  OrdinalEncoder bad;
  bad.set_param("handle_unknown", std::string("whatever"));
  EML_CHECK_THROWS(bad.fit(X), ValueError);
}

EML_TEST(ordinal_encoder_nan_is_a_category) {
  Mat X{{1}, {kNaN}, {2}};
  OrdinalEncoder enc;
  const Mat out = enc.fit_transform(X);
  EML_CHECK(enc.categories()[0].size() == 3);
  EML_CHECK(is_nan(enc.categories()[0][2]));  // NaN sorts last
  EML_CHECK_NEAR(out(0, 0), 0, 0);
  EML_CHECK_NEAR(out(1, 0), 2, 0);
  EML_CHECK_NEAR(out(2, 0), 1, 0);
}

EML_TEST(ordinal_encoder_save_load) {
  Mat X{{3}, {1}, {2}};
  OrdinalEncoder enc;
  enc.set_param("handle_unknown", std::string("use_encoded_value"));
  enc.set_param("unknown_value", -2.0);
  enc.fit(X);
  const OrdinalEncoder loaded =
      save_load_roundtrip(enc, "/tmp/opencode/enc_ordinal_encoder.eml");
  check_matrix_near(enc.transform(X), loaded.transform(X));
  EML_CHECK_NEAR(loaded.transform(Mat{{7}})(0, 0), -2.0, 0);
  EML_CHECK((loaded.categories() == enc.categories()));
}

// --- KBinsDiscretizer -------------------------------------------------------

EML_TEST(kbins_uniform_ordinal) {
  Mat X(10, 1);
  for (Index i = 0; i < 10; ++i) X(i, 0) = static_cast<Real>(i);
  KBinsDiscretizer disc("5", "ordinal", "uniform");
  const Mat out = disc.fit_transform(X);
  EML_CHECK(disc.fitted());
  EML_CHECK(disc.name() == "kbins_discretizer");
  EML_CHECK(out.rows() == 10 && out.cols() == 1);
  EML_CHECK(disc.bin_edges().size() == 1);
  EML_CHECK(disc.bin_edges()[0].size() == 4);
  EML_CHECK(disc.n_bins()[0] == 5);
  const Real expected[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
  for (Index i = 0; i < 10; ++i) EML_CHECK_NEAR(out(i, 0), expected[i], 0);
  EML_CHECK_THROWS(disc.transform(Mat(1, 2)), ShapeError);
}

EML_TEST(kbins_quantile_onehot) {
  Mat X(100, 1);
  for (Index i = 0; i < 100; ++i) X(i, 0) = static_cast<Real>(i);
  KBinsDiscretizer disc("4", "onehot", "quantile");
  const Mat out = disc.fit_transform(X);
  EML_CHECK(out.rows() == 100 && out.cols() == 4);
  EML_CHECK(disc.n_features_out() == 4);
  Index counts[4] = {0, 0, 0, 0};
  for (Index i = 0; i < 100; ++i) {
    Real sum = 0;
    for (Index j = 0; j < 4; ++j) {
      sum += out(i, j);
      if (out(i, j) == 1) ++counts[j];
    }
    EML_CHECK_NEAR(sum, 1.0, 1e-12);
  }
  EML_CHECK(counts[0] == 25 && counts[1] == 25 && counts[2] == 25 && counts[3] == 25);
  EML_CHECK_NEAR(out(0, 0), 1, 0);
  EML_CHECK_NEAR(out(99, 3), 1, 0);
}

EML_TEST(kbins_per_column_n_bins) {
  Mat X(4, 2);
  for (Index i = 0; i < 4; ++i) {
    X(i, 0) = static_cast<Real>(i);
    X(i, 1) = static_cast<Real>(i);
  }
  KBinsDiscretizer disc("2,3", "onehot", "uniform");
  const Mat out = disc.fit_transform(X);
  EML_CHECK(out.cols() == 5);  // 2 + 3
  EML_CHECK(disc.n_bins().size() == 2);
  EML_CHECK(disc.n_bins()[0] == 2 && disc.n_bins()[1] == 3);
  EML_CHECK_NEAR(out(0, 0), 1, 0);  // column 0, first bin
  EML_CHECK_NEAR(out(0, 2), 1, 0);  // column 1 block starts at 2
  EML_CHECK_NEAR(out(3, 1), 1, 0);  // column 0, last bin
  EML_CHECK_NEAR(out(3, 4), 1, 0);  // column 1, last bin
}

EML_TEST(kbins_kmeans_separates_clusters) {
  Rng rng(7);
  Mat X(90, 1);
  for (Index i = 0; i < 90; ++i) {
    const Real center = (i % 3 == 0) ? -10 : (i % 3 == 1 ? 0 : 10);
    X(i, 0) = center + rng.normal() * 0.5;
  }
  KBinsDiscretizer disc("3", "ordinal", "kmeans");
  disc.set_param("random_state", 0);
  const Mat out = disc.fit_transform(X);
  EML_CHECK(disc.bin_edges()[0].size() == 2);
  EML_CHECK(disc.n_bins()[0] == 3);
  EML_CHECK(out(0, 0) < out(1, 0));
  EML_CHECK(out(1, 0) < out(2, 0));
  // Every bin is used.
  bool seen[3] = {false, false, false};
  for (Index i = 0; i < 90; ++i) seen[static_cast<int>(out(i, 0))] = true;
  EML_CHECK(seen[0] && seen[1] && seen[2]);
}

EML_TEST(kbins_save_load) {
  Mat X(20, 2);
  for (Index i = 0; i < 20; ++i) {
    X(i, 0) = static_cast<Real>(i);
    X(i, 1) = static_cast<Real>((i % 5) * 2.5);
  }
  KBinsDiscretizer disc("3,4", "onehot", "quantile");
  disc.fit(X);
  const KBinsDiscretizer loaded =
      save_load_roundtrip(disc, "/tmp/opencode/disc_kbins_discretizer.eml");
  check_matrix_near(disc.transform(X), loaded.transform(X));
  EML_CHECK(loaded.n_bins() == disc.n_bins());
  EML_CHECK(loaded.bin_edges().size() == disc.bin_edges().size());
  EML_CHECK(loaded.get_params().get_string("encode", "") == "onehot");
  EML_CHECK(loaded.get_params().get_string("strategy", "") == "quantile");
}

EML_TEST(kbins_parameter_validation) {
  KBinsDiscretizer disc;
  EML_CHECK_THROWS(disc.transform(Mat{{0}}), NotFittedError);
  EML_CHECK_THROWS(disc.set_param("bogus", 1), ValueError);

  KBinsDiscretizer bad_bins;
  bad_bins.set_param("n_bins", 0);
  EML_CHECK_THROWS(bad_bins.fit(Mat{{0}, {1}}), ValueError);

  KBinsDiscretizer bad_count;
  bad_count.set_param("n_bins", std::string("3,4"));
  EML_CHECK_THROWS(bad_count.fit(Mat{{0}, {1}}), ValueError);  // one column, two counts

  KBinsDiscretizer bad_encode;
  bad_encode.set_param("encode", std::string("sparse"));
  EML_CHECK_THROWS(bad_encode.fit(Mat{{0}}), ValueError);

  KBinsDiscretizer bad_strategy;
  bad_strategy.set_param("strategy", std::string("magic"));
  EML_CHECK_THROWS(bad_strategy.fit(Mat{{0}}), ValueError);

  KBinsDiscretizer nan_input;
  EML_CHECK_THROWS(nan_input.fit(Mat{{kNaN}}), ValueError);

  KBinsDiscretizer ok;
  ok.set_param("n_bins", 3);
  ok.fit(Mat{{0}, {1}, {2}});
  EML_CHECK(ok.get_params().get_string("n_bins", "") == "3");
  EML_CHECK(ok.get_params().get_string("strategy", "") == "uniform");
  EML_CHECK(ok.get_params().get_int("random_state", -1) == 0);
}
