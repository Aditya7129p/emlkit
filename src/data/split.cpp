#include "eml/data/split.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>

#include "eml/core/rng.hpp"
#include "eml/model/model.hpp"

namespace eml {

Split train_test_indices(Index n_samples, Real test_size, bool shuffle, std::int64_t random_state) {
  if (n_samples <= 0) throw ValueError("train_test_split: no samples");
  if (!(test_size > 0 && test_size < 1)) throw ValueError("train_test_split: test_size must be in (0, 1)");
  std::vector<Index> all(static_cast<Size>(n_samples));
  std::iota(all.begin(), all.end(), 0);
  if (shuffle) {
    Rng rng(resolve_seed(random_state));
    rng.shuffle(all);
  }
  const Index n_test = std::max<Index>(1, static_cast<Index>(n_samples * test_size));
  Split split;
  split.test.assign(all.begin(), all.begin() + n_test);
  split.train.assign(all.begin() + n_test, all.end());
  return split;
}

std::vector<Split> kfold_indices(Index n_samples, int n_splits, bool shuffle,
                                std::int64_t random_state) {
  if (n_splits < 2) throw ValueError("kfold: n_splits must be >= 2");
  if (n_samples < n_splits) throw ValueError("kfold: fewer samples than folds");
  std::vector<Index> all(static_cast<Size>(n_samples));
  std::iota(all.begin(), all.end(), 0);
  if (shuffle) {
    Rng rng(resolve_seed(random_state));
    rng.shuffle(all);
  }
  std::vector<Split> folds(static_cast<Size>(n_splits));
  for (Index i = 0; i < n_samples; ++i) {
    const int fold = static_cast<int>(i % n_splits);
    for (int f = 0; f < n_splits; ++f) {
      if (f == fold) folds[static_cast<Size>(f)].test.push_back(all[static_cast<Size>(i)]);
      else folds[static_cast<Size>(f)].train.push_back(all[static_cast<Size>(i)]);
    }
  }
  return folds;
}

std::vector<Split> stratified_kfold_indices(const Labels& y, int n_splits,
                                           std::int64_t random_state) {
  if (n_splits < 2) throw ValueError("stratified_kfold: n_splits must be >= 2");
  Rng rng(resolve_seed(random_state));
  // Remap arbitrary label values to 0..k-1.
  const std::vector<int> classes = unique_labels(y);
  const Labels encoded = encode_labels(y, classes);
  std::vector<std::vector<Index>> by_class(classes.size());
  for (Index i = 0; i < static_cast<Index>(encoded.size()); ++i)
    by_class[static_cast<Size>(encoded[static_cast<Size>(i)])].push_back(i);
  std::vector<Split> folds(static_cast<Size>(n_splits));
  for (auto& group : by_class) {
    rng.shuffle(group);
    for (Index i = 0; i < static_cast<Index>(group.size()); ++i) {
      const int fold = static_cast<int>(i % n_splits);
      folds[static_cast<Size>(fold)].test.push_back(group[static_cast<Size>(i)]);
    }
  }
  // Build train sets.
  std::vector<Index> all;
  for (const auto& f : folds) all.insert(all.end(), f.test.begin(), f.test.end());
  std::sort(all.begin(), all.end());
  for (auto& f : folds) {
    std::sort(f.test.begin(), f.test.end());
    f.train.clear();
    std::set_difference(all.begin(), all.end(), f.test.begin(), f.test.end(),
                        std::back_inserter(f.train));
  }
  return folds;
}

Mat take_rows(const Mat& X, const std::vector<Index>& indices) {
  Mat out(static_cast<Index>(indices.size()), X.cols());
  for (Index i = 0; i < out.rows(); ++i)
    std::copy_n(X.row(indices[static_cast<Size>(i)]).begin(), static_cast<Size>(X.cols()), out.row(i).begin());
  return out;
}

Vec take_values(const Vec& y, const std::vector<Index>& indices) {
  Vec out(static_cast<Size>(indices.size()));
  for (Size i = 0; i < indices.size(); ++i) out[i] = y[static_cast<Size>(indices[i])];
  return out;
}

Labels take_labels(const Labels& y, const std::vector<Index>& indices) {
  Labels out(static_cast<Size>(indices.size()));
  for (Size i = 0; i < indices.size(); ++i) out[i] = y[static_cast<Size>(indices[i])];
  return out;
}

std::pair<Dataset, Dataset> train_test_split(const Dataset& dataset, Real test_size,
                                            bool shuffle, std::int64_t random_state) {
  const Split split = train_test_indices(dataset.n_samples(), test_size, shuffle, random_state);
  auto subset = [&](const std::vector<Index>& rows) {
    Dataset d;
    d.X = take_rows(dataset.X, rows);
    // A dataset carries either a numeric target, class ids, or both; only
    // slice the vectors that exist.
    if (!dataset.y.empty()) d.y = take_values(dataset.y, rows);
    if (!dataset.y_class.empty()) d.y_class = take_labels(dataset.y_class, rows);
    d.classes = dataset.classes;
    d.feature_names = dataset.feature_names;
    d.target_name = dataset.target_name;
    return d;
  };
  return {subset(split.train), subset(split.test)};
}

}  // namespace eml
