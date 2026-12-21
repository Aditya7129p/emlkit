#pragma once

#include <utility>
#include <vector>

#include "eml/core/matrix.hpp"
#include "eml/data/dataset.hpp"

namespace eml {

/// Train/test index split.
struct Split {
  std::vector<Index> train;
  std::vector<Index> test;
};

Split train_test_indices(Index n_samples, Real test_size = 0.25, bool shuffle = true,
                         std::int64_t random_state = -1);

/// K-fold cross validation indices.
std::vector<Split> kfold_indices(Index n_samples, int n_splits = 5, bool shuffle = true,
                                std::int64_t random_state = -1);

/// Stratified k-fold that keeps class proportions per fold.
std::vector<Split> stratified_kfold_indices(const Labels& y, int n_splits = 5,
                                           std::int64_t random_state = -1);

/// Row selection helpers.
Mat take_rows(const Mat& X, const std::vector<Index>& indices);
Vec take_values(const Vec& y, const std::vector<Index>& indices);
Labels take_labels(const Labels& y, const std::vector<Index>& indices);

inline Mat take_rows(const Mat& X, const std::vector<int>& indices) {
  return take_rows(X, std::vector<Index>(indices.begin(), indices.end()));
}
inline Vec take_values(const Vec& y, const std::vector<int>& indices) {
  return take_values(y, std::vector<Index>(indices.begin(), indices.end()));
}
inline Labels take_labels(const Labels& y, const std::vector<int>& indices) {
  return take_labels(y, std::vector<Index>(indices.begin(), indices.end()));
}

/// Splits a dataset into train/test subsets (keeps feature/class metadata).
std::pair<Dataset, Dataset> train_test_split(const Dataset& dataset, Real test_size = 0.25,
                                            bool shuffle = true, std::int64_t random_state = -1);

}  // namespace eml
