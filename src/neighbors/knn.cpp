#include "eml/neighbors/knn.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

#include "eml/core/parallel.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {
namespace {

// Rows of query points sent through the gemm trick at once.
constexpr Index kQueryBlock = 256;

void validate_weights(const std::string& weights) {
  if (weights != "uniform" && weights != "distance")
    throw ValueError("k_neighbors: weights must be 'uniform' or 'distance', got '" + weights + "'");
}

void validate_metric(const std::string& metric) {
  if (metric != "euclidean" && metric != "manhattan" && metric != "cosine" && metric != "minkowski")
    throw ValueError(
        "k_neighbors: metric must be 'euclidean', 'manhattan', 'cosine' or 'minkowski', got '" + metric +
        "'");
}

Real minkowski_distance(const Real* a, const Real* b, Index d, int p) {
  if (p == 1) return distance::manhattan(a, b, d);
  if (p == 2) return distance::euclidean(a, b, d);
  Real s = 0;
  for (Index i = 0; i < d; ++i) s += std::pow(std::abs(a[i] - b[i]), static_cast<Real>(p));
  return std::pow(s, 1 / static_cast<Real>(p));
}

Real point_distance(const Real* a, const Real* b, Index d, const std::string& metric, int p) {
  if (metric == "euclidean") return distance::euclidean(a, b, d);
  if (metric == "manhattan") return distance::manhattan(a, b, d);
  if (metric == "cosine") return distance::cosine(a, b, d);
  if (metric == "minkowski") return minkowski_distance(a, b, d, p);
  throw ValueError("k_neighbors: unknown metric '" + metric + "'");
}

using Neighbor = std::pair<Real, Index>;  // (distance, training index)

/// Bounded max-heap: keeps the k best (smallest) neighbors. The top is the
/// worst retained neighbor, so replacement is a single comparison.
class NeighborHeap {
 public:
  explicit NeighborHeap(int k) : k_(k) {}

  void push(Real dist, Index index) {
    if (static_cast<int>(heap_.size()) < k_) {
      heap_.emplace(dist, index);
      return;
    }
    const Neighbor worst = heap_.top();
    if (dist < worst.first || (dist == worst.first && index < worst.second)) {
      heap_.pop();
      heap_.emplace(dist, index);
    }
  }

  /// Writes the retained neighbors sorted by (distance, index).
  void write_row(Mat& distances, Matrix<Index>& indices, Index row) const {
    std::vector<Neighbor> sorted;
    sorted.reserve(heap_.size());
    auto copy = heap_;
    while (!copy.empty()) {
      sorted.push_back(copy.top());
      copy.pop();
    }
    std::sort(sorted.begin(), sorted.end(), [](const Neighbor& a, const Neighbor& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    for (Size j = 0; j < sorted.size(); ++j) {
      distances(row, static_cast<Index>(j)) = sorted[j].first;
      indices(row, static_cast<Index>(j)) = sorted[j].second;
    }
  }

 private:
  int k_;
  std::priority_queue<Neighbor> heap_;
};

/// Brute-force search of the k nearest training rows for every query row.
void search_neighbors(const Mat& train, const Mat& queries, int k, const std::string& metric, int p,
                      Mat& distances, Matrix<Index>& indices) {
  if (queries.cols() != train.cols())
    throw ShapeError("k_neighbors: query has " + std::to_string(queries.cols()) +
                     " features, expected " + std::to_string(train.cols()));
  if (k < 1) throw ValueError("k_neighbors: n_neighbors must be >= 1");
  if (k > static_cast<int>(train.rows()))
    throw ValueError("k_neighbors: n_neighbors (" + std::to_string(k) +
                     ") cannot exceed the number of training samples (" +
                     std::to_string(train.rows()) + ")");
  if (p < 1) throw ValueError("k_neighbors: p must be >= 1");

  distances = Mat(queries.rows(), k);
  indices = Matrix<Index>(queries.rows(), k);
  if (queries.rows() == 0) return;

  if (metric == "euclidean") {
    // Blocked pairwise squared distances: one gemm per block of query rows.
    const Index n_blocks = (queries.rows() + kQueryBlock - 1) / kQueryBlock;
    parallel_for(n_blocks, [&](Index begin, Index end) {
      Mat squared;
      for (Index b = begin; b < end; ++b) {
        const Index q0 = b * kQueryBlock;
        const Index q1 = std::min(q0 + kQueryBlock, queries.rows());
        const Mat block = queries.block(q0, 0, q1 - q0, queries.cols());
        distance::pairwise_squared_euclidean(block, train, squared);
        for (Index i = 0; i < block.rows(); ++i) {
          NeighborHeap heap(k);
          const Real* row = squared.data() + i * train.rows();
          // Work in squared distance (sqrt is expensive and only needed for
          // the k selected neighbors).
          for (Index j = 0; j < train.rows(); ++j) heap.push(row[j], j);
          heap.write_row(distances, indices, q0 + i);
          for (Index c = 0; c < k; ++c)
            distances(q0 + i, c) = std::sqrt(std::max<Real>(0, distances(q0 + i, c)));
        }
      }
    });
    return;
  }

  parallel_for(queries.rows(), [&](Index begin, Index end) {
    for (Index i = begin; i < end; ++i) {
      NeighborHeap heap(k);
      const Real* q = queries.data() + i * queries.cols();
      for (Index j = 0; j < train.rows(); ++j)
        heap.push(point_distance(q, train.data() + j * train.cols(), queries.cols(), metric, p), j);
      heap.write_row(distances, indices, i);
    }
  });
}

/// Per-neighbor vote weight. With distance weighting, exact matches dominate:
/// when any neighbor is at distance zero only those neighbors count.
Vec neighbor_weights(const Vec& distances, bool distance_weighted) {
  Vec weights(distances.size(), 1);
  if (!distance_weighted) return weights;
  bool has_zero = false;
  for (Real d : distances) has_zero = has_zero || d == 0;
  for (Size i = 0; i < distances.size(); ++i) {
    if (has_zero)
      weights[i] = distances[i] == 0 ? 1 : 0;
    else
      weights[i] = 1 / distances[i];
  }
  return weights;
}

ParamMap knn_params(int n_neighbors, const std::string& weights, const std::string& metric, int p) {
  ParamMap params;
  params.set("n_neighbors", n_neighbors);
  params.set("weights", weights);
  params.set("metric", metric);
  params.set("p", p);
  return params;
}

void set_knn_param(const std::string& who, const std::string& key, const ParamValue& value, int& n_neighbors,
                   std::string& weights, std::string& metric, int& p) {
  if (key == "n_neighbors") {
    const int k = as_int(value);
    if (k < 1) throw ValueError(who + ": n_neighbors must be >= 1");
    n_neighbors = k;
  } else if (key == "weights") {
    const std::string parsed = as_string(value);
    validate_weights(parsed);
    weights = parsed;
  } else if (key == "metric") {
    const std::string parsed = as_string(value);
    validate_metric(parsed);
    metric = parsed;
  } else if (key == "p") {
    const int power = as_int(value);
    if (power < 1) throw ValueError(who + ": p must be >= 1");
    p = power;
  } else {
    throw ValueError(who + ": unknown parameter '" + key + "'");
  }
}

}  // namespace

// --- KNeighborsClassifier ---------------------------------------------------

void KNeighborsClassifier::fit(const Mat& X, const Labels& y) {
  if (X.rows() == 0) throw ValueError("KNeighborsClassifier: empty training data");
  if (static_cast<Index>(y.size()) != X.rows())
    throw ShapeError("KNeighborsClassifier: X/y length mismatch");
  validate_weights(weights_);
  validate_metric(metric_);
  if (n_neighbors_ < 1) throw ValueError("KNeighborsClassifier: n_neighbors must be >= 1");
  X_ = X;
  y_ = y;
  classes_ = unique_labels(y);
  y_encoded_ = encode_labels(y, classes_);
  fitted_ = true;
}

std::pair<Mat, Matrix<Index>> KNeighborsClassifier::kneighbors(const Mat& X,
                                                               int n_neighbors) const {
  if (!fitted_) throw NotFittedError("KNeighborsClassifier: not fitted");
  const int k = n_neighbors > 0 ? n_neighbors : n_neighbors_;
  Mat distances;
  Matrix<Index> indices;
  search_neighbors(X_, X, k, metric_, p_, distances, indices);
  return {std::move(distances), std::move(indices)};
}

Mat KNeighborsClassifier::predict_proba(const Mat& X) const {
  const auto [distances, indices] = kneighbors(X);
  Mat proba(X.rows(), static_cast<Index>(classes_.size()), Real(0));
  for (Index i = 0; i < X.rows(); ++i) {
    Vec row_distances(static_cast<Size>(indices.cols()));
    for (Index j = 0; j < indices.cols(); ++j) row_distances[static_cast<Size>(j)] = distances(i, j);
    const Vec weights = neighbor_weights(row_distances, weights_ == "distance");
    Real total = 0;
    for (Index j = 0; j < indices.cols(); ++j) {
      const int c = y_encoded_[static_cast<Size>(indices(i, j))];
      proba(i, c) += weights[static_cast<Size>(j)];
      total += weights[static_cast<Size>(j)];
    }
    if (total > 0)
      for (Index c = 0; c < proba.cols(); ++c) proba(i, c) /= total;
  }
  return proba;
}

Labels KNeighborsClassifier::predict(const Mat& X) const {
  const Mat proba = predict_proba(X);
  Labels out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    Index best = 0;
    for (Index c = 1; c < proba.cols(); ++c)
      if (proba(i, c) > proba(i, best)) best = c;
    out[static_cast<Size>(i)] = classes_[static_cast<Size>(best)];
  }
  return out;
}

ParamMap KNeighborsClassifier::get_params() const {
  return knn_params(n_neighbors_, weights_, metric_, p_);
}

void KNeighborsClassifier::set_param(const std::string& key, const ParamValue& value) {
  set_knn_param("k_neighbors_classifier", key, value, n_neighbors_, weights_, metric_, p_);
}

void KNeighborsClassifier::save(BinaryWriter& w) const {
  write_all(w, n_neighbors_, weights_, metric_, p_, X_, y_, y_encoded_, classes_, fitted_);
}

void KNeighborsClassifier::load(BinaryReader& r) {
  read_all(r, n_neighbors_, weights_, metric_, p_, X_, y_, y_encoded_, classes_, fitted_);
}

// --- KNeighborsRegressor ----------------------------------------------------

void KNeighborsRegressor::fit(const Mat& X, const Vec& y) {
  if (X.rows() == 0) throw ValueError("KNeighborsRegressor: empty training data");
  if (static_cast<Index>(y.size()) != X.rows())
    throw ShapeError("KNeighborsRegressor: X/y length mismatch");
  validate_weights(weights_);
  validate_metric(metric_);
  if (n_neighbors_ < 1) throw ValueError("KNeighborsRegressor: n_neighbors must be >= 1");
  X_ = X;
  y_ = y;
  fitted_ = true;
}

std::pair<Mat, Matrix<Index>> KNeighborsRegressor::kneighbors(const Mat& X,
                                                              int n_neighbors) const {
  if (!fitted_) throw NotFittedError("KNeighborsRegressor: not fitted");
  const int k = n_neighbors > 0 ? n_neighbors : n_neighbors_;
  Mat distances;
  Matrix<Index> indices;
  search_neighbors(X_, X, k, metric_, p_, distances, indices);
  return {std::move(distances), std::move(indices)};
}

Vec KNeighborsRegressor::predict(const Mat& X) const {
  const auto [distances, indices] = kneighbors(X);
  Vec out(static_cast<Size>(X.rows()));
  for (Index i = 0; i < X.rows(); ++i) {
    Vec row_distances(static_cast<Size>(indices.cols()));
    for (Index j = 0; j < indices.cols(); ++j) row_distances[static_cast<Size>(j)] = distances(i, j);
    const Vec weights = neighbor_weights(row_distances, weights_ == "distance");
    Real total = 0, value = 0;
    for (Index j = 0; j < indices.cols(); ++j) {
      value += weights[static_cast<Size>(j)] * y_[static_cast<Size>(indices(i, j))];
      total += weights[static_cast<Size>(j)];
    }
    out[static_cast<Size>(i)] = total > 0 ? value / total : 0;
  }
  return out;
}

ParamMap KNeighborsRegressor::get_params() const {
  return knn_params(n_neighbors_, weights_, metric_, p_);
}

void KNeighborsRegressor::set_param(const std::string& key, const ParamValue& value) {
  set_knn_param("k_neighbors_regressor", key, value, n_neighbors_, weights_, metric_, p_);
}

void KNeighborsRegressor::save(BinaryWriter& w) const {
  write_all(w, n_neighbors_, weights_, metric_, p_, X_, y_, fitted_);
}

void KNeighborsRegressor::load(BinaryReader& r) {
  read_all(r, n_neighbors_, weights_, metric_, p_, X_, y_, fitted_);
}

}  // namespace eml
