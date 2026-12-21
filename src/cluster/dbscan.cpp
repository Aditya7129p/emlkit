#include "eml/cluster/dbscan.hpp"

#include <algorithm>
#include <vector>

#include "eml/core/parallel.hpp"
#include "eml/linalg/distance.hpp"

namespace eml {
namespace {

constexpr Label kUnvisited = -2;
constexpr Label kNoise = -1;

/// Rows per distance block: keeps one block around 16 MB.
Index block_rows(Index n) {
  constexpr Size kBlockBytes = Size(16) << 20;
  const Size per_row = std::max<Size>(static_cast<Size>(n) * sizeof(Real), 1);
  const auto rows = static_cast<Index>(kBlockBytes / per_row);
  return std::max<Index>(1, std::min<Index>(rows, n));
}

}  // namespace

void DBSCAN::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("DBSCAN: empty input");
  if (eps_ <= 0) throw ValueError("DBSCAN: eps must be > 0");
  if (min_samples_ < 1) throw ValueError("DBSCAN: min_samples must be >= 1");

  const Index n = X.rows();
  const Index d = X.cols();
  const Real eps2 = eps_ * eps_;
  const Index block = block_rows(n);

  // Pass 1: core-point flags. Each query block is compared with the whole
  // data set, so only a block x n tile of distances is alive at any time.
  std::vector<char> core(static_cast<Size>(n), 0);
  const Index n_blocks = (n + block - 1) / block;
  parallel_for(n_blocks, [&](Index begin, Index end) {
    for (Index b = begin; b < end; ++b) {
      const Index i0 = b * block;
      const Index rows = std::min(block, n - i0);
      Mat D;
      distance::pairwise_squared_euclidean(X.block(i0, 0, rows, d), X, D);
      for (Index r = 0; r < rows; ++r) {
        int count = 0;
        for (Index j = 0; j < n; ++j)
          if (D(r, j) <= eps2) ++count;
        core[static_cast<Size>(i0 + r)] = count >= min_samples_ ? 1 : 0;
      }
    }
  });

  // Pass 2: BFS expansion. Frontier points are always core points, so each
  // sample is expanded at most once and the queue stays bounded by n.
  labels_.assign(static_cast<Size>(n), kUnvisited);
  std::vector<Index> frontier;
  std::vector<Index> next;
  int cluster = 0;
  for (Index seed = 0; seed < n; ++seed) {
    if (labels_[static_cast<Size>(seed)] != kUnvisited) continue;
    if (!core[static_cast<Size>(seed)]) {
      labels_[static_cast<Size>(seed)] = kNoise;
      continue;
    }
    labels_[static_cast<Size>(seed)] = cluster;
    frontier.assign(1, seed);
    while (!frontier.empty()) {
      next.clear();
      for (Index q0 = 0; q0 < static_cast<Index>(frontier.size()); q0 += block) {
        const Index rows = std::min(block, static_cast<Index>(frontier.size()) - q0);
        Mat queries(rows, d);
        for (Index r = 0; r < rows; ++r)
          std::copy_n(X.row(frontier[static_cast<Size>(q0 + r)]).begin(), d, queries.row(r).begin());
        Mat D;
        distance::pairwise_squared_euclidean(queries, X, D);
        for (Index r = 0; r < rows; ++r) {
          for (Index j = 0; j < n; ++j) {
            if (D(r, j) > eps2) continue;
            if (labels_[static_cast<Size>(j)] == kNoise) {
              labels_[static_cast<Size>(j)] = cluster;  // border point
            } else if (labels_[static_cast<Size>(j)] == kUnvisited) {
              labels_[static_cast<Size>(j)] = cluster;
              if (core[static_cast<Size>(j)]) next.push_back(j);
            }
          }
        }
      }
      frontier.swap(next);
    }
    ++cluster;
  }

  n_clusters_ = cluster;
  core_sample_indices_.clear();
  for (Index i = 0; i < n; ++i)
    if (core[static_cast<Size>(i)]) core_sample_indices_.push_back(static_cast<int>(i));
  fitted_ = true;
}

Labels DBSCAN::fit_predict(const Mat& X) {
  fit(X);
  return labels_;
}

ParamMap DBSCAN::get_params() const {
  ParamMap p;
  p.set("eps", eps_);
  p.set("min_samples", min_samples_);
  return p;
}

void DBSCAN::set_param(const std::string& key, const ParamValue& value) {
  if (key == "eps") eps_ = as_real(value);
  else if (key == "min_samples") min_samples_ = as_int(value);
  else throw ValueError("dbscan: unknown parameter '" + key + "'");
}

void DBSCAN::save(BinaryWriter& w) const {
  write_all(w, eps_, min_samples_, labels_, core_sample_indices_, n_clusters_, fitted_);
}

void DBSCAN::load(BinaryReader& r) {
  read_all(r, eps_, min_samples_, labels_, core_sample_indices_, n_clusters_, fitted_);
}

}  // namespace eml
