#include "eml/cluster/meanshift.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include "eml/linalg/distance.hpp"

namespace eml {
namespace {

/// Rows per distance block: keeps one block around 16 MB.
Index block_rows(Index n) {
  constexpr Size kBlockBytes = Size(16) << 20;
  const Size per_row = std::max<Size>(static_cast<Size>(n) * sizeof(Real), 1);
  const auto rows = static_cast<Index>(kBlockBytes / per_row);
  return std::max<Index>(1, std::min<Index>(rows, n));
}

/// Median of the pairwise euclidean distances, found by histogram bisection.
/// Every pass streams the upper triangle one row block at a time, so memory
/// stays O(block * n) instead of O(n^2). The two middle order statistics are
/// bracketed independently.
Real median_pairwise_distance(const Mat& X) {
  const Index n = X.rows();
  if (n < 2) throw ValueError("MeanShift: bandwidth estimation needs at least 2 samples");
  const Index d = X.cols();
  const Index block = block_rows(n);
  const std::uint64_t total =
      static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(n - 1) / 2;
  const std::uint64_t rank_lo = (total - 1) / 2;
  const std::uint64_t rank_hi = total / 2;
  const bool single = rank_lo == rank_hi;

  auto for_each_upper = [&](const auto& visit) {
    for (Index i0 = 0; i0 < n; i0 += block) {
      const Index rows = std::min(block, n - i0);
      Mat D;
      distance::pairwise_squared_euclidean(X.block(i0, 0, rows, d), X, D);
      for (Index r = 0; r < rows; ++r) {
        const Index i = i0 + r;
        const Real* dist = D.row(r).data();
        for (Index j = i + 1; j < n; ++j) visit(std::sqrt(dist[j]));
      }
    }
  };

  Real max_dist = 0;
  for_each_upper([&](Real v) { max_dist = std::max(max_dist, v); });
  if (!(max_dist > 0)) return 0;

  Real lo_a = 0;
  Real hi_a = max_dist;
  Real lo_b = 0;
  Real hi_b = max_dist;
  constexpr int kBins = 512;
  for (int refine = 0; refine < 8; ++refine) {
    const Real w_a = (hi_a - lo_a) / static_cast<Real>(kBins);
    const Real w_b = single ? 0 : (hi_b - lo_b) / static_cast<Real>(kBins);
    if (!(w_a > 0) || (!single && !(w_b > 0))) break;
    std::vector<std::uint64_t> hist_a(kBins, 0);
    std::vector<std::uint64_t> hist_b(kBins, 0);
    for_each_upper([&](Real v) {
      ++hist_a[static_cast<Size>(
          std::clamp(static_cast<int>((v - lo_a) / w_a), 0, kBins - 1))];
      if (!single)
        ++hist_b[static_cast<Size>(
            std::clamp(static_cast<int>((v - lo_b) / w_b), 0, kBins - 1))];
    });
    const auto narrow = [&](Real& lo, Real& hi, Real width,
                            const std::vector<std::uint64_t>& hist, std::uint64_t rank) {
      std::uint64_t acc = 0;
      int b = kBins - 1;
      for (int t = 0; t < kBins; ++t) {
        acc += hist[static_cast<Size>(t)];
        if (rank < acc) {
          b = t;
          break;
        }
      }
      const Real next = lo + width * static_cast<Real>(b);
      hi = next + width;
      lo = next;
    };
    narrow(lo_a, hi_a, w_a, hist_a, rank_lo);
    if (!single) narrow(lo_b, hi_b, w_b, hist_b, rank_hi);
    const bool done_a = hi_a - lo_a <= 1e-12 * std::max<Real>(1, hi_a);
    const bool done_b = single || hi_b - lo_b <= 1e-12 * std::max<Real>(1, hi_b);
    if (done_a && done_b) break;
  }
  if (single) return (lo_a + hi_a) / 2;
  return ((lo_a + hi_a) / 2 + (lo_b + hi_b) / 2) / 2;
}

/// Seeds from the densest bins of a grid with cell size `bandwidth`: the seed
/// of a bin is the mean of its samples. Bins with fewer than `min_bin_freq`
/// samples are dropped unless that would leave no seed at all.
Mat bin_seeds(const Mat& X, Real bandwidth, int min_bin_freq) {
  struct Bin {
    Index count = 0;
    Vec sum;
  };
  std::map<std::vector<int>, Bin> bins;
  for (Index i = 0; i < X.rows(); ++i) {
    std::vector<int> key(static_cast<Size>(X.cols()));
    for (Index j = 0; j < X.cols(); ++j)
      key[static_cast<Size>(j)] = static_cast<int>(std::floor(X(i, j) / bandwidth));
    Bin& bin = bins[key];
    if (bin.sum.empty()) bin.sum.assign(static_cast<Size>(X.cols()), 0);
    ++bin.count;
    for (Index j = 0; j < X.cols(); ++j) bin.sum[static_cast<Size>(j)] += X(i, j);
  }
  Index max_count = 0;
  for (const auto& entry : bins) max_count = std::max(max_count, entry.second.count);
  const Index threshold = std::min<Index>(min_bin_freq, max_count);
  Index n_seeds = 0;
  for (const auto& entry : bins) n_seeds += entry.second.count >= threshold ? 1 : 0;
  Mat seeds(n_seeds, X.cols());
  Index row = 0;
  for (const auto& entry : bins) {
    const Bin& bin = entry.second;
    if (bin.count < threshold) continue;
    for (Index j = 0; j < X.cols(); ++j)
      seeds(row, j) = bin.sum[static_cast<Size>(j)] / static_cast<Real>(bin.count);
    ++row;
  }
  return seeds;
}

/// Runs the flat-kernel mean shift descent for every seed. Returns the
/// converged modes (one row per seed) and the number of sweeps performed.
Mat mean_shift_descent(const Mat& X, const Mat& seeds, Real bandwidth, int max_iter,
                       int& n_iter_out) {
  const Index n = X.rows();
  const Index d = X.cols();
  const Real bw2 = bandwidth * bandwidth * (1 + 1e-12);
  const Real tol = 1e-3 * bandwidth;
  const Index block = block_rows(n);
  Mat centers = seeds;
  const Index n_seeds = centers.rows();
  Vec sum(static_cast<Size>(d));
  int iter = 0;
  for (; iter < max_iter; ++iter) {
    Real max_shift = 0;
    for (Index s0 = 0; s0 < n_seeds; s0 += block) {
      const Index rows = std::min(block, n_seeds - s0);
      Mat D;
      distance::pairwise_squared_euclidean(centers.block(s0, 0, rows, d), X, D);
      for (Index r = 0; r < rows; ++r) {
        const Real* dist = D.row(r).data();
        std::fill(sum.begin(), sum.end(), 0);
        Index count = 0;
        for (Index j = 0; j < n; ++j) {
          if (dist[j] > bw2) continue;
          const Real* xj = X.row(j).data();
          for (Index c = 0; c < d; ++c) sum[static_cast<Size>(c)] += xj[c];
          ++count;
        }
        if (count == 0) continue;
        const Real inv = 1 / static_cast<Real>(count);
        Real shift = 0;
        for (Index c = 0; c < d; ++c) {
          const Real target = sum[static_cast<Size>(c)] * inv;
          const Real delta = target - centers(s0 + r, c);
          shift += delta * delta;
          centers(s0 + r, c) = target;
        }
        max_shift = std::max(max_shift, std::sqrt(shift));
      }
    }
    if (max_shift <= tol) {
      ++iter;
      break;
    }
  }
  n_iter_out = iter;
  return centers;
}

/// Merges converged modes that lie within `bandwidth` of a denser mode and
/// returns the surviving centers ordered by decreasing local density.
Mat merge_modes(const Mat& X, const Mat& modes, Real bandwidth) {
  const Index n = X.rows();
  const Index d = X.cols();
  const Index m = modes.rows();
  const Real bw2 = bandwidth * bandwidth * (1 + 1e-12);
  const Index block = block_rows(n);

  Vec intensity(static_cast<Size>(m), 0);
  for (Index s0 = 0; s0 < m; s0 += block) {
    const Index rows = std::min(block, m - s0);
    Mat D;
    distance::pairwise_squared_euclidean(modes.block(s0, 0, rows, d), X, D);
    for (Index r = 0; r < rows; ++r) {
      Index count = 0;
      const Real* dist = D.row(r).data();
      for (Index j = 0; j < n; ++j) count += dist[j] <= bw2 ? 1 : 0;
      intensity[static_cast<Size>(s0 + r)] = count;
    }
  }

  std::vector<Index> order(static_cast<Size>(m));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
    return intensity[static_cast<Size>(a)] > intensity[static_cast<Size>(b)];
  });

  std::vector<Index> kept;
  for (Index idx : order) {
    bool too_close = false;
    for (Index k : kept) {
      if (distance::squared_euclidean(modes.row(idx).data(), modes.row(k).data(), d) <= bw2) {
        too_close = true;
        break;
      }
    }
    if (!too_close) kept.push_back(idx);
  }

  Mat centers(static_cast<Index>(kept.size()), d);
  for (Size r = 0; r < kept.size(); ++r)
    std::copy_n(modes.row(kept[r]).begin(), static_cast<Size>(d), centers.row(static_cast<Index>(r)).begin());
  return centers;
}

Labels assign_labels(const Mat& X, const Mat& centers, Real bandwidth, bool cluster_all) {
  const Index n = X.rows();
  const Index d = X.cols();
  const Index k = centers.rows();
  const Real bw2 = bandwidth * bandwidth * (1 + 1e-12);
  const Index block = block_rows(n);
  Labels labels(static_cast<Size>(n), -1);
  for (Index i0 = 0; i0 < n; i0 += block) {
    const Index rows = std::min(block, n - i0);
    Mat D;
    distance::pairwise_squared_euclidean(X.block(i0, 0, rows, d), centers, D);
    for (Index r = 0; r < rows; ++r) {
      Index best = 0;
      for (Index c = 1; c < k; ++c)
        if (D(r, c) < D(r, best)) best = c;
      if (cluster_all || D(r, best) <= bw2)
        labels[static_cast<Size>(i0 + r)] = static_cast<Label>(best);
    }
  }
  return labels;
}

}  // namespace

void MeanShift::fit(const Mat& X) {
  if (X.rows() == 0 || X.cols() == 0) throw ValueError("MeanShift: empty input");
  if (!(bandwidth_ < 0) && !(bandwidth_ > 0))
    throw ValueError("MeanShift: bandwidth must be > 0 or -1");
  if (max_iter_ < 1) throw ValueError("MeanShift: max_iter must be >= 1");
  if (min_bin_freq_ < 1) throw ValueError("MeanShift: min_bin_freq must be >= 1");

  Real bandwidth = bandwidth_;
  if (bandwidth < 0) bandwidth = median_pairwise_distance(X);
  if (!(bandwidth > 0))
    throw ValueError("MeanShift: could not estimate a positive bandwidth (all samples coincide?)");

  Mat seeds = bin_seeding_ ? bin_seeds(X, bandwidth, min_bin_freq_) : X;
  if (seeds.rows() == 0) seeds = X;

  int n_iter = 0;
  const Mat modes = mean_shift_descent(X, seeds, bandwidth, max_iter_, n_iter);
  centers_ = merge_modes(X, modes, bandwidth);
  labels_ = assign_labels(X, centers_, bandwidth, cluster_all_);
  bandwidth_used_ = bandwidth;
  n_iter_ = n_iter;
  fitted_ = true;
}

Labels MeanShift::fit_predict(const Mat& X) {
  fit(X);
  return labels_;
}

Labels MeanShift::predict(const Mat& X) const {
  if (!fitted_) throw NotFittedError("mean_shift: not fitted");
  check_features(X, centers_.cols(), "mean_shift");
  return assign_labels(X, centers_, bandwidth_used_, cluster_all_);
}

ParamMap MeanShift::get_params() const {
  ParamMap p;
  p.set("bandwidth", bandwidth_);
  p.set("bin_seeding", bin_seeding_);
  p.set("cluster_all", cluster_all_);
  p.set("max_iter", max_iter_);
  p.set("min_bin_freq", min_bin_freq_);
  return p;
}

void MeanShift::set_param(const std::string& key, const ParamValue& value) {
  if (key == "bandwidth") bandwidth_ = as_real(value);
  else if (key == "bin_seeding") bin_seeding_ = as_bool(value);
  else if (key == "cluster_all") cluster_all_ = as_bool(value);
  else if (key == "max_iter") max_iter_ = as_int(value);
  else if (key == "min_bin_freq") min_bin_freq_ = as_int(value);
  else throw ValueError("mean_shift: unknown parameter '" + key + "'");
}

void MeanShift::save(BinaryWriter& w) const {
  write_all(w, bandwidth_, bin_seeding_, cluster_all_, max_iter_, min_bin_freq_, centers_, labels_,
            bandwidth_used_, n_iter_, fitted_);
}

void MeanShift::load(BinaryReader& r) {
  read_all(r, bandwidth_, bin_seeding_, cluster_all_, max_iter_, min_bin_freq_, centers_, labels_,
           bandwidth_used_, n_iter_, fitted_);
}

}  // namespace eml
