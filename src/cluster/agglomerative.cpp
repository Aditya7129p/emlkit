#include "eml/cluster/agglomerative.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

#include "eml/linalg/distance.hpp"

namespace eml {
namespace {

bool known_linkage(const std::string& linkage) {
  return linkage == "ward" || linkage == "complete" || linkage == "average" ||
         linkage == "single";
}

distance::Metric parse_metric(const std::string& name) {
  if (name == "euclidean") return distance::Metric::Euclidean;
  if (name == "manhattan") return distance::Metric::Manhattan;
  if (name == "cosine") return distance::Metric::Cosine;
  if (name == "chebyshev") return distance::Metric::Chebyshev;
  throw ValueError("AgglomerativeClustering: unknown metric '" + name + "'");
}

/// Lance-Williams distance between the merged cluster (i, j) and cluster k.
/// For ward linkage the distances are squared euclidean ones.
Real lance_williams(const std::string& linkage, Real d_ik, Real d_jk, Real d_ij, Index size_i,
                    Index size_j, Index size_k) {
  const Real ni = static_cast<Real>(size_i);
  const Real nj = static_cast<Real>(size_j);
  const Real nk = static_cast<Real>(size_k);
  if (linkage == "ward")
    return ((ni + nk) * d_ik + (nj + nk) * d_jk - nk * d_ij) / (ni + nj + nk);
  if (linkage == "complete") return std::max(d_ik, d_jk);
  if (linkage == "average") return (ni * d_ik + nj * d_jk) / (ni + nj);
  return std::min(d_ik, d_jk);  // single
}

}  // namespace

void AgglomerativeClustering::fit(const Mat& X) {
  const Index n = X.rows();
  if (n == 0 || X.cols() == 0) throw ValueError("AgglomerativeClustering: empty input");
  if (n_clusters_ < 1 || n_clusters_ > n)
    throw ValueError("AgglomerativeClustering: n_clusters must be between 1 and n_samples");
  if (!known_linkage(linkage_))
    throw ValueError("AgglomerativeClustering: unknown linkage '" + linkage_ + "'");
  const distance::Metric metric = parse_metric(metric_);
  if (linkage_ == "ward" && metric_ != "euclidean")
    throw ValueError("AgglomerativeClustering: ward linkage requires the euclidean metric");

  Mat dist;
  distance::pairwise_distances(X, X, dist, metric);
  if (linkage_ == "ward")
    for (Index i = 0; i < dist.size(); ++i) dist[i] *= dist[i];

  constexpr Real kInf = std::numeric_limits<Real>::infinity();
  std::vector<Index> cluster_size(static_cast<Size>(n), 1);
  std::vector<char> active(static_cast<Size>(n), 1);
  std::vector<Index> point_cluster(static_cast<Size>(n));
  std::iota(point_cluster.begin(), point_cluster.end(), Index(0));
  std::vector<Index> node_id(static_cast<Size>(n));
  std::iota(node_id.begin(), node_id.end(), Index(0));
  std::vector<Index> nn(static_cast<Size>(n), -1);
  std::vector<Real> nn_dist(static_cast<Size>(n), kInf);

  auto refresh = [&](Index i) {
    nn[static_cast<Size>(i)] = -1;
    nn_dist[static_cast<Size>(i)] = kInf;
    for (Index j = 0; j < n; ++j) {
      if (j == i || !active[static_cast<Size>(j)]) continue;
      const Real d = dist(i, j);
      if (d < nn_dist[static_cast<Size>(i)]) {
        nn_dist[static_cast<Size>(i)] = d;
        nn[static_cast<Size>(i)] = j;
      }
    }
  };
  for (Index i = 0; i < n; ++i) refresh(i);

  const Index n_merges = n - n_clusters_;
  children_ = Mat(n_merges, 2);
  merge_distances_.assign(static_cast<Size>(n_merges), 0);
  Index next_node = n;
  for (Index step = 0; step < n_merges; ++step) {
    // Closest active pair from the nearest-neighbour cache.
    Index i = -1;
    Real best = kInf;
    for (Index a = 0; a < n; ++a) {
      if (!active[static_cast<Size>(a)]) continue;
      if (nn_dist[static_cast<Size>(a)] < best) {
        best = nn_dist[static_cast<Size>(a)];
        i = a;
      }
    }
    const Index j = nn[static_cast<Size>(i)];
    children_(step, 0) = static_cast<Real>(node_id[static_cast<Size>(i)]);
    children_(step, 1) = static_cast<Real>(node_id[static_cast<Size>(j)]);
    merge_distances_[static_cast<Size>(step)] = best;

    // Merge j into i and apply the Lance-Williams update.
    const Index si = cluster_size[static_cast<Size>(i)];
    const Index sj = cluster_size[static_cast<Size>(j)];
    const Real dij = dist(i, j);
    for (Index k = 0; k < n; ++k) {
      if (!active[static_cast<Size>(k)] || k == i || k == j) continue;
      const Real d = lance_williams(linkage_, dist(i, k), dist(j, k), dij, si, sj,
                                    cluster_size[static_cast<Size>(k)]);
      dist(i, k) = d;
      dist(k, i) = d;
    }
    cluster_size[static_cast<Size>(i)] += sj;
    active[static_cast<Size>(j)] = 0;
    node_id[static_cast<Size>(i)] = next_node++;
    for (Index p = 0; p < n; ++p)
      if (point_cluster[static_cast<Size>(p)] == j) point_cluster[static_cast<Size>(p)] = i;

    // Repair the nearest-neighbour cache.
    for (Index k = 0; k < n; ++k) {
      if (!active[static_cast<Size>(k)] || k == i) continue;
      if (nn[static_cast<Size>(k)] == i || nn[static_cast<Size>(k)] == j) {
        refresh(k);
      } else if (dist(k, i) < nn_dist[static_cast<Size>(k)]) {
        nn[static_cast<Size>(k)] = i;
        nn_dist[static_cast<Size>(k)] = dist(k, i);
      }
    }
    refresh(i);
  }

  labels_.assign(static_cast<Size>(n), -1);
  std::vector<int> remap(static_cast<Size>(n), -1);
  int next_label = 0;
  for (Index p = 0; p < n; ++p) {
    const Index root = point_cluster[static_cast<Size>(p)];
    if (remap[static_cast<Size>(root)] < 0) remap[static_cast<Size>(root)] = next_label++;
    labels_[static_cast<Size>(p)] = remap[static_cast<Size>(root)];
  }
  fitted_ = true;
}

ParamMap AgglomerativeClustering::get_params() const {
  ParamMap p;
  p.set("n_clusters", n_clusters_);
  p.set("linkage", linkage_);
  p.set("metric", metric_);
  return p;
}

void AgglomerativeClustering::set_param(const std::string& key, const ParamValue& value) {
  if (key == "n_clusters") n_clusters_ = as_int(value);
  else if (key == "linkage") linkage_ = as_string(value);
  else if (key == "metric") metric_ = as_string(value);
  else throw ValueError("agglomerative_clustering: unknown parameter '" + key + "'");
}

void AgglomerativeClustering::save(BinaryWriter& w) const {
  write_all(w, n_clusters_, linkage_, metric_, labels_, children_, merge_distances_, fitted_);
}

void AgglomerativeClustering::load(BinaryReader& r) {
  read_all(r, n_clusters_, linkage_, metric_, labels_, children_, merge_distances_, fitted_);
}

}  // namespace eml
