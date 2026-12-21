#include "eml/profiling/profiler.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

#include "eml/data/binary.hpp"
#include "eml/model/model.hpp"

namespace eml {
namespace {

std::uint64_t read_status_value(const char* key) {
#if defined(__linux__)
  std::ifstream status("/proc/self/status");
  std::string line;
  const std::string prefix = key;
  while (std::getline(status, line)) {
    if (line.rfind(prefix, 0) == 0) {
      std::istringstream is(line.substr(prefix.size()));
      std::uint64_t kb = 0;
      is >> kb;
      return kb * 1024;
    }
  }
#else
  (void)key;
#endif
  return 0;
}

std::string human_bytes(std::uint64_t bytes) {
  if (bytes == 0) return "n/a";
  const char* units[] = {"B", "KB", "MB", "GB"};
  double value = static_cast<double>(bytes);
  int unit = 0;
  while (value >= 1024 && unit < 3) {
    value /= 1024;
    ++unit;
  }
  std::ostringstream os;
  os << std::fixed << std::setprecision(value < 10 ? 2 : 1) << value << " " << units[unit];
  return os.str();
}

}  // namespace

std::uint64_t current_rss_bytes() { return read_status_value("VmRSS:"); }

std::uint64_t peak_rss_bytes() { return read_status_value("VmHWM:"); }

void Profiler::start(const std::string& stage) {
  running_.emplace_back(stage, Clock::now());
}

double Profiler::stop(const std::string& stage) {
  const auto now = Clock::now();
  for (Size i = running_.size(); i > 0; --i) {
    if (running_[i - 1].first == stage) {
      const double seconds = std::chrono::duration<double>(now - running_[i - 1].second).count();
      running_.erase(running_.begin() + static_cast<std::ptrdiff_t>(i - 1));
      entries_.emplace_back(stage, seconds);
      return seconds;
    }
  }
  throw ValueError("Profiler: stage '" + stage + "' was not started");
}

double Profiler::elapsed(const std::string& stage) const {
  for (const auto& [name, seconds] : entries_)
    if (name == stage) return seconds;
  return 0;
}

bool Profiler::has(const std::string& stage) const {
  for (const auto& [name, seconds] : entries_)
    if (name == stage) return true;
  return false;
}

void Profiler::reset() {
  entries_.clear();
  running_.clear();
}

std::uint64_t model_size_bytes(const Configurable& model) {
  try {
    std::ostringstream buffer;
    BinaryWriter writer(buffer);
    model.save(writer);
    return static_cast<std::uint64_t>(buffer.str().size());
  } catch (const std::exception&) {
    return 0;
  }
}

std::string complexity_note(const std::string& model_name) {
  auto starts = [&](const char* prefix) { return model_name.rfind(prefix, 0) == 0; };
  if (starts("linear_regression")) return "O(n*p^2 + p^3)";
  if (starts("ridge")) return "O(n*p^2 + p^3) (or dual O(p^3 + n^2 p))";
  if (starts("lasso") || starts("elastic_net")) return "O(iter*n*p)";
  if (starts("logistic_regression")) return "O(lbfgs_iters * n*p*k)";
  if (starts("svc") || starts("svr")) return "O(n^2 * d) per kernel eval (cached)";
  if (starts("linear_svc")) return "O(iter*n*p)";
  if (starts("decision_tree")) return "O(n*p*log(bins)*depth)";
  if (starts("random_forest") || starts("extra_trees")) return "O(trees * n log n * max_features)";
  if (starts("gradient_boosting")) return "O(estimators * depth * n * max_features)";
  if (starts("adaboost")) return "O(estimators * n * max_features)";
  if (starts("isolation_forest")) return "O(trees * max_samples * log(max_samples))";
  if (starts("sgd")) return "O(epochs*n*p)";
  if (starts("kmeans")) return "O(n_init * iters * n*k*d)";
  if (starts("dbscan")) return "O(n^2*d) worst case";
  if (starts("agglomerative")) return "O(n^2) memory, O(n^2..n^3) time";
  if (starts("gaussian_mixture")) return "O(iters * n * k * d^2)";
  if (starts("pca")) return "O(n*p^2) or dual O(p*n^2)";
  if (starts("nmf")) return "O(iters * n*p*k)";
  if (starts("truncated_svd")) return "O(n*p*k) per iteration";
  if (starts("mlp")) return "O(epochs * n * sum(layer_i * layer_i+1))";
  if (starts("gaussian_process")) return "O(n^3) fit, O(n^2) per prediction";
  if (starts("kneighbors")) return "O(n_train * n_query * d) brute force";
  if (starts("gaussian_nb") || starts("multinomial_nb") || starts("bernoulli_nb"))
    return "O(n*p*k)";
  if (starts("lda")) return "O(n*p^2 + p^3)";
  if (starts("qda")) return "O(k*p^3 + n*p^2)";
  if (starts("variance_threshold") || starts("select_k_best") || starts("select_percentile"))
    return "O(n*p)";
  return "O(n*p)";
}

std::string format_profile(const ModelProfile& profile) {
  std::ostringstream os;
  os << "profile: " << profile.model << "  (" << profile.n_samples << " samples, "
     << profile.n_features << " features)\n";
  os << "  fit time        : " << profile.fit_seconds * 1000 << " ms\n";
  os << "  predict time    : " << profile.predict_seconds * 1000 << " ms ("
     << profile.predict_us_per_sample << " us/sample)\n";
  os << "  throughput      : " << profile.throughput_samples_per_sec << " samples/s\n";
  os << "  model size      : " << human_bytes(profile.model_bytes) << "\n";
  os << "  peak RSS        : " << human_bytes(profile.peak_rss) << "\n";
  os << "  complexity      : " << profile.complexity << "\n";
  return os.str();
}

}  // namespace eml
