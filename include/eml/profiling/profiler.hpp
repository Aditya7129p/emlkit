#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "eml/core/types.hpp"

namespace eml {

class Configurable;

/// Current resident set size of the process in bytes (0 when unknown).
std::uint64_t current_rss_bytes();
/// Peak resident set size of the process in bytes (0 when unknown).
std::uint64_t peak_rss_bytes();

/// Wall-clock stage timer.
class Profiler {
 public:
  void start(const std::string& stage);
  /// Stops a stage and returns its duration in seconds.
  double stop(const std::string& stage);
  double elapsed(const std::string& stage) const;
  bool has(const std::string& stage) const;
  const std::vector<std::pair<std::string, double>>& entries() const { return entries_; }
  void reset();

 private:
  using Clock = std::chrono::steady_clock;
  std::vector<std::pair<std::string, double>> entries_;
  std::vector<std::pair<std::string, Clock::time_point>> running_;
};

/// End-to-end profile of a fitted model.
struct ModelProfile {
  std::string model;
  Index n_samples = 0;
  Index n_features = 0;
  double fit_seconds = 0;
  double predict_seconds = 0;
  double predict_us_per_sample = 0;
  double throughput_samples_per_sec = 0;
  std::uint64_t model_bytes = 0;  // serialized size (0 when not persistable)
  std::uint64_t peak_rss = 0;
  std::string complexity;  // rough expected cost
};

/// Multi-line human readable report.
std::string format_profile(const ModelProfile& profile);

/// Measures the serialized size of a model (writes it to memory).
std::uint64_t model_size_bytes(const Configurable& model);

/// Rough complexity note for a registered model name.
std::string complexity_note(const std::string& model_name);

}  // namespace eml
