#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "eml/core/types.hpp"

namespace eml {

inline std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/// Fast, high quality PRNG (xoshiro256++). Not thread safe: give every thread
/// its own instance (estimators derive per-worker seeds from random_state).
class Rng {
 public:
  explicit Rng(std::uint64_t seed = 42) { reseed(seed); }

  void reseed(std::uint64_t seed) {
    for (auto& s : state_) s = splitmix64(seed);
    have_normal_ = false;
  }

  std::uint64_t next_u64() {
    const std::uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
  }

  /// Uniform in [0, 1).
  double uniform() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }

  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }

  /// Uniform integer in [0, n).
  int uniform_int(int n) { return static_cast<int>(next_u64() % static_cast<std::uint64_t>(n)); }

  bool bernoulli(double p) { return uniform() < p; }

  /// Standard normal (Box-Muller with cached second value).
  double normal() {
    if (have_normal_) {
      have_normal_ = false;
      return normal_cache_;
    }
    double u1;
    do {
      u1 = uniform();
    } while (u1 <= 0.0);
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 6.283185307179586476925 * u2;
    normal_cache_ = r * std::sin(theta);
    have_normal_ = true;
    return r * std::cos(theta);
  }

  template <class T>
  void shuffle(std::vector<T>& v) {
    for (Size i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<Size>(uniform_int(static_cast<int>(i)))]);
  }

  std::vector<int> permutation(int n) {
    std::vector<int> p(static_cast<Size>(n));
    std::iota(p.begin(), p.end(), 0);
    shuffle(p);
    return p;
  }

  /// k indices out of n, with or without replacement.
  std::vector<int> choice(int n, int k, bool replace = false) {
    if (!replace) {
      auto p = permutation(n);
      p.resize(static_cast<Size>(k));
      return p;
    }
    std::vector<int> out(static_cast<Size>(k));
    for (auto& v : out) v = uniform_int(n);
    return out;
  }

 private:
  static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

  std::uint64_t state_[4]{};
  bool have_normal_ = false;
  double normal_cache_ = 0.0;
};

/// Turns a user supplied random_state into a concrete seed.
/// A negative value means "non deterministic".
inline std::uint64_t resolve_seed(std::int64_t random_state) {
  if (random_state >= 0) return static_cast<std::uint64_t>(random_state);
  static std::atomic<std::uint64_t> counter{0};
  const auto now = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return now ^ (counter.fetch_add(0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL);
}

}  // namespace eml
