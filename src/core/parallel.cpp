#include "eml/core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace eml {
namespace {

std::atomic<int>& thread_override() {
  static std::atomic<int> value{0};
  return value;
}

std::once_flag& env_once() {
  static std::once_flag flag;
  return flag;
}

void init_from_env() {
  if (const char* s = std::getenv("EML_NUM_THREADS")) {
    const int v = std::atoi(s);
    if (v > 0) thread_override().store(v);
  }
}

int auto_threads() {
  const unsigned hc = std::thread::hardware_concurrency();
  return hc == 0 ? 1 : static_cast<int>(hc);
}

// Below this many work items, spawning threads costs more than it saves.
constexpr Index kMinItems = 8;

}  // namespace

int num_threads() {
  std::call_once(env_once(), init_from_env);
  const int v = thread_override().load(std::memory_order_relaxed);
  return v > 0 ? v : auto_threads();
}

void set_num_threads(int n_threads) {
  std::call_once(env_once(), init_from_env);
  thread_override().store(n_threads > 0 ? n_threads : 0);
}

void parallel_for(Index n, const std::function<void(Index, Index)>& body, int n_threads) {
  if (n <= 0) return;

  thread_local bool in_region = false;
  int threads = n_threads > 0 ? n_threads : num_threads();

  if (in_region || threads <= 1 || n < kMinItems) {
    body(0, n);
    return;
  }

  threads = std::min<int>(threads, static_cast<int>(n));
  const Index chunks = std::min<Index>(static_cast<Index>(threads) * 4, n);

#ifdef _OPENMP
  // OpenMP runtime: persistent thread pool, no per-call thread creation.
  if (omp_in_parallel()) {
    body(0, n);
    return;
  }
  std::exception_ptr omp_error;
  std::mutex omp_error_mutex;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (Index chunk = 0; chunk < chunks; ++chunk) {
    try {
      const Index begin = chunk * n / chunks;
      const Index end = (chunk + 1) * n / chunks;
      body(begin, end);
    } catch (...) {
      std::lock_guard<std::mutex> lock(omp_error_mutex);
      if (!omp_error) omp_error = std::current_exception();
    }
  }
  if (omp_error) std::rethrow_exception(omp_error);
  return;
#else
  std::atomic<Index> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;

  auto worker = [&] {
    in_region = true;
    try {
      for (;;) {
        const Index chunk = next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunks) break;
        const Index begin = chunk * n / chunks;
        const Index end = (chunk + 1) * n / chunks;
        body(begin, end);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = std::current_exception();
    }
    in_region = false;
  };

  std::vector<std::thread> workers;
  workers.reserve(static_cast<Size>(threads - 1));
  for (int t = 0; t < threads - 1; ++t) workers.emplace_back(worker);

  worker();

  for (auto& w : workers) w.join();

  if (error) std::rethrow_exception(error);
#endif
}

}  // namespace eml
