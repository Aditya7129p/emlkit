#pragma once

#include <functional>

#include "eml/core/types.hpp"

namespace eml {

/// Number of worker threads used by parallel primitives. Defaults to the
/// hardware concurrency, can be overridden with the EML_NUM_THREADS environment
/// variable or set_num_threads().
int num_threads();

/// Override the thread count (0 restores the automatic default).
void set_num_threads(int n_threads);

/// Runs body(begin, end) over chunks of [0, n) on multiple threads.
///
/// * The range is split dynamically into chunks, so imbalanced work is fine.
/// * Nested calls (from inside a parallel region) execute serially, which
///   avoids oversubscription and deadlocks.
/// * `body` must be safe to run concurrently on disjoint ranges and must not
///   throw. Exceptions from a worker are captured and rethrown by the caller.
void parallel_for(Index n, const std::function<void(Index, Index)>& body,
                  int n_threads = 0);

}  // namespace eml
