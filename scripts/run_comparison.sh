#!/usr/bin/env bash
# Reproducible C++ vs scikit-learn comparison.
#
# Runs the same models on the same CSVs in single-thread and multi-thread mode,
# with medians over repeated runs, CPU pinning (when taskset is available) and
# controlled BLAS/OpenMP thread pools.
#
# usage: scripts/run_comparison.sh [threads] [repeats] [output_dir]
set -euo pipefail

THREADS=${1:-$(nproc)}
REPEATS=${2:-3}
OUT=${3:-benchmark_results}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p "$OUT"

echo "== building (Release, native) =="
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DEML_NATIVE_OPT=ON > /dev/null
cmake --build build --target eml_example_compare_sklearn > /dev/null

echo "== generating shared datasets =="
python3 scripts/generate_datasets.py "$OUT/data" > /dev/null

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
  echo "cores: $(nproc)"
  echo "threads tested: 1 and $THREADS (pinned with taskset when available)"
  echo "repeats: $REPEATS"
  echo "compiler: $(c++ --version | head -1)"
  python3 -c "import sys, sklearn, numpy; print('python', sys.version.split()[0], '| sklearn', sklearn.__version__, '| numpy', numpy.__version__)" 2>/dev/null || echo "python/sklearn unavailable"
} > "$OUT/environment.txt"

PREFIX=()
if command -v taskset > /dev/null 2>&1 && [ "$THREADS" -le "$(nproc)" ]; then
  PREFIX=(taskset -c "0-$((THREADS - 1))")
fi

for MODE in single multi; do
  if [ "$MODE" = "single" ]; then T=1; else T=$THREADS; fi
  echo "== $MODE-thread comparison ($T threads, $REPEATS repeats) =="

  EML_NUM_THREADS=$T OMP_NUM_THREADS=$T \
    "${PREFIX[@]}" ./build/eml_example_compare_sklearn "$OUT/data" "$OUT/eml_$MODE.csv" "$REPEATS"

  EML_COMPARE_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T \
    "${PREFIX[@]}" python3 scripts/compare_sklearn.py \
      "$OUT/data" "$OUT/eml_$MODE.csv" "$OUT" "$MODE" "$REPEATS"
done

echo "== done: results in $OUT =="
ls "$OUT"
