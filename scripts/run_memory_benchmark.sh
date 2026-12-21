#!/usr/bin/env bash
# Fresh-process memory benchmark: one process per (dataset, model) so that
# peak RSS (VmHWM) is attributable to a single model.
#
# Output columns: dataset, model, peak_rss_mb, rss_after_fit_mb,
#                 rss_after_predict_mb, model_kb
#
# usage: scripts/run_memory_benchmark.sh [data_dir] [output_dir]
set -euo pipefail

DATA=${1:-benchmark_results/data}
OUT=${2:-benchmark_results}
BIN=./build/eml_example_memory_benchmark

if [ ! -x "$BIN" ]; then
  echo "building $BIN"
  cmake --build build --target eml_example_memory_benchmark > /dev/null
fi
mkdir -p "$OUT"
echo "dataset,model,peak_rss_mb,rss_after_fit_mb,rss_after_predict_mb,model_kb" > "$OUT/memory.csv"

run() { # dataset task model params
  "$BIN" "$DATA/$1_train.csv" "$2" "$3" "$4" "$5" >> "$OUT/memory.csv"
}

for m in logistic_regression decision_tree_classifier random_forest_classifier gradient_boosting_classifier kneighbors_classifier svc mlp_classifier; do
  case $m in
    random_forest_classifier) p="n_estimators=100,random_state=0" ;;
    gradient_boosting_classifier) p="n_estimators=100,random_state=0" ;;
    kneighbors_classifier) p="n_neighbors=5" ;;
    svc) p="C=1.0" ;;
    mlp_classifier) p="hidden_layer_sizes=100,max_iter=300,random_state=0" ;;
    *) p="" ;;
  esac
  run blobs_clf label classification "$m" "$p"
done

for m in linear_regression ridge random_forest_regressor gradient_boosting_regressor kneighbors_regressor svr mlp_regressor; do
  case $m in
    random_forest_regressor) p="n_estimators=100,random_state=0" ;;
    gradient_boosting_regressor) p="n_estimators=100,random_state=0" ;;
    kneighbors_regressor) p="n_neighbors=5" ;;
    svr) p="C=1.0" ;;
    mlp_regressor) p="hidden_layer_sizes=100,max_iter=300,random_state=0" ;;
    *) p="" ;;
  esac
  run regression target regression "$m" "$p"
done

echo "wrote $OUT/memory.csv"
column -s, -t < "$OUT/memory.csv"
