#!/usr/bin/env bash
# CLI walkthrough on the real iris dataset: train, inspect, evaluate, predict
# and tune a model without writing any C++.
#
#   examples/real_data_cli.sh        (run from the repository root)
set -euo pipefail

cd "$(dirname "$0")/.."
BIN=./build/eml
DATA=examples/data/iris.csv
WORKDIR=/tmp/opencode/eml_cli_example
mkdir -p "$WORKDIR"

if [ ! -x "$BIN" ]; then
  echo "building the CLI"
  cmake --build build --target eml_cli > /dev/null
fi

echo "== 1. train (with 5-fold cross validation) =="
"$BIN" train --data "$DATA" --target species --model random_forest_classifier \
  --params "n_estimators=150,random_state=0" --cv 5 --output "$WORKDIR/iris.eml" --seed 0

echo
echo "== 2. inspect the saved model =="
"$BIN" inspect --model "$WORKDIR/iris.eml"

echo
echo "== 3. evaluate on the training file (optimistic - it was trained on it) =="
"$BIN" eval --model "$WORKDIR/iris.eml" --data "$DATA" | sed -n '1,6p'

echo
echo "== 4. predict with probabilities =="
"$BIN" predict --model "$WORKDIR/iris.eml" --data "$DATA" \
  --output "$WORKDIR/predictions.csv" --proba
head -4 "$WORKDIR/predictions.csv"

echo
echo "== 5. tune hyperparameters by grid search =="
"$BIN" gridsearch --data "$DATA" --target species --model logistic_regression \
  --grid "C=0.01,0.1,1,10" --cv 5 --output "$WORKDIR/iris_tuned.eml" | tail -4

echo
echo "artifacts in $WORKDIR"
