# Command line interface

The `eml` executable (CMake target `eml_cli`, output name `eml`) exposes the
library's models, backends and training/evaluation workflows without writing
C++.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target eml_cli
./build/eml help
```

## Sample data

The examples below use two small CSV files. Create them once:

```bash
cat > data.csv <<'EOF'
sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,setosa
4.9,3.0,1.4,0.2,setosa
4.7,3.2,1.3,0.2,setosa
5.0,3.6,1.4,0.2,setosa
4.6,3.4,1.4,0.3,setosa
5.4,3.9,1.7,0.4,setosa
5.7,2.8,4.1,1.3,versicolor
5.8,2.7,4.1,1.0,versicolor
5.4,3.0,4.5,1.5,versicolor
5.7,2.9,4.2,1.3,versicolor
5.1,2.5,3.0,1.1,versicolor
5.6,2.8,4.9,2.0,versicolor
6.3,3.3,6.0,2.5,virginica
5.8,2.7,5.1,1.9,virginica
7.1,3.0,5.9,2.1,virginica
6.3,2.9,5.6,1.8,virginica
6.5,3.0,5.8,2.2,virginica
7.6,3.0,6.6,2.1,virginica
5.9,3.2,4.8,1.8,virginica
6.7,3.1,5.6,2.4,virginica
5.6,3.0,4.5,1.5,versicolor
5.9,3.0,4.2,1.5,versicolor
6.4,3.2,5.3,2.3,virginica
6.1,2.8,4.7,1.2,versicolor
EOF

cat > regression.csv <<'EOF'
x1,x2,price
1.0,2.0,10.5
2.0,1.0,12.0
3.0,4.0,19.5
4.0,3.0,24.0
5.0,2.0,27.5
6.0,5.0,38.0
7.0,1.0,33.0
8.0,6.0,48.5
9.0,4.0,46.0
10.0,3.0,49.5
11.0,7.0,62.0
12.0,5.0,61.5
EOF
```

Supported table formats: `.csv` (comma), `.tsv`/`.tab` (tab),
`.parquet`/`.pq`.

## Global conventions

- Every command accepts `--backend cpu|cuda|opencl` (alias `gpu` for `cuda`).
  Switching to a backend that is not available throws `NotSupportedError`.
- `eml help` and `eml <command> --help` print the help text.
- `eml version` (or `eml --version`) prints the version, active backend and
  thread count.
- Errors are printed to stderr as `error: <message>` and the process exits with
  status 1.
- `--seed N` seeds data splits and cross-validation shuffling. Model-internal
  randomness is controlled by the model's own `random_state` parameter passed
  through `--params`.
- `--params "key=value,key=value"` values are auto-typed: `true`/`false` are
  booleans, integers are ints, decimals are doubles, the rest are strings.
- `--scoring` defaults to `accuracy` for classification and `r2` for regression.

## `list-models`

Lists every registered model, sorted by id, with its current parameters.

```bash
./build/eml list-models
```

```
adaboost_classifier
    learning_rate=1, n_estimators=50, random_state=-1
...
ridge
    alpha=1, fit_intercept=true
...
```

Options: none.

## `backends`

Shows every compiled-in backend with its device name, ISA and availability,
then the active backend and the thread count.

```bash
./build/eml backends
```

```
cuda    no CUDA device  [n/a]  unavailable
opencl  no OpenCL device  [n/a]  unavailable
cpu     Intel(R) Core(TM) Ultra 5 225H  [avx2+fma]  available
active backend: cpu
threads: 14
```

Options: none.

## `info`

Shows the type, complexity note and parameter defaults of one model.

```bash
./build/eml info --model ridge
```

```
model: ridge
type: regressor
complexity: O(n*p^2 + p^3) (or dual O(p^3 + n^2 p))
parameters:
  alpha = 1
  fit_intercept = true
```

Options:

| Option | Required | Meaning |
|---|---|---|
| `--model NAME` | yes | registry id |

## `train`

Fits a classifier or regressor, evaluates it on a holdout split, optionally
cross-validates, prints a profile and saves a `SavedModel` (estimator plus table
encoding).

```bash
./build/eml train --data data.csv --target species \
  --model random_forest_classifier --params "n_estimators=100,random_state=0" \
  --test-size 0.25 --cv 5 --output iris.eml
```

```
dataset:  24 samples, 4 features, 3 classes (target 'species')
backend:  cpu (Intel(R) Core(TM) Ultra 5 225H, avx2+fma)
fit:      0.0123 s on 18 samples
holdout evaluation (6 samples):
accuracy:  0.833333
precision: 0.888889 (macro)
recall:    0.833333 (macro)
f1:        0.833333 (macro)
log loss:  0.421123
confusion matrix (rows = true, cols = predicted):
              setosa versicolor virginica
  setosa        2    0        0
  versicolor    1    1        0
  virginica     0    1        1
profile: random_forest_classifier  (24 samples, 4 features)
  fit time        : 12.3 ms
  predict time    : 0.2 ms (33.3 us/sample)
  throughput      : 30000 samples/s
  model size      : 42.1 KB
  peak RSS        : 7.2 MB
  complexity      : O(trees * n log n * max_features)
saved:    iris.eml
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data FILE` | required | CSV/TSV/Parquet table |
| `--target COL` | required | target column |
| `--model NAME` | required | registry id |
| `--params "k=v,..."` | empty | hyperparameters |
| `--output FILE` | `model.eml` | where the `SavedModel` is written |
| `--test-size F` | `0.25` | holdout fraction; `0` disables holdout evaluation |
| `--cv N` | `0` | cross-validation folds after fitting |
| `--scoring NAME` | accuracy / r2 | metric for `--cv` |
| `--seed N` | `-1` | split and CV seed |
| `--task TYPE` | auto | `classification` forces a numeric target to classes |
| `--backend NAME` | active | execution backend |
| `--no-save` | off | do not write a model file |

Notes:

- Only `Classifier` and `Regressor` models are accepted; transformers and
  unsupervised models are rejected.
- A categorical target (or `--task classification`) trains a classifier; a
  numeric target trains a regressor.
- The saved `.eml` file contains the estimator and the `DataEncoder`, so
  `predict`/`eval` can consume raw tables.

## `predict`

Loads a `SavedModel` and writes predictions for a table.

```bash
./build/eml predict --model iris.eml --data data.csv --output predictions.csv --proba
```

```
wrote 24 predictions to predictions.csv
```

```
prediction,proba_setosa,proba_versicolor,proba_virginica
setosa,0.99,0.01,0
...
```

Without `--output` the CSV is printed to stdout.

Options:

| Option | Required | Meaning |
|---|---|---|
| `--model FILE` | yes | `.eml` file written by `train`/`gridsearch` |
| `--data FILE` | yes | table to predict |
| `--output FILE` | no | output CSV (default stdout) |
| `--proba` | no | add class probability columns (classifiers) |

Classifier predictions are written as the original class names; regressor
predictions are numeric.

## `eval`

Like `predict`, but prints metrics instead of writing a file. The input table
must contain the target column used at training time.

```bash
./build/eml eval --model iris.eml --data data.csv
```

Options: `--model FILE`, `--data FILE` (both required).

## `inspect`

Shows what a saved model file contains: estimator id, task, target, feature
names, classes, parameters and complexity.

```bash
./build/eml inspect --model iris.eml
```

```
file:      iris.eml
estimator: random_forest_classifier
task:      classification
target:    species
features:  4
  - sepal_length
  - sepal_width
  - petal_length
  - petal_width
classes:   setosa, versicolor, virginica
params:    bootstrap=true, max_bins=256, max_depth=-1, ...
complexity: O(trees * n log n * max_features)
```

Options: `--model FILE` (required).

## `crossval`

Runs k-fold cross validation on a table without saving a model. Classifiers use
stratified folds, regressors plain k-fold.

```bash
./build/eml crossval --data data.csv --target species --model svc --cv 5 --params "C=10"
```

```
cross-validation (accuracy): 0.916667 0.875 0.916667 0.958333 0.875
  mean: 0.908333 +/- 0.0333333
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data FILE` | required | table |
| `--target COL` | required | target column |
| `--model NAME` | required | registry id |
| `--cv N` | `5` | folds |
| `--params "k=v,..."` | empty | hyperparameters |
| `--scoring NAME` | accuracy / r2 | metric |
| `--seed N` | `-1` | fold shuffling seed |

## `gridsearch`

Exhaustive hyperparameter search with cross validation; saves the best model as
a `SavedModel`.

```bash
./build/eml gridsearch --data data.csv --target species \
  --model logistic_regression --grid "C=0.1,1,10" --cv 5 --output best.eml
```

```
grid search (accuracy, 5 folds):
  #1  0.95 +/- 0.04  C=10
  #2  0.93 +/- 0.05  C=1
  #3  0.90 +/- 0.06  C=0.1
best params: C=10
best cv score: 0.95
saved best model to best.eml
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data`, `--target`, `--model` | required | as in `crossval` |
| `--grid "k=v1,v2;..."` | required | parameter grid; `;` separates parameters, `,` separates values |
| `--cv N` | `5` | folds |
| `--params "k=v,..."` | empty | fixed parameters applied to every candidate |
| `--scoring NAME` | accuracy / r2 | metric |
| `--seed N` | `-1` | CV seed |
| `--output FILE` | `best_model.eml` | saved best model |

Regression example:

```bash
./build/eml gridsearch --data regression.csv --target price --model ridge \
  --grid "alpha=0.0,0.1,1,10" --cv 3
```

## `randomsearch`

Same as `gridsearch`, but samples `--n-iter` distinct combinations from the grid
instead of evaluating all of them.

```bash
./build/eml randomsearch --data data.csv --target species \
  --model random_forest_classifier \
  --grid "n_estimators=20,50;max_depth=2,4" --n-iter 4 --cv 5
```

Options: all `gridsearch` options plus:

| Option | Default | Meaning |
|---|---|---|
| `--n-iter N` | `10` | sampled combinations (all of them when the grid is smaller) |

The sampling is deterministic for a fixed `--seed`.

## Quick reference

| Command | Purpose |
|---|---|
| `eml list-models` | list registry ids and defaults |
| `eml backends` | show backends, active backend, threads |
| `eml info --model NAME` | show one model's type and parameters |
| `eml train ...` | fit, evaluate, profile and save |
| `eml predict ...` | apply a saved model to a table |
| `eml eval ...` | metrics of a saved model on a labeled table |
| `eml inspect --model FILE` | summarize a saved model |
| `eml crossval ...` | k-fold score without saving |
| `eml gridsearch ...` | exhaustive search, save the best |
| `eml randomsearch ...` | sampled search, save the best |
