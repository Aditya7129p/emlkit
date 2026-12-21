# Examples on real data

Runnable programs that train real models on small, classic datasets. The data
ships in `examples/data/` (see [its README](../examples/data/README.md) for
provenance), so everything works offline and reproducibly.

## Datasets

| File | Rows | Features | Target | Task |
|---|---|---|---|---|
| `iris.csv` | 150 | 4 | `species` (3 classes) | classification |
| `wine.csv` | 178 | 13 | `cultivar` (3 classes) | classification |
| `diabetes.csv` | 442 | 10 | `progression` | regression |
| `breast_cancer.csv` | 569 | 30 | `diagnosis` (2 classes) | classification |

Regenerate them at any time with `python3 scripts/export_datasets.py`
(requires numpy + scikit-learn; the C++ examples do not need Python).

## Building and running

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

CMake globs `examples/*.cpp`, so every example becomes its own executable named
`eml_example_<file>`. Run them from the repository root (the default data paths
are relative), or pass a CSV path explicitly:

```bash
./build/eml_example_real_iris
./build/eml_example_real_iris /path/to/other.csv
```

## What each example shows

| Executable | Source | Demonstrates |
|---|---|---|
| `eml_example_blobs_forest` | `blobs_forest.cpp` | random forest on synthetic blobs - no data files needed |
| `eml_example_real_iris` | `real_iris.cpp` | `load_dataset`, holdout split, decision tree, classification report, cross-validated forest, feature importances |
| `eml_example_real_wine` | `real_wine.cpp` | why feature scaling matters, `ClassifierPipeline`, `SavedModel` save/load deployment |
| `eml_example_real_diabetes` | `real_diabetes.cpp` | regression, alpha tuning by cross validation, ridge vs gradient boosting |
| `eml_example_real_cancer` | `real_cancer.cpp` | supervised feature selection (`SelectKBest`) vs all features |
| `eml_example_pipeline_workflow` | `pipeline_workflow.cpp` | CSV -> split -> scaler+PCA+logistic pipeline -> CV |
| `eml_example_regression_boosting` | `regression_boosting.cpp` | gradient boosting vs linear regression |
| `eml_example_tensor_xor` | `tensor_xor.cpp` | autograd tensor, layers, SGD optimizer |
| `eml_example_http_inference_server` | `http_inference_server.cpp` | serve a `.eml` model over HTTP (see [integration.md](integration.md)) |
| `eml_example_compare_sklearn` | `compare_sklearn.cpp` | the C++ side of the scikit-learn comparison harness |

There is also a pure CLI walkthrough: [`examples/real_data_cli.sh`](../examples/real_data_cli.sh).

## Walkthrough: Iris (`real_iris.cpp`)

The smallest complete workflow: read a CSV, train, evaluate, cross-validate.

```cpp
const Dataset data = load_dataset("examples/data/iris.csv", "species");
const auto [train, test] = train_test_split(data, 0.3, true, 42);

DecisionTreeClassifier tree;
tree.set_param("max_depth", 3);
tree.fit(train.X, train.y_class);
const Labels pred = tree.predict(test.X);
std::cout << metrics::classification_report(test.y_class, pred).accuracy;
```

Output:

```
iris: 150 samples x 4 features
classes: setosa versicolor virginica

split: 105 train / 45 test

decision tree (max_depth=3):
  accuracy: 0.955556  macro f1: 0.953004
  setosa: precision 0.947368  recall 1  f1 0.972973
  versicolor: precision 1  recall 0.857143  f1 0.923077
  virginica: precision 0.928571  recall 1  f1 0.962963

random forest 5-fold cv accuracy: 0.96 +/- 0.038873
feature importances:
  sepal_length_cm: 0.0905298
  sepal_width_cm: 0.020321
  petal_length_cm: 0.421567
  petal_width_cm: 0.467582
```

Takeaways: petal measurements carry almost all the signal, and the
cross-validated forest reports a mean +/- spread instead of a single holdout
number.

## Walkthrough: Wine (`real_wine.cpp`)

Shows the effect of preprocessing and how to ship a model.

```
wine: 178 samples x 13 features, 3 cultivars

SVC on raw features:        0.698113
SVC after StandardScaler:   0.981132  (macro f1 0.980247)

reloaded 'classifier_pipeline' from /tmp/opencode/wine_svc.eml
first 10 predictions: cultivar_0 cultivar_0 ...
```

RBF SVC is not scale invariant - raw chemical measurements have wildly
different units, and scaling lifts accuracy from 70% to 98% on this split.

The second half is the deployment story:

```cpp
SavedModel("classification", encoder, std::move(pipeline)).save(model_path);
const SavedModel loaded = SavedModel::load(model_path);
const Labels predictions = loaded.predict_labels(read_csv(path));
```

`SavedModel` stores the estimator **and** the column encoding learned from the
training table, so a new CSV is featurized exactly like the training data.

## Walkthrough: Diabetes (`real_diabetes.cpp`)

A regression dataset (no class labels):

```
diabetes: 442 samples x 10 features (target: disease progression)
split: 332 train / 110 test

  ridge alpha=0: cv r2 0.471735 +/- 0.0355827
  ...
  best alpha: 0

holdout performance:
  ridge: r2 0.53292  rmse 52.5213  mae 42.0135
  gradient boosting: r2 0.445495  rmse 57.2259  mae 47.0081
```

`cross_val_score` is reused to pick `alpha`; on this small dataset the linear
model generalizes better than the boosted trees.

## Walkthrough: Breast cancer (`real_cancer.cpp`)

Feature selection with a supervised score:

```
breast cancer: 569 samples x 30 features

logistic regression, all 30 features:     accuracy 0.971831
top 10 features: worst_concave_points, mean_concave_points, ...
logistic regression, 10 selected features: accuracy 0.908451
```

Here dropping 20 features costs accuracy - a reminder that selection is a
trade-off (simplicity and speed vs score) and should be validated, not assumed.

## CLI walkthrough

No C++ required - `examples/real_data_cli.sh` drives the `eml` binary:

```bash
./build/eml train --data examples/data/iris.csv --target species \
    --model random_forest_classifier --params "n_estimators=150" --cv 5
./build/eml inspect --model model.eml
./build/eml eval --model model.eml --data examples/data/iris.csv
./build/eml predict --model model.eml --data examples/data/iris.csv --proba --output preds.csv
./build/eml gridsearch --data examples/data/iris.csv --target species \
    --model logistic_regression --grid "C=0.01,0.1,1,10"
```

`train` prints a profile (fit time, inference latency, model size, peak RSS,
complexity) and writes a `.eml` file that `predict`/`eval`/`inspect` consume.

## Using your own data

The loaders accept CSV, TSV and Parquet. Column handling is automatic:

- numeric columns become features;
- categorical feature columns are one-hot encoded;
- a categorical target becomes the class label, a numeric target regression;
- missing numeric values become `NaN` - run them through `SimpleImputer`
  first if your model needs complete data;
- integer-looking class labels can be forced with `--task classification` on
  the CLI, or `EncodeOptions::force_classification` in C++.

## Adding an example

Drop a `.cpp` file into `examples/`, rebuild, and CMake creates
`eml_example_<name>` automatically. Keep examples self-contained and short,
and add a row to the table above.
