# Estimator reference

This page documents every estimator shipped with Easy Mlearning: the class, its
registry id (the name accepted by the CLI, pipelines and model files), the main
hyperparameters with defaults, and a minimal usage example.

## Conventions

- Registry ids live in `src/model/registry.cpp`; they are the names accepted by
  `eml train --model`, `eml info --model` and `eml list-models`.
- Every estimator is `Configurable`: `get_params()`, `set_param(key, value)`,
  `clone()`, `save()`/`load()`.
- `Classifier` models train with `fit(X, y)` where `y` is `Labels` (arbitrary
  integers); `Regressor` models take a `Vec` target; `Transformer` models take
  `fit(X)` / `transform(X)`.
- In C++ examples below we assume:

  ```cpp
  #include <eml/eml.hpp>
  using namespace eml;
  // X: n x p feature matrix (Mat)
  // y: Labels for classifiers, Vec for regressors
  ```

- `--params "key=value,key=value"` on the CLI is exactly `set_param` with
  auto-typed values (`true`/`false` become bool, integers int, decimals double,
  everything else string).
- CLI snippets assume a table containing the named target column; runnable
  sample CSVs are created in [cli.md](cli.md) and [quickstart.md](quickstart.md).
- `eml train` only accepts `Classifier` and `Regressor` models. Unsupervised and
  transformer models are usable from C++/Python (through their class APIs) but
  not through `eml train`; the CLI equivalent is omitted for them.
- Some classes have a `name()` that differs from their registry id (for
  example `AgglomerativeClustering::name()` is `agglomerative_clustering` but
  the registry id is `agglomerative`). The registry id is authoritative for the
  CLI.

## Summary

| Family | Registered ids | Kinds |
|---|---|---|
| Linear models | `linear_regression`, `ridge`, `lasso`, `elastic_net`, `logistic_regression` | regressors, classifier |
| SGD | `sgd_classifier`, `sgd_regressor` | classifier, regressor |
| Decision trees | `decision_tree_classifier`, `decision_tree_regressor` | classifier, regressor |
| Ensembles | `random_forest_classifier`, `random_forest_regressor`, `extra_trees_classifier`, `extra_trees_regressor`, `gradient_boosting_classifier`, `gradient_boosting_regressor`, `adaboost_classifier`, `adaboost_regressor`, `isolation_forest` | classifiers, regressors, anomaly detection |
| SVM | `linear_svc`, `svc`, `svr`, `one_class_svm` | classifiers, regressor, outlier detection |
| Neighbors | `kneighbors_classifier`, `kneighbors_regressor` | classifier, regressor |
| Naive Bayes | `gaussian_nb`, `multinomial_nb`, `bernoulli_nb` | classifiers |
| Discriminant analysis | `lda`, `qda` | classifiers |
| Neural networks | `mlp_classifier`, `mlp_regressor` | classifier, regressor |
| Gaussian process | `gaussian_process` (class only, not registered) | regressor |
| Clustering | `kmeans`, `dbscan`, `agglomerative`, `mean_shift`, `gaussian_mixture` | transformers / unsupervised |
| Decomposition | `pca`, `kernel_pca`, `nmf`, `truncated_svd` | transformers |
| Preprocessing | `standard_scaler`, `minmax_scaler`, `maxabs_scaler`, `robust_scaler`, `normalizer`, `binarizer`, `simple_imputer`, `knn_imputer`, `label_encoder`, `one_hot_encoder`, `ordinal_encoder`, `kbins_discretizer`, `polynomial_features` | transformers / encoders |
| Feature selection | `variance_threshold`, `select_k_best`, `select_percentile` | transformers |
| Meta-estimators | `classifier_pipeline`, `regressor_pipeline`, `feature_union` | pipelines |

---

## Linear models

### LinearRegression

`linear_regression` · Regressor

Ordinary least squares with an optional intercept, solved with a QR least-squares
factorization.

| Parameter | Default | Meaning |
|---|---|---|
| `fit_intercept` | `true` | estimate an intercept term |

```cpp
LinearRegression model;
model.fit(X, y);
Vec prediction = model.predict(X);
std::cout << "intercept: " << model.intercept() << "\n";
```

```bash
eml train --data regression.csv --target price --model linear_regression
```

### Ridge

`ridge` · Regressor

L2-regularized least squares. Uses the primal formulation when
`n_features <= n_samples` and the dual one otherwise, so it stays fast for
wide data.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `1.0` | L2 penalty strength |
| `fit_intercept` | `true` | estimate an intercept term |

```cpp
Ridge model(0.5);
model.fit(X, y);
Vec prediction = model.predict(X);
```

```bash
eml train --data regression.csv --target price --model ridge --params "alpha=0.5"
```

### Lasso

`lasso` · Regressor

L1-regularized least squares via cyclic coordinate descent.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `0.01` | L1 penalty strength |
| `fit_intercept` | `true` | estimate an intercept |
| `max_iter` | `1000` | coordinate descent sweeps |
| `tol` | `1e-4` | convergence tolerance |

```cpp
Lasso model;
model.set_param("alpha", 0.05);
model.fit(X, y);
```

```bash
eml train --data regression.csv --target price --model lasso --params "alpha=0.05"
```

### ElasticNet

`elastic_net` · Regressor

Mixed L1/L2 regularization via cyclic coordinate descent.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `0.01` | overall penalty strength |
| `l1_ratio` | `0.5` | L1 share (`1` = lasso, `0` = ridge) |
| `fit_intercept` | `true` | estimate an intercept |
| `max_iter` | `1000` | coordinate descent sweeps |
| `tol` | `1e-4` | convergence tolerance |

```cpp
ElasticNet model;
model.set_param("alpha", 0.1);
model.set_param("l1_ratio", 0.7);
model.fit(X, y);
```

```bash
eml train --data regression.csv --target price --model elastic_net --params "alpha=0.1,l1_ratio=0.7"
```

### LogisticRegression

`logistic_regression` · Classifier · `predict_proba`

Binary and multinomial logistic regression with L2 regularization, optimized with
L-BFGS.

| Parameter | Default | Meaning |
|---|---|---|
| `C` | `1.0` | inverse regularization strength |
| `fit_intercept` | `true` | estimate an intercept |
| `max_iter` | `200` | L-BFGS iterations |
| `tol` | `1e-7` | convergence tolerance |

```cpp
LogisticRegression model;
model.set_param("C", 10.0);
model.fit(X, y);
Labels prediction = model.predict(X);
Mat proba = model.predict_proba(X);  // n x n_classes
std::cout << "classes: " << model.classes().size() << "\n";
```

```bash
eml train --data iris.csv --target species --model logistic_regression --params "C=10"
```

---

## Stochastic gradient descent

### SGDClassifier

`sgd_classifier` · Classifier · `predict_proba` (only with `loss=log_loss`)

Linear classifier trained with SGD, one-vs-rest for multiclass problems.

| Parameter | Default | Meaning |
|---|---|---|
| `loss` | `hinge` | `hinge`, `log_loss`, `squared_hinge`, `perceptron` |
| `penalty` | `l2` | `l2`, `l1`, `elasticnet`, `none` |
| `alpha` | `1e-4` | regularization strength |
| `l1_ratio` | `0.15` | L1 share for `elasticnet` |
| `max_iter` | `1000` | epochs |
| `tol` | `1e-3` | stopping tolerance |
| `learning_rate` | `optimal` | learning rate schedule |
| `eta0` | `0.01` | initial learning rate |
| `shuffle` | `true` | shuffle every epoch |
| `random_state` | `-1` | seed, negative means non-deterministic |

```cpp
SGDClassifier model;
model.set_param("loss", std::string("log_loss"));
model.set_param("random_state", 0);
model.fit(X, y);
```

```bash
eml train --data blobs.csv --target label --model sgd_classifier --params "loss=log_loss,random_state=0"
```

### SGDRegressor

`sgd_regressor` · Regressor

Linear regressor trained with SGD.

| Parameter | Default | Meaning |
|---|---|---|
| `loss` | `squared_error` | `squared_error` or `huber` |
| `penalty` | `l2` | `l2`, `l1`, `elasticnet`, `none` |
| `alpha` | `1e-4` | regularization strength |
| `l1_ratio` | `0.15` | L1 share for `elasticnet` |
| `max_iter` | `1000` | epochs |
| `tol` | `1e-3` | stopping tolerance |
| `learning_rate` | `optimal` | learning rate schedule |
| `eta0` | `0.01` | initial learning rate |
| `shuffle` | `true` | shuffle every epoch |
| `random_state` | `-1` | seed |

```cpp
SGDRegressor model;
model.set_param("loss", std::string("huber"));
model.set_param("random_state", 0);
model.fit(X, y);
Vec prediction = model.predict(X);
```

```bash
eml train --data regression.csv --target price --model sgd_regressor --params "loss=huber"
```

---

## Decision trees

Both trees are CART implementations with histogram-based split finding and the
same hyperparameter set.

### DecisionTreeClassifier

`decision_tree_classifier` · Classifier · `predict_proba`

### DecisionTreeRegressor

`decision_tree_regressor` · Regressor

| Parameter | Default | Meaning |
|---|---|---|
| `criterion` | `gini` (classifier), `squared_error` (regressor) | classifier: `gini`, `entropy`/`log_loss`; regressor: `squared_error` |
| `max_depth` | `-1` | maximum depth, `-1` = unlimited |
| `min_samples_split` | `2` | minimum samples to consider a split |
| `min_samples_leaf` | `1` | minimum samples per leaf |
| `min_impurity_decrease` | `0` | required impurity improvement |
| `max_features` | `all` | `all`, `sqrt`, `log2`, an int or a fraction like `0.5` |
| `max_bins` | `256` | histogram bins per feature |
| `splitter` | `best` | `best` or `random` |
| `random_state` | `-1` | seed |

```cpp
DecisionTreeClassifier tree;
tree.set_param("max_depth", 6);
tree.fit(X, y);
Labels prediction = tree.predict(X);
Mat proba = tree.predict_proba(X);
Vec importance = tree.feature_importances();
```

```bash
eml train --data iris.csv --target species --model decision_tree_classifier --params "max_depth=6"
```

```cpp
DecisionTreeRegressor tree;
tree.set_param("max_depth", 8);
tree.fit(X, y);
Vec prediction = tree.predict(X);
```

---

## Ensembles

Forests and extra trees accept all tree parameters (see
[decision trees](#decision-trees)) plus the options below. The forest
classifier defaults `max_features` to `sqrt`; the forest regressor defaults to
`all`; extra trees default to `splitter=random`, `max_features=sqrt` and
`bootstrap=false`.

### RandomForestClassifier

`random_forest_classifier` · Classifier · `predict_proba`

Bagged CART trees with feature subsampling; probabilities are averaged over trees.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | number of trees |
| `bootstrap` | `true` | bootstrap samples per tree |
| `oob_score` | `false` | compute the out-of-bag score |
| `random_state` | `-1` | seed |

```cpp
RandomForestClassifier forest;
forest.set_param("n_estimators", 200);
forest.set_param("random_state", 0);
forest.fit(X, y);
Labels prediction = forest.predict(X);
std::cout << "oob: " << forest.oob_score() << "\n";
```

```bash
eml train --data iris.csv --target species --model random_forest_classifier --params "n_estimators=200,random_state=0"
```

### RandomForestRegressor

`random_forest_regressor` · Regressor

Averaged regression trees.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | number of trees |
| `bootstrap` | `true` | bootstrap samples per tree |
| `oob_score` | `false` | compute the out-of-bag score |
| `random_state` | `-1` | seed |

```cpp
RandomForestRegressor forest;
forest.set_param("n_estimators", 100);
forest.fit(X, y);
Vec prediction = forest.predict(X);
```

```bash
eml train --data regression.csv --target price --model random_forest_regressor
```

### ExtraTreesClassifier

`extra_trees_classifier` · Classifier · `predict_proba`

Extremely randomized trees: random split thresholds and no bootstrap.

```cpp
ExtraTreesClassifier forest;
forest.set_param("n_estimators", 100);
forest.fit(X, y);
```

```bash
eml train --data iris.csv --target species --model extra_trees_classifier
```

### ExtraTreesRegressor

`extra_trees_regressor` · Regressor

Randomized-threshold regression forest.

```cpp
ExtraTreesRegressor forest;
forest.fit(X, y);
Vec prediction = forest.predict(X);
```

```bash
eml train --data regression.csv --target price --model extra_trees_regressor
```

### GradientBoostingClassifier

`gradient_boosting_classifier` · Classifier · `predict_proba`

Gradient boosted trees with logistic (binary) or softmax (multiclass) loss and a
Newton step on the leaves.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | boosting rounds |
| `learning_rate` | `0.1` | shrinkage |
| `max_depth` | `3` | depth of each tree |
| `min_samples_split` | `2` | tree parameter |
| `min_samples_leaf` | `1` | tree parameter |
| `subsample` | `1.0` | row sampling fraction per round |
| `max_features` | `all` | feature subsampling |
| `random_state` | `-1` | seed |

```cpp
GradientBoostingClassifier model;
model.set_param("n_estimators", 200);
model.set_param("learning_rate", 0.05);
model.fit(X, y);
Mat proba = model.predict_proba(X);
```

```bash
eml train --data blobs.csv --target label --model gradient_boosting_classifier --params "n_estimators=200,learning_rate=0.05"
```

### GradientBoostingRegressor

`gradient_boosting_regressor` · Regressor

Squared-loss gradient boosting.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | boosting rounds |
| `learning_rate` | `0.1` | shrinkage |
| `max_depth` | `3` | depth of each tree |
| `min_samples_split` | `2` | tree parameter |
| `min_samples_leaf` | `1` | tree parameter |
| `subsample` | `1.0` | row sampling fraction |
| `max_features` | `all` | feature subsampling |
| `random_state` | `-1` | seed |

```cpp
GradientBoostingRegressor model;
model.set_param("n_estimators", 150);
model.fit(X, y);
Vec prediction = model.predict(X);
Vec first_40 = model.staged_predict(X, 40);  // prediction with the first 40 trees
```

```bash
eml train --data regression.csv --target price --model gradient_boosting_regressor
```

### AdaBoostClassifier

`adaboost_classifier` · Classifier · `predict_proba`

SAMME AdaBoost with depth-1 decision stumps.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `50` | maximum stumps |
| `learning_rate` | `1.0` | shrinkage of each stump weight |
| `random_state` | `-1` | seed |

```cpp
AdaBoostClassifier model;
model.set_param("n_estimators", 100);
model.fit(X, y);
```

```bash
eml train --data blobs.csv --target label --model adaboost_classifier
```

### AdaBoostRegressor

`adaboost_regressor` · Regressor

AdaBoost.R2 regression with shallow regression trees.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `50` | maximum estimators |
| `learning_rate` | `1.0` | shrinkage |
| `random_state` | `-1` | seed |

```cpp
AdaBoostRegressor model;
model.fit(X, y);
Vec prediction = model.predict(X);
```

```bash
eml train --data regression.csv --target price --model adaboost_regressor
```

### IsolationForest

`isolation_forest` · Unsupervised (`Configurable`)

Anomaly detection with randomized isolation trees.

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | number of trees |
| `max_samples` | `auto` | `auto` (= min(256, n)) or an integer |
| `contamination` | `auto` | `auto` or a real in `(0, 0.5]` |
| `max_features` | `1.0` | feature fraction per tree |
| `random_state` | `-1` | seed |

```cpp
IsolationForest model;
model.set_param("contamination", 0.05);
model.fit(X);
Labels flags = model.predict(X);        // 1 = inlier, -1 = outlier
Vec scores = model.score_samples(X);    // lower = more anomalous
Vec decision = model.decision_function(X);  // scores - offset
```

---

## Support vector machines

### LinearSVC

`linear_svc` · Classifier

Linear SVM trained with dual coordinate descent (LIBLINEAR-style), one-vs-rest
for multiclass. It does **not** implement `predict_proba` (throws
`NotSupportedError`); use `decision_function`.

| Parameter | Default | Meaning |
|---|---|---|
| `C` | `1.0` | penalty |
| `loss` | `squared_hinge` | `squared_hinge` or `hinge` |
| `fit_intercept` | `true` | learn a bias |
| `max_iter` | `1000` | coordinate descent sweeps |
| `tol` | `1e-4` | projected-gradient tolerance |

```cpp
LinearSVC model;
model.set_param("C", 10.0);
model.fit(X, y);
Labels prediction = model.predict(X);
Mat decision = model.decision_function(X);
```

```bash
eml train --data iris.csv --target species --model linear_svc --params "C=10"
```

### SVC

`svc` · Classifier · `predict_proba`

Kernel C-SVC trained with Platt SMO, a kernel cache and second-order working set
selection. One-vs-one for multiclass; probabilities via pairwise Platt scaling and
coupling.

| Parameter | Default | Meaning |
|---|---|---|
| `C` | `1.0` | penalty |
| `kernel` | `rbf` | `rbf`, `linear`, `poly`, `sigmoid` |
| `gamma` | `scale` | `scale`, `auto` or a positive number |
| `degree` | `3` | `poly` degree |
| `coef0` | `0` | independent term for `poly`/`sigmoid` |
| `tol` | `1e-3` | stopping tolerance |
| `max_iter` | `-1` | SMO iterations, `<= 0` = unlimited |

```cpp
SVC model(10.0);
model.set_param("kernel", std::string("rbf"));
model.set_param("gamma", 0.5);
model.fit(X, y);
Mat proba = model.predict_proba(X);
```

```bash
eml train --data iris.csv --target species --model svc --params "C=10,gamma=0.5"
```

### SVR

`svr` · Regressor

Epsilon support vector regression trained with SMO.

| Parameter | Default | Meaning |
|---|---|---|
| `C` | `1.0` | penalty |
| `epsilon` | `0.1` | width of the epsilon-insensitive tube |
| `kernel` | `rbf` | `rbf`, `linear`, `poly`, `sigmoid` |
| `gamma` | `scale` | `scale`, `auto` or a positive number |
| `degree` | `3` | `poly` degree |
| `coef0` | `0` | independent term |
| `tol` | `1e-3` | stopping tolerance |
| `max_iter` | `-1` | SMO iterations, `<= 0` = unlimited |

```cpp
SVR model(10.0, 0.05);
model.fit(X, y);
Vec prediction = model.predict(X);
std::cout << "support vectors: " << model.n_support_vectors() << "\n";
```

```bash
eml train --data regression.csv --target price --model svr --params "C=10,epsilon=0.05"
```

### OneClassSVM

`one_class_svm` · Unsupervised (`Configurable`)

Scholkopf one-class SVM for novelty detection.

| Parameter | Default | Meaning |
|---|---|---|
| `kernel` | `rbf` | `rbf`, `linear`, `poly`, `sigmoid` |
| `nu` | `0.5` | upper bound on outliers / lower bound on support vectors |
| `gamma` | `scale` | `scale`, `auto` or a positive number |
| `degree` | `3` | `poly` degree |
| `coef0` | `0` | independent term |
| `tol` | `1e-3` | stopping tolerance |
| `max_iter` | `-1` | SMO iterations |

```cpp
OneClassSVM model(0.1);
model.set_param("gamma", 0.5);
model.fit(X);
Labels flags = model.predict(X);           // +1 inlier, -1 outlier
Vec decision = model.decision_function(X);
Vec scores = model.score_samples(X);       // decision = scores - offset
```

---

## Nearest neighbors

### KNeighborsClassifier

`kneighbors_classifier` · Classifier · `predict_proba`

Brute-force k-NN classifier. Euclidean distances use the GEMM trick over blocks
of 256 query rows and a bounded max-heap keeps the k nearest neighbors.

| Parameter | Default | Meaning |
|---|---|---|
| `n_neighbors` | `5` | number of neighbors |
| `weights` | `uniform` | `uniform` or `distance` |
| `metric` | `euclidean` | `euclidean`, `manhattan`, `cosine`, `minkowski` |
| `p` | `2` | Minkowski exponent |

```cpp
KNeighborsClassifier knn(5);
knn.set_param("weights", std::string("distance"));
knn.fit(X, y);
Labels prediction = knn.predict(X);
auto [distances, indices] = knn.kneighbors(X.block(0, 0, 4, X.cols()));
```

```bash
eml train --data iris.csv --target species --model kneighbors_classifier --params "n_neighbors=5,weights=distance"
```

### KNeighborsRegressor

`kneighbors_regressor` · Regressor

Same neighbors search; predictions are (weighted) averages of the neighbor
targets.

```cpp
KNeighborsRegressor knn(3);
knn.fit(X, y);
Vec prediction = knn.predict(X);
```

```bash
eml train --data regression.csv --target price --model kneighbors_regressor
```

---

## Naive Bayes

### GaussianNB

`gaussian_nb` · Classifier · `predict_proba`

Gaussian naive Bayes with per-class means and variances. NaN feature values are
ignored during fit and predict.

| Parameter | Default | Meaning |
|---|---|---|
| `var_smoothing` | `1e-9` | fraction of the largest variance added to every variance |

```cpp
GaussianNB model;
model.fit(X, y);
Mat proba = model.predict_proba(X);
```

```bash
eml train --data iris.csv --target species --model gaussian_nb
```

### MultinomialNB

`multinomial_nb` · Classifier · `predict_proba`

Multinomial naive Bayes for non-negative count features (negative values throw
`ValueError`).

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `1.0` | additive smoothing |
| `fit_prior` | `true` | learn class priors from frequencies |
| `class_prior` | unset | explicit prior, e.g. `"0.3,0.7"` |

```cpp
MultinomialNB model(0.5);
model.fit(X, y);  // X must be non-negative counts
```

```bash
eml train --data counts.csv --target label --model multinomial_nb --params "alpha=0.5"
```

### BernoulliNB

`bernoulli_nb` · Classifier · `predict_proba`

Bernoulli naive Bayes on binarized features.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `1.0` | additive smoothing |
| `binarize` | `0.0` | threshold: `x > binarize` becomes 1 |
| `fit_prior` | `true` | learn class priors |

```cpp
BernoulliNB model;
model.set_param("binarize", 0.5);
model.fit(X, y);
```

```bash
eml train --data binary.csv --target label --model bernoulli_nb
```

---

## Discriminant analysis

### LinearDiscriminantAnalysis

`lda` · Classifier · `predict_proba`

One Gaussian per class with a shared pooled covariance. `reg_param` shrinks the
covariance towards a multiple of the identity.

| Parameter | Default | Meaning |
|---|---|---|
| `reg_param` | `0.0` | shrinkage in `[0, 1]` |
| `n_components` | `0` | optional projection onto the top discriminant directions |

```cpp
LinearDiscriminantAnalysis model(0.05);
model.fit(X, y);
Mat proba = model.predict_proba(X);
```

```bash
eml train --data iris.csv --target species --model lda --params "reg_param=0.05"
```

### QuadraticDiscriminantAnalysis

`qda` · Classifier · `predict_proba`

One covariance matrix per class, regularized on the diagonal before a Cholesky
factorization.

| Parameter | Default | Meaning |
|---|---|---|
| `reg_param` | `0.0` | diagonal regularization |

```cpp
QuadraticDiscriminantAnalysis model(0.01);
model.fit(X, y);
```

```bash
eml train --data iris.csv --target species --model qda --params "reg_param=0.01"
```

---

## Neural networks (MLP)

### MLPClassifier

`mlp_classifier` · Classifier · `predict_proba`

Multi-layer perceptron trained with backpropagation (Adam or SGD), softmax output.

| Parameter | Default | Meaning |
|---|---|---|
| `hidden_layer_sizes` | `"100"` | comma separated hidden widths, e.g. `"100,50"` |
| `activation` | `relu` | `relu`, `tanh`, `logistic` |
| `solver` | `adam` | `adam` or `sgd` |
| `alpha` | `1e-4` | L2 penalty |
| `batch_size` | `200` | mini-batch size |
| `learning_rate_init` | `0.001` | step size |
| `max_iter` | `200` | epochs |
| `tol` | `1e-4` | early-stopping tolerance |
| `random_state` | `-1` | seed |
| `shuffle` | `true` | shuffle each epoch |

```cpp
MLPClassifier model;
model.set_param("hidden_layer_sizes", std::string("64,32"));
model.set_param("activation", std::string("tanh"));
model.set_param("max_iter", 500);
model.set_param("random_state", 0);
model.fit(X, y);
```

```bash
eml train --data blobs.csv --target label --model mlp_classifier --params "hidden_layer_sizes=64,max_iter=500"
```

`--params` splits on commas, so a multi-layer width list such as `"64,32"`
cannot be expressed on the CLI; use the C++ API when you need more than one
hidden layer.

### MLPRegressor

`mlp_regressor` · Regressor

Same options as `MLPClassifier`; the output layer is linear and the loss is MSE.

```cpp
MLPRegressor model;
model.set_param("hidden_layer_sizes", std::string("32,16"));
model.set_param("learning_rate_init", 0.01);
model.fit(X, y);
Vec prediction = model.predict(X);
```

```bash
eml train --data regression.csv --target price --model mlp_regressor --params "hidden_layer_sizes=32,max_iter=500"
```

---

## Gaussian process

### GaussianProcessRegressor

`gaussian_process` · Regressor · **not registered in the CLI registry**

Kernel ridge regression / GP posterior mean with an optional L-BFGS optimization
of the kernel hyperparameters by marginal likelihood. Construct it directly in
C++ (it is not currently registered, so `eml train --model gaussian_process`
does not work).

| Parameter | Default | Meaning |
|---|---|---|
| `kernel` | `rbf` | `rbf`, `matern32`, `matern52`, `linear`, `white` |
| `alpha` | `1e-10` | noise added to the kernel diagonal |
| `normalize_y` | `false` | standardize the target |
| `optimizer` | `true` | optimize kernel hyperparameters |
| `n_restarts_optimizer` | `0` | extra random restarts |
| `random_state` | `-1` | seed |

```cpp
GaussianProcessRegressor gp;
gp.set_param("kernel", std::string("matern52"));
gp.set_param("normalize_y", true);
gp.fit(X, y);
Vec stddev;
Vec prediction = gp.predict(X, stddev);      // mean + predictive stddev
Mat samples = gp.sample_y(X, 5);             // 5 functions, columns = points
std::cout << "log likelihood: " << gp.log_marginal_likelihood() << "\n";
```

Kernels can also be built directly:

```cpp
auto kernel = make_kernel("matern32");  // rbf, matern32, matern52, linear, white
Mat K = kernel->evaluate(X);
Vec theta = kernel->log_params();
kernel->set_log_params(theta);
```

---

## Clustering

Clustering models are not trainable through `eml train` (they are not
classifiers or regressors).

### KMeans

`kmeans` · Transformer (with `predict`)

k-means with k-means++ initialization, several restarts and chunked distance evaluation.

| Parameter | Default | Meaning |
|---|---|---|
| `n_clusters` | `8` | number of clusters |
| `n_init` | `10` | restarts |
| `max_iter` | `300` | iterations per run |
| `tol` | `1e-4` | convergence tolerance on center movement |
| `init` | `k-means++` | initialization |
| `random_state` | `-1` | seed |

```cpp
KMeans kmeans(3);
kmeans.set_param("n_init", 5);
kmeans.set_param("random_state", 0);
Labels labels = kmeans.fit_predict(X);
Mat distances = kmeans.transform(X);   // n x k distance to each centroid
std::cout << "inertia: " << kmeans.inertia() << "\n";
```

### DBSCAN

`dbscan` · Unsupervised (`Configurable`)

Density-based clustering; labels `-1` mark noise. Neighborhoods are evaluated in
row blocks, so no n x n distance matrix is materialized.

| Parameter | Default | Meaning |
|---|---|---|
| `eps` | `0.5` | neighborhood radius |
| `min_samples` | `5` | neighbors (including the point) to be a core point |

```cpp
DBSCAN model(0.8, 5);
Labels labels = model.fit_predict(X);
std::cout << "clusters: " << model.n_clusters() << "\n";
Labels cores = model.core_sample_indices();
```

### AgglomerativeClustering

`agglomerative` · Unsupervised (`Configurable`)

Bottom-up hierarchical clustering driven by a nearest-neighbor cache and
Lance-Williams updates.

| Parameter | Default | Meaning |
|---|---|---|
| `n_clusters` | `2` | number of clusters to cut the tree at |
| `linkage` | `ward` | `ward` (euclidean only), `complete`, `average`, `single` |
| `metric` | `euclidean` | `euclidean`, `manhattan`, `cosine`, `chebyshev` |

```cpp
AgglomerativeClustering model(3, "average");
Labels labels = model.fit_predict(X);
const Mat& merges = model.children();          // one row per merge
const Vec& heights = model.merge_distances();
```

### MeanShift

`mean_shift` · Unsupervised (`Configurable`)

Mode-seeking clustering with a flat kernel; converged modes closer than the
bandwidth are merged.

| Parameter | Default | Meaning |
|---|---|---|
| `bandwidth` | `-1` | kernel radius; `-1` estimates it from the median pairwise distance |
| `bin_seeding` | `false` | seed from dense bins instead of every sample |
| `cluster_all` | `true` | assign every point, otherwise far points get `-1` |
| `max_iter` | `300` | iterations per seed |
| `min_bin_freq` | `1` | minimum samples per bin when bin seeding |

```cpp
MeanShift model;
model.set_param("bandwidth", 1.5);
Labels labels = model.fit_predict(X);
std::cout << "modes: " << model.cluster_centers().rows() << "\n";
```

### GaussianMixture

`gaussian_mixture` · Unsupervised (`Configurable`)

Expectation-maximization for Gaussian mixtures with `full`, `tied`, `diag` or
`spherical` covariances. Stored covariances include `reg_covar` (and any jitter
needed for positive definiteness), so `covariances()`, the Cholesky factors,
`score_samples()` and `bic()` always describe the same distribution. Empty
components are re-seeded at the worst explained samples.

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | `1` | number of mixture components |
| `covariance_type` | `full` | `full`, `tied`, `diag` or `spherical` |
| `max_iter` | `100` | EM iterations |
| `tol` | `1e-3` | convergence tolerance on the mean log likelihood |
| `n_init` | `1` | restarts |
| `random_state` | `-1` | seed |
| `reg_covar` | `1e-6` | non-negative regularization added to covariance diagonals |
| `init_params` | `kmeans` | `kmeans` or `random` |
| `warm_start` | `false` | reuse the previous solution as one restart |

Extra API: `precisions()` (inverse covariances), `sample(n, rng)` / `sample(n, seed)`,
`weights()`, `means()`, `covariances()`, `lower_bound()`, `n_iter()`, `converged()`.

```cpp
GaussianMixture model(3, "diag", 200, 1e-6, 2, 7);
model.set_param("reg_covar", 1e-5);
model.fit(X);
Labels labels = model.predict(X);
Mat proba = model.predict_proba(X);
Mat drawn = model.sample(100, 42);
std::cout << "BIC: " << model.bic(X) << "  AIC: " << model.aic(X) << "\n";
```

---

## Decomposition

### PCA

`pca` · Transformer

Principal component analysis via the covariance or Gram matrix, solved with a
symmetric Jacobi eigendecomposition.

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | `-1` | number of components, `-1` keeps all |
| `whiten` | `false` | scale components to unit variance |

```cpp
PCA pca(2);
Mat Z = pca.fit_transform(X);
Mat back = pca.inverse_transform(Z);
std::cout << "explained: " << pca.explained_variance_ratio()[0] << "\n";
```

### KernelPCA

`kernel_pca` · Transformer

Kernel PCA with RBF, linear, polynomial or sigmoid kernels. `inverse_transform`
always throws `NotSupportedError`.

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | `-1` | components to keep, `-1` = all |
| `kernel` | `rbf` | `rbf`, `linear`, `poly`, `sigmoid` |
| `gamma` | `scale` | `scale`, `auto` or a positive number |
| `degree` | `3` | `poly` degree |
| `coef0` | `1` | independent term |
| `whiten` | `false` | unit-variance components |

```cpp
KernelPCA kpca(2, "rbf", 1.0);
Mat Z = kpca.fit_transform(X);
```

### NMF

`nmf` · Transformer

Non-negative matrix factorization `X ~= W H` with multiplicative updates.

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | `-1` | rank; `-1` is resolved by `fit` |
| `init` | `random` | `random` or `nndsvd` |
| `max_iter` | `200` | iterations |
| `tol` | `1e-4` | tolerance |
| `alpha` | `0` | L2 penalty on both factors |
| `random_state` | `-1` | seed |

```cpp
NMF nmf(2, "nndsvd", 500);
Mat W = nmf.fit_transform(X);
Mat Xhat = nmf.inverse_transform(W);
std::cout << "reconstruction error: " << nmf.reconstruction_err() << "\n";
```

### TruncatedSVD

`truncated_svd` · Transformer

Truncated SVD of `X` without centering (`X ~= U S V^T`); `transform(X) = X V^T`.

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | `2` | components |
| `algorithm` | `arpack` | `arpack` (exact one-sided Jacobi) or `randomized` |
| `random_state` | `-1` | seed for the randomized solver |
| `n_iter` | `5` | power iterations (randomized) |

```cpp
TruncatedSVD svd(10, "randomized", 42);
Mat Z = svd.fit_transform(X);
```

---

## Preprocessing

All preprocessing entries below are transformers (except `LabelEncoder`) and
are not trainable through `eml train`.

### StandardScaler

`standard_scaler` · Transformer

Centers to zero mean and scales to unit variance (NaN aware).

| Parameter | Default | Meaning |
|---|---|---|
| `with_mean` | `true` | subtract the mean |
| `with_std` | `true` | divide by the standard deviation |

```cpp
StandardScaler scaler;
Mat Z = scaler.fit_transform(X);
Mat back = scaler.inverse_transform(Z);
```

### MinMaxScaler

`minmax_scaler` · Transformer

Scales every feature to a range.

| Parameter | Default | Meaning |
|---|---|---|
| `feature_min` | `0` | lower bound |
| `feature_max` | `1` | upper bound |

```cpp
MinMaxScaler scaler(0, 1);
Mat Z = scaler.fit_transform(X);
```

### MaxAbsScaler

`maxabs_scaler` · Transformer

Divides each feature by its maximum absolute value (keeps sparsity). No
hyperparameters.

```cpp
MaxAbsScaler scaler;
Mat Z = scaler.fit_transform(X);
```

### RobustScaler

`robust_scaler` · Transformer

Centers with the median and scales with the inter-quartile range.

| Parameter | Default | Meaning |
|---|---|---|
| `with_centering` | `true` | subtract the median |
| `with_scaling` | `true` | divide by the IQR |
| `q_min` | `25` | lower quantile (percent) |
| `q_max` | `75` | upper quantile (percent) |

```cpp
RobustScaler scaler;
Mat Z = scaler.fit_transform(X);
```

### Normalizer

`normalizer` · Transformer

Scales every **sample** to unit norm.

| Parameter | Default | Meaning |
|---|---|---|
| `norm` | `l2` | `l1`, `l2` or `max` |

```cpp
Normalizer normalizer("l1");
Mat Z = normalizer.fit_transform(X);
```

### Binarizer

`binarizer` · Transformer

Maps values above a threshold to 1 and the rest to 0.

| Parameter | Default | Meaning |
|---|---|---|
| `threshold` | `0` | comparison threshold (`x > threshold`) |

```cpp
Binarizer binarizer(0.5);
Mat Z = binarizer.fit_transform(X);
```

### SimpleImputer

`simple_imputer` · Transformer

Replaces NaN with a per-column statistic.

| Parameter | Default | Meaning |
|---|---|---|
| `strategy` | `mean` | `mean`, `median`, `most_frequent`, `constant` |
| `fill_value` | `0` | value used by `constant` |

```cpp
SimpleImputer imputer(ImputeStrategy::Median);
Mat Z = imputer.fit_transform(X);
```

### KNNImputer

`knn_imputer` · Transformer

Fills missing entries with the mean of the k nearest complete neighbors.

| Parameter | Default | Meaning |
|---|---|---|
| `n_neighbors` | `5` | neighbors |

```cpp
KNNImputer imputer(5);
Mat Z = imputer.fit_transform(X);
```

### LabelEncoder

`label_encoder` · Configurable (operates on label vectors, not `Mat`)

Maps integer or string labels to contiguous codes `0..k-1`; classes are sorted.
No hyperparameters.

```cpp
LabelEncoder encoder;
encoder.fit(std::vector<std::string>{"dog", "cat", "bird"});
Labels codes = encoder.transform(std::vector<std::string>{"cat", "dog"});  // {1, 2}
std::vector<std::string> names = encoder.inverse_transform_strings(codes);
```

### OneHotEncoder

`one_hot_encoder` · Transformer

Expands integer-coded categorical columns into dense one-hot blocks.

| Parameter | Default | Meaning |
|---|---|---|
| `drop` | `none` | `none` or `first` |
| `handle_unknown` | `error` | `error` or `ignore` (unseen values become all-zero) |

```cpp
eml::Mat codes{{0, 1}, {2, 1}, {0, 0}};
OneHotEncoder encoder("first", "ignore");
Mat Z = encoder.fit_transform(codes);
Index out_columns = encoder.n_features_out();
auto names = encoder.get_feature_names_out({"color", "shape"});
```

### OrdinalEncoder

`ordinal_encoder` · Transformer

Maps each column's distinct values to sorted ranks.

| Parameter | Default | Meaning |
|---|---|---|
| `handle_unknown` | `error` | `error` or `use_encoded_value` |
| `unknown_value` | `NaN` | value written for unknown categories |

```cpp
OrdinalEncoder encoder;
encoder.set_param("handle_unknown", std::string("use_encoded_value"));
encoder.set_param("unknown_value", -1.0);
Mat Z = encoder.fit_transform(X);
```

### KBinsDiscretizer

`kbins_discretizer` · Transformer

Bins continuous features.

| Parameter | Default | Meaning |
|---|---|---|
| `n_bins` | `5` | one value or comma separated per feature (`"5,3,10"`) |
| `encode` | `ordinal` | `ordinal` or `onehot` |
| `strategy` | `uniform` | `uniform`, `quantile`, `kmeans` |
| `random_state` | `0` | seed for the kmeans strategy |

```cpp
KBinsDiscretizer discretizer("5", "onehot", "quantile");
Mat Z = discretizer.fit_transform(X);
```

### PolynomialFeatures

`polynomial_features` · Transformer

Generates polynomial and interaction features.

| Parameter | Default | Meaning |
|---|---|---|
| `degree` | `2` | maximum degree |
| `include_bias` | `true` | include the constant column |
| `interaction_only` | `false` | no powers, only interactions |

```cpp
PolynomialFeatures poly(2, false, false);
Mat Z = poly.fit_transform(X);   // for 3 inputs: 3 + 6 = 9 columns
```

---

## Feature selection

### VarianceThreshold

`variance_threshold` · Transformer

Drops features whose population variance is below a threshold.

| Parameter | Default | Meaning |
|---|---|---|
| `threshold` | `0` | minimum variance |

```cpp
VarianceThreshold selector(0.01);
Mat Z = selector.fit_transform(X);
SupportMask kept = selector.get_support_mask();
```

### SelectKBest

`select_k_best` · Transformer (supervised)

Keeps the k highest-scoring features. `fit(X)` without a target throws
`ValueError`; use `fit(X, y)` with labels or a real target.

| Parameter | Default | Meaning |
|---|---|---|
| `k` | `10` | number of features or `all` |
| `score_func` | `f_classif` | `f_classif`, `f_regression`, `chi2`, `mutual_info_classif` |

```cpp
SelectKBest selector(5);
selector.fit(X, y);
Mat Z = selector.transform(X);
std::cout << "scores: " << selector.scores().size() << "\n";
```

### SelectPercentile

`select_percentile` · Transformer (supervised)

Keeps the best `percentile` percent of features.

| Parameter | Default | Meaning |
|---|---|---|
| `percentile` | `10` | percentage kept |
| `score_func` | `f_classif` | same options as `SelectKBest` |

```cpp
SelectPercentile selector(25);
selector.fit(X, y);
Mat Z = selector.transform(X);
```

---

## Pipelines and meta-estimators

### ClassifierPipeline

`classifier_pipeline` · Classifier

An ordered chain of transformers ending in a classifier. Nested parameters use
`step<N>__<param>` and `final__<param>`.

```cpp
auto pipeline = std::make_unique<ClassifierPipeline>();
pipeline->add(std::make_unique<StandardScaler>());
pipeline->add(std::make_unique<PolynomialFeatures>(2, false, false));
pipeline->set_final(std::make_unique<LogisticRegression>());
pipeline->fit(X, y);

Labels prediction = pipeline->predict(X);
Mat proba = pipeline->predict_proba(X);
pipeline->set_param("final__C", 10.0);
```

The pipeline can be persisted and restored through the registry:

```cpp
{
  BinaryWriter writer("pipeline.eml");
  pipeline->save(writer);
}
ClassifierPipeline loaded;
{
  BinaryReader reader("pipeline.eml");
  loaded.load(reader);
}
```

A fresh pipeline from the registry has no steps and no final estimator, so the
CLI cannot assemble one from `--params` alone; build pipelines in C++ (or load a
saved one).

### RegressorPipeline

`regressor_pipeline` · Regressor

The same chain ending in a regressor.

```cpp
RegressorPipeline pipeline;
pipeline.add(std::make_unique<StandardScaler>());
pipeline.set_final(std::make_unique<Ridge>(0.01));
pipeline.fit(X, y);
Vec prediction = pipeline.predict(X);
```

### FeatureUnion

`feature_union` · Transformer

Runs several transformers on the same input and concatenates their outputs
horizontally (columns in the order added). Nested parameters use
`step<N>__<param>`.

```cpp
FeatureUnion features;
features.add(std::make_unique<StandardScaler>());
features.add(std::make_unique<PolynomialFeatures>(2, false, false));
Mat Z = features.fit_transform(X);   // p + p*(p+1)/2 columns
```

Combine it with a pipeline:

```cpp
auto pipeline = std::make_unique<ClassifierPipeline>();
auto union_step = std::make_unique<FeatureUnion>();
union_step->add(std::make_unique<StandardScaler>());
union_step->add(std::make_unique<PCA>(2));
pipeline->add(std::move(union_step));
pipeline->set_final(std::make_unique<RandomForestClassifier>());
pipeline->fit(X, y);
```

---

## Persistence pattern

Every persistable estimator follows the same pattern, using `BinaryWriter` /
`BinaryReader`:

```cpp
Ridge model(0.1);
model.fit(X, y);
{
  BinaryWriter writer("model.eml");
  model.save(writer);
}
Ridge loaded;
{
  BinaryReader reader("model.eml");
  loaded.load(reader);
}
Vec prediction = loaded.predict(X);
```

`SavedModel` (written by `eml train`) additionally bundles the `DataEncoder`, so
it can consume raw tables:

```cpp
eml::SavedModel saved = eml::SavedModel::load("model.eml");
eml::Labels labels = saved.predict_labels(eml::read_csv("new.csv"));
```

See [architecture.md](architecture.md) for the file formats and [cli.md](cli.md)
for the command line.
