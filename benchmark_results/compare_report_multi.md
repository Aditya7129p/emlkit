# Easy Mlearning vs scikit-learn (multi-thread)

Same datasets, same train/test split, default-ish hyperparameters.

**Method**

- Datasets: `scripts/generate_datasets.py` (sklearn `make_classification` /
  `make_regression`, fixed seeds, 80/20 train/test split written as CSV).
- Both implementations read the same CSVs; timing covers only `fit` / `predict`.
- 3 repetition(s) per model; medians reported.
- Threads: 14 (threadpoolctl limited to 14 threads); CPU: Intel(R) Core(TM) Ultra 5 225H.
- Python 3.14.8, scikit-learn 1.10.0, numpy 2.5.5.
- Score: test accuracy (classification) or R^2 (regression).
- Model size: serialized bytes (`.eml` binary format vs Python pickle).
- Memory: approximate RSS delta of the process around each run.
- Timings are medians on a shared machine - treat small differences as noise.

| dataset | model | fit C++ (s) | fit sklearn (s) | speedup | score C++ | score sklearn | |diff|/SE | mem C++ (MB) | mem sklearn (MB) | model KB C++ | model KB sklearn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blobs_clf | logistic_regression | 0.0043 (0.0043-0.0044) | 0.0066 (0.0064-0.0119) | 1.52x | 0.8650 | 0.8650 | 0.0 | 0.1 | 4.1 | 0.3 | 0.9 |
| blobs_clf | decision_tree_classifier | 0.0082 (0.0067-0.0162) | 0.0143 (0.0137-0.0145) | 1.74x | 0.8550 | 0.8567 | 0.1 | 0.0 | 0.4 | 23.9 | 48.0 |
| blobs_clf | random_forest_classifier | 0.0232 (0.0218-0.0237) | 0.3263 (0.3190-0.3398) | 14.07x | 0.9133 | 0.9150 | 0.1 | 4.7 | 7.5 | 2356.0 | 4893.6 |
| blobs_clf | gradient_boosting_classifier | 0.4383 (0.4365-0.4769) | 1.6731 (1.1911-2.3005) | 3.82x | 0.9217 | 0.9100 | 1.0 | 9.8 | 0.0 | 239.9 | 542.9 |
| blobs_clf | kneighbors_classifier | 0.0001 (0.0001-0.0001) | 0.0020 (0.0020-0.0024) | 19.67x | 0.8983 | 0.8983 | 0.0 | 3.9 | 0.5 | 206.3 | 249.9 |
| blobs_clf | svc | 0.0322 (0.0320-0.0326) | 0.0512 (0.0511-0.0512) | 1.59x | 0.9217 | 0.9283 | 0.6 | 14.7 | 0.2 | 244.0 | 74.2 |
| blobs_clf | mlp_classifier | 1.7326 (1.5747-2.0833) | 1.6974 (1.6863-1.6974) | 0.98x | 0.9550 | 0.9533 | 0.2 | 0.0 | 2.2 | 13.5 | 56.4 |
| regression | linear_regression | 0.0008 (0.0007-0.0009) | 0.0018 (0.0017-0.0027) | 2.43x | 1.0000 | 1.0000 | - | 0.0 | 0.7 | 0.2 | 0.8 |
| regression | ridge | 0.0002 (0.0002-0.0002) | 0.0009 (0.0009-0.0010) | 4.30x | 1.0000 | 1.0000 | - | 0.0 | 0.3 | 0.2 | 0.6 |
| regression | random_forest_regressor | 0.3208 (0.1874-0.3229) | 0.1888 (0.1887-0.3228) | 0.59x | 0.8575 | 0.8514 | - | 30.1 | 26.3 | 13058.0 | 30829.9 |
| regression | gradient_boosting_regressor | 0.1397 (0.1395-0.1401) | 1.4636 (1.1416-1.4652) | 10.48x | 0.9368 | 0.9408 | - | 0.1 | 0.2 | 88.4 | 200.6 |
| regression | kneighbors_regressor | 0.0000 (0.0000-0.0000) | 0.0004 (0.0004-0.0005) | 14.16x | 0.6453 | 0.6453 | - | 9.2 | 0.9 | 393.8 | 394.3 |
| regression | svr | 0.0901 (0.0896-0.0907) | 0.1694 (0.1693-0.1698) | 1.88x | 0.2934 | 0.2934 | - | 0.3 | 0.0 | 393.9 | 403.9 |
| regression | mlp_regressor | 1.0501 (1.0499-1.2107) | 1.4719 (1.4686-1.4758) | 1.40x | 0.9967 | 0.9968 | - | 0.0 | 0.1 | 19.7 | 81.1 |
| highdim_clf | logistic_regression | 0.0021 (0.0021-0.0021) | 0.0147 (0.0120-0.0157) | 7.16x | 0.7975 | 0.7975 | 0.0 | 0.0 | 0.1 | 0.9 | 1.4 |
| highdim_clf | decision_tree_classifier | 0.0575 (0.0574-0.0579) | 0.1707 (0.1698-0.1889) | 2.97x | 0.6950 | 0.7200 | 1.1 | 0.0 | 0.0 | 17.1 | 34.6 |
| highdim_clf | random_forest_classifier | 0.0707 (0.0702-0.0730) | 0.2264 (0.2192-0.2322) | 3.20x | 0.8350 | 0.8675 | 1.9 | 5.6 | 0.0 | 1871.4 | 3885.4 |
| highdim_clf | gradient_boosting_classifier | 0.7223 (0.6209-1.2326) | 4.4963 (3.9921-4.4983) | 6.22x | 0.8550 | 0.8625 | 0.4 | 0.1 | 0.1 | 149.8 | 257.1 |
| highdim_clf | kneighbors_classifier | 0.0002 (0.0001-0.0002) | 0.0009 (0.0009-0.0010) | 5.82x | 0.9175 | 0.9175 | 0.0 | 0.3 | 1.2 | 1262.6 | 1263.1 |
| highdim_clf | svc | 0.0553 (0.0550-0.0554) | 0.0691 (0.0690-0.0692) | 1.25x | 0.9200 | 0.9200 | 0.0 | 0.0 | 0.0 | 1262.7 | 693.9 |
| highdim_clf | mlp_classifier | 3.2922 (2.5648-3.5447) | 0.7018 (0.7009-0.7060) | 0.21x | 0.9100 | 0.8800 | 1.8 | 0.0 | 1.4 | 83.0 | 328.1 |
