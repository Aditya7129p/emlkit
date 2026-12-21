# Easy Mlearning vs scikit-learn (single-thread)

Same datasets, same train/test split, default-ish hyperparameters.

**Method**

- Datasets: `scripts/generate_datasets.py` (sklearn `make_classification` /
  `make_regression`, fixed seeds, 80/20 train/test split written as CSV).
- Both implementations read the same CSVs; timing covers only `fit` / `predict`.
- 3 repetition(s) per model; medians reported.
- Threads: 1 (threadpoolctl limited to 1 threads); CPU: Intel(R) Core(TM) Ultra 5 225H.
- Python 3.14.8, scikit-learn 1.10.0, numpy 2.5.5.
- Score: test accuracy (classification) or R^2 (regression).
- Model size: serialized bytes (`.eml` binary format vs Python pickle).
- Memory: approximate RSS delta of the process around each run.
- Timings are medians on a shared machine - treat small differences as noise.

| dataset | model | fit C++ (s) | fit sklearn (s) | speedup | score C++ | score sklearn | |diff|/SE | mem C++ (MB) | mem sklearn (MB) | model KB C++ | model KB sklearn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blobs_clf | logistic_regression | 0.0044 (0.0044-0.0045) | 0.0129 (0.0126-0.0200) | 2.91x | 0.8650 | 0.8650 | 0.0 | 0.1 | 4.1 | 0.3 | 0.9 |
| blobs_clf | decision_tree_classifier | 0.0103 (0.0066-0.0152) | 0.0243 (0.0242-0.0247) | 2.37x | 0.8550 | 0.8567 | 0.1 | 0.0 | 0.3 | 23.9 | 48.0 |
| blobs_clf | random_forest_classifier | 0.1586 (0.1586-0.1590) | 0.2610 (0.2604-0.2799) | 1.65x | 0.9133 | 0.9150 | 0.1 | 12.4 | 5.2 | 2356.0 | 4893.6 |
| blobs_clf | gradient_boosting_classifier | 0.2200 (0.2187-0.2200) | 2.3100 (1.4058-2.3206) | 10.50x | 0.9217 | 0.9100 | 1.0 | 1.7 | 0.0 | 239.9 | 542.9 |
| blobs_clf | kneighbors_classifier | 0.0001 (0.0000-0.0001) | 0.0021 (0.0020-0.0024) | 41.27x | 0.8983 | 0.8983 | 0.0 | 3.6 | 0.4 | 206.3 | 249.9 |
| blobs_clf | svc | 0.0292 (0.0288-0.0293) | 0.0513 (0.0512-0.0515) | 1.76x | 0.9217 | 0.9283 | 0.6 | 14.5 | 0.2 | 244.0 | 74.2 |
| blobs_clf | mlp_classifier | 2.0762 (1.3945-2.0767) | 1.6891 (1.6866-1.6893) | 0.81x | 0.9550 | 0.9533 | 0.2 | 0.0 | 1.2 | 13.5 | 56.4 |
| regression | linear_regression | 0.0014 (0.0014-0.0014) | 0.0014 (0.0013-0.0020) | 0.96x | 1.0000 | 1.0000 | - | 0.0 | 0.7 | 0.2 | 0.8 |
| regression | ridge | 0.0004 (0.0004-0.0004) | 0.0009 (0.0009-0.0010) | 2.17x | 1.0000 | 1.0000 | - | 0.0 | 1.3 | 0.2 | 0.6 |
| regression | random_forest_regressor | 3.0603 (3.0600-3.0652) | 2.3434 (1.2467-2.3707) | 0.77x | 0.8575 | 0.8514 | - | 47.0 | 18.1 | 13058.0 | 30829.9 |
| regression | gradient_boosting_regressor | 0.2810 (0.2796-0.2814) | 1.4677 (0.9558-1.4818) | 5.22x | 0.9368 | 0.9408 | - | 1.2 | 0.2 | 88.4 | 200.6 |
| regression | kneighbors_regressor | 0.0000 (0.0000-0.0000) | 0.0004 (0.0003-0.0005) | 10.85x | 0.6453 | 0.6453 | - | 8.7 | 0.3 | 393.8 | 394.3 |
| regression | svr | 0.1489 (0.0920-0.1716) | 0.1694 (0.1690-0.1723) | 1.14x | 0.2934 | 0.2934 | - | 0.3 | 6.2 | 393.9 | 403.9 |
| regression | mlp_regressor | 1.7195 (1.0486-1.9967) | 1.4715 (1.4657-1.4728) | 0.86x | 0.9967 | 0.9968 | - | 0.0 | 0.0 | 19.7 | 81.1 |
| highdim_clf | logistic_regression | 0.0043 (0.0042-0.0044) | 0.0086 (0.0085-0.0102) | 2.02x | 0.7975 | 0.7975 | 0.0 | 0.0 | 0.1 | 0.9 | 1.4 |
| highdim_clf | decision_tree_classifier | 0.1151 (0.1150-0.1152) | 0.1685 (0.1684-0.1687) | 1.46x | 0.6950 | 0.7200 | 1.1 | 0.0 | 0.0 | 17.1 | 34.6 |
| highdim_clf | random_forest_classifier | 0.8911 (0.6033-0.9085) | 1.0580 (1.0547-1.0583) | 1.19x | 0.8350 | 0.8675 | 1.9 | 5.5 | 0.0 | 1871.4 | 3885.4 |
| highdim_clf | gradient_boosting_classifier | 0.7555 (0.5880-1.1789) | 4.4941 (4.4924-4.5310) | 5.95x | 0.8550 | 0.8625 | 0.4 | 0.1 | 0.0 | 149.8 | 257.1 |
| highdim_clf | kneighbors_classifier | 0.0002 (0.0001-0.0002) | 0.0009 (0.0008-0.0010) | 5.70x | 0.9175 | 0.9175 | 0.0 | 4.4 | 0.2 | 1262.6 | 1263.1 |
| highdim_clf | svc | 0.0993 (0.0990-0.0997) | 0.0793 (0.0789-0.0795) | 0.80x | 0.9200 | 0.9200 | 0.0 | 0.0 | 0.0 | 1262.7 | 693.9 |
| highdim_clf | mlp_classifier | 3.3907 (2.1925-3.4418) | 0.8106 (0.8100-0.8111) | 0.24x | 0.9100 | 0.8800 | 1.8 | 0.0 | 0.0 | 83.0 | 328.1 |
