# Bundled example datasets

Small, classic real-world datasets exported to CSV so the examples run offline.
Regenerate them with `python3 scripts/export_datasets.py`.

| File | Rows | Features | Target | Task | Source |
|---|---|---|---|---|---|
| `iris.csv` | 150 | 4 | `species` (3 classes) | classification | Fisher's iris, UCI / R datasets |
| `wine.csv` | 178 | 13 | `cultivar` (3 classes) | classification | UCI ML Repository (Forina et al.) |
| `diabetes.csv` | 442 | 10 | `progression` | regression | Efron, Hastie, Johnstone & Tibshirani (2004) |
| `breast_cancer.csv` | 569 | 30 | `diagnosis` (2 classes) | classification | Wisconsin Diagnostic Breast Cancer, UCI |

All four are widely redistributed public research datasets (they ship with
scikit-learn). Check the original sources for their exact licensing before
redistributing them elsewhere.

The first column block is numeric; the target column is categorical (a string)
for the classification files and numeric for `diabetes.csv`. That is exactly
what `eml::DataEncoder` auto-detects: numeric columns become features,
categorical features are one-hot encoded and a categorical target becomes the
class label.
