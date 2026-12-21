#!/usr/bin/env python3
"""Exports the small real-world datasets bundled with scikit-learn to CSV.

The CSVs under examples/data/ are checked into the repository so that the
example programs run offline and reproducibly. Regenerate them with:

    python3 scripts/export_datasets.py

Requires numpy + scikit-learn (only for this one-off export; the C++ examples
do not need Python).

Sources (all classic, freely distributed datasets):
- iris: Fisher (1936), UCI / R datasets
- wine: UCI Machine Learning Repository (Forina et al.)
- diabetes: Efron, Hastie, Johnstone, Tibshirani (2004), Stanford
- breast_cancer: Wisconsin Diagnostic Breast Cancer, UCI
"""
import csv
import os

from sklearn import datasets

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "examples", "data")


def sanitize(name):
    return (name.strip().replace(" ", "_").replace("(", "").replace(")", "")
            .replace("/", "_").replace("__", "_"))


def export(name, data, target, feature_names, target_name, class_names=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + ".csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([sanitize(n) for n in feature_names] + [target_name])
        for row, label in zip(data, target):
            value = class_names[label] if class_names is not None else f"{label:.6g}"
            writer.writerow([f"{v:.6g}" for v in row] + [value])
    print(f"wrote {path} ({len(data)} rows, {len(feature_names)} features)")


def main():
    iris = datasets.load_iris()
    export("iris", iris.data, iris.target, iris.feature_names, "species", iris.target_names)

    wine = datasets.load_wine()
    wine_names = [f"cultivar_{i}" for i in range(len(wine.target_names))]
    export("wine", wine.data, wine.target, wine.feature_names, "cultivar", wine_names)

    diabetes = datasets.load_diabetes()
    export("diabetes", diabetes.data, diabetes.target, diabetes.feature_names, "progression")

    cancer = datasets.load_breast_cancer()
    export("breast_cancer", cancer.data, cancer.target, cancer.feature_names, "diagnosis",
           cancer.target_names)


if __name__ == "__main__":
    main()
