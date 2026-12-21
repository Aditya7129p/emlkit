#!/usr/bin/env python3
"""Generates the datasets shared by the C++ and scikit-learn comparison.

Usage: python3 scripts/generate_datasets.py [output_dir]
Writes train/test CSVs (80/20 split) plus a manifest.json describing them.
Requires numpy + scikit-learn (only for dataset generation).
"""
import json
import os
import sys

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split


def save_split(name, X, y, target, task, out_dir, seed=0):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    n_features = X.shape[1]
    feature_names = [f"f{j}" for j in range(n_features)]
    header = ",".join(feature_names + [target])
    for split, Xs, ys in (("train", X_train, y_train), ("test", X_test, y_test)):
        path = os.path.join(out_dir, f"{name}_{split}.csv")
        with open(path, "w") as f:
            f.write(header + "\n")
            for row, label in zip(Xs, ys):
                values = ",".join(f"{v:.8g}" for v in row)
                f.write(f"{values},{label}\n")
    return {"name": name, "task": task, "target": target, "n_features": n_features,
            "n_train": int(X_train.shape[0]), "n_test": int(X_test.shape[0])}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "compare_data"
    os.makedirs(out_dir, exist_ok=True)
    manifest = []

    X, y = make_classification(n_samples=3000, n_features=10, n_informative=6,
                               n_classes=3, n_clusters_per_class=1, random_state=1)
    y = y.astype(int)
    manifest.append(save_split("blobs_clf", X, y, "label", "classification", out_dir))

    X, y = make_regression(n_samples=3000, n_features=20, n_informative=10, noise=0.1,
                           random_state=2)
    manifest.append(save_split("regression", X, y, "target", "regression", out_dir))

    X, y = make_classification(n_samples=2000, n_features=100, n_informative=20,
                               n_classes=2, random_state=3)
    y = y.astype(int)
    manifest.append(save_split("highdim_clf", X, y, "label", "classification", out_dir))

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {len(manifest)} dataset(s) to {out_dir}")


if __name__ == "__main__":
    main()
