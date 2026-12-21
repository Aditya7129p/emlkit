#!/usr/bin/env python3
"""scikit-learn side of the C++ vs Python comparison.

Prerequisites: scripts/generate_datasets.py and the C++ harness
(eml_example_compare_sklearn) must have produced the shared CSVs.

Usage:
  python3 scripts/compare_sklearn.py [data_dir] [eml_csv] [out_dir] [mode] [repeats]

Writes sklearn_<mode>.csv plus a merged report (compare_report_<mode>.md) with
median timings over `repeats` runs. Set EML_COMPARE_THREADS (or OMP/OPENBLAS/
MKL_NUM_THREADS) to control the Python-side thread pools; threadpoolctl is used
when installed.
"""
import csv
import json
import os
import pickle
import platform
import statistics
import sys
import time

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=200),
    "decision_tree_classifier": lambda: DecisionTreeClassifier(random_state=0),
    "random_forest_classifier": lambda: RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=n_jobs()),
    "gradient_boosting_classifier": lambda: GradientBoostingClassifier(n_estimators=100, random_state=0),
    "kneighbors_classifier": lambda: KNeighborsClassifier(n_neighbors=5),
    "svc": lambda: SVC(C=1.0),
    "mlp_classifier": lambda: MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0),
    "linear_regression": lambda: LinearRegression(),
    "ridge": lambda: Ridge(alpha=1.0),
    "random_forest_regressor": lambda: RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=n_jobs()),
    "gradient_boosting_regressor": lambda: GradientBoostingRegressor(n_estimators=100, random_state=0),
    "kneighbors_regressor": lambda: KNeighborsRegressor(n_neighbors=5),
    "svr": lambda: SVR(C=1.0),
    "mlp_regressor": lambda: MLPRegressor(hidden_layer_sizes=(100,), max_iter=300, random_state=0),
}

CLASSIFICATION_MODELS = {"logistic_regression", "decision_tree_classifier",
                         "random_forest_classifier", "gradient_boosting_classifier",
                         "kneighbors_classifier", "svc", "mlp_classifier"}


def n_jobs():
    """Forests honor n_jobs: one thread in single-thread mode for fairness."""
    return 1 if thread_limit() == 1 else -1


def parse_observations(text):
    return [float(v) for v in str(text).split(";") if v]


def median_iqr(values):
    """'median (q1-q3)' from raw observations."""
    if not values:
        return "-"
    vals = sorted(values)
    med = statistics.median(vals)
    if len(vals) < 2:
        return f"{med:.4f}"
    half = len(vals) // 2
    q1 = statistics.median(vals[:half]) if half else vals[0]
    q3 = statistics.median(vals[-half:]) if half else vals[-1]
    return f"{med:.4f} ({q1:.4f}-{q3:.4f})"


def rss_mb():
    """Resident set size of this process in MB (Linux)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def thread_limit():
    for name in ("EML_COMPARE_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        value = os.environ.get(name)
        if value:
            try:
                return max(1, int(value))
            except ValueError:
                pass
    return 0


def apply_thread_limit():
    limit = thread_limit()
    if limit <= 0:
        return "not limited"
    try:
        from threadpoolctl import threadpool_limits  # type: ignore

        threadpool_limits(limit)
        return f"threadpoolctl limited to {limit} threads"
    except ImportError:
        return f"threadpoolctl not installed; env vars set to {limit}"


def load_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    columns = list(zip(*rows[1:]))
    return {name: list(values) for name, values in zip(header, columns)}


def environment(mode, repeats):
    try:
        import sklearn
        version = sklearn.__version__
    except Exception:  # pragma: no cover
        version = "?"
    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "mode": mode,
        "repeats": repeats,
        "threads": thread_limit() or os.cpu_count() or 0,
        "thread_control": apply_thread_limit(),
        "cpu": cpu,
        "python": sys.version.split()[0],
        "sklearn": version,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "compare_data"
    eml_csv = sys.argv[2] if len(sys.argv) > 2 else "compare_eml.csv"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    mode = sys.argv[4] if len(sys.argv) > 4 else "multi"
    repeats = max(1, int(sys.argv[5])) if len(sys.argv) > 5 else 1
    os.makedirs(out_dir, exist_ok=True)

    env = environment(mode, repeats)
    print(f"sklearn comparison: threads={env['threads']} repeats={repeats} mode={mode}")
    print(f"  {env['thread_control']}")

    with open(os.path.join(data_dir, "manifest.json")) as f:
        datasets = json.load(f)

    results = []
    for spec in datasets:
        train = load_csv(os.path.join(data_dir, spec["name"] + "_train.csv"))
        test = load_csv(os.path.join(data_dir, spec["name"] + "_test.csv"))
        target = spec["target"]
        feature_names = [n for n in train if n != target]
        X_train = np.array([[float(v) for v in train[n]] for n in feature_names]).T
        X_test = np.array([[float(v) for v in test[n]] for n in feature_names]).T
        y_train_raw = train[target]
        y_test_raw = test[target]

        classification = spec["task"] == "classification"
        if classification:
            classes = sorted(set(y_train_raw))
            lookup = {c: i for i, c in enumerate(classes)}
            y_train = np.array([lookup[v] for v in y_train_raw])
            y_test = np.array([lookup[v] for v in y_test_raw])
        else:
            y_train = np.array([float(v) for v in y_train_raw])
            y_test = np.array([float(v) for v in y_test_raw])

        print(f"== {spec['name']} ({X_train.shape[0]} train, {X_test.shape[0]} test, {X_train.shape[1]} features)")
        for name, factory in MODELS.items():
            if (name in CLASSIFICATION_MODELS) != classification:
                continue
            fit_times, predict_times, metrics, memories = [], [], [], []
            model_kb = 0.0
            for _ in range(repeats):
                model = factory()
                before = rss_mb()
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                fit_times.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                pred = model.predict(X_test)
                predict_times.append(time.perf_counter() - t0)
                memories.append(max(0.0, rss_mb() - before))
                metrics.append(accuracy_score(y_test, pred) if classification
                               else r2_score(y_test, pred))
                model_kb = len(pickle.dumps(model)) / 1024
            row = {"dataset": spec["name"], "model": name,
                   "fit_s": statistics.median(fit_times),
                   "predict_s": statistics.median(predict_times),
                   "metric": statistics.median(metrics),
                   "model_kb": model_kb, "mem_mb": max(memories), "repeats": repeats,
                   "fit_obs": ";".join(f"{v:.9f}" for v in fit_times),
                   "predict_obs": ";".join(f"{v:.9f}" for v in predict_times),
                   "task": spec["task"], "n_test": int(X_test.shape[0])}
            results.append(row)
            print(f"  {name}: fit {row['fit_s']:.4f}s, metric {row['metric']:.4f}")

    fields = ["dataset", "model", "fit_s", "predict_s", "metric", "model_kb", "mem_mb", "repeats",
              "fit_obs", "predict_obs"]
    with open(os.path.join(out_dir, f"sklearn_{mode}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # Merge with the C++ results and print the comparison table.
    eml = {}
    if os.path.exists(eml_csv):
        with open(eml_csv) as f:
            for row in csv.DictReader(f):
                eml[(row["dataset"], row["model"])] = row

    print("\n" + "=" * 128)
    print(f"{'dataset':<14}{'model':<29}{'fit eml/sk (s)':>24}{'pred eml/sk':>22}{'score eml/sk':>20}{'mem MB eml/sk':>18}{'size KB eml/sk':>18}")
    print("=" * 128)
    rows_md = ["| dataset | model | fit C++ (s) | fit sklearn (s) | speedup | score C++ | score sklearn | |diff|/SE | mem C++ (MB) | mem sklearn (MB) | model KB C++ | model KB sklearn |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    noisy = 0
    comparable = 0
    for r in results:
        key = (r["dataset"], r["model"])
        if key not in eml:
            continue
        e = eml[key]
        fit_ratio = r["fit_s"] / max(float(e["fit_s"]), 1e-9)
        # Binomial standard error of the accuracy difference: a 400-sample
        # holdout has ~2% SE, so small gaps are not evidence of a real gap.
        if r.get("task") == "classification" and r.get("n_test"):
            p = float(r["metric"])
            se = max((p * (1 - p) / r["n_test"]) ** 0.5, 1e-9)
            sigma = abs(float(e["metric"]) - p) / se
            comparable += 1
            if sigma < 2:
                noisy += 1
            sigma_text = f"{sigma:.1f}"
        else:
            sigma_text = "-"
        print(f"{r['dataset']:<14}{r['model']:<29}"
              f"{float(e['fit_s']):>11.4f}/{r['fit_s']:<11.4f}"
              f"{float(e['predict_s']):>10.4f}/{r['predict_s']:<10.4f}"
              f"{float(e['metric']):>9.4f}/{r['metric']:<9.4f}"
              f"{sigma_text:>7}"
              f"{float(e.get('mem_mb', 0)):>8.1f}/{r['mem_mb']:<8.1f}"
              f"{float(e['model_kb']):>8.1f}/{r['model_kb']:<8.1f}")
        eml_fit_text = median_iqr(parse_observations(e.get("fit_obs", "")))
        rows_md.append(f"| {r['dataset']} | {r['model']} | {eml_fit_text} | "
                       f"{median_iqr(parse_observations(r['fit_obs']))} | {fit_ratio:.2f}x | "
                       f"{float(e['metric']):.4f} | {r['metric']:.4f} | {sigma_text} | "
                       f"{float(e.get('mem_mb', 0)):.1f} | {r['mem_mb']:.1f} | "
                       f"{float(e['model_kb']):.1f} | {r['model_kb']:.1f} |")
    print("=" * 128)
    print("speedup > 1 means Easy Mlearning was faster")
    if comparable:
        print(f"accuracy: {noisy}/{comparable} model/dataset pairs differ by less than 2 standard "
              "errors (i.e. within holdout noise)")

    with open(os.path.join(out_dir, f"compare_report_{mode}.md"), "w") as f:
        f.write(f"# Easy Mlearning vs scikit-learn ({mode}-thread)\n\n")
        f.write("Same datasets, same train/test split, default-ish hyperparameters.\n\n")
        f.write("**Method**\n\n")
        f.write("- Datasets: `scripts/generate_datasets.py` (sklearn `make_classification` /\n")
        f.write("  `make_regression`, fixed seeds, 80/20 train/test split written as CSV).\n")
        f.write("- Both implementations read the same CSVs; timing covers only `fit` / `predict`.\n")
        f.write(f"- {repeats} repetition(s) per model; medians reported.\n")
        f.write(f"- Threads: {env['threads']} ({env['thread_control']}); CPU: {env['cpu']}.\n")
        f.write(f"- Python {env['python']}, scikit-learn {env['sklearn']}, numpy {env['numpy']}.\n")
        f.write("- Score: test accuracy (classification) or R^2 (regression).\n")
        f.write("- Model size: serialized bytes (`.eml` binary format vs Python pickle).\n")
        f.write("- Memory: approximate RSS delta of the process around each run.\n")
        f.write("- Timings are medians on a shared machine - treat small differences as noise.\n\n")
        f.write("\n".join(rows_md) + "\n")
    print(f"\nwrote {out_dir}/sklearn_{mode}.csv and {out_dir}/compare_report_{mode}.md")


if __name__ == "__main__":
    main()
