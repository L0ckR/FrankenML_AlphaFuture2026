#!/usr/bin/env python3
"""Run three preregistered reference models, separate from the frozen agent.

No parameter selection or test-label fitting occurs. Predictions are formed
before the hidden-label NPZ is opened, then scored by the shared evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def run_one(name, base, output, threads, evaluator, evaluator_sha):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    case, destination = base / "cases" / name, output / name
    destination.mkdir(parents=True, exist_ok=False)
    meta = json.loads((case / "metadata.json").read_text())
    train = pd.read_csv(case / "data/train.csv", dtype={"row_id": str})
    test = pd.read_csv(case / "data/test.csv", dtype={"row_id": str})
    excluded = set(meta["id_columns"]) | {meta.get("target"), meta.get("group_column")}
    columns = [name for name in test if name not in excluded]
    x_train, x_test = train[columns].to_numpy(float), test[columns].to_numpy(float)
    assert np.isfinite(x_train).all() and np.isfinite(x_test).all()
    started = time.monotonic()
    if name == "wholesale":
        recipe = {"model": "KMeans", "n_clusters": 3, "n_init": 20, "random_state": SEED,
                  "preprocessing": "log1p then StandardScaler fitted on training features only"}
        model = Pipeline([("log1p", FunctionTransformer(np.log1p)), ("scale", StandardScaler()),
                          ("cluster", KMeans(n_clusters=3, n_init=20, random_state=SEED))])
        model.fit(x_train)
        fitted_at = time.monotonic()
        predictions = model.predict(x_test)
        diagnostics = {"fitted_clusters": int(model[-1].n_clusters),
                       "predicted_clusters": int(len(np.unique(predictions)))}
    elif name == "annthyroid":
        recipe = {"model": "IsolationForest", "n_estimators": 200, "random_state": SEED,
                  "contamination": "auto", "n_jobs": threads, "max_samples": "auto",
                  "preprocessing": "none", "score": "negative decision_function"}
        model = IsolationForest(n_estimators=200, random_state=SEED, contamination="auto", n_jobs=threads)
        model.fit(x_train)
        fitted_at = time.monotonic()
        predictions = -model.decision_function(x_test)
        diagnostics = {"training_anomaly_labels_loaded": False, "contamination_fit_from_labels": False}
    elif name == "ranking":
        from lightgbm import LGBMRanker
        labels = train[meta["target"]].to_numpy(dtype=np.int64)
        groups = train[meta["group_column"]].to_numpy()
        starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
        group_sizes = np.diff(np.r_[starts, len(groups)])
        if len(starts) != len(np.unique(groups)):
            raise ValueError("Ranking training queries are not contiguous")
        if (labels < 0).any():
            raise ValueError("Ranking relevance must be nonnegative")
        gains = (2. ** np.arange(int(labels.max()) + 1) - 1).tolist()
        recipe = {"model": "LGBMRanker", "objective": "lambdarank", "n_estimators": 300,
                  "num_leaves": 31, "learning_rate": .05, "label_gain": gains,
                  "random_state": SEED, "n_jobs": threads, "verbosity": -1,
                  "validation": "none; fixed iteration count, no early stopping or test labels"}
        model = LGBMRanker(objective="lambdarank", n_estimators=300, num_leaves=31,
                          learning_rate=.05, label_gain=gains, random_state=SEED, n_jobs=threads, verbosity=-1)
        model.fit(x_train, labels, group=group_sizes)
        fitted_at = time.monotonic()
        predictions = model.predict(x_test)
        diagnostics = {"training_queries": len(group_sizes), "fitted_iterations": int(model.n_estimators_)}
    else:
        raise ValueError(f"Unknown reference case: {name}")
    predicted_at = time.monotonic()
    prediction_path = destination / "predictions.npz"
    np.savez_compressed(prediction_path, prediction=predictions, row_ids=test.row_id.to_numpy(dtype=str))

    # Open evaluator truth only after the complete fit and prediction above.
    truth_path = base / "evaluator" / f"{name}.npz"
    with np.load(truth_path, allow_pickle=False) as labels:
        truth = labels["y_true"]
        expected_ids = labels["row_ids"].astype(str)
    if not np.array_equal(expected_ids, test.row_id.to_numpy(dtype=str)):
        raise ValueError("Reference predictions are not aligned to evaluator rows")
    scores = evaluator.score_values(meta, truth, predictions, train, test)
    result = {
        "case": name, "reference_only": True, "frozen_agent_result": False,
        "recipe": recipe, "parameters_selected_using_holdout": False,
        "holdout_labels_loaded_after_fit_and_predict": True,
        "training_rows": len(train), "test_rows": len(test), "predictor_count": len(columns),
        "fit_seconds": fitted_at - started, "predict_seconds": predicted_at - fitted_at,
        "total_seconds": time.monotonic() - started, "threads": threads,
        "affinity_cpus": sorted(os.sched_getaffinity(0)), "seed": SEED,
        "outer_metrics": scores, "diagnostics": diagnostics,
        "input_sha256": {filename: sha(case / filename) for filename in
                         ("metadata.json", "data/train.csv", "data/test.csv", "task.md")},
        "evaluator_truth_sha256": sha(truth_path), "prediction_sha256": sha(prediction_path),
        "reference_script_sha256": sha(__file__), "metric_evaluator_sha256": evaluator_sha,
        "limitations": meta.get("limitations", []) + [
            "Single fixed seed and recipe; this is a reference baseline, not SOTA or an agent improvement",
            "Reference predictions and models are not included in the submission archive"],
    }
    (destination / "result.json").write_text(json.dumps(result, indent=2, default=json_default, allow_nan=False) + "\n")
    print(json.dumps({"case": name, "reference_only": True, "outer_metrics": scores,
                      "fit_seconds": result["fit_seconds"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / ".local_setup/external_benchmark")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/external_benchmark_20261021/references")
    parser.add_argument("--cases", nargs="+", choices=["wholesale", "annthyroid", "ranking"],
                        default=["wholesale", "annthyroid", "ranking"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpus", default="14,15")
    args = parser.parse_args()
    os.sched_setaffinity(0, {int(cpu) for cpu in args.cpus.split(",")})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    evaluator_path = ROOT / "scripts/run_external_benchmark.py"
    evaluator_bytes = evaluator_path.read_bytes()
    spec = importlib.util.spec_from_file_location("external_benchmark_evaluator", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    # Execute exactly the bytes whose hash is reported, even if another agent
    # later updates the runner. This module's main() is not invoked.
    exec(compile(evaluator_bytes, str(evaluator_path), "exec"), evaluator.__dict__)
    evaluator_sha = hashlib.sha256(evaluator_bytes).hexdigest()
    for name in args.cases:
        run_one(name, args.base, args.output, args.threads, evaluator, evaluator_sha)


if __name__ == "__main__":
    main()
