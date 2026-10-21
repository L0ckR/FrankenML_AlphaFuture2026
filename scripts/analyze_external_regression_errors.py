#!/usr/bin/env python3
"""Read-only comparison of completed external regression runs.

Outputs contain aggregates and provenance hashes only. These are development
diagnostics on already opened holdouts: do not use them to select a new model
and then claim independent quality on these same rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V11_SHA256 = "7cf98d5344281e56d4963a52c42d05e6337db05ba5d4a0ae0bf996e3e6599558"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check_completed(agent, reference):
    """Check completion before opening evaluator labels or predictions."""
    if not (agent["passed"] and agent["returncode"] == 0
            and agent["runtime"]["status"] == "completed"
            and agent["runtime"]["submission_provenance"]["full_refit_complete"]):
        raise ValueError("Agent run is not a successfully completed full refit")
    if agent["archive_sha256"] != V11_SHA256:
        raise ValueError("This diagnostic requires the frozen v11 archive")
    if not (reference["passed"] and reference["returncode"] == 0
            and reference["training"]["full_refit_complete"]
            and reference["outer_labels_loaded_after_worker_exit"]
            and not reference["training"]["outer_labels_loaded"]):
        raise ValueError("Reference completion or label separation is unverified")


def read_prediction(path, ids, target):
    frame = pd.read_csv(path, dtype={"row_id": str})
    if list(frame.columns) != ["row_id", target] or not np.array_equal(frame.row_id.to_numpy(), ids):
        raise ValueError(f"Prediction schema or row order mismatch: {path}")
    prediction = frame[target].to_numpy(dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError(f"Nonfinite prediction: {path}")
    return prediction


def metrics(case, truth, prediction):
    if not len(truth):
        return None
    if case == "ames":
        error = prediction - truth
        return {"rmse_log": float(np.sqrt(np.mean(error ** 2))),
                "mae_log": float(np.mean(np.abs(error))), "bias_log": float(np.mean(error))}
    if (truth < 0).any() or (prediction < 0).any():
        raise ValueError("RMSLE requires nonnegative values; diagnostics do not clip")
    error = np.log1p(prediction) - np.log1p(truth)
    return {"rmsle": float(np.sqrt(np.mean(error ** 2))), "mae_log1p": float(np.mean(np.abs(error))),
            "bias_log1p": float(np.mean(error)), "bias_count": float(np.mean(prediction - truth)),
            "mae_count": float(np.mean(np.abs(prediction - truth)))}


def comparison(case, mask, truth, predictions):
    values = {name: metrics(case, truth[mask], prediction[mask]) for name, prediction in predictions.items()}
    output = {"n": int(np.sum(mask)), **values}
    if output["n"]:
        primary = "rmse_log" if case == "ames" else "rmsle"
        agent, reference = values["frozen_agent_v11"][primary], values["fixed_catboost"][primary]
        output["agent_minus_reference_primary_error"] = agent - reference
        output["agent_relative_error_change_percent"] = 100 * (agent / reference - 1) if reference else None
    return output


def feature_overlap_sensitivity(train, test, target, truth, predictions):
    """Remove overlapping Ames test feature groups for scoring only, without refit."""
    columns = [column for column in train if column not in {"row_id", target}]
    # Concatenation aligns dtypes before hashing; the ID and target are excluded.
    features = pd.concat([train[columns], test[columns]], ignore_index=True)
    hashes = pd.util.hash_pandas_object(features, index=False).to_numpy(dtype=np.uint64)
    train_hashes, test_hashes = hashes[:len(train)], hashes[len(train):]
    shared = np.intersect1d(train_hashes, test_hashes)
    # Confirm exact equality inside every shared hash group, not just a hash hit.
    for group in shared:
        positions = np.flatnonzero(hashes == group)
        first = features.iloc[positions[0]]
        if not all(first.equals(features.iloc[position]) for position in positions[1:]):
            raise ValueError("Feature hash collision or non-identical row group")
    excluded = np.isin(test_hashes, shared)
    return {"kind": "post_fit_sensitivity_excluding_test_feature_groups_seen_in_training",
            "primary_result_unchanged": True, "no_retraining_or_model_selection": True,
            "primary_split_limitation": "Ames primary split is row-random, not disjoint by exact feature groups",
            "exact_match_definition": "All feature columns, excluding row_id and target; aligned pandas dtypes, matching missing values; hash hits checked by exact row equality",
            "feature_columns_compared": len(columns),
            "overlapping_feature_groups": len(shared),
            "training_rows_in_overlapping_groups": int(np.isin(train_hashes, shared).sum()),
            "excluded_test_rows": int(excluded.sum()), "remaining_test_rows": int((~excluded).sum()),
            "same_predictions_scored_on_remaining_rows": comparison("ames", ~excluded, truth, predictions)}


def analyze_case(case, data_root, benchmark):
    directory = data_root / "cases" / case
    agent_dir, reference_dir = benchmark / "results" / case, benchmark / "references" / case
    agent = read_json(agent_dir / "result.json")
    reference = read_json(reference_dir / "result.json")
    check_completed(agent, reference)
    agent_protocol = read_json(agent_dir / "protocol.json")
    reference_protocol = reference["protocol"]
    # Both runs must have received precisely the same frozen case files.
    if set(agent_protocol["input_sha256"]) != set(reference_protocol["input_sha256"]):
        raise ValueError("Agent and reference input manifests differ")
    for relative, expected in agent_protocol["input_sha256"].items():
        if reference_protocol["input_sha256"].get(relative) != expected or digest(directory / relative) != expected:
            raise ValueError(f"Input mismatch or change after fitting: {case}/{relative}")
    meta = read_json(directory / "metadata.json")
    train = pd.read_csv(directory / "data/train.csv", dtype={"row_id": str})
    test = pd.read_csv(directory / "data/test.csv", dtype={"row_id": str})
    if meta["target"] in test:
        raise ValueError("Case exposes outer target to the agent")
    # Both processes have completed. Only now open the evaluator-owned labels.
    evaluator = data_root / "evaluator" / f"{case}.npz"
    with np.load(evaluator, allow_pickle=False) as saved:
        truth, ids = np.asarray(saved["y_true"], dtype=float), saved["row_ids"].astype(str)
    if truth.shape != (len(test),) or not np.isfinite(truth).all() or not np.array_equal(ids, test.row_id.to_numpy()):
        raise ValueError("Invalid evaluator labels or ordering")
    prediction_paths = {"frozen_agent_v11": agent_dir / "submission.csv", "fixed_catboost": reference_dir / "submission.csv"}
    predictions = {name: read_prediction(path, ids, meta["target"]) for name, path in prediction_paths.items()}
    all_rows = np.ones(len(test), dtype=bool)
    output = {"overall": comparison(case, all_rows, truth, predictions), "slices": {},
              "integrity": {"same_input_hashes": True, "current_case_unchanged": True,
                            "same_test_rows_and_order": True, "both_full_refits_complete": True,
                            "finite_predictions": True, "labels_loaded_after_completion_checks": True},
              "provenance": {"agent_result_sha256": digest(agent_dir / "result.json"),
                             "reference_result_sha256": digest(reference_dir / "result.json"),
                             "evaluator_sha256": digest(evaluator),
                             "train_csv_sha256": digest(directory / "data/train.csv"),
                             "test_csv_sha256": digest(directory / "data/test.csv"),
                             "predictions_sha256": {name: digest(path) for name, path in prediction_paths.items()}}}
    primary = "rmse_log" if case == "ames" else "rmsle"
    result_key = "rmse" if case == "ames" else "rmsle"
    for name, result in [("frozen_agent_v11", agent), ("fixed_catboost", reference)]:
        if not np.isclose(output["overall"][name][primary], result["outer_metrics"][result_key], atol=1e-12, rtol=0):
            raise ValueError(f"Recomputed metric disagrees with completed result: {case}/{name}")
    if case == "ames":
        # Thresholds are derived exclusively from the outer training prices.
        thresholds = np.quantile(np.exp(train[meta["target"]].to_numpy(dtype=float)), [.25, .5, .75], method="linear")
        buckets = np.searchsorted(thresholds, np.exp(truth), side="right")
        output["slices"]["train_price_quartiles"] = {
            "threshold_source": "exp(log_sale_price) from outer training rows only",
            "quantile_method": "numpy.quantile(method='linear')",
            "thresholds_price": thresholds.tolist(),
            "interval_rule": "Q1 price<q25; Q2 q25<=price<q50; Q3 q50<=price<q75; Q4 price>=q75",
            "assignment_note": "Outer true prices assign completed predictions to common diagnostic buckets; they are never used to fit or choose models",
            "buckets": [{"bucket": f"Q{i + 1}", **comparison(case, buckets == i, truth, predictions)} for i in range(4)]}
        output["sensitivity_exact_feature_overlap"] = feature_overlap_sensitivity(train, test, meta["target"], truth, predictions)
    else:
        times = pd.to_datetime(test["observation_time"], format="%Y-%m-%d %H:%M:%S", errors="raise")
        month = times.dt.strftime("%Y-%m")
        output["slices"]["calendar_month"] = {
            "bucket_source": "Test observation_time features; same rows for both models",
            "buckets": [{"bucket": value, **comparison(case, (month == value).to_numpy(), truth, predictions)}
                        for value in sorted(month.unique())]}
        output["slices"]["hour_of_day"] = {
            "bucket_source": "Hour extracted from test observation_time features; same rows for both models",
            "buckets": [{"bucket": hour, **comparison(case, (times.dt.hour == hour).to_numpy(), truth, predictions)}
                        for hour in range(24)]}
    for values in output["slices"].values():
        if sum(item["n"] for item in values["buckets"]) != len(test):
            raise ValueError("Diagnostic buckets do not partition the outer test")
        # The common slices must reconcile exactly to each overall mean/RMSE.
        for model in predictions:
            for metric, overall in output["overall"][model].items():
                squared = metric == primary
                weighted = sum(item["n"] * (item[model][metric] ** 2 if squared else item[model][metric])
                               for item in values["buckets"] if item["n"]) / len(test)
                if squared:
                    weighted = np.sqrt(weighted)
                if not np.isclose(weighted, overall, atol=1e-12, rtol=0):
                    raise ValueError("Slice metrics do not reconcile to the overall metric")
    output["integrity"]["all_slices_partition_and_reconcile_to_overall"] = True
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "experiments/external_benchmark_20261021")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".local_setup/external_benchmark")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.benchmark_root / "diagnostics/regression.json"
    report = {"evaluation": "development_only_post_fit_error_diagnostics", "independent_validation": False,
              "archive_sha256": V11_SHA256, "script_sha256": digest(__file__),
              "restrictions": ["Outer holdouts are already opened; these slices are descriptive diagnostics only",
                               "Do not select a new model using these results and report its performance on these same rows as independent validation",
                               "No training, source changes, archive changes, or row-level data exports are performed"],
              "bias_convention": "Prediction minus truth; positive bias indicates overprediction, negative bias underprediction",
              "error_scales": {"ames": "Natural-log price", "bike": "Natural log1p count; bias_count and mae_count additionally use original rental-count units"},
              "cases": {case: analyze_case(case, args.data_root, args.benchmark_root) for case in ["ames", "bike"]}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "overall": {name: result["overall"] for name, result in report["cases"].items()}}, indent=2))


if __name__ == "__main__":
    main()
