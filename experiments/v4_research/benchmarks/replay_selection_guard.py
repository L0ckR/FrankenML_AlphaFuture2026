"""Conditional INNER replay of an isolated final-selection patch; no model/API calls.

The frozen old Engine.select must first reproduce its saved final selection to
1e-10. Only then is the patched final selector evaluated on the same successes.
Train labels and classification feature rows reconstruct the existing grouped
calibration procedure. No test predictions or outer/sealed labels are loaded.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from frankenml.ensemble import convex_ensemble, guarded_postprocess, apply_postprocess
from frankenml.metrics import score_predictions, direction, validate_predictions
from frankenml.journal import atomic_json

TOLERANCE = 1e-10
PATCH_METHODS = {"select", "_ensemble_selection", "_incumbent_selection"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}, sort_keys=True).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def load_engine_methods(path):
    """Compile exactly the selector methods; never import Engine's planner/worker."""
    tree = ast.parse(Path(path).read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engine")
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in PATCH_METHODS]
    require(any(node.name == "select" for node in methods), "Engine.select is missing")
    selected = ast.ClassDef(name="ReplayEngine", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
    environment = {"np": np, "pd": pd, "copy": copy, "convex_ensemble": convex_ensemble,
                   "guarded_postprocess": guarded_postprocess, "apply_postprocess": apply_postprocess,
                   "score_predictions": score_predictions, "direction": direction, "atomic_json": atomic_json}
    exec(compile(module, str(path), "exec"), environment)
    return environment["ReplayEngine"]


def method_scope_check(base, patched):
    def split(path):
        tree = ast.parse(Path(path).read_text())
        engine = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engine")
        methods = {node.name: ast.dump(node, include_attributes=False) for node in engine.body if isinstance(node, ast.FunctionDef)}
        engine.body = [node for node in engine.body if not isinstance(node, ast.FunctionDef)]
        return methods, ast.dump(tree, include_attributes=False)
    before, before_other = split(base)
    after, after_other = split(patched)
    changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
    require(set(changed) == PATCH_METHODS and before_other == after_other, "Patch changes methods outside the authorized selector scope")
    return {"changed_functions": ["Engine." + name for name in changed],
            "all_other_engine_methods_unchanged": True, "all_other_module_ast_unchanged": True}


def make_engine(engine_class, directory, records, predictions, y, task_type, metric,
                config, features=None, classes=None, valid_idx=None, incumbent=None):
    engine = engine_class()
    engine.directory = Path(directory)
    engine.directory.mkdir(parents=True, exist_ok=True)
    engine.config = SimpleNamespace(**config)
    engine.valid_idx = np.arange(len(y)) if valid_idx is None else valid_idx
    engine.y_valid = np.asarray(y)[engine.valid_idx]
    engine.task = SimpleNamespace(task_type=task_type, metric=metric, y=np.asarray(y),
                                  X=features if features is not None else pd.DataFrame({"fixture_row": np.arange(len(y))}),
                                  classes=classes or [])
    # Dummy test predictions only exercise local shape/weight mapping. They are
    # explicitly not real test predictions and are never scored or published.
    dummy = np.zeros((1, len(classes))) if task_type == "classification" else np.zeros(1)
    engine.successes = [(copy.deepcopy(record), prediction.copy(), dummy.copy()) for record, prediction in zip(records, predictions)]
    engine.best_state = copy.deepcopy(incumbent)
    engine._write = lambda prediction, source, score=None: None
    return engine


class Evidence:
    def __init__(self):
        self.files, self.arrays = {}, {}

    def track(self, path, purpose):
        path = Path(path).resolve()
        require("sealed" not in path.parts and "outer" not in path.parts, "Outer/sealed inputs are forbidden")
        self.files[str(path)] = {"sha256": sha(path), "purpose": purpose}
        return path

    def json(self, path):
        return json.loads(self.track(path, "recorded_inner_metadata").read_text())

    def npz(self, path, name):
        require(name in {"valid_pred", "valid_idx", "train_idx"}, "Only inner members may be loaded")
        path = self.track(path, "only_inner_npz_members_loaded")
        with np.load(path, allow_pickle=False) as archive:
            value = np.array(archive[name], copy=True)
        self.arrays.setdefault(str(path), {})[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": array_sha(value)}
        return value


def load_run(directory, evidence):
    work = Path(directory).resolve()
    if (work / "trials.json").is_file():
        run, work = work, work.parent.parent
        require(run.parent.name == "frankenml_runs", "Unexpected direct run layout")
    else:
        top_report = evidence.json(work / "frankenml_report.json")
        run = work / "frankenml_runs" / Path(top_report["run_directory"]).name
    report, config = evidence.json(run / "report.json"), evidence.json(run / "config.json")
    profile = evidence.json(run / "profile.json")
    saved = evidence.json(run / "selection.json")
    require(report["selection"] == saved and config["ensemble"] is True, "Expected a completed ensemble run")
    train_idx = evidence.npz(run / "split.npz", "train_idx")
    valid_idx = evidence.npz(run / "split.npz", "valid_idx")
    digest = hashlib.sha256(np.asarray(train_idx, dtype=np.int64).tobytes() + np.asarray(valid_idx, dtype=np.int64).tobytes()).hexdigest()
    require(digest == report["split_hash"], "Recorded split hash mismatch")
    target, task_type = report["target"], report["task_type"]
    train = evidence.track(work / "train.csv", "target_and_classification_features_for_original_inner_calibration")
    feature_columns = list(profile["dtypes"]) if task_type == "classification" else []
    dtype = {col: object for col in profile.get("categorical_columns", []) if col in feature_columns}
    frame = pd.read_csv(train, usecols=[target, *feature_columns], dtype=dtype, encoding="utf-8-sig", low_memory=False)
    require(len(frame) == report["training_rows"] and not frame[target].isna().any(), "Target rows mismatch; no filtering is allowed")
    if task_type == "classification":
        counts = sorted(profile["target_summary"]["class_counts"], key=lambda row: row["class_index"])
        classes = [row["class_label"] for row in counts]
        y = pd.Categorical(frame[target], categories=classes).codes.astype(np.int64)
        require((y >= 0).all() and np.array_equal(np.bincount(y, minlength=len(classes)), [row["count"] for row in counts]),
                "Class mapping/counts differ from the recorded profile")
        features = frame.loc[:, feature_columns].copy()
        for column in profile["categorical_columns"]:
            features[column] = features[column].astype(object).where(features[column].notna(), np.nan)
        require({col: str(features[col].dtype) for col in features} == profile["dtypes"], "Feature dtypes changed; group hashes would be invalid")
    else:
        require(task_type == "regression", "Unknown task type")
        y = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=np.float64)
        require(np.isfinite(y).all(), "Nonfinite targets")
        features, classes = None, []
    indices = np.concatenate([train_idx, valid_idx])
    require(len(indices) == len(y) and np.array_equal(np.sort(indices), np.arange(len(y))), "Split is not a complete disjoint partition")
    selected_valid_idx = evidence.npz(run / "selected_predictions.npz", "valid_idx")
    require(np.array_equal(selected_valid_idx, valid_idx), "Selected validation rows mismatch")
    saved_pred = evidence.npz(run / "selected_predictions.npz", "valid_pred")
    records = [row for row in evidence.json(run / "trials.json") if row["status"] == "ok"]
    predictions, errors = [], []
    for record in records:
        require(record.get("training_completed") is True and record["split_hash"] == digest, "Successful trial lacks training/split evidence")
        prediction = evidence.npz(run / "trials" / record["trial_id"] / "predictions.npz", "valid_pred")
        prediction = validate_predictions(prediction, len(valid_idx), task_type, len(classes))
        score = float(score_predictions(y[valid_idx], prediction, report["metric"]))
        errors.append(abs(score - record["score"]))
        require(errors[-1] <= TOLERANCE, "Stored trial score does not reproduce: " + record["trial_id"])
        predictions.append(prediction)
    require(records and len(valid_idx) == report["validation_rows"], "Missing successes/validation rows")
    return {"run": run, "records": records, "predictions": predictions, "report": report,
            "config": config, "saved": saved, "saved_prediction": saved_pred,
            "y": y, "features": features, "classes": classes, "valid_idx": valid_idx,
            "max_trial_score_error": max(errors), "inner_target_sha256": array_sha(y[valid_idx]),
            "calibration_group_hash_sha256": array_sha(pd.util.hash_pandas_object(features.iloc[valid_idx], index=False).to_numpy()) if features is not None else None}


def replay(run, old_class, new_class, directory):
    arguments = {key: run[key] for key in ("records", "predictions", "y", "config", "features", "classes", "valid_idx")}
    arguments.update(task_type=run["report"]["task_type"], metric=run["report"]["metric"])
    old = make_engine(old_class, directory / "old", **arguments)
    old_state = old.select(final=True)
    with np.load(old.directory / "selected_predictions.npz", allow_pickle=False) as archive:
        old_prediction = archive["valid_pred"].copy()
    saved = run["saved"]
    checks = {"score_error": abs(old_state["score"] - saved["score"]),
              "weight_max_abs_error": float(np.max(np.abs(np.asarray(old_state["weights"]) - np.asarray(saved["weights"])))),
              "prediction_max_abs_error": float(np.max(np.abs(old_prediction - run["saved_prediction"]))),
              "single_best_score_error": abs(old_state["single_best_score"] - saved["single_best_score"]),
              "single_best_trial_identical": old_state["single_best_trial"] == saved["single_best_trial"],
              "postprocess_identical": old_state["postprocess"] == saved["postprocess"],
              "members_identical": old_state["members"] == saved["members"]}
    require(all(value if isinstance(value, bool) else value <= TOLERANCE for value in checks.values()),
            "OLD selection reproduction failed; guarded branch was not evaluated")
    new = make_engine(new_class, directory / "guarded", **arguments)
    # The actual intermediate v2 state is the single best, not the old final
    # ensemble. Reconstruct it without changing the saved candidate trajectory.
    new.select(final=False)
    guarded = new.select(final=True)
    with np.load(new.directory / "selected_predictions.npz", allow_pickle=False) as archive:
        guarded_prediction = archive["valid_pred"].copy()
    guard = guarded["selection_guard"]
    require(abs(guard["all_pool_score"] - old_state["score"]) <= TOLERANCE, "All-origin branch changed unexpectedly")
    sign = -1. if direction(run["report"]["metric"]) == "minimize" else 1.
    require(sign * (guarded["score"] - old_state["score"]) >= -TOLERANCE, "Guard degraded old final selection")
    if guard["builtin_pool_score"] is not None:
        require(sign * (guarded["score"] - guard["builtin_pool_score"]) >= -TOLERANCE, "Builtin-pool guarantee failed")
    return {"run_directory": str(run["run"]), "metric": run["report"]["metric"],
            "task_type": run["report"]["task_type"], "successful_trials": len(run["records"]),
            "max_trial_score_error": run["max_trial_score_error"], "inner_target_sha256": run["inner_target_sha256"],
            "calibration_group_hash_sha256": run["calibration_group_hash_sha256"],
            "old_reproduction": {"passed": True, "tolerance": TOLERANCE, **checks},
            "old_selection": old_state, "guarded_selection": guarded,
            "conditional_inner_metric_gain": sign * (guarded["score"] - old_state["score"]),
            "old_prediction_sha256": array_sha(old_prediction), "guarded_prediction_sha256": array_sha(guarded_prediction),
            "guarded_prediction_equal_old": bool(np.array_equal(guarded_prediction, old_prediction))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="Unique name=completed run/work directory; repeat as needed")
    parser.add_argument("--base-engine", type=Path, default=ROOT / "frankenml/engine.py")
    parser.add_argument("--patched-engine", type=Path, default=ROOT / "validation/release_guard_v3/engine.py")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    evidence = Evidence()
    scope = method_scope_check(args.base_engine, args.patched_engine)
    old_class, new_class = load_engine_methods(args.base_engine), load_engine_methods(args.patched_engine)
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "post_hoc_final_only_guard_replay_on_realized_v2_inner_trajectory", "new_agent_run": False,
              "independent_evaluation": False, "primary_selection_changed": False,
              "model_training_runs": 0, "api_calls": 0, "outer_labels_loaded": False,
              "sealed_labels_loaded": False, "test_labels_loaded": False, "test_prediction_members_loaded": False,
              "extra_ensembles_only_after_search": True, "base_engine_sha256": sha(args.base_engine),
              "patched_engine_sha256": sha(args.patched_engine), "patch_scope_check": scope,
              "selection_source_sha256": {str(ROOT / "frankenml" / name): sha(ROOT / "frankenml" / name) for name in ("ensemble.py", "metrics.py", "journal.py")},
              "analyzer_sha256": sha(Path(__file__)), "runs": {},
              "limitations": ["The replay conditions on already realized candidates, their saved predictions, split and adaptively reused inner labels; it is not a new agent run or independent assessment.",
                              "The guard protects the available builtin pool and a materialized incumbent, not every possible historical LLM ensemble or an unattained global optimum.",
                              "Refits/submissions are not executed. Runtime, API responses and full-refit test quality cannot be transferred from v2 to a future v3 live run.",
                              "Whole NPZ bytes are hashed, but only valid_pred/valid_idx/train_idx members are loaded; dummy test arrays are used solely by an isolated selector with disabled submission writes."]}
    try:
        with tempfile.TemporaryDirectory(prefix="franken-final-guard-") as temporary:
            for number, raw in enumerate(args.run):
                name, directory = raw.split("=", 1)
                require(name and name not in result["runs"], "Each run name must be unique")
                run = load_run(Path(directory), evidence)
                item = replay(run, old_class, new_class, Path(temporary) / str(number))
                result["runs"][name] = item
                print(json.dumps({"run": name, "old_reproduced": True, "old_score": item["old_selection"]["score"],
                                  "guarded_score": item["guarded_selection"]["score"],
                                  "chosen_pool": item["guarded_selection"]["selection_guard"]["chosen_pool"]}), flush=True)
        result.update(exact_inputs=evidence.files, loaded_array_members=evidence.arrays,
                      analysis_wall_seconds=time.monotonic() - started)
        output = args.output.resolve()
        require(str(output) not in evidence.files, "Output must not overwrite run evidence")
        atomic_json(output, result)
        print("JSON:", output)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(2, f"Guard replay stopped: {exc}\n")


if __name__ == "__main__":
    main()
