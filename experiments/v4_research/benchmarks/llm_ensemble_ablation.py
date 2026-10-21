"""Post-hoc REGRESSION ensemble ablation on already saved inner predictions.

Example:
    python benchmarks/llm_ensemble_ablation.py benchmarks/work/regression/llm2_legacy \
        --offline benchmarks/work/regression/llm2_offline \
        --output validation/regression_llm2_legacy_ensemble_ablation.json

Reads only run metadata, train.csv's target column and inner NPZ members. Never
loads test_pred, sealed labels, pickles, model files or provider credentials.
The existing deterministic ensemble/metric functions are reused, without model
training. Actual final selection must reproduce within 1e-10 before ablation.
No primary result, winner, submission or run metadata is changed.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(json.dumps({"shape": list(array.shape), "dtype": array.dtype.str}, sort_keys=True).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


class Evidence:
    def __init__(self):
        self.files, self.arrays = {}, {}

    def track(self, path, purpose):
        path = Path(path).resolve()
        require("sealed" not in path.parts, "Sealed inputs are forbidden")
        self.files[str(path)] = {"sha256": sha(path), "purpose": purpose}
        return path

    def json(self, path):
        path = self.track(path, "recorded_run_metadata")
        return json.loads(path.read_text(encoding="utf-8"))

    def npz(self, path, *members):
        require(set(members) <= {"valid_pred", "valid_idx", "train_idx"}, "Only inner NPZ members may be loaded")
        path = self.track(path, "inner_prediction_or_split_archive")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]).copy() for name in members}
        self.arrays[str(path)] = {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                        "array_sha256": array_sha(value)} for name, value in arrays.items()}
        return arrays


def locate(directory, evidence):
    directory = Path(directory).resolve()
    require(directory.is_dir() and "sealed" not in directory.parts, "Expected a run or work directory")
    if (directory / "trials.json").is_file():
        require(directory.parent.name == "frankenml_runs", "A direct run must be inside work/frankenml_runs")
        return directory.parent.parent, directory
    report = evidence.json(directory / "frankenml_report.json")
    run = (directory / "frankenml_runs" / Path(str(report["run_directory"])).name).resolve()
    require(run.is_relative_to(directory) and (run / "trials.json").is_file(), "Recorded run was not found inside the supplied work directory")
    return directory, run


def origin(record):
    values = {value for value in (record.get("origin"), record.get("candidate", {}).get("origin")) if value in {"builtin", "llm"}}
    require(len(values) == 1, "Explicit unambiguous builtin/llm origin is required")
    return values.pop()


def load_run(directory, evidence):
    work, run = locate(directory, evidence)
    report, config = evidence.json(run / "report.json"), evidence.json(run / "config.json")
    require(report.get("task_type") == "regression" and report.get("metric") in REGRESSION_METRICS,
            "This analyzer supports regression only")
    require(config.get("ensemble") is True, "Expected an ensemble-enabled final selection")
    require(isinstance(config.get("max_models"), int) and 1 <= config["max_models"] <= 5, "Missing recorded max_models")
    saved = evidence.json(run / "selection.json")
    require(saved == report.get("selection"), "Final report/selection disagree")
    split = evidence.npz(run / "split.npz", "train_idx", "valid_idx")
    for value in split.values():
        require(value.ndim == 1 and np.issubdtype(value.dtype, np.integer), "Invalid stored split indices")
    split_digest = hashlib.sha256(split["train_idx"].astype(np.int64).tobytes() + split["valid_idx"].astype(np.int64).tobytes()).hexdigest()
    require(split_digest == report.get("split_hash"), "Split hash mismatch")
    train_path = evidence.track(work / "train.csv", "read_only_target_column_for_recorded_inner_rows")
    target = report["target"]
    column = pd.read_csv(train_path, encoding="utf-8-sig", low_memory=False, usecols=[target])[target]
    require(not column.isna().any(), "Training target contains missing values; no row filtering is permitted")
    labels = pd.to_numeric(column, errors="raise").to_numpy(dtype=np.float64)
    require(np.isfinite(labels).all() and len(labels) == report["training_rows"], "Training labels do not match the recorded rows")
    indices = np.concatenate([split["train_idx"], split["valid_idx"]])
    require(len(indices) == len(labels) and np.array_equal(np.sort(indices), np.arange(len(labels))), "Stored split is not a complete nonoverlapping partition")
    y = labels[split["valid_idx"]]
    require(len(y) == report["validation_rows"], "Validation row count mismatch")
    selected = evidence.npz(run / "selected_predictions.npz", "valid_pred", "valid_idx")
    require(np.array_equal(selected["valid_idx"], split["valid_idx"]), "Selected prediction rows differ from the recorded split")
    saved_pred = validate_predictions(selected["valid_pred"], len(y), "regression")
    records, seen = [], set()
    for record in evidence.json(run / "trials.json"):
        if record.get("status") != "ok":
            continue
        trial_id = record.get("trial_id")
        require(isinstance(trial_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", trial_id) and trial_id not in seen, "Invalid/duplicate trial ID")
        seen.add(trial_id)
        require(record.get("training_completed") is True and record.get("split_hash") == split_digest, "Missing completed-training/split evidence")
        require(record.get("fingerprint") == fingerprint(record["candidate"]), "Candidate fingerprint no longer matches its recorded executable configuration")
        request = evidence.json(run / "trials" / trial_id / "request.json")
        require(request.get("metric") == report["metric"] and request.get("task_type") == "regression"
                and request.get("seed") == config.get("seed") and request.get("threads") == config.get("threads"),
                "Trial execution controls disagree with the recorded run")
        pred = evidence.npz(run / "trials" / trial_id / "predictions.npz", "valid_pred")["valid_pred"]
        pred = validate_predictions(pred, len(y), "regression")
        measured = float(score_predictions(y, pred, report["metric"]))
        require(abs(measured - record["score"]) <= ATOL, f"Saved trial score does not reproduce: {trial_id}")
        expected_utility = -measured if direction(report["metric"]) == "minimize" else measured
        require(abs(expected_utility - record["utility"]) <= ATOL, "Stored trial utility has a different scale/direction")
        records.append({"record": record, "prediction": pred, "origin": origin(record), "score_verified": measured})
    require(records, "No completed scored models")
    return {"work": work, "run": run, "report": report, "config": config, "selection": saved,
            "saved_prediction": saved_pred, "train_path": train_path, "split": split, "labels": labels,
            "y": y, "records": records}


def select(records, y, metric, config, top_k):
    # Same success-order stable shortlist and global weight mapping as Engine.select(final=True).
    indices = sorted(range(len(records)), key=lambda i: -records[i]["record"]["utility"])[:top_k]
    partial = convex_ensemble(y, [records[i]["prediction"] for i in indices], metric, config["max_models"])
    weights = np.zeros(len(records))
    for index, weight in zip(indices, partial["weights"]):
        weights[index] = weight
    postprocess = guarded_postprocess(y, partial["prediction"], metric, None, config["seed"], None)
    prediction = apply_postprocess(partial["prediction"], postprocess)
    return {"score": float(score_predictions(y, prediction, metric)), "weights": weights,
            "prediction": prediction, "postprocess": postprocess,
            "single_best_score": partial["single_best_score"],
            "single_best_trial": records[indices[partial["single_best_index"]]]["record"]["trial_id"],
            "shortlist_trial_ids": [records[i]["record"]["trial_id"] for i in indices],
            "members": [{"trial_id": row["record"]["trial_id"], "fingerprint": row["record"]["fingerprint"],
                         "origin": row["origin"], "weight": float(weight)}
                        for row, weight in zip(records, weights) if weight > 1e-8]}


def verify_actual(run, reproduced):
    saved, records, y = run["selection"], run["records"], run["y"]
    weights = np.asarray(saved["weights"], dtype=float)
    require(weights.shape == (len(records),), "Recorded weights are not aligned with successful trials")
    direct = np.zeros_like(y)
    for row, weight in zip(records, weights):
        if weight:
            direct += weight * row["prediction"]
    direct = apply_postprocess(direct, saved["postprocess"])
    checks = {"saved_prediction_score_error": abs(float(score_predictions(y, run["saved_prediction"], run["report"]["metric"])) - saved["score"]),
              "saved_weight_blend_max_abs_error": float(np.max(np.abs(direct - run["saved_prediction"]))),
              "procedure_score_error": abs(reproduced["score"] - saved["score"]),
              "procedure_prediction_max_abs_error": float(np.max(np.abs(reproduced["prediction"] - run["saved_prediction"]))),
              "procedure_weight_max_abs_error": float(np.max(np.abs(reproduced["weights"] - weights))),
              "single_best_score_error": abs(reproduced["single_best_score"] - saved["single_best_score"])}
    checks.update(postprocess_identical=reproduced["postprocess"] == saved["postprocess"],
                  single_best_trial_identical=reproduced["single_best_trial"] == saved["single_best_trial"])
    checks["passed"] = all(value if isinstance(value, bool) else value <= ATOL for value in checks.values())
    require(checks["passed"], "Actual selection reproduction failed; ablation was NOT performed")
    return {"tolerance": ATOL, **checks}


def selection_metadata(result):
    return {key: value for key, value in result.items() if key not in {"prediction", "weights"}} | {
        "prediction_array_sha256": array_sha(result["prediction"]), "weights": result["weights"].tolist()}


def compare_builtin(current, offline):
    def indexed(run):
        selected = [row for row in run["records"] if row["origin"] == "builtin"]
        result = {row["record"]["fingerprint"]: row for row in selected}
        require(len(result) == len(selected), "Duplicate builtin fingerprints make matching ambiguous")
        return result
    left, right = indexed(current), indexed(offline)
    alignment = {"metric_same": current["report"]["metric"] == offline["report"]["metric"],
                 "target_same": current["report"]["target"] == offline["report"]["target"],
                 "training_file_bytes_same": sha(current["train_path"]) == sha(offline["train_path"]),
                 "training_labels_exactly_equal": bool(np.array_equal(current["labels"], offline["labels"])),
                 "train_indices_exactly_equal": bool(np.array_equal(current["split"]["train_idx"], offline["split"]["train_idx"])),
                 "validation_indices_exactly_equal": bool(np.array_equal(current["split"]["valid_idx"], offline["split"]["valid_idx"])),
                 "seed_same": current["config"]["seed"] == offline["config"]["seed"],
                 "threads_same": current["config"]["threads"] == offline["config"]["threads"]}
    pairs = []
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        same_shape = a["prediction"].shape == b["prediction"].shape
        pairs.append({"fingerprint": key, "current_trial_id": a["record"]["trial_id"], "offline_trial_id": b["record"]["trial_id"],
                      "valid_array_exactly_equal": bool(np.array_equal(a["prediction"], b["prediction"])),
                      "max_abs_difference": float(np.max(np.abs(a["prediction"] - b["prediction"]))) if same_shape else None,
                      "current_array_sha256": array_sha(a["prediction"]), "offline_array_sha256": array_sha(b["prediction"]),
                      "current_max_seconds": a["record"].get("metadata", {}).get("requested_max_seconds"),
                      "offline_max_seconds": b["record"].get("metadata", {}).get("requested_max_seconds")})
    complete = (all(alignment.values()) and set(left) == set(right) and all(pair["valid_array_exactly_equal"] for pair in pairs))
    return {"status": "complete_exact_match" if complete else "incomplete_or_nonidentical_match", "alignment": alignment,
            "current_builtin_count": len(left), "offline_builtin_count": len(right), "common_fingerprint_count": len(pairs),
            "current_only_fingerprints": sorted(set(left) - set(right)), "offline_only_fingerprints": sorted(set(right) - set(left)),
            "all_common_arrays_exactly_equal": all(pair["valid_array_exactly_equal"] for pair in pairs), "pairs": pairs}


def procedure_metadata(source_root):
    tree = ast.parse((source_root / "frankenml" / "engine.py").read_text())
    engine = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engine")
    method = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == "select")
    shortlist = next(node.value for node in ast.walk(method) if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "indices" for target in node.targets))
    require(isinstance(shortlist, ast.Subscript) and isinstance(shortlist.slice, ast.Slice)
            and isinstance(shortlist.slice.upper, ast.Constant) and shortlist.slice.upper.value == 8,
            "Engine.select shortlist changed; review the replay wrapper")
    ensemble = ast.parse((source_root / "frankenml" / "ensemble.py").read_text())
    function = next(node for node in ensemble.body if isinstance(node, ast.FunctionDef) and node.name == "convex_ensemble")
    alpha_loop = next(node for node in ast.walk(function) if isinstance(node, ast.For)
                      and isinstance(node.target, ast.Name) and node.target.id == "alpha")
    grid = ast.literal_eval(alpha_loop.iter)
    return {"top_k": 8, "alpha_grid": list(grid), "shortlist_order": "stable descending recorded utility, original successful-trial order for ties",
            "ensemble_function": "frankenml.ensemble.convex_ensemble", "postprocess_function": "frankenml.ensemble.guarded_postprocess",
            "regression_postprocess_arguments": {"class_counts": None, "groups": None},
            "engine_select_ast_sha256": hashlib.sha256(ast.dump(method, include_attributes=False).encode()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Regression-only post-hoc inner ensemble ablation; no model fits, API or outer labels.")
    parser.add_argument("directory", type=Path, help="Completed LLM run/work directory")
    parser.add_argument("--offline", required=True, type=Path, help="Completed corresponding offline run/work directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Trusted project source containing the existing frozen selection procedure")
    args = parser.parse_args(argv)
    started = time.monotonic()
    global np, pd, convex_ensemble, guarded_postprocess, apply_postprocess, score_predictions, direction, validate_predictions, REGRESSION_METRICS, fingerprint
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    source_root = args.source_root.resolve()
    sys.path.insert(0, str(source_root))
    import numpy as np
    import pandas as pd
    import frankenml.ensemble as ensemble_module
    from frankenml.ensemble import convex_ensemble, guarded_postprocess, apply_postprocess
    from frankenml.metrics import score_predictions, direction, validate_predictions, REGRESSION_METRICS
    from frankenml.journal import fingerprint
    require(Path(ensemble_module.__file__).resolve().parent == source_root / "frankenml", "Wrong imported selection source")
    try:
        evidence = Evidence()
        procedure = procedure_metadata(source_root)
        current = load_run(args.directory, evidence)
        actual = select(current["records"], current["y"], current["report"]["metric"], current["config"], procedure["top_k"])
        replay = verify_actual(current, actual)  # Mandatory gate before any ablation.
        builtin = [row for row in current["records"] if row["origin"] == "builtin"]
        require(builtin, "No builtin models remain for ablation")
        ablated = select(builtin, current["y"], current["report"]["metric"], current["config"], procedure["top_k"])
        offline = load_run(args.offline, evidence)
        require(offline["config"].get("llm") is False and all(row["origin"] == "builtin" for row in offline["records"]), "Offline comparison is not an explicit builtin-only run")
        offline_selected = select(offline["records"], offline["y"], offline["report"]["metric"], offline["config"], procedure["top_k"])
        offline_replay = verify_actual(offline, offline_selected)
        matched = compare_builtin(current, offline)
        improvement = ablated["score"] - actual["score"] if direction(current["report"]["metric"]) == "minimize" else actual["score"] - ablated["score"]
        same_tuner = all(current["config"].get(key) == offline["config"].get(key) for key in ("seed", "max_models", "ensemble"))
        llm_ids = {row["record"]["trial_id"] for row in current["records"] if row["origin"] == "llm"}
        inherited = [{"trial_id": row["record"]["trial_id"], "has_feature_code": bool(row["record"]["candidate"].get("feature_code")),
                      "direct_llm_parent": row["record"]["candidate"].get("parent_id") in llm_ids}
                     for row in builtin if row["record"]["candidate"].get("feature_code") or row["record"]["candidate"].get("parent_id") in llm_ids]
        source_files = [source_root / "solution.py", *sorted((source_root / "frankenml").glob("*.py"))]
        source_digest = hashlib.sha256()
        for path in sorted(source_files):
            source_digest.update(path.name.encode()); source_digest.update(path.read_bytes())
        result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_scope": "post_hoc_conditional_inner_contribution", "independent_test": False,
            "primary_selection_changed": False, "model_training_runs": 0, "api_calls": 0, "outer_labels_loaded": False,
            "test_prediction_members_loaded": False, "new_predictions_trained": False,
            "current_run": str(current["run"]), "offline_run": str(offline["run"]), "metric": current["report"]["metric"],
            "target_column_read": current["report"]["target"], "validation_rows": len(current["y"]),
            "target_handling": "pd.read_csv(usecols=[recorded target]); reject missing/nonfinite targets without filtering; select stored valid_idx",
            "inner_target_array_sha256": array_sha(current["y"]), "source_sha256": source_digest.hexdigest(),
            "source_files_sha256": {str(path): sha(path) for path in source_files}, "analyzer_sha256": sha(Path(__file__)),
            "package_versions": {name: metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")},
            "tuner_parameters": {**procedure, "max_models": current["config"]["max_models"], "seed": current["config"]["seed"]},
            "actual_reproduction": replay, "actual_selection": selection_metadata(actual),
            "builtin_only_reselection": selection_metadata(ablated), "removed_llm_trial_ids": sorted(llm_ids),
            "retained_builtin_with_code_or_direct_llm_parent": inherited,
            "conditional_metric_improvement": improvement,
            "relative_rmse_improvement": improvement / ablated["score"] if current["report"]["metric"] == "rmse" and ablated["score"] > 0 else None,
            "offline_reproduction": offline_replay, "offline_selection": selection_metadata(offline_selected),
            "builtin_prediction_comparison": matched,
            "builtin_reselection_vs_offline": {"same_tuner_parameters": same_tuner,
                "absolute_score_difference": abs(ablated["score"] - offline_selected["score"]),
                "prediction_arrays_exactly_equal": bool(np.array_equal(ablated["prediction"], offline_selected["prediction"])),
                "interpretation_requires_complete_builtin_match": True},
            "exact_inputs": evidence.files, "loaded_array_members": evidence.arrays,
            "limitations": [
                "This is a post-hoc recomputation on adaptively reused inner labels and the observed candidate pool, not an independent treatment effect or a new primary selection.",
                "Deleting LLM-origin models and rerunning the original top-8 selection measures their conditional contribution to this observed ensemble. It does not reconstruct the search trajectory or additional models that another scheduler might have trained.",
                "Any retained builtin with generated code/LLM parent is listed; origin removal alone does not establish complete removal of inherited LLM ideas. Exact offline fingerprint/array matching supplies the stronger control when available.",
                "Only inner prediction members are decompressed. Whole NPZ bytes are hashed for provenance; test_pred members and official/sealed evaluation labels are not loaded.",
                "Full-data refit quality is not measured by this inner ablation. No winner, report, submission or underlying run evidence is rewritten.",
            ], "analysis_wall_seconds": time.monotonic() - started}
        output = args.output.resolve()
        require(output.suffix.lower() == ".json" and str(output) not in evidence.files, "Output must be a separate JSON artifact")
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".llm-ensemble-ablation-", dir=output.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
            os.replace(temporary, output)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(json.dumps({"output": str(output), "actual_reproduced": replay["passed"], "actual_score": actual["score"],
            "builtin_only_score": ablated["score"], "conditional_inner_improvement": improvement,
            "builtin_offline_match": matched["status"], "model_training_runs": 0, "outer_labels_loaded": False}, ensure_ascii=False))
    except (OSError, ValueError, TypeError, KeyError, StopIteration) as exc:
        parser.exit(2, f"Ensemble ablation stopped: {exc}\n")


if __name__ == "__main__":
    main()
