"""Finite CPU regression source reproduction for the shared V34 controller.

The controller owns splits, stopping labels, study budget, secondary tests,
mixture selection, confirmation and publication. This adapter does no I/O on
task data, provider call, downloading, autonomous search or external scoring.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    from .wids_blocks import InputBlocks
except ImportError:
    from wids_blocks import InputBlocks


FAMILIES = ("xgboost", "lightgbm", "catboost")
BLOCKS = ("history_direct", "history_residual", "residual_imputation", "residual_pca", "residual_combined")
PARAMETERS = {
    "xgboost": {"n_estimators": 2000, "max_depth": 6, "learning_rate": .04,
        "min_child_weight": 5., "reg_lambda": 5., "colsample_bytree": .85},
    "lightgbm": {"n_estimators": 2000, "num_leaves": 63, "learning_rate": .04,
        "min_child_samples": 40, "reg_lambda": 5., "colsample_bytree": .85},
    "catboost": {"iterations": 2000, "depth": 7, "learning_rate": .04,
        "l2_leaf_reg": 5.},
}


def initial_candidates():
    """Block-major order prevents a budget cutoff from privileging one family."""
    return [{"recipe_id": family + "__" + block, "family": family,
        "params": copy.deepcopy(PARAMETERS[family]), "target_transform": "identity",
        "features": {"history": True, "residual_baseline": None if block == "history_direct" else "last_mean",
            "pca": block in {"residual_pca", "residual_combined"},
            "learned_imputation": block in {"residual_imputation", "residual_combined"},
            "target_encoding": False}, "method_tag": block,
        "reference_recipe_id": family + "__history_residual"}
        for block in BLOCKS for family in FAMILIES]


def study_recipe_groups():
    return {"schema_version": 1, "design": "finite_block_major_matched_family_parameters",
        "families": list(FAMILIES), "blocks": list(BLOCKS), "primary_recipes": 15,
        "maximum_fit_seconds": 240, "maximum_refit_seconds": 1200, "primary_ceiling_seconds": 3600,
        "full_study_ceiling_seconds": 7200,
        "groups": [{"family": family, "reference_recipe_id": family + "__history_residual",
            "direct_reference_recipe_id": family + "__history_direct",
            "single_block_comparisons": [family + "__residual_imputation", family + "__residual_pca"],
            "combined_recipe_id": family + "__residual_combined"} for family in FAMILIES],
        "selection_owner": "common_controller_only",
        "combined_does_not_inherit_single_block_evidence": True,
        "secondary_recommendation": "Freeze one successful matched pair per single block using primary scores; compare each on the same earlier temporal window. No fallback window or retry.",
        "refit_recommendation": "Reserve time for at most three locked components; all use learned fixed iteration counts and no stopping labels.",
        "quality_claim": False}


def suggest_candidate(*args, **kwargs):
    raise ValueError("This source reproduction has a frozen finite recipe list; adaptive HPO is not enabled")


def lock_recipe_for_refit(recipe, result):
    """Preserve chosen key roles and the learned count; fit statistics refit anew."""
    count = result.get("best_iteration")
    metadata = result.get("metadata", {})
    history = metadata.get("schema", {}).get("temporal_history")
    if (isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1
            or not isinstance(history, dict) or not history.get("keys")
            or metadata.get("fit_capacity_complete") is not True
            or metadata.get("recipe_sha256") != _sha(recipe)):
        raise ValueError("Refit recipe needs its exact successful source recipe, learned count and history schema")
    locked = copy.deepcopy(recipe)
    locked.setdefault("params", {})["best_iteration"] = int(count)
    locked["resolved_history"] = copy.deepcopy(history)
    return locked


def select_block_pairs(records):
    """Freeze up to two positive exact ablations; never inspect secondary scores."""
    successful = []
    for identity, record in records.items():
        value = record.get("score")
        if (record.get("status", "ok") != "ok" or isinstance(value, bool)
                or not isinstance(value, (int, float, np.number)) or not np.isfinite(value)):
            continue
        recipe = record.get("recipe", {})
        if recipe.get("family") not in FAMILIES:
            continue
        successful.append((str(identity), recipe, float(value)))
    selected = []
    for block, feature in (("pca", "pca"), ("imputation", "learned_imputation")):
        options = []
        for child_id, child, child_score in successful:
            flags = child.get("features", {})
            other = "learned_imputation" if feature == "pca" else "pca"
            if flags.get(feature) is not True or flags.get(other) is not False:
                continue
            expected = copy.deepcopy(flags)
            expected[feature] = False
            for base_id, base, base_score in successful:
                if (base_id == child_id or base.get("family") != child.get("family")
                        or base.get("features") != expected or base.get("params") != child.get("params")
                        or base.get("target_transform") != child.get("target_transform")
                        or flags.get("residual_baseline") != "last_mean"):
                    continue
                gain = base_score - child_score
                if gain > 0.:
                    options.append({"baseline_id": base_id, "candidate_id": child_id,
                        "primary_gain": gain, "block": block, "family": child["family"]})
        if options:
            options.sort(key=lambda item: (-item["primary_gain"], FAMILIES.index(item["family"]),
                item["baseline_id"], item["candidate_id"]))
            selected.append(options[0])
    return selected


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def schema_from_training(X_fit, task_metadata=None):
    """Resolve supplied roles or label-free entity discovery on raw fit X only."""
    from frankenml_hypotheses import temporal_history_hypotheses
    metadata = task_metadata or {}
    if metadata.get("execution_device", "cpu") != "cpu":
        raise ValueError("This matched study is CPU-only")
    supplied = copy.deepcopy(metadata.get("regression_schema", {}))
    time_column = (supplied.get("time_column") or metadata.get("time_column")
        or metadata.get("split_info", {}).get("details", {}).get("column"))
    if time_column not in X_fit:
        raise ValueError("The history comparison requires an explicit available temporal column")
    history = supplied.get("temporal_history")
    discovery = {"source": "explicit_fit_schema"}
    if not history:
        candidates, discovery = temporal_history_hypotheses(
            SimpleNamespace(X=X_fit, task_type="regression", metric="rmse"),
            {"kind": "temporal", "details": {"column": time_column}},
            [{"family": f, "params": {}, "features": {}} for f in ("lightgbm", "catboost")])
        selected = next((c for c in candidates if c.get("changed_component") == "refined_temporal_history"), None)
        selected = selected or next(iter(candidates), None)
        if selected:
            history = selected["features"]["temporal_history"]
    if not isinstance(history, dict) or history.get("time_column") != time_column or not history.get("keys"):
        raise ValueError("History baseline unavailable: no explicit valid or fit-discovered entity key")
    for key in history["keys"]:
        if (not isinstance(key, list) or len(key) < 2 or len(key) != len(set(key))
                or time_column in key or any(column not in X_fit for column in key)):
            raise ValueError("History key references unavailable or invalid predictor columns")
    history = copy.deepcopy(history)
    history.pop("residual_baseline", None)
    return {"time_column": time_column, "temporal_history": history,
        "history_discovery": discovery, "fit_predictors_only": True,
        "execution_device": "cpu"}


def compile_candidate(recipe, schema):
    from frankenml_candidates import effective_config
    family = recipe.get("family")
    if family not in FAMILIES:
        raise ValueError("Only the three balanced CPU tree families are allowed")
    features = recipe.get("features", {})
    if recipe.get("target_transform", "identity") != "identity" or features.get("target_encoding", False):
        raise ValueError("Raw RMSE and no target encoding are fixed across this block comparison")
    if features.get("history") is not True:
        raise ValueError("Every study recipe must retain the history baseline")
    residual = features.get("residual_baseline")
    if residual not in (None, "last_mean"):
        raise ValueError("Unknown fixed residual representation")
    if set(features) - {"history", "residual_baseline", "pca", "learned_imputation", "target_encoding"}:
        raise ValueError("Unexpected feature option in the frozen block design")
    if any(not isinstance(features.get(key, False), bool) for key in ("pca", "learned_imputation", "target_encoding")):
        raise ValueError("Block switches must be explicit booleans")
    history = copy.deepcopy(schema["temporal_history"])
    if residual:
        history["residual_baseline"] = residual
    candidate = {"family": family, "params": copy.deepcopy(recipe.get("params", {})),
        "features": {"missing_indicators": True, "frequency_encoding": True,
            "temporal_history": history}, "target_transform": "none", "class_weight_power": 0.}
    effective = effective_config(candidate, task_type="regression", metric="rmse", task_metadata={})
    # effective_config expresses the learned count as the family's native
    # iteration parameter. The trainer explicitly consumes best_iteration.
    dropped = set(candidate["params"]) - set(effective.get("params", {})) - {"best_iteration"}
    if dropped:
        raise ValueError("Unsupported model parameter(s): " + ",".join(sorted(dropped)))
    return candidate


def fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes=None,
                seed=20261028, threads=8, max_seconds=240., refit=False, task_metadata=None):
    """Train from supplied frames only; fixed-round full refits have no labels to select on."""
    from threadpoolctl import threadpool_limits
    import frankenml_models
    started = time.monotonic()
    max_seconds = float(max_seconds)
    ceiling = 1200. if refit else 240.
    if not np.isfinite(max_seconds) or max_seconds <= 0 or max_seconds > ceiling:
        raise ValueError(f"Each complete {'refit' if refit else 'fit'} needs a positive wall ceiling no greater than {ceiling:g} seconds")
    if isinstance(threads, bool) or not 1 <= int(threads) <= 8:
        raise ValueError("The matched CPU study allows one through eight threads")
    y_fit = np.asarray(y_fit, dtype=float).reshape(-1)
    if len(y_fit) != len(X_fit) or not len(y_fit) or not np.isfinite(y_fit).all():
        raise ValueError("Finite aligned nonempty training labels required")
    if refit:
        if X_stop is not None or y_stop is not None:
            raise ValueError("Fixed-round refit accepts no stopping or confirmation labels")
        count = recipe.get("params", {}).get("best_iteration")
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Fixed-round refit requires a positive learned iteration count")
    else:
        if X_stop is None or y_stop is None:
            raise ValueError("Primary/secondary fits require an explicit stopping partition")
        y_stop = np.asarray(y_stop, dtype=float).reshape(-1)
        if len(y_stop) != len(X_stop) or not len(y_stop) or not np.isfinite(y_stop).all():
            raise ValueError("Finite aligned nonempty stopping labels required")
    metadata_roles = copy.deepcopy(task_metadata or {})
    if recipe.get("resolved_history") is not None:
        fixed_history = recipe["resolved_history"]
        if not isinstance(fixed_history, dict):
            raise ValueError("Resolved history must be a source-bound dictionary")
        supplied = metadata_roles.setdefault("regression_schema", {})
        supplied["temporal_history"] = copy.deepcopy(fixed_history)
        supplied["time_column"] = fixed_history.get("time_column")
    schema = schema_from_training(X_fit, metadata_roles)
    if not refit:
        fit_times = pd.to_numeric(X_fit[schema["time_column"]], errors="raise").to_numpy(float)
        stop_times = pd.to_numeric(X_stop[schema["time_column"]], errors="raise").to_numpy(float)
        if (not np.isfinite(fit_times).all() or not np.isfinite(stop_times).all()
                or not fit_times.max() < stop_times.min()):
            raise ValueError("Stopping rows must be strictly later than all fit rows")
    candidate = compile_candidate(recipe, schema)
    queries = X_query if isinstance(X_query, dict) else {"query": X_query}
    if not queries or any(not isinstance(frame, pd.DataFrame) for frame in queries.values()):
        raise ValueError("Query frames are required and must contain predictors only")
    feature_start = time.monotonic()
    block = InputBlocks(pca=recipe["features"].get("pca", False),
        imputation=recipe["features"].get("learned_imputation", False),
        seed=seed, threads=threads, time_column=schema["time_column"])
    deadline = started + max_seconds
    with threadpool_limits(limits=int(threads)):
        train = block.fit_transform(X_fit, deadline=deadline)
        stop = block.transform(X_stop, deadline=deadline) if not refit else None
        parts = {key: block.transform(frame, deadline=deadline) for key, frame in queries.items()}
        query = pd.concat(list(parts.values()), ignore_index=True)
        remaining = deadline - time.monotonic()
        if remaining <= 3.:
            raise TimeoutError("Feature blocks left no complete learner/prediction budget")
        result = frankenml_models.fit_predict(train, y_fit, stop, query,
            task_type="regression", metric="rmse", n_classes=0, candidate=candidate,
            seed=int(seed), threads=int(threads), max_seconds=remaining,
            y_valid=y_stop if not refit else None, task_metadata={})
    native = result["metadata"]
    if native.get("ignored_parameters"):
        raise ValueError("Native trainer ignored requested parameters")
    if native.get("cooperative_deadline_reached") or time.monotonic() > deadline:
        raise TimeoutError("Training or prediction exhausted the complete fit allowance")
    rounds = int(result["best_iteration"])
    if rounds < 1:
        raise ValueError("The fitted model has no completed iterations")
    natural = (recipe["family"] == "lightgbm" and native.get("full_fit_natural_convergence") is True)
    if refit and rounds != int(count) and not (natural and 0 < rounds < int(count)):
        raise TimeoutError("Full refit did not finish its frozen iteration contract")
    prediction = np.asarray(result["test_pred"], float).reshape(-1)
    valid = np.asarray(result["valid_pred"], float).reshape(-1) if not refit else np.array([], float)
    if (prediction.shape != (len(query),) or not np.isfinite(prediction).all()
            or (not refit and (valid.shape != y_stop.shape or not np.isfinite(valid).all()))):
        raise ValueError("Finite row-aligned predictions required")
    outputs, offset = {}, 0
    for key, part in parts.items():
        outputs[key] = prediction[offset:offset + len(part)]
        offset += len(part)
    metadata = {"recipe": copy.deepcopy(recipe), "recipe_sha256": _sha(recipe),
        "candidate": candidate, "candidate_sha256": _sha(candidate), "schema": schema,
        "method_tag": recipe.get("method_tag", "explicit_test_fixture"),
        "input_blocks": block.evidence_, "native": native,
        "backend_source": {"path": str(Path(frankenml_models.__file__).resolve()),
            "sha256": hashlib.sha256(Path(frankenml_models.__file__).read_bytes()).hexdigest()},
        "device": "cpu", "threads": int(threads), "training_rows": len(train),
        "early_stop_rows": len(stop) if stop is not None else 0,
        "query_rows": {str(key): len(part) for key, part in parts.items()},
        "best_iteration": rounds, "fixed_iterations_requested": int(count) if refit else None,
        "refit": bool(refit), "fit_capacity_complete": True,
        "iteration_contract": "fixed_count_or_native_natural_convergence" if refit else "raw_rmse_early_stopping",
        "query_labels_accepted": False, "independent_confirmation_claimed": False,
        "input_block_wall_seconds": max(0., (deadline - remaining) - feature_start),
        "elapsed_seconds": time.monotonic() - started}
    return {"valid_pred": valid, "test_pred": outputs if isinstance(X_query, dict) else outputs["query"],
        "best_iteration": rounds, "metadata": metadata}
