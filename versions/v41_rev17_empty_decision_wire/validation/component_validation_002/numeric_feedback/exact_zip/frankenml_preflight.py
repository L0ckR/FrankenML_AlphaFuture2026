"""Exact execution feasibility checks; no quality selection or learner fitting.

Only proved resource/OOF unavailability is an admission rejection. Malformed
inputs and unexpected exceptions remain errors. Gaussian preprocessing runs
inside the existing isolated worker and is included in its original deadline.
"""
from __future__ import annotations

import copy
import time
import numpy as np


class AdmissionRejected(ValueError):
    def __init__(self, evidence):
        self.evidence = copy.deepcopy(evidence)
        super().__init__(str(evidence["reason"]))


def requires_oof(candidate):
    spec = candidate.get("ensemble") or {}
    return candidate.get("family") == "llm_ensemble" and (
        spec.get("method") == "stack" or
        (spec.get("method") == "blend" and spec.get("weight_mode", "fixed") == "oof"))


def exact_oof_admission(candidate, X, y, *, task_type, seed, groups=None,
                        time_column=None, scope="worker_training"):
    if not requires_oof(candidate):
        return {"status": "not_applicable", "scope": scope}
    from frankenml_candidates import normalize_ensemble_spec
    from frankenml_oof import make_oof_plan, validate_oof_plan
    from frankenml_stacking import _validated_plan
    spec = normalize_ensemble_spec(candidate["ensemble"], task_type=task_type,
                                   allow_materialized_code=True)
    plan, metadata = make_oof_plan(X, y, task_type, seed, folds=spec["folds"],
                                   groups=groups, time_column=time_column)
    validate_oof_plan(plan, metadata)
    evidence = {"status": "admitted", "kind": "oof_plan", "scope": scope,
        "source_hash": metadata["source_hash"], "training_rows": len(X),
        "created_folds": len(plan), "required_minimum_folds": 2,
        "requested_folds": spec["folds"], "time_column": time_column,
        "new_model_fits": 0, "quality_measured": False}
    if metadata.get("available") is not True or len(plan) < 2:
        reason = metadata.get("reason") or "fewer_than_two_complete_folds"
        evidence.update(status="rejected", reason="OOF unavailable on " + scope + ": " + str(reason))
        raise AdmissionRejected(evidence)
    # Reuse the trainer's full coverage/class/integrity checks; malformed plans
    # are errors, never translated into ordinary resource unavailability.
    _validated_plan(X, np.asarray(y), task_type, seed, spec["folds"], groups, time_column)
    return evidence


def _gaussian_admission(candidate, X, y, query_rows, *, task_type, seed, deadline, scope):
    if candidate.get("family") != "gaussian_nb":
        return []
    from frankenml_candidates import validate_candidate_semantics
    from frankenml_cleaning import clean_training_rows, normalize_cleaning_config
    from frankenml_features import FeatureBuilder
    from frankenml_classical import ClassicalPreprocessor, MAX_DENSE_CELLS
    validate_candidate_semantics(candidate, task_type=task_type)
    if normalize_cleaning_config(candidate.get("cleaning"))["method"] != "none":
        # A budgeted detector can keep different rows if run twice. Do not
        # claim an exact preview or alter the requested cleaning operation.
        return [{"kind": "gaussian_dense_cells", "scope": scope, "status": "deferred",
            "reason": "nontrivial_cleaning_requires_single_training_pass",
            "supervised_estimator_fits": 0, "preparation_completed": False,
            "quality_measured": False}]
    features = dict(candidate.get("features", {}))
    selected = features.get("selected_columns")
    selected = set(map(str, selected)) if selected is not None else set(map(str, X.columns))
    dropped = set(map(str, features.get("drop_columns", [])))
    eligible = [c for c in X.columns if str(c) in selected and str(c) not in dropped]
    kept, weights, cleaning = clean_training_rows(X, np.asarray(y), candidate.get("cleaning"),
        task_type=task_type, seed=seed, deadline=deadline, eligible_columns=eligible)
    kept = np.asarray(kept, dtype=np.int64)
    if (not len(kept) or len(weights) != len(kept) or np.any(kept < 0)
            or np.any(kept >= len(X)) or np.any(np.diff(kept) <= 0)
            or not np.isfinite(weights).all() or np.any(np.asarray(weights) <= 0)):
        raise ValueError("Invalid aligned cleaning result during admission")
    if not np.array_equal(kept, np.arange(len(X))):
        X, y = X.iloc[kept].reset_index(drop=True), np.asarray(y)[kept]
    features.pop("domain_weighting", None)  # Weighting does not alter feature width.
    builder = FeatureBuilder(features, family="linear")
    prepared = builder.fit_transform(X)
    common = {"kind": "gaussian_dense_cells", "scope": scope, "training_rows": len(X),
        "preparation_completed": True, "supervised_estimator_fits": 0,
        "cleaning_detector_fits": cleaning.get("actual_detector_fits", 0),
        "fit_only_preprocessing": True, "quality_measured": False}
    if len(np.unique(y)) == 1 or bool((prepared.nunique(dropna=False) <= 1).all()):
        return [{**common, "status": "not_applicable", "reason": "existing_constant_model_path"}]
    preprocessor = ClassicalPreprocessor(builder.categorical_feature_names_, features)
    encoded = preprocessor.fit_transform(prepared)
    width = int(encoded.shape[1])
    rows = {"training": len(X), **query_rows}
    checks = [{"partition": key, "rows": int(count), "encoded_features": width,
               "dense_cells": int(count) * width} for key, count in rows.items()]
    report = {**common, "status": "admitted", "encoded_features": width,
        "maximum_dense_cells": MAX_DENSE_CELLS, "partitions": checks}
    exceeded = next((c for c in checks if c["dense_cells"] > MAX_DENSE_CELLS), None)
    if exceeded:
        report.update(status="rejected", reason=("GaussianNB " + scope + "/" + exceeded["partition"] +
            " requires " + str(exceeded["dense_cells"]) + " dense cells (" + str(exceeded["rows"]) +
            " x " + str(width) + "); limit=" + str(MAX_DENSE_CELLS)))
        raise AdmissionRejected(report)
    if time.monotonic() >= deadline:
        raise TimeoutError("Worker allocation exhausted during resource admission")
    return [report]


def worker_admission(request, data):
    """Return metadata only, before any requested supervised estimator fit."""
    candidate = request["candidate"]
    deadline = time.monotonic() + max(1., float(request["max_seconds"])) * .92
    task_type, seed = request["task_type"], request["seed"]
    query_rows = {key: len(data[key]) for key in ("X_valid", "X_test", "X_confirmation")
                  if data.get(key) is not None}
    if candidate.get("family") != "llm_ensemble":
        return _gaussian_admission(candidate, data["X_train"], data["y_train"], query_rows,
            task_type=task_type, seed=seed, deadline=deadline, scope="whole_recipe")
    from frankenml_stacking import unpack_ensemble_views, _validated_plan
    from frankenml_candidates import normalize_ensemble_spec
    raw, views = unpack_ensemble_views(data["X_train"])
    spec = normalize_ensemble_spec(candidate["ensemble"], task_type=task_type,
                                   allow_materialized_code=True)
    time_column = (request.get("task_metadata") or {}).get("_ensemble_time_column")
    groups = data.get("groups_train")
    checks = [exact_oof_admission(candidate, raw, data["y_train"], task_type=task_type,
        seed=seed, groups=groups, time_column=time_column)]
    plan = []
    if requires_oof(candidate):
        plan, _, _ = _validated_plan(raw, np.asarray(data["y_train"]), task_type, seed,
                                    spec["folds"], groups, time_column)
    for index, member in enumerate(spec["members"]):
        recipe = member["recipe"]
        checks += _gaussian_admission(recipe, views[index], data["y_train"], query_rows,
            task_type=task_type, seed=seed, deadline=deadline, scope="member_" + str(index) + "/full")
        for fold in plan:
            tr, va = fold["train_idx"], fold["valid_idx"]
            checks += _gaussian_admission(recipe, views[index].iloc[tr], np.asarray(data["y_train"])[tr],
                {"OOF_heldout": len(va)}, task_type=task_type, seed=seed, deadline=deadline,
                scope="member_" + str(index) + "/oof_" + str(fold["fold_index"]))
    return checks
