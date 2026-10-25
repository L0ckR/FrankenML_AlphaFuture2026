"""Train-only fidelity planning and conservative adaptive screening evidence.

No estimator, optimizer, worker, external label or publication path is used.
Small-sample rankings are conditional diagnostics: only an ordinary full-row
primary fit may enter the existing secondary/confirmation/selection pipeline.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from frankenml_metrics import (CLASSIFICATION_METRICS, REGRESSION_METRICS,
    direction, normalize_metric, score_predictions, validate_predictions)
from frankenml_validation import _components, _indices

_SCOPE = "adaptive_primary_validation_screening_not_confirmation_or_external_quality"


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _index_sha(indices):
    return hashlib.sha256(np.ascontiguousarray(indices, dtype="<i8").tobytes()).hexdigest()


def _integer(value, low=0, high=2**32-1):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and low <= value <= high


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)


def make_screening_plan(X, primary_train_idx, primary_valid_idx, split_info, *,
        task_type, y_train=None, groups=None, n_classes=None, seed=2026,
        fractions=(.25, .5), min_rows=128, min_class_rows=5, min_units=8):
    """Return nested global-position rungs and JSON-only metadata.

    ``y_train`` is aligned ONLY with the supplied primary_train_idx, in its
    input order. No validation/confirmation labels are accepted. Each rung
    contains train_idx, unchanged valid_idx and aligned X-only valid_units.
    All transforms must be fitted anew on the rung training rows by the caller.
    Temporal and non-supervised tasks deliberately bypass row screening.
    Infeasible/malformed contracts return no rungs and an explicit reason.
    """
    metadata = {"available": False, "scope": _SCOPE,
        "task_type": task_type if isinstance(task_type, str) else None,
        "publication_authorized": False, "full_promotion_required": True,
        "validation_reused_unchanged": True, "screen_scores_eligible_for_selection": False,
        "limitations": ["Coverage thresholds are execution heuristics, not sample-size guarantees.",
            "Subsampling changes fitted encoders and text vocabularies as well as the estimator.",
            "Observed duplicates/groups cannot identify all latent dependence."]}

    def unavailable(reason):
        metadata["reason"] = reason
        return [], metadata

    if not isinstance(task_type, str) or task_type not in {"classification", "regression"}:
        return unavailable("unsupported_task_requires_full_row_path")
    if not isinstance(split_info, dict):
        return unavailable("invalid_primary_split_metadata")
    kind = split_info.get("kind")
    if isinstance(kind, str) and kind.startswith("temporal"):
        return unavailable("temporal_row_screening_not_supported")
    supported = {"random", "stratified_random", "declared_group_holdout",
                 "group_holdout", "stratified_group_holdout", "group_random", "group_stratified",
                 "stratified_group"}
    if not isinstance(kind, str) or kind not in supported:
        return unavailable("unknown_primary_split_semantics")
    if (not _integer(seed) or not _integer(min_rows, 2, 1_000_000)
            or not _integer(min_class_rows, 1, 10000) or not _integer(min_units, 2, 10000)):
        return unavailable("invalid_screening_controls")
    if (not isinstance(fractions, (tuple, list)) or not 1 <= len(fractions) <= 4
            or any(not _finite(f) or not 0 < f < 1 for f in fractions)
            or list(fractions) != sorted(set(fractions))):
        return unavailable("invalid_nested_fractions")
    if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
        return unavailable("invalid_feature_frame")
    try:
        raw_train = np.asarray(primary_train_idx)
        _indices(primary_train_idx, "primary_train_idx", len(X))
        _indices(primary_valid_idx, "primary_valid_idx", len(X))
        # Validate with the shared helper but preserve the caller's row order:
        # validation targets/predictions and full-primary identity use it.
        train = np.array(primary_train_idx, dtype=np.int64, copy=True)
        valid = np.array(primary_valid_idx, dtype=np.int64, copy=True)
    except (TypeError, ValueError):
        return unavailable("invalid_primary_indices")
    if not len(valid) or len(train) < 2*min_rows:
        return unavailable("insufficient_rows_for_useful_screening")
    if np.intersect1d(train, valid).size:
        return unavailable("primary_train_validation_overlap")
    explicit = None if groups is None else np.asarray(groups)
    if explicit is not None and (explicit.ndim != 1 or len(explicit) != len(X)):
        return unavailable("invalid_group_alignment")
    try:
        components, row_hashes = _components(X, explicit)
    except (ValueError, TypeError):
        return unavailable("feature_component_construction_unavailable")
    if np.intersect1d(components[train], components[valid]).size:
        return unavailable("primary_component_boundary_overlap")
    unit_ids = np.unique(components[train])
    if len(unit_ids) < 2*min_units:
        return unavailable("insufficient_independent_training_units")
    labels = None
    counts = None
    if task_type == "classification":
        labels = np.asarray(y_train)
        if (labels.ndim != 1 or len(labels) != len(raw_train) or labels.dtype.kind not in "iu"
                or np.any(labels < 0)):
            return unavailable("invalid_primary_training_labels")
        if n_classes is None:
            n_classes = int(np.max(labels)) + 1
        if not _integer(n_classes, 2, 100000) or np.any(labels >= n_classes):
            return unavailable("invalid_declared_class_mapping")
        labels = labels.astype(np.int64, copy=False)
        n_classes = int(n_classes)
        counts = np.bincount(labels, minlength=n_classes)
        if np.any(counts < min_class_rows):
            return unavailable("insufficient_primary_support_for_all_classes")
    train_components = components[train]
    iid = len(unit_ids) == len(train)
    # Hash priorities are deterministic and do not depend on validation labels.
    priority = np.array([int.from_bytes(hashlib.sha256(f"{int(seed)}:{int(h)}".encode()).digest()[:8], "big")
                         for h in row_hashes[train]], dtype=np.uint64)
    order = np.argsort(priority, kind="stable")
    groups_order = []
    seen = set()
    for position in order:
        unit = int(train_components[position])
        if unit not in seen:
            groups_order.append(unit)
            seen.add(unit)
    component_order = np.argsort(train_components, kind="stable")
    _, starts = np.unique(train_components[component_order], return_index=True)
    positions_by_unit = {int(train_components[part[0]]): part
                        for part in np.split(component_order, starts[1:])}
    core = []
    if labels is not None and not iid:
        coverage = np.zeros(n_classes, dtype=np.int64)
        for unit in groups_order:
            unit_counts = np.bincount(labels[positions_by_unit[unit]], minlength=n_classes)
            if np.any((coverage < min_class_rows) & (unit_counts > 0)):
                core.append(unit)
                coverage += unit_counts
            if np.all(coverage >= min_class_rows):
                break
        if np.any(coverage < min_class_rows):
            return unavailable("class_coverage_infeasible_with_whole_components")
    core_set = set(core)
    ordered_units = core + [unit for unit in groups_order if unit not in core_set]
    valid_units = pd.factorize(components[valid], sort=False)[0].astype(np.int64)
    valid_sha = _index_sha(valid)
    rungs = []
    previous = None
    for requested in fractions:
        fraction = max(float(requested), min_rows/len(train), min_units/len(unit_ids))
        if labels is not None and iid:
            parts = []
            for label, count in enumerate(counts):
                eligible = order[labels[order] == label]
                take = min(int(count), max(min_class_rows, math.ceil(fraction*int(count))))
                parts.append(eligible[:take])
            positions = np.sort(np.concatenate(parts))
        else:
            target = max(min_rows, math.ceil(float(requested)*len(train)))
            selected, total = [], 0
            for unit in ordered_units:
                selected.append(unit)
                total += len(positions_by_unit[unit])
                if total >= target and len(selected) >= max(min_units, len(core)):
                    break
            positions = np.sort(np.concatenate([positions_by_unit[unit] for unit in selected]))
        selected_train = train[positions]
        if len(selected_train) >= len(train) or previous is not None and np.array_equal(previous, selected_train):
            continue
        if previous is not None and np.setdiff1d(previous, selected_train).size:
            return unavailable("nested_component_plan_invariant_failed")
        class_counts = None if labels is None else np.bincount(labels[positions], minlength=n_classes).tolist()
        if class_counts is not None and min(class_counts) < min_class_rows:
            return unavailable("rung_lost_required_class_support")
        rungs.append({"rung_id": f"screen_{len(rungs)}", "train_idx": selected_train.copy(),
            "valid_idx": valid.copy(), "valid_units": valid_units.copy(),
            "train_indices_sha256": _index_sha(selected_train), "valid_indices_sha256": valid_sha,
            "train_rows": len(selected_train), "requested_fraction": float(requested),
            "actual_fraction": len(selected_train)/len(train), "full_fidelity": False,
            "unit_count": len(np.unique(components[selected_train])), "class_counts": class_counts})
        previous = selected_train
    if not rungs:
        return unavailable("whole_component_or_coverage_floor_prevents_reduced_rung")
    rungs.append({"rung_id": "full", "train_idx": train.copy(), "valid_idx": valid.copy(),
        "valid_units": valid_units.copy(), "train_indices_sha256": _index_sha(train),
        "valid_indices_sha256": valid_sha, "train_rows": len(train), "requested_fraction": 1.,
        "actual_fraction": 1., "full_fidelity": True, "unit_count": len(unit_ids),
        "class_counts": None if counts is None else counts.tolist()})
    feature_hash = hashlib.sha256(np.ascontiguousarray(row_hashes[np.r_[train, valid]], dtype="<u8").tobytes()).hexdigest()
    plan_sha = _sha({"task_type": task_type, "kind": kind, "seed": int(seed),
        "columns": list(map(str, X.columns)), "feature_rows_sha256": feature_hash,
        "component_assignments_sha256": _index_sha(components[np.r_[train, valid]]),
        "rungs": [{k: v for k, v in rung.items() if k not in {"train_idx", "valid_idx", "valid_units"}} for rung in rungs]})
    for rung in rungs:
        rung["plan_sha256"] = plan_sha
        rung["split_hash"] = _sha({"plan": plan_sha, "train": rung["train_indices_sha256"], "valid": valid_sha})
    metadata.update(available=True, reason="deterministic_nested_primary_train_only", plan_sha256=plan_sha,
        seed=int(seed), primary_train_rows=len(train), validation_rows=len(valid), low_rungs=len(rungs)-1,
        primary_train_class_counts=None if counts is None else counts.tolist(),
        unit_kind="iid_rows" if iid else "group_duplicate_components", primary_train_units=len(unit_ids),
        validation_units=int(len(np.unique(valid_units))), class_mapping_preserved=True,
        temporal_screening=False, minimum_rows=int(min_rows), minimum_class_rows=int(min_class_rows),
        minimum_units=int(min_units))
    return rungs, metadata


def screening_evidence_preflight(y_valid, *, metric, task_type=None, n_classes=None,
        valid_units=None, bootstrap_draws=48, min_units=8, max_metric_cells=10_000_000):
    """Check prediction-independent bootstrap feasibility before optional fits.

    Only the already exposed primary validation labels/units are inspected.
    This is a necessary execution check, not a promise that random draws will
    contain all classes or that a measured learning curve can safely prune.
    Rejection must promote to the full-row path, never reject the recipe.
    """
    result = {"available": False, "scope": _SCOPE, "publication_authorized": False,
              "predictions_examined": False, "full_promotion_required": True}

    def unavailable(reason):
        result["reason"] = reason
        return result

    try:
        metric = normalize_metric(metric)
    except (TypeError, ValueError):
        return unavailable("unsupported_task_metric")
    inferred = ("classification" if metric in CLASSIFICATION_METRICS else
                "regression" if metric in REGRESSION_METRICS else None)
    task_type = inferred if task_type is None else task_type
    if inferred is None or inferred != task_type:
        return unavailable("unsupported_task_metric")
    if (not _integer(bootstrap_draws, 16, 128) or not _integer(min_units, 2, 10000)
            or not _integer(max_metric_cells, 1, 1_000_000_000)):
        return unavailable("invalid_bootstrap_controls")
    y = np.asarray(y_valid)
    if y.ndim != 1 or not len(y):
        return unavailable("invalid_validation_target_shape")
    if task_type == "classification":
        if (not _integer(n_classes, 2, 100000) or y.dtype.kind not in "iu"
                or np.any(y < 0) or np.any(y >= n_classes)):
            return unavailable("invalid_frozen_class_mapping")
        n_classes = int(n_classes)
    units = np.arange(len(y)) if valid_units is None else np.asarray(valid_units)
    if units.ndim != 1 or len(units) != len(y) or pd.isna(units).any():
        return unavailable("invalid_validation_units")
    try:
        codes, unique = pd.factorize(units, sort=False)
    except (ValueError, TypeError):
        return unavailable("invalid_validation_units")
    result["validation_units"] = len(unique)
    if len(unique) < min_units:
        return unavailable("insufficient_validation_units")
    if task_type == "classification" and (len(np.unique(y)) != n_classes
            or any(len(np.unique(codes[y == label])) < 2 for label in range(n_classes))):
        return unavailable("insufficient_class_units_for_resampling")
    cells = 2 * len(y) * (n_classes if task_type == "classification" else 1) * int(bootstrap_draws)
    result.update(metric=metric, bootstrap_draws=int(bootstrap_draws),
                  planned_metric_prediction_cells=cells, max_metric_cells=int(max_metric_cells))
    if cells > max_metric_cells:
        return unavailable("bootstrap_compute_budget")
    result.update(available=True, reason="prediction_independent_checks_passed")
    return result


def paired_screening_evidence(y_valid, candidate_pred, baseline_pred, *, metric, seed=2026,
        task_type=None, n_classes=None, valid_units=None, bootstrap_draws=48,
        confidence=.90, min_units=8, max_metric_cells=10_000_000, deadline=None):
    """Paired raw-metric bootstrap on fixed PRIMARY validation rows only.

    Bounds describe conditional stability, not formal confidence coverage or
    learning-curve extrapolation. Undefined class-incomplete draws are retained
    as uncertainty; seeds/draws are never retried to manufacture a decision.
    An optional absolute monotonic deadline is cooperative: checked between
    metric calls and before returning, but cannot interrupt an in-flight metric.
    """
    result = {"available": False, "uncertain": True, "scope": _SCOPE,
        "publication_authorized": False, "full_promotion_required": True,
        "utility_gain": None, "lower_gain": None, "upper_gain": None,
        "baseline_score": None, "candidate_score": None, "bootstrap_draws": None,
        "valid_draws": 0, "invalid_draws": 0,
        "method": "paired_whole_unit_percentile_bootstrap_raw_metric",
        "limitations": ["Adaptive conditional stability, not population confidence or training-subset uncertainty.",
                        "A small-data loser can become the full-data winner."]}

    def uncertain(reason):
        result["reason"] = reason
        return result

    try:
        metric = normalize_metric(metric)
    except (TypeError, ValueError):
        return uncertain("unsupported_task_metric")
    result["metric"] = metric
    inferred = "classification" if metric in CLASSIFICATION_METRICS else "regression" if metric in REGRESSION_METRICS else None
    if task_type is None:
        task_type = inferred
    if inferred is None or task_type != inferred:
        return uncertain("unsupported_task_metric")
    if (not _integer(seed) or not _integer(bootstrap_draws, 16, 128)
            or not _integer(min_units, 2, 10000) or not _integer(max_metric_cells, 1, 1_000_000_000)
            or not _finite(confidence) or not .5 < confidence < 1
            or deadline is not None and (not _finite(deadline) or not np.isrealobj(deadline))):
        return uncertain("invalid_bootstrap_controls")
    bootstrap_draws = int(bootstrap_draws)
    result["bootstrap_draws"] = bootstrap_draws
    result["deadline_mode"] = "cooperative_between_metric_calls" if deadline is not None else "not_supplied"

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    if expired():
        return uncertain("screening_evidence_deadline")
    y = np.asarray(y_valid)
    if y.ndim != 1 or not len(y):
        return uncertain("invalid_validation_target_shape")
    if task_type == "classification":
        raw = np.asarray(candidate_pred)
        if n_classes is None and raw.ndim == 2:
            n_classes = raw.shape[1]
        if (not _integer(n_classes, 2, 100000) or y.dtype.kind not in "iu"
                or np.any(y < 0) or np.any(y >= n_classes)):
            return uncertain("invalid_frozen_class_mapping")
        n_classes = int(n_classes)
    try:
        candidate = validate_predictions(candidate_pred, len(y), task_type, n_classes)
        baseline = validate_predictions(baseline_pred, len(y), task_type, n_classes)
        if expired():
            return uncertain("screening_evidence_deadline")
        base_score = float(score_predictions(y, baseline, metric, n_classes))
        if expired():
            return uncertain("screening_evidence_deadline")
        candidate_score = float(score_predictions(y, candidate, metric, n_classes))
        if not np.isfinite([base_score, candidate_score]).all():
            return uncertain("nonfinite_metric")
    except (TypeError, ValueError, ArithmeticError):
        return uncertain("invalid_predictions_or_metric")
    sign = -1. if direction(metric) == "minimize" else 1.
    result.update(available=True, baseline_score=base_score, candidate_score=candidate_score,
                  utility_gain=sign*(candidate_score-base_score))
    if expired():
        return uncertain("screening_evidence_deadline")
    units = np.arange(len(y)) if valid_units is None else np.asarray(valid_units)
    if units.ndim != 1 or len(units) != len(y) or pd.isna(units).any():
        return uncertain("invalid_validation_units")
    try:
        codes, unique = pd.factorize(units, sort=False)
    except (ValueError, TypeError):
        return uncertain("invalid_validation_units")
    result["validation_units"] = len(unique)
    if len(unique) < min_units:
        return uncertain("insufficient_validation_units")
    if task_type == "classification" and (len(np.unique(y)) != n_classes
            or any(len(np.unique(codes[y == label])) < 2 for label in range(n_classes))):
        return uncertain("insufficient_class_units_for_resampling")
    width = n_classes if task_type == "classification" else 1
    if 2*len(y)*width*bootstrap_draws > max_metric_cells:
        return uncertain("bootstrap_compute_budget")
    order = np.argsort(codes, kind="stable")
    parts = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    gains, cells = [], 0

    def timed_out():
        result.update(valid_draws=len(gains), metric_prediction_cells=cells)
        return uncertain("screening_evidence_deadline")

    for _ in range(bootstrap_draws):
        if expired():
            return timed_out()
        rows = np.concatenate([parts[i] for i in rng.integers(0, len(parts), size=len(parts))])
        cells += 2*len(rows)*width
        if cells > max_metric_cells:
            result.update(metric_prediction_cells=cells, valid_draws=len(gains))
            return uncertain("bootstrap_compute_budget")
        try:
            if task_type == "classification" and len(np.unique(y[rows])) != n_classes:
                raise ValueError("Fixed draw lacks a declared class")
            if metric == "r2" and np.ptp(y[rows]) == 0:
                raise ValueError("Fixed draw has a constant R2 target")
            if expired():
                return timed_out()
            draw_candidate = score_predictions(y[rows], candidate[rows], metric, n_classes)
            if expired():
                return timed_out()
            draw_baseline = score_predictions(y[rows], baseline[rows], metric, n_classes)
            gain = sign*(draw_candidate-draw_baseline)
            if not np.isfinite(gain):
                raise ValueError("Nonfinite bootstrap metric")
            gains.append(float(gain))
        except (TypeError, ValueError, ArithmeticError):
            result["invalid_draws"] += 1
    result.update(valid_draws=len(gains), metric_prediction_cells=cells)
    if expired():
        return timed_out()
    if result["invalid_draws"] or len(gains) != bootstrap_draws:
        return uncertain("undefined_metric_in_fixed_draws")
    tail = (1-float(confidence))/2
    low, high = np.quantile(gains, [tail, 1-tail])
    if expired():
        return timed_out()
    result.update(uncertain=bool(low <= 0 <= high), lower_gain=float(low), upper_gain=float(high),
                  reason="paired_conditional_stability", bootstrap_seed=int(seed), confidence=float(confidence))
    return result


def compare_screening_predictions(y, baseline_pred, candidate_pred, *, metric, seed=2026, units=None, **kwargs):
    """Baseline-first convenience alias; same adaptive evidence contract."""
    return paired_screening_evidence(y, candidate_pred, baseline_pred, metric=metric,
                                    seed=seed, valid_units=units, **kwargs)


def decide_screening_curve(observations, *, exploration=False, last_low_rung=False):
    """Stop only consistently dominated, non-improving matched low-rung curves.

    Caller chooses protected exploration before outcomes (e.g. new family or
    every fourth hypothesis). Any returned promotion still requires an ordinary
    full primary fit and all pre-existing validation/confirmation guards.
    """
    result = {"action": "promote_full", "reason": "uncertain_or_incomparable_evidence",
        "full_promotion_required": True, "publication_authorized": False, "screen_only": True,
        "permanent_recipe_or_family_rejection": False, "scope": _SCOPE,
        "matched_rungs": 0, "rank_reversal": False, "improving_curve": False}
    if type(exploration) is not bool or type(last_low_rung) is not bool:
        result["reason"] = "invalid_decision_controls"
        return result
    if exploration:
        result["reason"] = "protected_diversity_exploration"
        return result
    if not isinstance(observations, (tuple, list)) or not 1 <= len(observations) <= 4:
        return result
    signatures, previous_rows, previous_hashes, gains, uppers = [], 0, set(), [], []
    for row in observations:
        try:
            if (not isinstance(row, dict) or row.get("full_fidelity") is not False
                    or not _integer(row.get("train_rows"), 1)):
                raise ValueError("Only reduced-rung evidence is screened")
            identities = [row[name] for name in ("baseline_identity", "candidate_identity")]
            required = {"recipe_sha256", "train_indices_sha256", "valid_indices_sha256", "seed", "time_cap_seconds", "metric"}
            if any(not isinstance(identity, dict) or set(identity) != required for identity in identities):
                raise ValueError("Incomplete paired execution identity")
            for identity in identities:
                if (any(not isinstance(identity[k], str) or len(identity[k]) != 64
                        or any(c not in "0123456789abcdef" for c in identity[k])
                        for k in ("recipe_sha256", "train_indices_sha256", "valid_indices_sha256"))
                        or not _integer(identity["seed"]) or not _finite(identity["time_cap_seconds"])
                        or identity["time_cap_seconds"] <= 0
                        or identity["metric"] not in CLASSIFICATION_METRICS | REGRESSION_METRICS):
                    raise ValueError("Invalid paired execution identity")
            if any(identities[0][key] != identities[1][key] for key in required-{"recipe_sha256"}):
                raise ValueError("Unmatched rung resources")
            if identities[0]["recipe_sha256"] == identities[1]["recipe_sha256"]:
                raise ValueError("No changed recipe to screen")
            current = identities[0]
            if (row["train_rows"] <= previous_rows or current["train_indices_sha256"] in previous_hashes
                    or not isinstance(row.get("rung_id"), str) or not row["rung_id"]
                    or not isinstance(row.get("plan_sha256"), str) or len(row["plan_sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in row["plan_sha256"])):
                raise ValueError("Non-increasing or unbound ladder")
            signature = (row["plan_sha256"], identities[0]["recipe_sha256"], identities[1]["recipe_sha256"],
                         current["valid_indices_sha256"], current["seed"], current["metric"])
            if signatures and signature != signatures[-1]:
                raise ValueError("Recipes, validation, metric or seed changed between rungs")
            evidence = row["evidence"]
            if (not isinstance(evidence, dict) or evidence.get("available") is not True
                    or evidence.get("uncertain") is not False or evidence.get("metric") != current["metric"]
                    or any(not _finite(evidence.get(k)) for k in ("utility_gain", "lower_gain", "upper_gain"))
                    or evidence["lower_gain"] > evidence["upper_gain"]):
                raise ValueError("Unavailable or uncertain measured curve")
            if not evidence["lower_gain"] <= evidence["utility_gain"] <= evidence["upper_gain"]:
                # Point estimates can lie outside a percentile interval. Such
                # a curve remains useful feedback but is unsafe to prune here.
                raise ValueError("Unstable point estimate versus resample bounds")
            signatures.append(signature)
            gains.append(float(evidence["utility_gain"]))
            uppers.append(float(evidence["upper_gain"]))
            previous_rows = row["train_rows"]
            previous_hashes.add(current["train_indices_sha256"])
        except (TypeError, ValueError, KeyError):
            return result
    result["matched_rungs"] = len(gains)
    result["rank_reversal"] = min(gains) < 0 < max(gains)
    result["improving_curve"] = any(later > earlier for earlier, later in zip(gains, gains[1:]))
    if result["rank_reversal"] or result["improving_curve"]:
        result["reason"] = "rank_reversal_or_improving_curve"
    elif len(gains) >= 2 and all(upper < 0 for upper in uppers):
        result.update(action="stop_screening", reason="consistent_negative_bounds_without_improvement")
    elif len(gains) < 2 and not last_low_rung:
        result.update(action="continue", reason="need_another_matched_rung")
    else:
        result["reason"] = "full_fidelity_required_for_promising_or_remaining_uncertainty"
    return result
