"""Bounded secondary validation on primary training rows only.

These folds are additional development diagnostics. They are not out-of-fold
training features, a fresh test set, or a replacement for the primary split.
No estimator is imported or fitted by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

_MAX_FOLDS = 5
_LIMITATIONS = [
    "Secondary folds reuse primary training data and provide adaptive development evidence, not unseen test evidence.",
    "Fold scores are correlated; their mean/minimum and sign consistency do not establish statistical significance.",
    "These splits do not form an OOF feature contract and do not change primary model selection.",
    "Exact duplicate grouping does not identify every latent entity or near-duplicate; supply known groups when available.",
]


def _indices(value: Any, name: str, rows: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 1 and not len(array):
        return np.empty(0, dtype=np.int64)
    if array.ndim != 1 or array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if len(array) and (np.any(array < 0) or np.any(array >= rows)):
        raise ValueError(f"{name} contains out-of-range rows")
    array = array.astype(np.int64, copy=True)
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} contains duplicate rows")
    return np.sort(array)


def _components(frame: pd.DataFrame, explicit: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Union duplicate-feature and explicit-group edges, including transitivity."""
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    parent = np.arange(len(frame), dtype=np.int64)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    def join_codes(codes):
        first = {}
        for i, code in enumerate(codes):
            key = int(code)
            if key in first:
                a, b = root(i), root(first[key])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[key] = i

    join_codes(hashes)
    if explicit is not None:
        # Missing group IDs are one conservative group, never row-specific IDs.
        codes, _ = pd.factorize(explicit, sort=False, use_na_sentinel=False)
        join_codes(codes)
    roots = np.array([root(i) for i in range(len(frame))], dtype=np.int64)
    return pd.factorize(roots, sort=False)[0].astype(np.int64), hashes


def _times(series: pd.Series) -> tuple[np.ndarray | None, str]:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        observed = series.notna()
        if pd.api.types.is_numeric_dtype(series.dtype) or (observed.any() and numeric[observed].notna().all()):
            return numeric.to_numpy(dtype=float, na_value=np.nan), "numeric"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
        if observed.any() and not parsed[observed].notna().all():
            return None, "unparseable"
    values = parsed.astype("int64").to_numpy(dtype=float)
    values[parsed.isna().to_numpy()] = np.nan
    return values, "datetime_nanoseconds"


def secondary_splits(
    X, y, task_type, primary_train_idx, primary_valid_idx, split_info,
    seed, max_folds=2, groups=None, *, cv=False,
):
    """Return ``(folds, metadata)`` with global positional row indices.

    Each fold contains ``fold_id``, ``split_hash``, ``kind``, ``train_idx`` and
    ``valid_idx``. Both sides are subsets of primary_train_idx. IID folds keep
    exact-feature duplicates and supplied groups together; classification
    requires every class present in primary training on both sides. Temporal
    folds use strictly earlier times, purge training groups present in their
    validation, and never substitute a random split when infeasible.

    ``cv=True`` requests a complete 2..4-fold component partition for IID data;
    an infeasible partition is not replaced by a subset or repeated holdouts.
    Temporal data retain expanding windows and explicitly report warm-up rows
    and incomplete requests. The default preserves legacy diagnostic splits:
    classification selects up to two stratified-group folds, while regression
    uses repeated 20% group holdouts. Neither default is advertised as full CV.

    At most five legacy folds and four bounded stratification attempts are permitted.
    Malformed inputs raise ValueError; statistically/structurally infeasible
    splits return an empty list and explicit unavailable metadata.
    """
    if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
        raise ValueError("X must be a DataFrame with unique column names")
    if task_type not in {"classification", "regression"}:
        raise ValueError("Secondary validation supports classification and regression only")
    if not isinstance(split_info, dict):
        raise ValueError("split_info must be a dictionary")
    if isinstance(max_folds, (bool, np.bool_)) or not isinstance(max_folds, (int, np.integer)) or max_folds < 1:
        raise ValueError("max_folds must be a positive integer")
    if not isinstance(cv, (bool, np.bool_)):
        raise ValueError("cv must be Boolean")
    if cv and not 2 <= max_folds <= 4:
        raise ValueError("Explicit CV requires 2..4 folds")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in 0..2**32-1")
    limit = min(int(max_folds), _MAX_FOLDS)
    train = _indices(primary_train_idx, "primary_train_idx", len(X))
    valid = _indices(primary_valid_idx, "primary_valid_idx", len(X))
    if np.intersect1d(train, valid).size:
        raise ValueError("Primary training and validation indices overlap")
    labels = None
    if y is not None:
        target = np.asarray(y)
        if target.ndim != 1 or len(target) != len(X):
            raise ValueError("y must be one-dimensional and aligned with X")
        # No label from primary validation is examined, including for coverage.
        selected_y = target[train]
        if task_type == "classification":
            if pd.isna(selected_y).any():
                raise ValueError("Primary training class labels contain missing values")
            if selected_y.dtype.kind in "fci" and not np.isfinite(selected_y).all():
                raise ValueError("Primary training class labels must be finite")
            labels = pd.factorize(selected_y, sort=False)[0]
    elif task_type == "classification":
        raise ValueError("Classification secondary validation requires y")
    explicit = None
    if groups is not None:
        all_groups = np.asarray(groups)
        if all_groups.ndim != 1 or len(all_groups) != len(X):
            raise ValueError("groups must be one-dimensional and aligned with X")
        explicit = all_groups[train]
    frame = X.iloc[train]
    component, feature_hashes = _components(frame, explicit)
    n_classes = int(labels.max() + 1) if labels is not None and len(labels) else 0
    signature = hashlib.sha256(train.tobytes() + feature_hashes.tobytes() + component.tobytes()
                               + json.dumps([str(c) for c in X.columns]).encode()).hexdigest()
    metadata = {
        "available": False, "status": "unavailable", "scope": "primary_training_only",
        "purpose": "additional_development_diagnostics", "seed": int(seed),
        "requested_folds": int(max_folds), "bounded_max_folds": limit,
        "primary_training_rows": len(train), "primary_validation_rows_excluded": len(valid),
        "source_signature": signature, "n_components": int(len(np.unique(component))),
        "explicit_groups": groups is not None, "primary_validation_labels_used": False,
        "class_coverage_policy": "every_primary_training_class_on_both_sides" if labels is not None else None,
        "n_classes": n_classes if labels is not None else None,
        "rejected_folds": [], "limitations": list(_LIMITATIONS),
        "cv_requested": bool(cv), "full_cv_coverage": False,
        "validation_scheme": "temporal_expanding" if str(split_info.get("kind", "")).startswith("temporal")
            else "component_kfold" if cv else "legacy_additional_holdouts",
    }
    folds = []
    seen = set()

    def unavailable(reason):
        metadata["reason"] = reason
        metadata["folds_created"] = 0
        metadata["requested_folds_complete"] = False
        metadata["full_cv_coverage"] = False
        return [], metadata

    if len(train) < 4:
        return unavailable("fewer_than_four_primary_training_rows")
    if labels is not None and n_classes < 2:
        return unavailable("fewer_than_two_primary_training_classes")
    if len(np.unique(component)) < 2:
        return unavailable("fewer_than_two_independent_components")

    def add(left, right, kind, details=None):
        left, right = np.sort(np.asarray(left, dtype=np.int64)), np.sort(np.asarray(right, dtype=np.int64))
        if len(left) < 2 or len(right) < 2:
            metadata["rejected_folds"].append({"reason": "fewer_than_two_rows_on_a_side"})
            return
        if np.intersect1d(component[left], component[right]).size:
            raise RuntimeError("Secondary split crossed a duplicate or explicit group boundary")
        if labels is not None:
            left_counts = np.bincount(labels[left], minlength=n_classes)
            right_counts = np.bincount(labels[right], minlength=n_classes)
            if (left_counts == 0).any() or (right_counts == 0).any():
                metadata["rejected_folds"].append({"reason": "incomplete_class_coverage",
                    "missing_train_classes": np.flatnonzero(left_counts == 0).tolist(),
                    "missing_valid_classes": np.flatnonzero(right_counts == 0).tolist()})
                return
        digest = hashlib.sha256(signature.encode() + train[left].tobytes() + train[right].tobytes()).hexdigest()
        if digest in seen:
            return
        seen.add(digest)
        fold = {"fold_id": f"secondary_{len(folds) + 1:02d}", "split_hash": digest,
                "kind": kind, "train_idx": train[left].copy(), "valid_idx": train[right].copy(),
                "n_train": len(left), "n_valid": len(right), "group_overlap": 0,
                "details": details or {}}
        if labels is not None:
            fold["class_counts"] = {"train": left_counts.tolist(), "validation": right_counts.tolist()}
        folds.append(fold)

    if str(split_info.get("kind", "")).startswith("temporal"):
        details = split_info.get("details", {})
        if not isinstance(details, dict):
            raise ValueError("Temporal primary split details must be a dictionary")
        column = details.get("column")
        if column not in frame:
            raise ValueError("Temporal primary split requires an existing time column")
        values, time_kind = _times(frame[column])
        if values is None:
            return unavailable("unparseable_primary_training_time")
        finite = np.isfinite(values)
        periods = np.unique(values[finite])
        metadata.update(time_column=str(column), time_kind=time_kind,
                        excluded_missing_time_rows=int((~finite).sum()), kind="temporal_expanding")
        if len(periods) < 2:
            return unavailable("fewer_than_two_training_periods")
        count = min(limit, len(periods) - 1)
        if len(periods) <= limit + 2:
            windows = [np.array([period]) for period in periods[-count:]]
        else:
            windows = list(np.array_split(periods, count + 1))[1:]
        for window in windows:
            left = np.flatnonzero(finite & (values < window[0]))
            right = np.flatnonzero(finite & (values >= window[0]) & (values <= window[-1]))
            # Purge earlier rows of an explicit group that occurs in validation.
            # This keeps both guarantees; it may make a panel split unavailable.
            kept = ~np.isin(component[left], component[right])
            purged = int((~kept).sum())
            left = left[kept]
            add(left, right, "temporal_expanding", {
                "time_column": str(column), "train_time_max": float(values[left].max()) if len(left) else None,
                "valid_time_min": float(window[0]), "valid_time_max": float(window[-1]),
                "purged_group_rows": purged, "future_rows_excluded": int((finite & (values > window[-1])).sum()),
            })
    else:
        metadata["kind"] = "stratified_component_holdout" if labels is not None else "component_holdout"
        if labels is not None:
            counts = [len(np.unique(component[labels == value])) for value in range(n_classes)]
            metadata["independent_components_per_class"] = counts
            if min(counts) < 2:
                return unavailable("class_present_in_fewer_than_two_independent_components")
            from sklearn.model_selection import StratifiedGroupKFold
            if cv and min(counts) < limit:
                return unavailable("class_present_in_fewer_components_than_requested_cv_folds")
            n_splits = limit if cv else min(5, min(counts), len(np.unique(component)))
            metadata["stratification_n_splits"] = n_splits
            if cv:
                metadata.update(kind="stratified_component_kfold", validation_scheme="stratified_component_kfold")
            for attempt in range(4):
                if cv:
                    # A complete partition must come from one splitter. Mixing
                    # feasible folds from different attempts can validate a row
                    # twice while silently leaving other rows untested.
                    folds.clear()
                    seen.clear()
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                               random_state=(int(seed) + attempt) % (2 ** 32))
                for left, right in splitter.split(np.zeros((len(train), 1)), labels, component):
                    add(left, right, "stratified_component_kfold" if cv else "stratified_component_holdout")
                    if len(folds) >= limit:
                        break
                if len(folds) >= limit:
                    if cv:
                        metadata["stratification_attempt"] = attempt
                    break
            if cv and len(folds) != limit:
                metadata["feasible_folds_in_last_partition"] = len(folds)
                return unavailable("no_complete_class_covered_cv_partition")
        else:
            if cv:
                if len(np.unique(component)) < limit:
                    return unavailable("fewer_components_than_requested_cv_folds")
                from sklearn.model_selection import GroupKFold
                splitter = GroupKFold(n_splits=limit)
                metadata.update(kind="component_kfold", validation_scheme="component_kfold")
            else:
                from sklearn.model_selection import GroupShuffleSplit
                splitter = GroupShuffleSplit(n_splits=limit, test_size=.2, random_state=int(seed))
            for left, right in splitter.split(np.zeros((len(train), 1)), groups=component):
                add(left, right, "component_kfold" if cv else "component_holdout")
            if cv and len(folds) != limit:
                metadata["feasible_folds_in_partition"] = len(folds)
                return unavailable("no_complete_component_cv_partition")
    metadata["folds_created"] = len(folds)
    coverage = np.zeros(len(train), dtype=np.int64)
    for fold in folds:
        coverage[np.searchsorted(train, fold["valid_idx"])] += 1
    if cv and metadata["kind"] != "temporal_expanding" and not (coverage == 1).all():
        return unavailable("incomplete_or_overlapping_cv_partition")
    covered = int(np.count_nonzero(coverage))
    metadata["validation_coverage"] = {
        "rows_covered": covered, "primary_training_rows": len(train),
        "fraction": covered / len(train), "rows_validated_more_than_once": int(np.count_nonzero(coverage > 1)),
        "validation_sets_disjoint": bool((coverage <= 1).all()),
        "every_primary_training_row_exactly_once": bool((coverage == 1).all()),
    }
    metadata["requested_folds_complete"] = len(folds) == int(max_folds)
    metadata["full_cv_coverage"] = bool(cv and metadata["kind"] != "temporal_expanding"
        and metadata["requested_folds_complete"] and (coverage == 1).all())
    if metadata["kind"] == "temporal_expanding":
        metadata["warmup_or_unvalidated_rows"] = len(train) - covered
    metadata["plan_identity_sha256"] = hashlib.sha256(json.dumps({
        "source_signature": signature, "seed": int(seed), "cv_requested": bool(cv),
        "requested_folds": int(max_folds), "scheme": metadata["validation_scheme"],
        "split_hashes": [fold["split_hash"] for fold in folds],
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not folds:
        metadata["reason"] = "no_feasible_secondary_fold"
    else:
        metadata.update(available=True, status="available" if len(folds) == limit else "partial",
                        reason=None if len(folds) == limit else "fewer_feasible_folds_than_requested")
    return folds, metadata


def _evaluations(value):
    rows = value.get("evaluations") if isinstance(value, dict) else value
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Evaluations must be a list or an object containing evaluations")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("fold_id"), str) or not row["fold_id"]:
            raise ValueError("Each evaluation needs a nonempty fold_id")
        if not isinstance(row.get("split_hash"), str) or not row["split_hash"]:
            raise ValueError("Each evaluation needs a nonempty split_hash")
        if row["fold_id"] in indexed:
            raise ValueError("Duplicate evaluation fold_id")
        indexed[row["fold_id"]] = row
    return indexed


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric evidence")
    return float(value)


def _utility(row):
    score = None
    metric = row.get("metric")
    if metric is not None:
        from frankenml_metrics import normalize_metric, direction
        metric = normalize_metric(metric)
        score = _number(row.get("score"), "score")
        utility = score if direction(metric) == "maximize" else -score
        if row.get("utility") is not None and not math.isclose(_number(row["utility"], "utility"), utility,
                                                              rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Score direction and supplied utility disagree")
    else:
        utility = _number(row.get("utility"), "utility")
    return utility, score, metric


def summarize_paired_folds(candidate, parent, *, validation_plan=None):
    """Describe paired development evaluations without a significance claim.

    Inputs are lists of {fold_id, split_hash, status, score, metric} dictionaries
    or {evaluations: [...]} objects. status defaults to 'ok'. Explicit utility
    can replace score/metric in both inputs; supplied score-derived utility must
    agree with the metric direction. Matching fold IDs and hashes are required.
    Failed pairs remain visible and prevent a claim of consistent improvement.
    Means weight each successfully paired fold equally, not by validation size.
    With validation_plan, missing requested folds remain unavailable evidence
    even when the splitter or budget produced fewer evaluation rows. Dispersion
    is descriptive population standard deviation, not a standard error or CI.
    """
    child, baseline = _evaluations(candidate), _evaluations(parent)
    if child.keys() != baseline.keys():
        raise ValueError("Candidate and parent must describe the same fold IDs")
    rows, gains, metrics = [], [], set()
    for fold_id in sorted(child):
        a, b = child[fold_id], baseline[fold_id]
        if a["split_hash"] != b["split_hash"]:
            raise ValueError("Paired fold hashes do not match")
        row = {"fold_id": fold_id, "split_hash": a["split_hash"],
               "candidate_status": a.get("status", "ok"), "parent_status": b.get("status", "ok")}
        if row["candidate_status"] != "ok" or row["parent_status"] != "ok":
            row.update(available=False, reason="paired_fit_failed_or_unavailable", utility_gain=None)
        else:
            au, av, am = _utility(a)
            bu, bv, bm = _utility(b)
            if am != bm:
                raise ValueError("Paired metrics do not match")
            metrics.add(am)
            gain = au - bu
            if not math.isfinite(gain):
                raise ValueError("Paired utility difference is not finite")
            gains.append(gain)
            row.update(available=True, candidate_score=av, parent_score=bv, metric=am,
                       candidate_utility=au, parent_utility=bu, utility_gain=gain)
        rows.append(row)
    if len(metrics) > 1:
        raise ValueError("Cannot summarize different metrics across folds")
    if validation_plan is not None and not isinstance(validation_plan, dict):
        raise ValueError("validation_plan must be a dictionary")
    plan = validation_plan or {}
    requested = plan.get("requested_folds", plan.get("folds_created", len(rows)))
    if isinstance(requested, (bool, np.bool_)) or not isinstance(requested, (int, np.integer)) or requested < 0:
        raise ValueError("Requested fold count must be a nonnegative integer")
    if requested < len(rows):
        raise ValueError("Evaluation count exceeds the requested fold count")
    created = plan.get("folds_created", requested)
    if (isinstance(created, (bool, np.bool_)) or not isinstance(created, (int, np.integer))
            or not len(rows) <= created <= requested):
        raise ValueError("Created fold count must cover evaluations without exceeding the request")
    for key in ("requested_folds_complete", "full_cv_coverage"):
        if key in plan and not isinstance(plan[key], (bool, np.bool_)):
            raise ValueError(key + " must be Boolean")
    unobserved = int(requested) - len(rows)
    failed = len(rows) - len(gains) + unobserved
    positive, negative = sum(v > 1e-12 for v in gains), sum(v < -1e-12 for v in gains)
    if len(gains) < 2 or failed:
        stability = "insufficient_evidence"
    elif positive == len(gains):
        stability = "consistently_improved"
    elif negative == len(gains):
        stability = "consistently_worsened"
    elif positive == negative == 0:
        stability = "unchanged"
    else:
        stability = "mixed"
    mean_gain = math.fsum(value / len(gains) for value in gains) if gains else None
    if gains:
        scale = max(abs(value) for value in gains)
        scaled_mean = math.fsum(value / scale / len(gains) for value in gains) if scale else 0.
        # Population SD cannot exceed max(abs(values)); cap round-off at that
        # mathematical bound so near-float-limit inputs remain serializable.
        variance_scaled = math.fsum(((value / scale - scaled_mean) ** 2) / len(gains)
                                   for value in gains) if scale else 0.
        std_gain = scale * math.sqrt(min(1., variance_scaled))
    else:
        std_gain = None
    complete = bool(requested and len(gains) == requested and not failed
                    and plan.get("requested_folds_complete", True))
    if not complete:
        stability = "insufficient_evidence"
    return {"available": bool(gains), "scope": "paired_secondary_development_folds",
            "folds": rows, "paired_folds": len(gains), "missing_or_failed_folds": failed,
            "requested_folds": int(requested), "unobserved_requested_folds": unobserved,
            "complete_requested_folds": complete,
            "validation_scheme": plan.get("validation_scheme"),
            "full_cv_coverage": bool(complete and plan.get("full_cv_coverage", False)),
            "mean_utility_gain": mean_gain,
            "std_utility_gain": std_gain, "std_ddof": 0,
            "min_utility_gain": float(np.min(gains)) if gains else None,
            "max_utility_gain": float(np.max(gains)) if gains else None,
            "improved_folds": positive, "worsened_folds": negative,
            "unchanged_folds": len(gains) - positive - negative,
            "stability": stability, "fold_weighting": "equal_successfully_paired_folds",
            "statistical_significance_established": False,
            "limitations": list(_LIMITATIONS)}
