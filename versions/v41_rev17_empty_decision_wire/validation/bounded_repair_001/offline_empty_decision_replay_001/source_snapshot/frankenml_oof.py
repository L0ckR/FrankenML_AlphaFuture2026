"""Trusted, bounded OOF plans on a supplied primary-training frame.

This module never fits a model or accepts primary validation/test inputs. Label
stratification is legitimate here; a trainer must nevertheless receive only
``y[train_idx]`` for each fit. A plan is development evidence, not a test set.
"""
from __future__ import annotations

import hashlib
import json
import numbers
from typing import Any

import numpy as np
import pandas as pd

from frankenml_validation import _components, _times


_SCHEMA = 1
_LIMITATIONS = [
    "The caller must supply primary-training rows only; local indices cannot prove the caller's data provenance.",
    "Exact duplicates and declared groups are protected; unknown entities and near-duplicates are not detected.",
    "OOF development predictions are not independent test evidence or a generalization guarantee.",
    "Temporal predictions condition on earlier periods; warm-up rows have no OOF prediction and no IID claim is made.",
]


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _index_hash(source_hash: str, train: np.ndarray, valid: np.ndarray) -> str:
    digest = hashlib.sha256(source_hash.encode("ascii"))
    for name, array in ((b"train", train), (b"valid", valid)):
        values = np.asarray(array, dtype="<i8")
        digest.update(name)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _local_indices(values, rows: int) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("OOF indices must be one-dimensional integers")
    if (values < 0).any() or (values >= rows).any():
        raise ValueError("OOF indices must refer to the supplied primary-training frame")
    result = values.astype(np.int64, copy=True)
    if len(np.unique(result)) != len(result):
        raise ValueError("OOF indices contain repeated rows")
    result.setflags(write=False)
    return result


def make_oof_plan(X, y, task_type, seed, folds=3, groups=None, time_column=None):
    """Return ``(folds, metadata)`` for 2..4 requested OOF folds.

    Each fold has read-only local ``train_idx``/``valid_idx`` int64 arrays,
    ``fold_index`` and ``split_hash``. Classification and regression use one
    component K-fold partition, with no split retries. Classification requires
    every class on *both* sides of every fold. Temporal plans instead use fixed
    expanding time windows and purge training components present in validation.
    Every evaluated row appears once; the initial warm-up window is uncovered.

    Malformed arguments raise ValueError. Infeasible partitions fail closed:
    no partial collection of successful IID folds or selected temporal windows
    is returned. Metadata is detached, JSON-native, and hash-bound to the exact
    source/order/indices. ``validate_oof_plan`` detects accidental mutation; its
    hashes are integrity checks, not authentication of an untrusted plan.
    """
    if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
        raise ValueError("X must be a DataFrame with unique columns")
    if not all(isinstance(column, str) for column in X.columns):
        raise ValueError("OOF feature column names must be strings")
    if task_type not in {"classification", "regression"}:
        raise ValueError("OOF supports classification and regression only")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in 0..2**32-1")
    if isinstance(folds, (bool, np.bool_)) or not isinstance(folds, (int, np.integer)) or not 2 <= folds <= 4:
        raise ValueError("folds must be an integer in 2..4")
    if time_column is not None and (not isinstance(time_column, str) or time_column not in X.columns):
        raise ValueError("time_column must name an existing feature column")
    target = np.asarray(y)
    if target.ndim != 1 or len(target) != len(X):
        raise ValueError("y must be one-dimensional and aligned with X")
    if pd.isna(target).any():
        raise ValueError("Primary-training targets cannot be missing")
    if target.dtype.kind in "fc" and not np.isfinite(target).all():
        raise ValueError("Primary-training targets must be finite")
    if target.dtype.kind == "O" and any(
            isinstance(value, numbers.Number) and not np.isfinite(value) for value in target):
        raise ValueError("Primary-training numeric class labels must be finite")
    if target.dtype.kind == "c":
        raise ValueError("Complex targets are unsupported")
    if task_type == "regression" and target.dtype.kind not in "biuf":
        raise ValueError("Regression targets must be numeric")
    explicit = None
    if groups is not None:
        explicit = np.asarray(groups)
        if explicit.ndim != 1 or len(explicit) != len(X):
            raise ValueError("groups must be one-dimensional and aligned with X")
    try:
        components, feature_hashes = _components(X, explicit)
        labels = pd.factorize(target, sort=False)[0] if task_type == "classification" else None
        target_hashes = pd.util.hash_pandas_object(pd.Series(target), index=False).to_numpy(dtype=np.uint64)
    except (TypeError, ValueError) as exc:
        raise ValueError("OOF inputs must contain hashable scalar feature, group and target values") from exc
    rows, requested = len(X), int(folds)
    classes = int(labels.max() + 1) if labels is not None and len(labels) else 0
    # Row labels/index are deliberately ignored: the contract is positional.
    source_header = {"columns": list(X.columns), "dtypes": [str(dtype) for dtype in X.dtypes],
                     "rows": rows, "task_type": task_type, "seed": int(seed),
                     "requested_folds": requested, "time_column": time_column,
                     "explicit_groups": groups is not None}
    source = hashlib.sha256(_json_hash(source_header).encode("ascii"))
    for values in (feature_hashes, components, target_hashes):
        source.update(np.asarray(values, dtype="<u8").tobytes())
    source_hash = source.hexdigest()
    temporal = time_column is not None
    metadata = {
        "schema_version": _SCHEMA, "available": False, "reason": None,
        "scope": "primary_training_only", "task_type": task_type, "seed": int(seed),
        "requested_folds": requested, "created_folds": 0,
        "requested_folds_complete": False, "source_hash": source_hash,
        "n_rows": rows, "n_components": int(len(np.unique(components))),
        "class_count": classes if labels is not None else None,
        "explicit_groups": groups is not None,
        "strategy": "temporal_expanding" if temporal else "stratified_component_kfold"
                    if labels is not None else "component_kfold",
        "temporal_conditional": temporal, "claims_iid": False,
        "time_column": time_column, "covered_rows": 0, "uncovered_rows": rows,
        "covered_indices": [], "uncovered_indices": list(range(rows)),
        "warmup_indices": [], "coverage_fraction": 0.0, "complete_oof": False,
        "rows_validated_more_than_once": 0, "fold_summaries": [], "rejected_folds": [],
        "validation_labels_passed_to_trainer": False,
        "class_coverage_policy": "all_training_classes_on_both_sides" if labels is not None else None,
        "limitations": list(_LIMITATIONS),
    }

    def unavailable(reason):
        metadata["reason"] = reason
        metadata["plan_hash"] = _json_hash(metadata)
        return [], metadata

    if rows < 4:
        return unavailable("fewer_than_four_primary_training_rows")
    if labels is not None and classes < 2:
        return unavailable("fewer_than_two_classes")
    if metadata["n_components"] < 2:
        return unavailable("fewer_than_two_independent_components")

    proposals = []
    time_values = None
    if temporal:
        time_values, time_kind = _times(X[time_column])
        metadata["time_kind"] = time_kind
        if time_values is None or not np.isfinite(time_values).all():
            return unavailable("missing_or_unparseable_time")
        periods = np.unique(time_values)
        metadata["distinct_periods"] = len(periods)
        if len(periods) < 2:
            return unavailable("fewer_than_two_time_periods")
        count = min(requested, len(periods) - 1)
        windows = np.array_split(periods, count + 1)
        metadata["warmup_indices"] = np.flatnonzero(np.isin(time_values, windows[0])).tolist()
        for window in windows[1:]:
            valid = np.flatnonzero(np.isin(time_values, window))
            earlier = np.flatnonzero(time_values < window[0])
            train = earlier[~np.isin(components[earlier], components[valid])]
            proposals.append((train, valid, {"purged_training_rows": int(len(earlier) - len(train)),
                "train_time_max": float(time_values[train].max()) if len(train) else None,
                "valid_time_min": float(window[0]), "valid_time_max": float(window[-1]),
                "validation_periods": len(window)}))
    else:
        if metadata["n_components"] < requested:
            return unavailable("fewer_components_than_requested_folds")
        if labels is not None:
            pairs = np.unique(np.column_stack((labels, components)), axis=0)
            component_counts = np.bincount(pairs[:, 0], minlength=classes).tolist()
            metadata["components_per_class"] = component_counts
            if min(component_counts) < requested:
                return unavailable("class_present_in_fewer_components_than_requested_folds")
            from sklearn.model_selection import StratifiedGroupKFold
            splitter = StratifiedGroupKFold(n_splits=requested, shuffle=True, random_state=int(seed))
        else:
            from sklearn.model_selection import GroupKFold
            splitter = GroupKFold(n_splits=requested)
        try:
            proposals = [(train, valid, {}) for train, valid in
                         splitter.split(np.zeros(rows), labels, components)]
        except ValueError:
            return unavailable("component_partition_unavailable")

    result = []
    summaries = []
    seen = np.zeros(rows, dtype=np.int8)
    for index, (left, right, details) in enumerate(proposals):
        train, valid = _local_indices(left, rows), _local_indices(right, rows)
        reason = None
        if len(train) < 2 or len(valid) < 2:
            reason = "fewer_than_two_rows_on_a_side"
        elif np.intersect1d(train, valid).size or np.intersect1d(components[train], components[valid]).size:
            reason = "component_overlap"
        elif temporal and not time_values[train].max() < time_values[valid].min():
            reason = "time_order_violation"
        elif not temporal and len(train) + len(valid) != rows:
            reason = "incomplete_fold_partition"
        class_counts = None
        if labels is not None:
            left_counts = np.bincount(labels[train], minlength=classes)
            right_counts = np.bincount(labels[valid], minlength=classes)
            class_counts = {"train": left_counts.tolist(), "validation": right_counts.tolist()}
            if not reason and ((left_counts == 0).any() or (right_counts == 0).any()):
                reason = "incomplete_class_coverage"
        if reason:
            metadata["rejected_folds"].append({"fold_index": index, "reason": reason})
            return unavailable("fixed_partition_infeasible")
        seen[valid] += 1
        digest = _index_hash(source_hash, train, valid)
        result.append({"fold_index": index, "train_idx": train, "valid_idx": valid, "split_hash": digest})
        summaries.append({"fold_index": index, "split_hash": digest, "train_rows": len(train),
                          "valid_rows": len(valid), "class_counts": class_counts,
                          "group_overlap": 0, "details": details})
    if not result or (seen > 1).any() or (not temporal and (len(result) != requested or (seen != 1).any())):
        return unavailable("incomplete_or_repeated_oof_coverage")
    covered = np.flatnonzero(seen == 1).tolist()
    uncovered = np.flatnonzero(seen == 0).tolist()
    if temporal and uncovered != metadata["warmup_indices"]:
        return unavailable("unexpected_temporal_coverage_gap")
    metadata.update(available=True, reason=None, created_folds=len(result),
                    requested_folds_complete=len(result) == requested, fold_summaries=summaries,
                    covered_rows=len(covered), uncovered_rows=len(uncovered),
                    covered_indices=covered, uncovered_indices=uncovered,
                    coverage_fraction=float(len(covered) / rows), complete_oof=not uncovered)
    metadata["plan_hash"] = _json_hash(metadata)
    validate_oof_plan(result, metadata)
    return result, metadata


def validate_oof_plan(plan, metadata):
    """Reject accidental mutation of an in-memory trusted plan; return True.

    This checks hashes, bounds and coverage, not authenticity. A caller must not
    accept externally supplied plans merely because somebody recomputed hashes.
    """
    if not isinstance(metadata, dict) or metadata.get("schema_version") != _SCHEMA:
        raise ValueError("Unsupported OOF metadata")
    unsigned = {key: value for key, value in metadata.items() if key != "plan_hash"}
    if metadata.get("plan_hash") != _json_hash(unsigned):
        raise ValueError("OOF metadata hash mismatch")
    if not isinstance(plan, list) or len(plan) != metadata["created_folds"]:
        raise ValueError("OOF fold count mismatch")
    if not metadata["available"]:
        if plan:
            raise ValueError("Unavailable OOF plans cannot contain folds")
        return True
    rows = metadata["n_rows"]
    seen = np.zeros(rows, dtype=np.int8)
    if len(metadata["fold_summaries"]) != len(plan):
        raise ValueError("OOF summary count mismatch")
    for index, (fold, summary) in enumerate(zip(plan, metadata["fold_summaries"])):
        train = _local_indices(fold["train_idx"], rows)
        valid = _local_indices(fold["valid_idx"], rows)
        if np.intersect1d(train, valid).size or min(len(train), len(valid)) < 2:
            raise ValueError("OOF training/validation overlap or empty side")
        digest = _index_hash(metadata["source_hash"], train, valid)
        if (fold["fold_index"] != index or summary["fold_index"] != index
                or fold["split_hash"] != digest or summary["split_hash"] != digest
                or summary["train_rows"] != len(train) or summary["valid_rows"] != len(valid)):
            raise ValueError("OOF split hash or summary mismatch")
        seen[valid] += 1
    if ((seen > 1).any() or np.flatnonzero(seen == 1).tolist() != metadata["covered_indices"]
            or np.flatnonzero(seen == 0).tolist() != metadata["uncovered_indices"]):
        raise ValueError("OOF coverage mismatch")
    return True
