"""Bounded empirical ambiguity diagnostics using supplied training rows only.

These bounds describe deterministic predictions on the inspected feature rows.
They do not bound future accuracy, noisy-label ground truth, or classifiers using
additional information. No validation/test data are accepted by this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classification_ambiguity(frame: pd.DataFrame, target, *, max_rows: int = 100000,
                             max_cells: int = 5000000, max_columns: int = 128,
                             max_classes: int = 64, seed: int = 2026) -> dict:
    """Summarize exact-feature groups and optimistic empirical metric bounds.

    The macro-F1 bound optimizes each class as an independent binary decision on
    indivisible feature groups. Those binary optima need not form one multiclass
    classifier, so their mean is an optimistic upper bound, not an achievable
    score. The binary optimum is a prefix sorted by within-group class fraction:
    adding a group improves F1 exactly when its fraction exceeds current F1/2.

    Factorization uses exact pandas equality (including equal missing values),
    not rounded numeric features or hash-only equality. String/object columns
    must contain scalar, hashable values. Inputs are never mutated.
    """
    unavailable = {"available": False, "scope": "supplied_training_rows_only"}
    if not isinstance(frame, pd.DataFrame):
        return {**unavailable, "reason": "features_not_dataframe"}
    labels = np.asarray(target)
    if labels.ndim != 1 or len(labels) != len(frame):
        return {**unavailable, "reason": "unaligned_target"}
    n, width = frame.shape
    if n == 0:
        return {**unavailable, "reason": "empty_training_data"}
    if width > max(0, int(max_columns)):
        return {**unavailable, "reason": "feature_count_exceeds_limit", "input_rows": n,
                "input_features": width}
    cap = min(max(0, int(max_rows)), max(0, int(max_cells)) // max(width, 1))
    if cap == 0:
        return {**unavailable, "reason": "resource_limit_zero"}
    chosen = (np.sort(np.random.default_rng(int(seed)).choice(n, size=cap, replace=False))
              if n > cap else np.arange(n))
    inspected = frame.iloc[chosen]
    selected_labels = labels[chosen]
    try:
        if pd.isna(selected_labels).any():
            return {**unavailable, "reason": "missing_training_targets"}
        encoded, classes = pd.factorize(selected_labels, sort=False)
        if len(classes) > max(1, int(max_classes)):
            return {**unavailable, "reason": "class_count_exceeds_limit",
                    "inspected_class_count": len(classes)}
        if width:
            groups, unique = pd.factorize(pd.MultiIndex.from_frame(inspected), sort=False)
            group_count = len(unique)
        else:
            groups = np.zeros(len(chosen), dtype=np.int64)
            group_count = 1
    except (TypeError, ValueError, OverflowError):
        return {**unavailable, "reason": "unsupported_feature_or_target_values"}

    k = len(classes)
    group_sizes = np.bincount(groups, minlength=group_count)
    pair_codes, pair_counts = np.unique(groups.astype(np.int64) * k + encoded,
                                       return_counts=True)
    pair_groups, pair_classes = pair_codes // k, pair_codes % k
    labels_per_group = np.bincount(pair_groups, minlength=group_count)
    conflicting = labels_per_group > 1
    majority = np.zeros(group_count, dtype=np.int64)
    np.maximum.at(majority, pair_groups, pair_counts)
    per_class = []
    for c in range(k):
        mask = pair_classes == c
        positives = pair_counts[mask]
        group_total = group_sizes[pair_groups[mask]]
        support = int(positives.sum())
        order = np.argsort(-(positives / group_total), kind="stable")
        cumulative_tp = np.cumsum(positives[order], dtype=np.int64)
        predicted_positive = np.cumsum(group_total[order], dtype=np.int64)
        upper = float(np.max(2. * cumulative_tp / (support + predicted_positive)))
        per_class.append({"class_index": int(c), "label": str(classes[c])[:120],
                          "support": support, "independent_binary_f1_upper_bound": upper})
    inspected_n = len(chosen)
    return {
        "available": True, "scope": "supplied_training_rows_only",
        "input_rows": int(n), "inspected_rows": int(inspected_n),
        "input_features": int(width), "all_features_used": True,
        "inspected_class_count": int(k),
        "class_scope": "classes_present_in_inspected_rows",
        "row_subsampled": bool(inspected_n != n),
        "sampling": "deterministic_uniform_without_replacement" if inspected_n != n else "all_rows",
        "sampling_seed": int(seed), "unique_feature_groups": int(group_count),
        "duplicate_rows": int(inspected_n - group_count),
        "conflicting_feature_groups": int(conflicting.sum()),
        "conflicting_rows": int(group_sizes[conflicting].sum()),
        "conflicting_row_fraction": float(group_sizes[conflicting].sum() / inspected_n),
        "empirical_accuracy_upper_bound": float(majority.sum() / inspected_n),
        "optimistic_empirical_macro_f1_upper_bound": float(np.mean([
            item["independent_binary_f1_upper_bound"] for item in per_class])),
        "per_class": per_class,
        "interpretation": (
            "Bounds apply only to deterministic predictions from the supplied features on "
            "the inspected empirical rows. They are not validation/test performance bounds, "
            "do not prove label errors, and do not apply to predictions using extra information "
            "or random decisions. Independent per-class optima may be mutually incompatible. "
            "If rows were sampled, bounds describe only that subset and classes present in it."
        ),
    }
