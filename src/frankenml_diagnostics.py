"""Bounded validation feedback for the planner; never consumes outer labels.

Feature boundaries use training features only. Validation errors identify useful
questions, not causal effects or extra validation folds. No individual examples,
targets, predictions, or query identifiers are returned.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from frankenml_metrics import normalize_metric, score_predictions


def feature_delta(original: pd.DataFrame, transformed: pd.DataFrame, max_rows: int = 2048) -> dict:
    """Record observable training-feature changes, ignoring transport noise.

    JSON transport can change dtypes and the last floating-point bits. This is
    evidence of a changed representation, not evidence of improved predictions.
    Only the first bounded training rows are inspected; no targets are used.
    """
    rows = min(len(original), max_rows)
    changed, representation = [], []
    for column in original.columns.intersection(transformed.columns):
        left = original[column].iloc[:rows].reset_index(drop=True)
        right = transformed[column].iloc[:rows].reset_index(drop=True)
        if left.dtype != right.dtype:
            representation.append(str(column))
        missing_left, missing_right = left.isna().to_numpy(), right.isna().to_numpy()
        equal = np.array_equal(missing_left, missing_right)
        if equal:
            keep = ~missing_left
            # Compare values, not category vocabularies or nullable dtypes.
            if pd.api.types.is_numeric_dtype(left.dtype) and pd.api.types.is_numeric_dtype(right.dtype):
                a = left[keep].to_numpy(dtype=float)
                b = right[keep].to_numpy(dtype=float)
                equal = bool(np.allclose(a, b, rtol=1e-12, atol=1e-14, equal_nan=True))
            else:
                a = left[keep].astype(object).to_numpy()
                b = right[keep].astype(object).to_numpy()
                equal = bool(np.array_equal(a, b))
        if not equal:
            changed.append(str(column))
    added = [str(c) for c in transformed.columns if c not in original]
    removed = [str(c) for c in original.columns if c not in transformed]
    return {"added_columns": added[:100], "removed_columns": removed[:100],
            "changed_original_columns": changed[:100], "dtype_changed_columns": representation[:100],
            "changed": bool(added or removed or changed), "rows_checked": rows,
            "scope": "training_features_only_first_rows", "numeric_rtol": 1e-12, "numeric_atol": 1e-14,
            "columns_before": len(original.columns), "columns_after": len(transformed.columns)}


def _strings(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("")


def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def feature_error_slices(
    X_train: pd.DataFrame, X_valid: pd.DataFrame, y_valid: Any, prediction: Any,
    *, task_type: str, metric: str, text_columns: list[str] | None = None,
    feature_importance: dict | None = None, max_columns: int = 16,
    max_slices: int = 8,
) -> dict:
    """Summarize difficult observable slices with explicit diagnostic loss.

    Classification uses per-row log loss even if the primary metric is AUC/F1;
    unlike a sliced AUC this remains meaningful for one-class subsets. RMSE/R2
    use squared residuals, MAE uses absolute residuals, and RMSLE uses squared
    log residuals. It is deliberately not a new model-selection objective.
    """
    if task_type not in {"classification", "regression"}:
        return {"available": False, "reason": "No supervised row-loss diagnostic for this task type"}
    truth = np.asarray(y_valid).reshape(-1)
    pred = np.asarray(prediction, dtype=float)
    if len(truth) != len(X_valid) or len(pred) != len(truth):
        raise ValueError("Feature diagnostics require aligned validation rows")
    metric = normalize_metric(metric)
    if task_type == "classification":
        if pred.ndim == 1:
            pred = np.column_stack([1. - pred, pred])
        if pred.ndim != 2 or pred.shape[1] < 2:
            raise ValueError("Classification diagnostics require class probabilities")
        encoded = truth.astype(int)
        if (encoded < 0).any() or (encoded >= pred.shape[1]).any():
            raise ValueError("Class labels are outside the probability schema")
        chosen = pred[np.arange(len(truth)), encoded]
        loss = -np.log(np.clip(chosen, 1e-15, 1.))
        bias = None
        loss_name = "per_row_log_loss"
    else:
        truth = truth.astype(float)
        pred = pred.reshape(-1)
        residual = pred - truth
        if metric == "rmsle":
            if (truth < 0).any() or (pred < 0).any():
                raise ValueError("RMSLE error slices require nonnegative values")
            residual = np.log1p(pred) - np.log1p(truth)
            loss_name = "squared_log_residual"
        elif metric == "mae":
            loss_name = "absolute_residual"
        else:
            loss_name = "squared_residual"
        loss = np.abs(residual) if metric == "mae" else residual ** 2
        bias = residual
    finite = np.isfinite(loss)
    n = int(finite.sum())
    minimum = max(8, int(math.ceil(n * .025)))
    baseline = float(loss[finite].mean()) if n else 0.
    result = {"available": bool(n), "loss_name": loss_name, "primary_metric": metric,
              "scope": "inner_validation_only", "boundaries_fit_on": "training_features_only",
              "baseline_loss": baseline, "rows": n, "minimum_support": minimum,
              "slices": []}
    if task_type == "regression":
        result["residual_definition"] = "prediction minus target; positive means overprediction, negative means underprediction (log1p scale for RMSLE)"
    if n < minimum * 2:
        return result
    importance = feature_importance if isinstance(feature_importance, dict) else {}
    declared_text = set(text_columns or []) | set(X_train.attrs.get("text_columns", []))
    common = [name for name in X_train.columns if name in X_valid.columns]
    def priority(name):
        value = importance.get(name, 0.)
        value = float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.
        return (0 if name in declared_text else 1, -value, common.index(name))
    chosen_columns = sorted(common, key=priority)[:max(1, min(32, int(max_columns)))]
    candidates = []

    def add(name, kind, label, mask):
        mask = np.asarray(mask, dtype=bool) & finite
        count = int(mask.sum())
        if count < minimum or count > n - minimum:
            return
        mean = float(loss[mask].mean())
        item = {"feature": str(name)[:150], "kind": kind, "slice": str(label)[:100],
                "count": count, "fraction": count / n, "mean_loss": mean,
                "loss_ratio": mean / max(baseline, 1e-15)}
        if bias is not None:
            item["mean_residual"] = float(bias[mask].mean())
            item["bias_direction"] = "overprediction" if item["mean_residual"] > 0 else "underprediction" if item["mean_residual"] < 0 else "zero"
        candidates.append(item)

    def numeric_slices(name, kind, train_values, valid_values):
        clean = train_values[np.isfinite(train_values)]
        if len(clean) < 8 or np.unique(clean).size < 2:
            return
        edges = np.unique(np.quantile(clean, [.25, .5, .75]))
        bins = np.searchsorted(edges, valid_values, side="right")
        valid = np.isfinite(valid_values)
        for index in range(len(edges) + 1):
            low = "-inf" if index == 0 else f"{edges[index - 1]:.5g}"
            high = "+inf" if index == len(edges) else f"{edges[index]:.5g}"
            add(name, kind, f"[{low}, {high})", valid & (bins == index))

    for name in chosen_columns:
        train_column, valid_column = X_train[name], X_valid[name]
        add(name, "missingness", "missing", valid_column.isna().to_numpy())
        if name in declared_text:
            train_text, valid_text = _strings(train_column), _strings(valid_column)
            numeric_slices(name, "text_characters", train_text.str.len().to_numpy(dtype=float),
                           valid_text.str.len().to_numpy(dtype=float))
            numeric_slices(name, "text_words", train_text.str.count(r"\S+").to_numpy(dtype=float),
                           valid_text.str.count(r"\S+").to_numpy(dtype=float))
        elif pd.api.types.is_numeric_dtype(train_column) and not pd.api.types.is_bool_dtype(train_column):
            numeric_slices(name, "numeric", _numeric(train_column), _numeric(valid_column))
        else:
            # Only frequent training categories are inspected; unseen values
            # form one aggregate. Long arbitrary strings never become labels.
            train_text, valid_text = _strings(train_column), _strings(valid_column)
            counts = train_text.value_counts(dropna=False)
            if len(counts) > max(50, len(train_column) // 4):
                continue
            for category in counts.index[:4]:
                if len(str(category)) <= 80:
                    add(name, "category", f"equals {category}", valid_text.eq(category).to_numpy())
            add(name, "category_novelty", "unseen_in_train", ~valid_text.isin(counts.index).to_numpy())
    # Rank descriptive error concentrations, not tiny noisy groups. Retain at
    # most two slices per column so one feature cannot dominate the evidence.
    counts = {}
    for item in sorted(candidates, key=lambda row: (-row["loss_ratio"], -row["count"], row["feature"], row["slice"])):
        if item["loss_ratio"] <= 1. or counts.get(item["feature"], 0) >= 2:
            continue
        result["slices"].append(item)
        counts[item["feature"]] = counts.get(item["feature"], 0) + 1
        if len(result["slices"]) >= max(1, min(16, int(max_slices))):
            break
    result["columns_inspected"] = len(chosen_columns)
    return result


def query_error_summary(y_valid: Any, prediction: Any, groups: Any, metric: str) -> dict:
    """Ranking quality by query size, without revealing individual query IDs."""
    truth = np.asarray(y_valid)
    pred = np.asarray(prediction, dtype=float)
    query = np.asarray(groups)
    if not (len(truth) == len(pred) == len(query)):
        raise ValueError("Query diagnostics require aligned rows")
    values = []
    for indices in pd.Series(np.arange(len(query))).groupby(query, sort=False).groups.values():
        indices = np.asarray(list(indices), dtype=int)
        score = score_predictions(truth[indices], pred[indices], metric,
                                  groups=np.zeros(len(indices), dtype=int))
        values.append((len(indices), float(score), bool(np.max(truth[indices]) <= 0)))
    if not values:
        return {"available": False, "reason": "No validation queries"}
    rows = []
    for lo, hi in ((1, 1), (2, 5), (6, 10), (11, 25), (26, np.inf)):
        subset = [value for value in values if lo <= value[0] <= hi]
        if subset:
            rows.append({"query_size": f"{lo}..{hi if math.isfinite(hi) else 'inf'}",
                         "query_count": len(subset), "mean_ndcg": float(np.mean([value[1] for value in subset]))})
    return {"available": True, "scope": "inner_validation_only", "metric": normalize_metric(metric),
            "queries": len(values), "zero_relevance_queries": sum(value[2] for value in values),
            "mean_ndcg": float(np.mean([value[1] for value in values])),
            "worst_quartile_ndcg": float(np.quantile([value[1] for value in values], .25)),
            "by_query_size": rows}
