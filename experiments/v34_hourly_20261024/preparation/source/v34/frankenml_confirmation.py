"""One locked supervised comparison on a reserve of supplied training rows.

The splitter accepts no labels. Its outputs must be applied before any target
profile, adaptive search, priors, or secondary validation are constructed.
This module does not enforce the caller's one-shot state machine: the caller
must freeze both recipes, blend weights and postprocessing before passing y.
It must not send the decision back to an adaptive planner.

The bootstrap is a bounded, conditional stability diagnostic. Whole duplicate/
declared-group components and chronological blocks are resampled together.
It is not a distribution-free confidence guarantee, a fresh external test, or
proof that an LLM outperforms a separately budgeted offline search.

An explicit scarce-time policy can instead compare a locked challenger on
each actual future period, conditional on trusted earlier rolling evidence.
That path never bootstraps periods or claims statistical confidence.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd

from frankenml_metrics import (
    CLASSIFICATION_METRICS, REGRESSION_METRICS, direction, normalize_metric,
    score_predictions, validate_predictions,
)
from frankenml_validation import _components, _times


def _integer(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must lie in {minimum}..{maximum}")
    return value


def _number(value, name, low, high, *, open_low=False, open_high=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if (not np.isfinite(value) or value < low or value > high
            or (open_low and value == low) or (open_high and value == high)):
        raise ValueError(f"{name} is outside its supported range")
    return value


def reserve_supervised_confirmation(
    X: pd.DataFrame, split_info: dict[str, Any], *,
    groups=None, seed: int = 2026, fraction: float = .2,
    min_units: int = 20, min_rows: int = 100, max_time_blocks: int = 50,
    temporal_policy: str = "block_bootstrap",
):
    """Return ``(development_idx, confirmation_idx, units, metadata)``.

    Row indices are global positions in supplied training X. Units align with
    confirmation_idx and are private evaluator inputs, not predictors. Whole
    X-only components are held out for IID/group tasks. Temporal tasks reserve
    the newest suffix and purge development rows connected to that suffix.
    The caller MUST rebuild its primary split entirely inside development_idx,
    before profile/priors/search, so fit < search validation < confirmation.
    Only temporal column/cutoff are read from the initial split metadata; no
    class distribution or other label-derived field is read or returned.

    ``conditional_future_period`` opts into a non-bootstrap alternative when
    too few temporal blocks exist. Three distinct development times must
    remain for the caller's primary and earlier rolling splits. The returned
    metadata requires exact earlier evidence before final comparison.

    Infeasibility returns every original row and an empty reserve. It
    never retries the assignment, uses targets to restore class coverage, or
    falls back from a temporal/group boundary to a random row split.
    """
    if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
        raise ValueError("X must be a DataFrame with unique columns")
    if not isinstance(split_info, dict):
        raise ValueError("split_info must be a dictionary")
    seed = _integer(seed, "seed", 0, 2**32 - 1)
    min_units = _integer(min_units, "min_units", 2, 1000)
    min_rows = _integer(min_rows, "min_rows", 2, 1_000_000)
    max_time_blocks = _integer(max_time_blocks, "max_time_blocks", 2, 1000)
    if not isinstance(temporal_policy, str) or temporal_policy not in {"block_bootstrap", "conditional_future_period"}:
        raise ValueError("Unknown temporal confirmation policy")
    fraction = _number(fraction, "fraction", 0., .5, open_low=True, open_high=True)
    original = np.arange(len(X), dtype=np.int64)
    explicit = None if groups is None else np.asarray(groups)
    if explicit is not None and (explicit.ndim != 1 or len(explicit) != len(X)):
        raise ValueError("groups must align with all X rows")
    components, row_hashes = _components(X, explicit)
    info = {
        "kind": "reserved_supervised_confirmation", "enabled": False,
        "assignment_uses_labels": False, "seed": seed,
        "requested_fraction": fraction, "minimum_rows": min_rows,
        "minimum_units": min_units, "original_train_rows": len(X),
        "primary_split_must_be_rebuilt_on_development_only": True,
        "label_access": "one_final_locked_comparison_only",
        "scope": "supplied_training_rows_only_not_external_holdout",
    }

    def unavailable(reason):
        info.update(reason=reason, development_rows=len(X), confirmation_rows=0,
                    confirmation_units=0)
        return original, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), info

    if len(X) < 2 * min_rows:
        return unavailable("insufficient_development_or_confirmation_rows")
    temporal = str(split_info.get("kind", "")).startswith("temporal")
    if temporal:
        details = split_info.get("details", {})
        if not isinstance(details, dict):
            return unavailable("temporal_column_unavailable")
        column = details.get("column")
        if not isinstance(column, str) or column not in X:
            return unavailable("temporal_column_unavailable")
        values, time_kind = _times(X[column])
        if values is None or not np.isfinite(values).all():
            return unavailable("temporal_values_unavailable")
        ordered = np.sort(values)
        declared_cutoff = details.get("cutoff")
        if (isinstance(declared_cutoff, (int, float, np.number))
                and not isinstance(declared_cutoff, (bool, np.bool_))
                and np.isfinite(declared_cutoff)):
            cutoff = float(declared_cutoff)
            cutoff_source = "initial_x_only_temporal_boundary"
        else:
            cutoff = ordered[min(len(ordered) - 1, int((1. - fraction) * len(ordered)))]
            cutoff_source = "x_only_ordered_row_quantile_boundary"
        confirmation = original[values >= cutoff]
        development = original[values < cutoff]
        if not len(development) or not len(confirmation):
            return unavailable("temporal_boundary_has_empty_partition")
        before_purge = len(development)
        development = development[~np.isin(components[development], components[confirmation])]
        times, time_codes = np.unique(values[confirmation], return_inverse=True)
        # Contiguous equal-time buckets; same timestamp can never be split.
        # sqrt(n distinct times) is fixed before seeing outcomes and avoids
        # pretending every high-frequency row is an independent observation.
        n_blocks = min(max_time_blocks, max(1, int(math.sqrt(len(times)))))
        block_codes = np.minimum(n_blocks - 1, time_codes * n_blocks // max(1, len(times)))
        units, _ = _components(pd.DataFrame({"block": block_codes}), components[confirmation])
        unit_kind = "group_time_blocks" if explicit is not None else "time_blocks"
        info.update(temporal_scope="future_of_all_development_rows",
                    time_column=column, time_kind=time_kind,
                    cutoff_source=cutoff_source,
                    development_rows_purged_for_confirmation_components=before_purge - len(development),
                    proposed_time_blocks=n_blocks,
                    time_block_rule="contiguous_equal_timestamp_buckets_sqrt_distinct_times_capped",
                    time_order="development < confirmation; caller must split fit < search_validation inside development")
        if temporal_policy == "conditional_future_period" and len(np.unique(units)) < min_units:
            # A few observed future periods are not many independent samples.
            # Preserve the same suffix and purge; use each actual time value
            # only for a conditional per-period comparison, never bootstrap.
            development_periods = len(np.unique(values[development]))
            info.update(conditional_future_period_policy_requested=True,
                        development_distinct_periods=development_periods)
            if development_periods < 3:
                return unavailable("insufficient_periods_for_earlier_rolling_evidence")
            if len(times) > max_time_blocks:
                return unavailable("conditional_future_period_count_limit")
            units = time_codes.astype(np.int64)
            unit_kind = "future_periods"
            info.update(decision_policy="conditional_future_period_check_no_bootstrap_certainty",
                        requires_earlier_rolling_evidence=True,
                        periods_assumed_independent=False,
                        confirmation_distinct_periods=len(times),
                        time_block_rule="actual_equal_timestamp_periods_no_resampling")
    else:
        unique = np.unique(components)
        reserve_count = int(math.ceil(len(unique) * fraction))
        if reserve_count < min_units:
            return unavailable("insufficient_confirmation_components_at_requested_fraction")
        if reserve_count >= len(unique):
            return unavailable("insufficient_development_components")
        # Hash a stable X-only representative of each component, not its
        # first-seen integer code. Reordering rows cannot change assignment.
        order = np.argsort(components, kind="stable")
        ordered_components, starts = np.unique(components[order], return_index=True)
        representatives = np.minimum.reduceat(row_hashes[order], starts)
        hashed = [hashlib.sha256(f"{seed}:{int(value)}".encode("ascii")).digest()
                  for value in representatives]
        positions = sorted(range(len(hashed)), key=lambda i: hashed[i])[:reserve_count]
        chosen = ordered_components[positions]
        mask = np.isin(components, chosen)
        development, confirmation = original[~mask], original[mask]
        units = pd.factorize(components[confirmation], sort=False)[0].astype(np.int64)
        unit_kind = ("iid_rows" if explicit is None and len(unique) == len(X)
                     else "group_components")
    info["unit_kind"] = unit_kind
    development_units = len(np.unique(components[development]))
    if len(development) < min_rows or len(confirmation) < min_rows:
        return unavailable("insufficient_development_or_confirmation_rows")
    if development_units < min_units or (unit_kind != "future_periods" and len(np.unique(units)) < min_units):
        return unavailable("insufficient_development_or_confirmation_units")
    if len(np.intersect1d(components[development], components[confirmation])):
        raise RuntimeError("Confirmation component isolation failed")
    digest = hashlib.sha256()
    for array in (development, confirmation, units):
        digest.update(np.ascontiguousarray(array, dtype=np.int64).tobytes())
    info.update(enabled=True, reason="reserved_without_label_access", development_rows=len(development),
                confirmation_rows=len(confirmation), confirmation_units=len(np.unique(units)),
                actual_confirmation_fraction=len(confirmation) / len(X),
                development_components=development_units, component_overlap_with_development=0,
                split_hash=digest.hexdigest())
    return development.astype(np.int64), confirmation.astype(np.int64), units.astype(np.int64), info


_HARD_LABEL_METRICS = frozenset({
    "macro_f1", "weighted_f1", "f1", "accuracy", "balanced_accuracy",
})


def _group_classification_statistics(truth, candidate, baseline, codes, n_units, n_classes):
    """Exact sufficient counts, not averages of group-level metric values.

    Five G x K integer tables contain true support and, for each locked model,
    predicted support and true positives. A repeated unit repeats every row of
    that unit through its integer multiplicity, including unequal-size groups.
    """
    def count(labels, mask=None):
        indices = codes * n_classes + labels
        if mask is not None:
            indices = indices[mask]
        return np.bincount(indices, minlength=n_units * n_classes).reshape(n_units, n_classes)

    tables = [count(truth)]
    for predictions in (candidate, baseline):
        labels = (predictions.astype(np.int64) if predictions.ndim == 1
                  else predictions.argmax(axis=1))
        tables.extend((count(labels), count(truth, labels == truth)))
    return np.stack(tables, axis=1)


def _score_classification_statistics(support, predicted, true_positive, metric):
    if np.any(support == 0):
        raise ValueError("A fixed bootstrap draw lacks a declared class")
    if metric == "accuracy":
        return float(true_positive.sum() / support.sum())
    if metric == "balanced_accuracy":
        return float(np.mean(true_positive / support))
    f1 = 2. * true_positive / (support + predicted)
    if metric == "f1":
        if len(support) != 2:
            raise ValueError("Unqualified F1 is binary")
        return float(f1[1])
    if metric == "weighted_f1":
        return float(np.average(f1, weights=support))
    return float(np.mean(f1))


def _conditional_future_period_decision(truth, challenger, baseline, metric, *,
        task_type, n_classes, codes, n_periods, evidence_confirmed, min_gain,
        max_rows, max_work, max_cells, max_periods, result):
    """One conditional check on each real future period; no certainty claim.

    ``evidence_confirmed`` is a trusted caller assertion about exact matched
    earlier development evidence, not a field accepted from an LLM. The caller
    must check that provenance before opening this reserve, freeze the whole
    comparison and never feed these results back into the adaptive search.
    """
    result.update(method="conditional_future_period_check_no_bootstrap_certainty",
                  confidence=None, bootstrap_seed=None, requested_bootstrap_draws=0,
                  minimum_units=1, periods_assumed_independent=False,
                  earlier_rolling_evidence_confirmed=evidence_confirmed,
                  period_checks=[], conditional_period_row_evaluations=0,
                  conditional_prediction_cells=0)
    result["limitations"].extend([
        "Future periods are not assumed independent; no bootstrap interval, confidence level or p-value is computed.",
        "Acceptance is conditional on the observed reserved periods and independently verified earlier rolling development evidence; it is not future generalization assurance.",
    ])

    def reject(reason):
        result["reason"] = reason
        return result

    if not evidence_confirmed:
        return reject("earlier_rolling_development_evidence_required")
    if n_periods < 1 or n_periods > max_periods or len(truth) < 2:
        return reject("conditional_future_period_count_or_rows")
    width = n_classes if task_type == "classification" else 1
    # Two locked models, once over all rows and once over their disjoint periods.
    if len(truth) > max_rows or 4 * len(truth) > max_work or 4 * len(truth) * width > max_cells:
        return reject("confirmation_metric_compute_budget")
    try:
        if task_type == "classification" and len(np.unique(truth)) != n_classes:
            return reject("insufficient_confirmation_class_support")
        candidate = validate_predictions(challenger, len(truth), task_type, n_classes)
        base = validate_predictions(baseline, len(truth), task_type, n_classes)
        if metric == "r2" and np.ptp(truth) == 0:
            return reject("constant_target_r2_confirmation")
        candidate_score = score_predictions(truth, candidate, metric, n_classes)
        baseline_score = score_predictions(truth, base, metric, n_classes)
        sign = -1. if direction(metric) == "minimize" else 1.
        delta = sign * (candidate_score - baseline_score)
        result.update(challenger_score=candidate_score, baseline_score=baseline_score,
                      utility_delta=delta, conditional_period_row_evaluations=2 * len(truth),
                      conditional_prediction_cells=2 * len(truth) * width)
        if delta <= min_gain:
            return reject("locked_challenger_did_not_improve")
        for period in range(n_periods):
            rows = np.flatnonzero(codes == period)
            check = {"period_code": period, "rows": len(rows), "accepted": False}
            result["period_checks"].append(check)
            if task_type == "classification" and len(np.unique(truth[rows])) != n_classes:
                check["reason"] = "missing_declared_class"
                return reject("undefined_metric_in_reserved_future_period")
            if metric == "r2" and (len(rows) < 2 or np.ptp(truth[rows]) == 0):
                check["reason"] = "constant_or_single_row_r2"
                return reject("undefined_metric_in_reserved_future_period")
            a = score_predictions(truth[rows], candidate[rows], metric, n_classes)
            b = score_predictions(truth[rows], base[rows], metric, n_classes)
            gain = sign * (a - b)
            result["conditional_period_row_evaluations"] += 2 * len(rows)
            result["conditional_prediction_cells"] += 2 * len(rows) * width
            check.update(challenger_score=a, baseline_score=b, utility_delta=gain,
                         accepted=bool(gain > min_gain))
            if gain <= min_gain:
                return reject("reserved_future_period_did_not_improve")
    except (ValueError, TypeError, FloatingPointError):
        return reject("invalid_locked_predictions_or_metric")
    result.update(accepted=True, reason="locked_challenger_passed_conditional_future_period_check")
    return result


def supervised_confirmation_decision(
    y, challenger, baseline, metric: str, *, task_type: str,
    units, unit_kind: str, n_classes: int | None = None,
    seed: int = 2026, n_bootstrap: int = 200, confidence: float = .90,
    min_units: int = 20, min_class_units: int = 2, min_gain: float = 0.,
    max_rows: int = 50_000, max_bootstrap_row_evaluations: int = 20_000_000,
    max_bootstrap_prediction_cells: int = 50_000_000,
    max_bootstrap_statistic_cells: int = 200_000_000,
    max_statistic_storage_cells: int = 4_000_000,
    temporal_evidence_confirmed: bool = False, max_future_periods: int = 50,
):
    """Compare exactly two already-locked predictions; never select/tune them.

    Metric values are recomputed on each paired whole-unit resample, including
    nonadditive F1/AUC/RMSE. No average of per-row F1/AUC is substituted. All
    requested draws must be evaluable: no retry until a desirable sample and
    no conditioning on class-complete draws. Insufficient data, class support,
    compute budget or undefined resampled metrics conservatively keep baseline.

    Hard-label classification metrics use exact per-unit sufficient counts;
    the draws and nonlinear metric are unchanged, without repeatedly copying
    N x K probabilities. Probability metrics retain row-based scoring. Actual
    unit/statistic work and retained statistic cells have separate caps.

    Call only at the final closed-label boundary. Returned scores are private
    final evidence, not adaptive feedback. The function is intentionally
    stateless; Engine must enforce a single invocation/immutable selection.
    """
    metric = normalize_metric(metric)
    if ((task_type == "regression" and metric not in REGRESSION_METRICS)
            or (task_type == "classification" and metric not in CLASSIFICATION_METRICS)
            or task_type not in {"classification", "regression"}):
        raise ValueError("A supported supervised task/metric pair is required")
    if unit_kind not in {"iid_rows", "group_components", "time_blocks", "group_time_blocks", "future_periods"}:
        raise ValueError("Unknown confirmation unit kind")
    seed = _integer(seed, "seed", 0, 2**32 - 1)
    n_bootstrap = _integer(n_bootstrap, "n_bootstrap", 20, 1000)
    min_units = _integer(min_units, "min_units", 2, 1000)
    min_class_units = _integer(min_class_units, "min_class_units", 1, 1000)
    max_rows = _integer(max_rows, "max_rows", 2, 1_000_000)
    max_work = _integer(max_bootstrap_row_evaluations, "max_bootstrap_row_evaluations", 1, 1_000_000_000)
    max_cells = _integer(max_bootstrap_prediction_cells, "max_bootstrap_prediction_cells", 1, 1_000_000_000)
    max_stat_work = _integer(max_bootstrap_statistic_cells, "max_bootstrap_statistic_cells", 1, 1_000_000_000)
    max_stat_storage = _integer(max_statistic_storage_cells, "max_statistic_storage_cells", 1, 100_000_000)
    max_future_periods = _integer(max_future_periods, "max_future_periods", 1, 1000)
    if not isinstance(temporal_evidence_confirmed, bool):
        raise ValueError("temporal_evidence_confirmed must be a trusted boolean")
    confidence = _number(confidence, "confidence", .5, 1., open_high=True)
    min_gain = _number(min_gain, "min_gain", 0., 1e100)
    truth = np.asarray(y)
    unit_values = np.asarray(units)
    if truth.ndim != 1 or unit_values.ndim != 1 or len(truth) != len(unit_values):
        raise ValueError("Truth and units must be aligned one-dimensional arrays")
    if pd.isna(unit_values).any():
        raise ValueError("Confirmation units must be nonmissing")
    codes, unique = pd.factorize(unit_values, sort=False)
    result = {
        "kind": "single_reserved_supervised_confirmation", "accepted": False,
        "comparison_count": 1, "scope": "supplied_training_confirmation_only",
        "metric": metric, "direction": direction(metric), "rows": len(truth),
        "unit_kind": unit_kind, "units": len(unique), "minimum_units": min_units,
        "method": "paired_whole_unit_percentile_bootstrap_of_raw_metric_utility_delta",
        "bootstrap_seed": seed, "requested_bootstrap_draws": n_bootstrap,
        "valid_bootstrap_draws": 0, "invalid_bootstrap_draws": 0,
        "bootstrap_row_evaluations": 0, "confidence": confidence,
        "bootstrap_prediction_cells": 0,
        "minimum_gain": min_gain, "utility_delta_interval": None,
        "limitations": [
            "Conditional stability diagnostic, not guaranteed confidence coverage or an external test.",
            "Group exchangeability/block length and selection/refit shift remain assumptions.",
            "A builtin pool in this run is not a separately budgeted offline counterfactual.",
        ],
    }

    def reject(reason):
        result["reason"] = reason
        return result

    if task_type == "classification":
        n_classes = _integer(n_classes, "n_classes", 2, 100_000)
        if (truth.dtype.kind not in "iu" or np.any(truth < 0)
                or np.any(truth >= n_classes)):
            raise ValueError("Classification truth must contain encoded integer classes")
    if unit_kind == "future_periods":
        return _conditional_future_period_decision(
            truth, challenger, baseline, metric, task_type=task_type,
            n_classes=n_classes, codes=codes, n_periods=len(unique),
            evidence_confirmed=temporal_evidence_confirmed, min_gain=min_gain,
            max_rows=max_rows, max_work=max_work, max_cells=max_cells,
            max_periods=max_future_periods, result=result)
    if len(unique) < min_units or len(truth) < 2:
        return reject("insufficient_confirmation_units")
    hard_labels = task_type == "classification" and metric in _HARD_LABEL_METRICS
    if len(truth) > max_rows or (not hard_labels and 2 * len(truth) * n_bootstrap > max_work):
        return reject("confirmation_metric_compute_budget")
    if unit_kind == "iid_rows" and len(unique) != len(truth):
        raise ValueError("IID row units must be unique per row")
    if task_type == "classification":
        if (len(np.unique(truth)) != n_classes
                or any(len(np.unique(codes[truth == k])) < min_class_units for k in range(n_classes))):
            return reject("insufficient_confirmation_class_support")
    prediction_width = n_classes if task_type == "classification" else 1
    if hard_labels:
        statistic_cells = 5 * len(unique) * n_classes
        initial_cells = 2 * len(truth) * n_classes
        result.update(compute_accounting="initial_predictions_and_exact_group_statistics",
                      statistic_storage_cells=statistic_cells, initial_prediction_cells=initial_cells,
                      bootstrap_statistic_cells=0, bootstrap_unit_draws=0,
                      bootstrap_resampled_rows=0)
        if (initial_cells > max_cells or statistic_cells > max_stat_storage
                or statistic_cells * n_bootstrap > max_stat_work
                or 2 * len(truth) + len(unique) * n_bootstrap > max_work):
            return reject("confirmation_metric_compute_budget")
    elif 2 * len(truth) * n_bootstrap * prediction_width > max_cells:
        return reject("confirmation_metric_compute_budget")
    try:
        candidate = validate_predictions(challenger, len(truth), task_type, n_classes)
        base = validate_predictions(baseline, len(truth), task_type, n_classes)
        if metric == "r2" and np.ptp(truth) == 0:
            return reject("constant_target_r2_confirmation")
        candidate_score = score_predictions(truth, candidate, metric, n_classes)
        baseline_score = score_predictions(truth, base, metric, n_classes)
    except (ValueError, TypeError, FloatingPointError):
        return reject("invalid_locked_predictions_or_metric")
    sign = -1. if direction(metric) == "minimize" else 1.
    delta = sign * (candidate_score - baseline_score)
    result.update(challenger_score=candidate_score, baseline_score=baseline_score,
                  utility_delta=delta)
    if delta <= min_gain:
        return reject("locked_challenger_did_not_improve")
    if hard_labels:
        statistics = _group_classification_statistics(
            truth, candidate, base, codes, len(unique), n_classes)
        unit_sizes = np.bincount(codes, minlength=len(unique))
    else:
        order = np.argsort(codes, kind="stable")
        parts = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_bootstrap):
        # Identical draw sequence to the row-expanding implementation.
        selected = rng.integers(0, len(unique), size=len(unique))
        if hard_labels:
            multiplicities = np.bincount(selected, minlength=len(unique))
            totals = multiplicities @ statistics.reshape(len(unique), -1)
            support, candidate_predicted, candidate_tp, baseline_predicted, baseline_tp = totals.reshape(5, n_classes)
            result["bootstrap_statistic_cells"] += int(statistics.size)
            result["bootstrap_unit_draws"] += len(unique)
            result["bootstrap_resampled_rows"] += int(multiplicities @ unit_sizes)
            try:
                delta = (_score_classification_statistics(support, candidate_predicted, candidate_tp, metric)
                         - _score_classification_statistics(support, baseline_predicted, baseline_tp, metric))
                if not np.isfinite(delta):
                    raise ValueError("Nonfinite bootstrap metric")
                deltas.append(float(delta))
            except (ValueError, TypeError, FloatingPointError):
                result["invalid_bootstrap_draws"] += 1
            continue
        rows = np.concatenate([parts[i] for i in selected])
        work = result["bootstrap_row_evaluations"] + 2 * len(rows)
        cells = result["bootstrap_prediction_cells"] + 2 * len(rows) * prediction_width
        if work > max_work or cells > max_cells:
            return reject("confirmation_metric_compute_budget")
        result["bootstrap_row_evaluations"] = work
        result["bootstrap_prediction_cells"] = cells
        try:
            if (task_type == "classification" and len(np.unique(truth[rows])) != n_classes):
                raise ValueError("A fixed bootstrap draw lacks a declared class")
            if metric == "r2" and np.ptp(truth[rows]) == 0:
                raise ValueError("A fixed bootstrap draw has constant R2 truth")
            delta = sign * (score_predictions(truth[rows], candidate[rows], metric, n_classes)
                            - score_predictions(truth[rows], base[rows], metric, n_classes))
            if not np.isfinite(delta):
                raise ValueError("Nonfinite bootstrap metric")
            deltas.append(float(delta))
        except (ValueError, TypeError, FloatingPointError):
            result["invalid_bootstrap_draws"] += 1
    result["valid_bootstrap_draws"] = len(deltas)
    if result["invalid_bootstrap_draws"] or len(deltas) != n_bootstrap:
        return reject("undefined_metric_in_fixed_bootstrap_draws")
    tail = (1. - confidence) / 2.
    interval = np.quantile(deltas, [tail, 1. - tail]).tolist()
    result["utility_delta_interval"] = interval
    result["accepted"] = bool(interval[0] > min_gain)
    result["reason"] = ("locked_challenger_passed_single_comparison" if result["accepted"]
                        else "paired_stability_lower_bound_not_positive")
    return result
