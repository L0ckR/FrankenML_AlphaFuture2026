"""Data-retention policy and explicitly adaptive supervised selection checks.

No model, prediction array, target label or external holdout is read here.
Retention decisions read X, configured capacity and positional split membership
only; proposed development partitions may use development labels. Reserved
labels never define the non-temporal capacity reference. The fallback
uses already measured, matched development evidence, never a bootstrap claim
or an independent confirmation. The engine must lock recipes/weights and stop
adaptation before using a final receipt, and must preserve atomic refit rules.
"""
from __future__ import annotations

import copy
import hashlib
import math
from numbers import Real

import numpy as np
import pandas as pd

from frankenml_decisions import build_decision_state, candidate_decision
from frankenml_metrics import CLASSIFICATION_METRICS, REGRESSION_METRICS, direction, normalize_metric
from frankenml_search import recipe_lineage
from frankenml_validation import _components, _indices, _times


_SCOPE = "adaptive_development_only_no_independent_confirmation"


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def _fraction(value, name):
    if not _finite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must lie in (0, 1]")
    return float(value)


def _frame_components(X, groups):
    if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
        raise ValueError("X must have unique DataFrame columns")
    explicit = None if groups is None else np.asarray(groups)
    if explicit is not None and (explicit.ndim != 1 or len(explicit) != len(X)):
        raise ValueError("groups must align with X")
    return _components(X, explicit)[0]


def assess_reserve_retention(X, original_train_idx, proposed_train_idx,
        proposed_valid_idx, confirmation_idx, split_info, *, groups=None,
        min_row_retention=.70, min_period_retention=.75):
    """Assess one prospective assignment before profiles, search or model scores.

    All indices address supplied training X, not a test frame. This helper does
    not create or reroll splits. For a rejected reserve, the caller retains the
    exact original primary split and may use the conservative adaptive guard.
    For non-temporal data, the row ratio uses configured training capacity,
    not a label-stratified original partition: otherwise even its size or
    overlap could reveal reserved labels. Proposed fit/validation partitions
    may legitimately stratify development labels; this helper does not read
    them. Temporal period retention compares actual
    training time values, so many rows cannot hide the loss of a whole period.
    No label-derived fields in split_info are inspected or copied.
    """
    min_row_retention = _fraction(min_row_retention, "min_row_retention")
    min_period_retention = _fraction(min_period_retention, "min_period_retention")
    if not isinstance(split_info, dict):
        raise ValueError("split_info must be a dictionary")
    components = _frame_components(X, groups)
    old = _indices(original_train_idx, "original_train_idx", len(X))
    fit = _indices(proposed_train_idx, "proposed_train_idx", len(X))
    valid = _indices(proposed_valid_idx, "proposed_valid_idx", len(X))
    held = _indices(confirmation_idx, "confirmation_idx", len(X))
    temporal = str(split_info.get("kind", "")).startswith("temporal")
    if temporal:
        reference_rows = len(old)
        reference_kind = "original_x_only_temporal_fit"
    else:
        fraction = split_info.get("requested_valid_fraction", .2)
        if not _finite(fraction) or not 0 < fraction < .5:
            raise ValueError("requested_valid_fraction must lie strictly in (0, .5)")
        reference_rows = len(X) - math.ceil(len(X) * float(fraction))
        reference_kind = "configured_x_only_capacity"
    result = {"kind": "x_only_confirmation_training_retention", "use_reserve": False,
        "helper_reads_target_labels": False, "reserved_labels_used": False,
        "development_labels_may_stratify_proposed_partitions": True,
        "model_scores_used": False,
        "minimum_row_retention": min_row_retention,
        "minimum_period_retention": min_period_retention,
        "reference_fit_rows": reference_rows, "reference_kind": reference_kind,
        "proposed_fit_rows": len(fit),
        "proposed_valid_rows": len(valid), "proposed_confirmation_rows": len(held),
        "row_retention": len(fit) / reference_rows if reference_rows else None,
        "fallback_policy": _SCOPE,
        "fallback_preserves_original_primary_split": True,
        "llm_disabled_by_this_policy": False,
        "publication_authorized": False}

    def refuse(reason):
        result["reason"] = reason
        return result

    if not reference_rows or not len(fit) or not len(valid) or not len(held):
        return refuse("prospective_partition_unavailable")
    parts = (fit, valid, held)
    if any(np.intersect1d(a, b).size for i, a in enumerate(parts) for b in parts[i + 1:]):
        return refuse("prospective_partition_overlap")
    if any(np.intersect1d(components[a], components[b]).size
           for i, a in enumerate(parts) for b in parts[i + 1:]):
        return refuse("prospective_group_or_duplicate_overlap")
    result["temporal"] = temporal
    if temporal:
        details = split_info.get("details")
        column = details.get("column") if isinstance(details, dict) else None
        if not isinstance(column, str) or column not in X:
            return refuse("temporal_column_unavailable")
        times, _ = _times(X[column])
        used = np.concatenate((old, fit, valid, held))
        if times is None or not np.isfinite(times[used]).all():
            return refuse("temporal_values_unavailable")
        if not times[fit].max() < times[valid].min() or not times[valid].max() < times[held].min():
            return refuse("prospective_time_order_unavailable")
        original_periods, proposed_periods = np.unique(times[old]), np.unique(times[fit])
        retained_periods = np.intersect1d(original_periods, proposed_periods)
        result.update(time_column=column, original_fit_rows=len(old),
            original_fit_rows_still_present=int(np.intersect1d(old, fit).size),
            original_fit_periods=len(original_periods),
            proposed_fit_periods=len(proposed_periods), retained_fit_periods=len(retained_periods),
            period_retention=len(retained_periods) / len(original_periods),
            proposed_time_order="fit < validation < confirmation")
        if result["period_retention"] < min_period_retention:
            return refuse("insufficient_training_period_retention")
    if result["row_retention"] < min_row_retention:
        return refuse("insufficient_training_row_retention")
    result.update(use_reserve=True, reason="prospective_reserve_retains_training_capacity")
    return result


def _plan_windows(plan, *, minimum=2):
    """Validate a trusted Engine._secondary_plan result, not an LLM plan.

    The caller reconstructs this plan from its original training indices/X and
    matches it by research ID. Its source signature is trusted, not an external
    authentication scheme. Each fold hash is recomputed from that signature
    and the actual positional arrays; time/group metadata come from the trusted
    split constructor. Saved outcome summaries alone cannot supply this input.
    """
    if not isinstance(plan, (tuple, list)) or len(plan) != 2:
        return None
    folds, metadata = plan
    if (not isinstance(folds, list) or not minimum <= len(folds) <= 5
            or not isinstance(metadata, dict) or metadata.get("available") is not True
            or metadata.get("kind") != "temporal_expanding"
            or metadata.get("scope") != "primary_training_only"
            or metadata.get("primary_validation_labels_used") is not False
            or type(metadata.get("folds_created")) is not int
            or metadata["folds_created"] != len(folds)):
        return None
    signature = metadata.get("source_signature")
    if not isinstance(signature, str) or len(signature) != 64:
        return None
    bound, windows, seen_ids = {}, [], set()
    for fold in folds:
        if not isinstance(fold, dict):
            return None
        identity, digest = fold.get("fold_id"), fold.get("split_hash")
        if (not isinstance(identity, str) or not identity or identity in seen_ids
                or not isinstance(digest, str) or not digest or digest in bound.values()
                or fold.get("kind") != "temporal_expanding"
                or type(fold.get("group_overlap")) is not int or fold["group_overlap"] != 0):
            return None
        seen_ids.add(identity)
        arrays = []
        for key in ("train_idx", "valid_idx"):
            array = np.asarray(fold.get(key))
            if (array.ndim != 1 or array.dtype.kind not in "iu" or len(array) < 2
                    or np.any(array < 0) or len(np.unique(array)) != len(array)):
                return None
            arrays.append(array.astype(np.int64, copy=False))
        train, valid = arrays
        if (np.intersect1d(train, valid).size or fold.get("n_train") != len(train)
                or fold.get("n_valid") != len(valid)):
            return None
        expected = hashlib.sha256(signature.encode() + train.tobytes() + valid.tobytes()).hexdigest()
        if digest != expected:
            return None
        detail = fold.get("details") or {}
        values = [detail.get(k) for k in ("train_time_max", "valid_time_min", "valid_time_max")]
        if (any(not _finite(v) for v in values) or not values[0] < values[1] <= values[2]
                or detail.get("time_column") != metadata.get("time_column")):
            return None
        windows.append((values[1], values[2], set(valid.tolist())))
        bound[identity] = digest
    windows.sort(key=lambda window: window[0])
    if any(a[1] >= b[0] or a[2] & b[2] for a, b in zip(windows, windows[1:])):
        return None
    return bound


def adaptive_selection_guard(records, research_results, proposal_trial_ids,
        baseline_score, proposal_score, *, baseline_trial_ids, task_type, metric,
        task_metadata=None, split_info=None, trusted_secondary_plans=None,
        anchor_trial_id=None, admission_split_hashes=None, validation_policy=None):
    """Check one locked primary-pool improvement using adaptive evidence only.

    ``trusted_secondary_plans`` maps a research result ID to the exact
    ``(folds, metadata)`` returned by Engine._secondary_plan(result['action']).
    Reconstruct those plans from the current original primary-training frame;
    do not populate this mapping from the result's claimed validation_plan.
    For temporal fallback, each nonanchor selected recipe needs a complete
    anchor comparison on at least two such earlier rolling windows. Code
    additionally requires its matched ablation. Builtin and LLM candidates use
    the same rule. Atomic ensembles require this evidence for the whole recipe;
    components retain execution/provenance safety requirements, independently
    of their standalone predictive quality or ablation efficacy.

    The engine owns score computation on the common primary validation rows,
    locks actual weights/postprocessing before this call, consumes the receipt
    once and cannot retry/revise after final selection. This helper never writes
    predictions or authorizes partial refits. The fixed anchor is the fallback.
    """
    result = {"kind": "adaptive_validated_primary_selection", "accepted": False,
        "scope": _SCOPE, "independent_confirmation": False,
        "bootstrap_performed": False, "utility_delta_interval": None,
        "statistical_confidence_claimed": False, "confirmation_labels_used": False,
        "publication_authorized": False, "requires_final_lock_and_atomic_refit": True,
        "baseline_search_score": baseline_score if _finite(baseline_score) else None,
        "proposal_search_score": proposal_score if _finite(proposal_score) else None,
        "baseline_trial_ids": [], "proposal_trial_ids": [], "checked_recipes": [],
        "checked_ensemble_components": []}

    def refuse(reason):
        result["reason"] = reason
        return result

    if task_type not in {"classification", "regression"}:
        return refuse("unsupported_adaptive_selection_task")
    if not isinstance(records, list) or not isinstance(research_results, list):
        return refuse("decision_history_unavailable")
    if not _finite(baseline_score) or not _finite(proposal_score):
        return refuse("nonfinite_primary_pool_score")
    try:
        metric = normalize_metric(metric)
        supported = CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
        if metric not in supported:
            return refuse("selection_metric_unavailable")
        gain = (float(proposal_score) - float(baseline_score)) * (-1 if direction(metric) == "minimize" else 1)
    except (ValueError, TypeError):
        return refuse("selection_metric_unavailable")
    result["primary_utility_gain"] = gain
    if not math.isfinite(gain) or gain <= 1e-12:
        return refuse("no_strict_primary_pool_improvement")
    pools = []
    for ids in (baseline_trial_ids, proposal_trial_ids):
        if (not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= 5
                or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids)):
            return refuse("invalid_selected_trial_ids")
        pools.append(list(ids))
    result["baseline_trial_ids"], result["proposal_trial_ids"] = pools
    # This API has no composition/weight identity. Passing several individually
    # admitted IDs cannot prove their mixture. Joint predictors must arrive as
    # one measured atomic recipe with their own exact paired evidence.
    if len(pools[1]) != 1:
        return refuse("unmeasured_multi_recipe_composition")
    if not isinstance(anchor_trial_id, str) or pools[0] != [anchor_trial_id]:
        return refuse("baseline_is_not_fixed_anchor")
    indexed = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("trial_id"), str):
            return refuse("invalid_primary_history")
        if row["trial_id"] in indexed:
            return refuse("duplicate_primary_trial_identity")
        indexed[row["trial_id"]] = row
    for identity in pools[0] + pools[1]:
        if identity not in indexed:
            return refuse("selected_primary_trial_unavailable")
    research_ids = [r.get("trial_id") for r in research_results if isinstance(r, dict)]
    if any(not isinstance(i, str) or not i for i in research_ids) or len(set(research_ids)) != len(research_ids):
        return refuse("ambiguous_research_identity")
    splits = set()
    pending = list(dict.fromkeys(pools[0] + pools[1]))
    required, processed = [], set()
    try:
        state = build_decision_state(records, research_results, task_type=task_type,
            metric=metric, task_metadata=task_metadata or {}, anchor_trial_id=anchor_trial_id,
            admission_split_hashes=admission_split_hashes, validation_policy=validation_policy)
        while pending:
            identity = pending.pop(0)
            if identity in processed:
                continue
            processed.add(identity)
            row = indexed[identity]
            candidate = row.get("candidate")
            if (not isinstance(candidate, dict) or row.get("status") != "ok"
                    or row.get("worker_started") is not True or row.get("training_completed") is not True
                    or row.get("purpose", "primary_search") != "primary_search"
                    or not _finite(row.get("score")) or not isinstance(row.get("split_hash"), str)
                    or not row["split_hash"]):
                return refuse("selected_recipe_is_not_trained_primary")
            splits.add(row["split_hash"])
            lineage = recipe_lineage(row, records)
            if lineage["unresolved_ancestor_ids"] or "unknown" in lineage["origins"]:
                return refuse("unresolved_selected_ancestry")
            if candidate.get("family") == "llm_ensemble":
                from frankenml_ensemble_tools import ensemble_component_admission
                components = ensemble_component_admission(candidate, records, task_type, state,
                    primary_split_hash=row["split_hash"])
                result["checked_ensemble_components"].append({"trial_id": identity, **components})
                if not components["eligible"]:
                    return refuse("selected_ensemble_component_invalid")
                # Members are not independently published or selected here.
                # Only this frozen joint recipe enters quality/temporal checks.
            receipt = candidate_decision(candidate, state)
            if receipt["fatal_validity_failure"]:
                return refuse("selected_recipe_execution_invalid")
            if identity != anchor_trial_id:
                summary = {"trial_id": identity, "recipe_fingerprint": receipt["recipe_fingerprint"],
                    "state": receipt["state"], "requires_code_ablation": receipt["requires_code_ablation"],
                    "code_ablation_state": receipt["code_ablation_state"],
                    "eligible": receipt["eligible_for_final_comparison"],
                    "reason_codes": copy.deepcopy(receipt["reason_codes"]),
                    "negative_ancestor_refs": copy.deepcopy(receipt["negative_ancestor_refs"])}
                result["checked_recipes"].append(summary)
                if not receipt["eligible_for_final_comparison"]:
                    return refuse("selected_recipe_lacks_fixed_anchor_evidence")
                required.append((row, receipt, summary))
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return refuse("decision_or_member_identity_unavailable")
    if len(splits) != 1:
        return refuse("selected_primary_split_mismatch")
    result["primary_split_hash"] = next(iter(splits))
    if not required:
        return refuse("no_nonanchor_challenger")
    if split_info is not None and not isinstance(split_info, dict):
        return refuse("selection_split_metadata_unavailable")
    temporal = str((split_info or {}).get("kind", "")).startswith("temporal")
    result["temporal"] = temporal
    if temporal:
        details = split_info.get("details")
        column = details.get("column") if isinstance(details, dict) else None
        if not isinstance(column, str) or not column:
            return refuse("trusted_temporal_column_unavailable")
        trusted_secondary_plans = trusted_secondary_plans or {}
        if not isinstance(trusted_secondary_plans, dict):
            return refuse("trusted_earlier_windows_unavailable")
        for row, receipt, summary in required:
            verified = []
            verified_tools = set()
            for comparison in receipt.get("comparisons", []):
                if comparison.get("state") != "secondary_confirmed":
                    continue
                research_id = comparison.get("research_id")
                if research_id not in receipt["admission_research_ids"] + receipt["ablation_research_ids"]:
                    continue
                try:
                    bound = _plan_windows(trusted_secondary_plans.get(research_id))
                except (ValueError, TypeError, OverflowError, AttributeError):
                    bound = None
                if (bound is None or trusted_secondary_plans[research_id][1].get("time_column") != column):
                    continue
                actual = comparison.get("folds", [])
                if (comparison.get("primary_split_hash") != row["split_hash"]
                        or len(actual) != len(bound)
                        or {f.get("fold_id"): f.get("split_hash") for f in actual} != bound):
                    continue
                verified.append({"research_id": research_id, "actual_windows": len(bound),
                    "fold_hashes": bound, "source_sha256": comparison["source_sha256"]})
                verified_tools.add(comparison.get("tool"))
            summary["earlier_rolling_evidence"] = verified
            if ("validate_recipe_pair" not in verified_tools or
                    receipt["requires_code_ablation"] and "ablate_feature_code" not in verified_tools):
                return refuse("at_least_two_verified_earlier_rolling_windows_required")
    result.update(accepted=True, reason="positive_exact_development_evidence_and_primary_pool_improvement",
        decision_state_sha256=state["source_sha256"],
        limitation="Adaptive reuse of training and primary validation; independent generalization gain is not established")
    return result
