"""Machine-checkable citations to evidence actually visible to the planner.

This verifies reported scalar observations, not the truth of a free-form
hypothesis, causal reasoning, or future model quality. In particular anomaly
stability is a robustness observation and never an estimate of ROC AUC.
"""
from __future__ import annotations

import math
from numbers import Real


_RECORD_FIELDS = (
    ("status", ("status",)),
    ("score", ("score",)),
    ("utility", ("utility",)),
    ("failure.category", ("failure", "category")),
    ("effective_parent_diff.semantic_change", ("effective_parent_diff", "semantic_change")),
    ("anomaly.nondegenerate", ("diagnostics", "anomaly", "nondegenerate")),
    ("anomaly.labels_used", ("diagnostics", "anomaly", "labels_used")),
    ("anomaly.external_quality_observable", ("diagnostics", "anomaly", "external_quality_observable")),
    ("anomaly.baseline_rank_correlation", ("diagnostics", "anomaly", "baseline_rank_correlation")),
    ("anomaly.perturbation_probe.available", ("diagnostics", "anomaly", "perturbation_probe", "available")),
    ("anomaly.perturbation_probe.finite", ("diagnostics", "anomaly", "perturbation_probe", "finite")),
    ("anomaly.perturbation_probe.rank_correlation", ("diagnostics", "anomaly", "perturbation_probe", "rank_correlation")),
    ("paired_queries.mean_delta", ("diagnostics", "paired_queries", "mean_delta")),
    ("paired_queries.standard_error", ("diagnostics", "paired_queries", "standard_error")),
    ("paired_queries.informative_queries", ("diagnostics", "paired_queries", "informative_queries")),
    ("paired_queries.improved_queries", ("diagnostics", "paired_queries", "improved_queries")),
    ("paired_queries.worsened_queries", ("diagnostics", "paired_queries", "worsened_queries")),
    ("query_error_summary.mean_ndcg", ("diagnostics", "query_error_summary", "mean_ndcg")),
    ("query_error_summary.queries", ("diagnostics", "query_error_summary", "queries")),
    ("validation_audit.mean_utility_gain", ("diagnostics", "validation_audit", "mean_utility_gain")),
    ("validation_audit.min_utility_gain", ("diagnostics", "validation_audit", "min_utility_gain")),
    ("validation_audit.paired_folds", ("diagnostics", "validation_audit", "paired_folds")),
    ("validation_audit.std_utility_gain", ("diagnostics", "validation_audit", "std_utility_gain")),
    ("validation_audit.stability", ("diagnostics", "validation_audit", "stability")),
    ("training_cleaning.input_rows", ("training_cleaning", "input_rows")),
    ("training_cleaning.kept_rows", ("training_cleaning", "kept_rows")),
    ("training_cleaning.removed_rows", ("training_cleaning", "removed_rows")),
    ("training_cleaning.affected_rows", ("training_cleaning", "affected_rows")),
    ("training_cleaning.actual_detector_fits", ("training_cleaning", "actual_detector_fits")),
)
_MISSING = object()
_BOOL_FIELDS = {"effective_parent_diff.semantic_change", "anomaly.nondegenerate", "anomaly.labels_used",
                "anomaly.external_quality_observable", "anomaly.perturbation_probe.available",
                "anomaly.perturbation_probe.finite"}
_STRING_FIELDS = {"status", "failure.category", "parent_comparison.parent_id", "acceptance.evaluation", "inspection.feature", "inspection.loss_name", "inspection.slice"}
_STRING_FIELDS.add("validation_audit.stability")
_BOOL_FIELDS.add("acceptance.machine_evaluated")
_BOOL_FIELDS.update({"screening.full_promotion_required", "screening.publication_authorized",
                     "screening.uncertain"})
_STRING_FIELDS.update({"screening.decision", "screening.reason"})
_BOOL_FIELDS.add("temporal_history.training_support.fallback_applied")
_STRING_FIELDS.update({"temporal_history.training_support.requested_baseline",
                       "temporal_history.training_support.effective_baseline",
                       "temporal_history.training_support.reason",
                       "temporal_history.training_support.requested_residual_loss",
                       "temporal_history.training_support.effective_loss",
                       "temporal_history.training_support.training_target_scale",
                       "temporal_history.training_support.fair_c_source"})


def _scalar(value):
    """JSON-compatible finite observations with Boolean/numeric types distinct."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        try:
            if not math.isfinite(value):
                return _MISSING
            return int(value) if isinstance(value, int) else float(value)
        except (OverflowError, ValueError):
            return _MISSING
    if isinstance(value, str):
        return value
    return _MISSING


def _same_type_value(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, Real) or isinstance(right, Real):
        return isinstance(left, Real) and isinstance(right, Real) and left == right
    return type(left) is type(right) and left == right


def _get(value, path):
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def make_observed_facts(compact_payload: dict) -> list[dict]:
    """Enumerate allowlisted scalars from the final, already-trimmed payload.

    Caller must invoke this *after* context trimming. Raw history, profiles,
    candidate hypotheses and supplied ``observed_facts`` are never scanned.
    Conflicting copies of one fact are omitted rather than silently preferring
    whichever record happened to be visited last. None/nonfinite values are not
    observed numerical results and therefore cannot be cited.
    """
    if not isinstance(compact_payload, dict):
        return []
    records = []
    for key in ("evidence", "recent_experiments", "parents", "research_results"):
        values = compact_payload.get(key)
        if isinstance(values, list):
            records.extend(item for item in values if isinstance(item, dict))
    if isinstance(compact_payload.get("measured_parent"), dict):
        records.append(compact_payload["measured_parent"])
    if isinstance(compact_payload.get("latest_execution_failure"), dict):
        records.append(compact_payload["latest_execution_failure"])
    facts, conflicts = {}, set()
    secondary_owners, ambiguous_secondary_owners = {}, set()
    for record in records:
        if not record.get("temporal_history_folds"):
            continue
        owner, digest = record.get("trial_id"), record.get("source_result_sha256")
        if owner in secondary_owners and secondary_owners[owner] != digest:
            ambiguous_secondary_owners.add(owner)
        secondary_owners[owner] = digest

    def add(fact_id, value, name):
        normalized = _scalar(value)
        if normalized is _MISSING or fact_id in conflicts:
            return
        valid_type = (isinstance(normalized, bool) if name in _BOOL_FIELDS else
                      isinstance(normalized, str) if name in _STRING_FIELDS else
                      isinstance(normalized, Real) and not isinstance(normalized, bool))
        if not valid_type:
            return
        if fact_id in facts and not _same_type_value(facts[fact_id], normalized):
            conflicts.add(fact_id)
            facts.pop(fact_id)
        else:
            facts[fact_id] = normalized

    def add_history(fit_id, history, namespace="temporal_history"):
        # Only the visible diagnostic projection is evidence. Never recover
        # omitted keys/folds from raw model metadata or hidden evaluation rows.
        if (not isinstance(fit_id, str) or not fit_id or not isinstance(history, dict)
                or history.get("status") != "ok" or not isinstance(history.get("keys"), list)):
            return
        support = history.get("training_support")
        if isinstance(support, dict):
            for field in ("training_rows", "training_periods", "warm_training_rows",
                          "cold_training_rows", "warm_training_fraction",
                          "nonzero_training_baseline_rows", "requested_baseline",
                          "effective_baseline", "fallback_applied", "reason",
                          "requested_residual_loss", "effective_loss",
                          "training_target_scale", "fair_c_source"):
                name = "training_support." + field
                add(fit_id + ":" + namespace + "." + name, support.get(field), "temporal_history." + name)
        for key in history["keys"][:3]:
            if not isinstance(key, dict):
                continue
            index = key.get("key_index")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < 3:
                continue
            # key_index is the fitted encoder identity, not the position left
            # after context compaction. The same fit may appear through an
            # inspect result and a paired result; add() detects contradictions.
            prefix = fit_id + ":" + namespace + ".key." + str(index) + "."
            for field in ("cold_rows", "warm_rows"):
                add(prefix + field, key.get(field), "temporal_history." + field)
            depth = key.get("period_depth_rows")
            if isinstance(depth, dict):
                for bucket in ("0", "1", "2", "3_plus"):
                    name = "period_depth_rows." + bucket
                    add(prefix + name, depth.get(bucket), "temporal_history." + name)
            errors = key.get("errors")
            if isinstance(errors, dict):
                for group in ("cold", "warm"):
                    measured = errors.get(group)
                    if not isinstance(measured, dict):
                        continue
                    for field in ("rows", "rmse", "mae", "bias", "squared_error_fraction"):
                        name = group + "." + field
                        add(prefix + name, measured.get(field), "temporal_history." + name)

    # inspect_trial exposes one measured experiment under an explicit tool
    # result container. Its ID belongs to the nested experiment, not the tool
    # invocation. Do not recursively scan arbitrary objects, claims or recipes.
    research_results = compact_payload.get("research_results", [])
    for result in research_results if isinstance(research_results, list) else []:
        if not isinstance(result, dict) or result.get("tool") != "inspect_trial":
            continue
        inspected = result.get("experiment")
        if not isinstance(inspected, dict):
            continue
        inspected_id = inspected.get("trial_id")
        if not isinstance(inspected_id, str) or not inspected_id:
            continue
        for name in ("score", "utility"):
            add(inspected_id + ":" + name, inspected.get(name), name)

    for record in records:
        trial_id = record.get("trial_id")
        if not isinstance(trial_id, str) or not trial_id:
            continue
        for name, path in _RECORD_FIELDS:
            add(trial_id + ":" + name, _get(record, path), name)
        add_history(trial_id, record.get("temporal_history_diagnostics"))
        inspected = record.get("experiment")
        if isinstance(inspected, dict):
            add_history(inspected.get("trial_id"), inspected.get("temporal_history_diagnostics"))
        history_folds = record.get("temporal_history_folds")
        if isinstance(history_folds, list) and trial_id not in ambiguous_secondary_owners:
            from frankenml_evidence_memory import visible_secondary_history_binding
            for fold in history_folds[:8]:
                if visible_secondary_history_binding(record, fold):
                    namespace = "secondary." + fold["side"] + "." + fold["fold_id"] + ".temporal_history"
                    add_history(trial_id, fold.get("history"), namespace)
        training = record.get("ensemble_training")
        if isinstance(training, dict):
            for name in ("member_count", "actual_base_fits", "actual_oof_base_fits", "actual_full_base_fits",
                         "actual_meta_fits", "oof_fold_count", "oof_coverage_fraction", "oof_rows", "meta_training_rows",
                         "actual_weight_optimizations", "weight_training_rows", "oof_fit_score"):
                add(trial_id + ":ensemble_training." + name, training.get(name), "ensemble_training." + name)
        ensemble = record.get("ensemble_inspection")
        if isinstance(ensemble, dict):
            for name in ("blend_score", "best_member_score", "utility_delta_vs_best", "validation_rows"):
                add(trial_id + ":ensemble_inspection." + name, ensemble.get(name), "ensemble_inspection." + name)
            for index, row in enumerate(ensemble.get("individual_scores", [])[:5]):
                if isinstance(row, dict):
                    add(trial_id + ":ensemble_inspection.member." + str(index) + ".score",
                        row.get("score"), "ensemble_inspection.score")
            for index, row in enumerate(ensemble.get("pairwise_correlations", [])[:10]):
                if isinstance(row, dict):
                    add(trial_id + ":ensemble_inspection.pair." + str(index) + ".correlation",
                        row.get("correlation"), "ensemble_inspection.correlation")
        screen = record.get("screening")
        if isinstance(screen, dict):
            for field in ("decision", "reason", "full_promotion_required", "publication_authorized",
                          "physical_fit_attempts", "elapsed_seconds"):
                add(trial_id+":screening."+field, screen.get(field), "screening."+field)
            for index, row in enumerate(screen.get("rungs", [])[:2]):
                if isinstance(row, dict):
                    for field in ("train_rows", "baseline_score", "candidate_score", "utility_gain",
                                  "lower_gain", "upper_gain", "uncertain"):
                        add(trial_id+":screening.rung."+str(index)+"."+field,
                            row.get(field), "screening."+field)
    # These projections are produced only from completed measured records.
    # They remain visible when a full recipe falls outside recent evidence.
    # Enumerate only their explicit scalar fields, never recover hidden history
    # or scan hypotheses, recipe controls, claimed facts or rejection feedback.
    for container, field in (("experiment_ledger", "best_by_family"),
                             ("search_state", "frontier")):
        projection = compact_payload.get(container, {})
        rows = projection.get(field, []) if isinstance(projection, dict) else []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            trial_id = row.get("trial_id")
            if not isinstance(trial_id, str) or not trial_id:
                continue
            for name in ("score", "utility"):
                add(trial_id + ":" + name, row.get(name), name)
    comparisons = compact_payload.get("parent_comparisons", [])
    memory = compact_payload.get("research_memory", {})
    if isinstance(memory, dict):
        recent = memory.get("latest_llm_parent_comparison")
        if isinstance(recent, dict) and recent.get("comparison_available") is True:
            child_id, parent_id = recent.get("trial_id"), recent.get("parent_id")
            if isinstance(child_id, str) and child_id and isinstance(parent_id, str) and parent_id:
                add(child_id + ":parent_comparison.parent_id", parent_id, "parent_comparison.parent_id")
                add(child_id + ":parent_comparison.utility_delta", recent.get("utility_delta"), "parent_comparison.utility_delta")
                for field in ("score", "utility"):
                    add(child_id + ":" + field, recent.get(field), field)
                    add(parent_id + ":" + field, recent.get("parent_" + field), field)
        adverse = memory.get("negative_secondary_comparisons", [])
        for row in adverse if isinstance(adverse, list) else []:
            if not isinstance(row, dict) or not isinstance(row.get("trial_id"), str) or not row["trial_id"]:
                continue
            for field in ("mean_utility_gain", "min_utility_gain", "paired_folds", "stability"):
                name = "validation_audit." + field
                add(row["trial_id"] + ":" + name, row.get(field), name)
            acceptance = row.get("acceptance")
            if isinstance(acceptance, dict):
                for field in ("evaluation", "machine_evaluated"):
                    name = "acceptance." + field
                    add(row["trial_id"] + ":" + name, acceptance.get(field), name)
    for record in records:
        result_id, inspection = record.get("trial_id"), record.get("inspection")
        if not isinstance(result_id, str) or not result_id or not isinstance(inspection, dict):
            continue
        if inspection.get("kind") == "error_inspection" and inspection.get("available") is True:
            for field in ("baseline_loss", "rows", "minimum_support", "columns_inspected", "loss_name"):
                add(result_id + ":inspection." + field, inspection.get(field), "inspection." + field)
            for index, row in enumerate(inspection.get("slices", [])):
                if not isinstance(row, dict):
                    continue
                for field in ("feature", "slice", "count", "fraction", "mean_loss", "loss_ratio", "mean_residual"):
                    add(result_id + ":inspection.slice." + str(index) + "." + field, row.get(field), "inspection." + field)
        features = inspection.get("features", [])
        for index, feature in enumerate(features if isinstance(features, list) else []):
            if not isinstance(feature, dict):
                continue
            prefix = result_id + ":inspection." + str(index)
            add(prefix + ".feature", feature.get("feature"), "inspection.feature")
            numeric = feature.get("characters", {}) if feature.get("kind") == "text" else feature
            if feature.get("kind") == "text":
                prefix += ".characters"
            for split, summary in numeric.get("splits", {}).items():
                if split not in {"train", "validation", "test"} or not isinstance(summary, dict):
                    continue
                for field in ("rows", "finite", "missing", "nonfinite_nonmissing", "unique_in_sample"):
                    add(prefix + "." + split + "." + field, summary.get(field), "inspection." + field)
                levels, quantiles = numeric.get("quantile_levels", []), summary.get("quantiles")
                if isinstance(levels, list) and isinstance(quantiles, list) and len(levels) == len(quantiles) and .5 in levels:
                    add(prefix + "." + split + ".median", quantiles[levels.index(.5)], "inspection.median")
            for split, shift in numeric.get("shift", {}).items():
                if split not in {"validation", "test"} or not isinstance(shift, dict) or shift.get("available") is not True:
                    continue
                for field in ("ks_statistic", "histogram_total_variation", "outside_sampled_train_range_fraction",
                              "unseen_in_sampled_train_fraction", "top_levels_total_variation"):
                    add(prefix + "." + split + "." + field, shift.get(field), "inspection." + field)
    if isinstance(comparisons, list):
        for row in comparisons:
            if not isinstance(row, dict):
                continue
            child_id, parent_id = row.get("child_id"), row.get("parent_id")
            if not isinstance(child_id, str) or not child_id or not isinstance(parent_id, str) or not parent_id:
                continue
            # This comparison is itself visible evidence even when the compact
            # payload has removed a full parent/child recipe. Do not reconstruct
            # missing comparisons from unseen historical records.
            add(child_id + ":parent_comparison.parent_id", parent_id, "parent_comparison.parent_id")
            add(child_id + ":parent_comparison.utility_delta", row.get("utility_delta"), "parent_comparison.utility_delta")
            for name in ("score", "utility"):
                add(parent_id + ":" + name, row.get("parent_" + name), name)
                add(child_id + ":" + name, row.get("child_" + name), name)
    return [{"fact_id": name, "value": facts[name]} for name in sorted(facts)]


def validate_evidence_claims(candidate: dict, facts: list[dict], require: bool = True) -> dict:
    """Audit structured citations; the candidate's free-form prose is unverified.

    Numeric citations permit only 1e-6 absolute rounding error, without relative
    tolerance. Strings and Booleans must match their types and values exactly.
    Unknown facts, numeric strings, NaN/Infinity, Boolean-as-number and malformed
    claims are rejected. An empty observation catalog requires no citation.
    """
    checks, errors, known = [], [], {}
    if not isinstance(facts, list):
        errors.append({"reason": "invalid_fact_catalog"})
        facts = []
    for row in facts:
        if (not isinstance(row, dict) or not isinstance(row.get("fact_id"), str)
                or not row["fact_id"] or "value" not in row):
            errors.append({"reason": "invalid_fact_catalog"})
            continue
        fact_id, value = row["fact_id"], _scalar(row["value"])
        if value is _MISSING or (fact_id in known and not _same_type_value(known[fact_id], value)):
            errors.append({"reason": "invalid_fact_catalog", "fact_id": fact_id})
            continue
        known[fact_id] = value
    if not isinstance(candidate, dict):
        errors.append({"reason": "invalid_candidate"})
        claims = []
    else:
        claims = candidate.get("evidence_claims", [])
    if not isinstance(claims, list):
        errors.append({"reason": "evidence_claims_must_be_list"})
        claims = []
    if require and known and not claims:
        errors.append({"reason": "missing_evidence_claims"})
    seen_claims = set()
    for index, claim in enumerate(claims):
        check = {"claim_index": index, "passed": False}
        if (not isinstance(claim, dict) or not isinstance(claim.get("fact_id"), str)
                or not claim.get("fact_id") or "value" not in claim):
            reason = "malformed_claim"
        else:
            fact_id = claim["fact_id"]
            check["fact_id"] = fact_id
            value = _scalar(claim["value"])
            if fact_id not in known:
                reason = "unknown_fact"
            elif fact_id in seen_claims:
                reason = "duplicate_claim"
            elif value is _MISSING:
                reason = "nonfinite_or_nonscalar_claim"
            else:
                expected = known[fact_id]
                check["observed_value"] = expected
                check["claimed_value"] = value
                if isinstance(expected, bool) or isinstance(value, bool):
                    reason = None if _same_type_value(expected, value) else "value_or_type_mismatch"
                elif isinstance(expected, Real) and isinstance(value, Real):
                    reason = None if math.isclose(expected, value, rel_tol=0., abs_tol=1e-6) else "numeric_mismatch"
                else:
                    reason = None if _same_type_value(expected, value) else "value_or_type_mismatch"
            seen_claims.add(fact_id)
        check["passed"] = reason is None
        if reason is not None:
            check["reason"] = reason
            errors.append({"claim_index": index, "reason": reason,
                           **({"fact_id": check["fact_id"]} if "fact_id" in check else {})})
        checks.append(check)
    passed = not errors
    return {"status": "rejected" if errors else "passed" if claims else "not_required",
            "passed": passed, "checks": checks, "errors": errors,
            "claims_checked": len(checks), "facts_available": len(known),
            "claim_requirement_active": bool(require and known),
            "scope": "Structured observed-fact citations only; free-form reasoning and causal claims are not verified."}
