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
)
_MISSING = object()
_BOOL_FIELDS = {"effective_parent_diff.semantic_change", "anomaly.nondegenerate", "anomaly.labels_used",
                "anomaly.external_quality_observable", "anomaly.perturbation_probe.available",
                "anomaly.perturbation_probe.finite"}
_STRING_FIELDS = {"status", "failure.category", "parent_comparison.parent_id"}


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

    for record in records:
        trial_id = record.get("trial_id")
        if not isinstance(trial_id, str) or not trial_id:
            continue
        for name, path in _RECORD_FIELDS:
            add(trial_id + ":" + name, _get(record, path), name)
    comparisons = compact_payload.get("parent_comparisons", [])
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
