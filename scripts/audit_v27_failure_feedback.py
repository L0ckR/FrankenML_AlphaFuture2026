"""Read-only V27 extension for hash-bound atomic-ensemble failure feedback.

This deliberately preserves the sealed legacy auditor's identity, error-tail,
request payload, failure category and omission checks. Only the recipe projection
is V27-specific: atomic member recipes are retained, generated source becomes its
SHA256, and the outer parent ID is not part of measured_recipe. No agent imports,
filesystem, network, array, model or label access.
"""
from __future__ import annotations
import copy
import hashlib
import json
import re


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _atomic_measured_recipe(record):
    candidate = record.get("candidate") or {}
    if candidate.get("family") != "llm_ensemble":
        raise ValueError("Only V27 atomic-ensemble recipes are supported")
    spec = candidate.get("ensemble")
    if not isinstance(spec, dict) or not isinstance(spec.get("members"), list):
        raise ValueError("Malformed atomic recipe")
    # Reject non-JSON values/nonfinite numbers; never stringify source mistakes.
    json.dumps(spec, sort_keys=True, ensure_ascii=False, allow_nan=False)
    recipe = {"family": "llm_ensemble", "ensemble": copy.deepcopy(spec)}
    for member in recipe["ensemble"]["members"]:
        if not isinstance(member, dict) or not isinstance(member.get("recipe"), dict):
            raise ValueError("Malformed member recipe")
        base = member["recipe"]
        code = base.pop("feature_code", None)
        if isinstance(code, str) and code:
            base["feature_code_sha256"] = sha_text(code)
    return recipe


def _recipe_sha(recipe):
    return sha_text(json.dumps(recipe, sort_keys=True, ensure_ascii=False, allow_nan=False))


def verified_atomic_failure_feedback(record, request, events):
    """Prove exact V27 atomic-ensemble failure feedback; no quality claim."""
    fail = lambda why: {"passed": False, "reason": why}
    try:
        call, request_sha = request.get("call"), request.get("request_sha256")
        if (type(call) is not int or call < 1 or not isinstance(request_sha, str)
                or re.fullmatch(r"[0-9a-f]{64}", request_sha) is None):
            return fail("invalid_request_identity")
        same_calls = [e for e in events if e.get("event") == "request" and e.get("call") == call]
        if len(same_calls) != 1 or same_calls[0] != request:
            return fail("ambiguous_request_identity")
        contexts = [e for e in events if e.get("event") == "request_context" and e.get("call") == call]
        if len(contexts) != 1:
            return fail("missing_or_ambiguous_delivered_context")
        context = contexts[0]; payload = context.get("payload")
        if not isinstance(payload, dict) or context.get("purpose") != request.get("purpose"):
            return fail("context_identity_mismatch")
        actual_sha = sha_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        if context.get("payload_sha256") != actual_sha or request.get("payload_sha256") != actual_sha:
            return fail("delivered_payload_hash_mismatch")
        failure = payload.get("latest_execution_failure")
        if not isinstance(failure, dict):
            return fail("missing_latest_failure")
        identity = record.get("trial_id")
        if (not isinstance(identity, str) or not identity or failure.get("trial_id") != identity
                or record.get("status") in (None, "ok", "pending", "running")
                or failure.get("status") != record.get("status")):
            return fail("failure_record_identity_mismatch")
        raw, delivered = record.get("error"), failure.get("error")
        if not isinstance(raw, str) or not raw or not isinstance(delivered, str) or not delivered:
            return fail("missing_failure_text")
        if failure.get("error_sha256") != sha_text(raw):
            return fail("wrong_original_error_hash")
        if delivered not in {raw[-480:], raw[-240:], raw[-160:]}:
            return fail("not_a_supported_exact_error_tail")
        rows = [e for e in request.get("evidence_summary", {}).get("trial_evidence", [])
                if e.get("trial_id") == identity]
        if (len(rows) != 1 or rows[0].get("status") != record.get("status")
                or rows[0].get("error_sha256") != sha_text(delivered)):
            return fail("delivered_summary_error_mismatch")
        source_failure = record.get("failure") or {}
        if (not isinstance(source_failure, dict)
                or failure.get("quality_measured") is not False
                or source_failure.get("quality_measured") is not False
                or failure.get("failure", {}).get("quality_measured") is not False
                or failure.get("failure", {}).get("category") != source_failure.get("category")
                or failure.get("family") != (record.get("candidate") or {}).get("family")):
            return fail("failure_contract_mismatch")
        errors = re.findall(r"(?:^|\n)([\w.]+(?:Error|Exception)):\s*([^\n]*)", raw[-4096:])
        expected_exception = errors[-1][0] if errors else str(source_failure.get("exception_type", "unknown"))
        if failure.get("exception_type") != expected_exception[-160:]:
            return fail("inner_exception_mismatch")
        requested, effective = _atomic_measured_recipe(record), _atomic_measured_recipe(record)
        requested_sha, effective_sha = _recipe_sha(requested), _recipe_sha(effective)
        if (failure.get("requested_recipe_sha256") != requested_sha
                or failure.get("effective_recipe_sha256") != effective_sha):
            return fail("source_recipe_hash_mismatch")
        if failure.get("recipe_complete") is True:
            if failure.get("candidate") != requested:
                return fail("delivered_recipe_changed")
        else:
            missing = failure.get("recipe_missing") or {}
            if (failure.get("recipe_complete") is not False or failure.get("candidate") is not None
                    or missing.get("trial_id") != identity or missing.get("sha256") != requested_sha
                    or not isinstance(missing.get("reason"), str) or not missing["reason"]):
                return fail("unverifiable_recipe_omission")
        return {"passed": True, "call": call, "trial_id": identity,
                "request_sha256": request_sha, "payload_sha256": actual_sha,
                "original_error_sha256": sha_text(raw), "delivered_error_sha256": sha_text(delivered),
                "delivered_error_characters": len(delivered), "original_error_characters": len(raw),
                "requested_recipe_sha256": requested_sha, "effective_recipe_sha256": effective_sha,
                "scope": "Exact hash-bound delivered error tail, original source and recipe identity; no quality claim"}
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return fail("malformed_failure_provenance")



def verify_failure_feedback(trials, events):
    """Return only exact legacy error_mismatch entries proven safe to remove.

    Empty means no proof, not success. Callers retain the original legacy audit
    and remove only exact {call, trial_id, reason} matches returned here. Other
    failures, successful outcomes and member training/OOF integrity stay outside
    this narrow compatibility rule.
    """
    if not isinstance(trials, list) or not isinstance(events, list):
        return []
    counts = {}
    indexed = {}
    for row in trials:
        if isinstance(row, dict) and isinstance(row.get("trial_id"), str):
            key = row["trial_id"]
            counts[key] = counts.get(key, 0) + 1
            indexed[key] = row
    removable = []
    for request in events:
        if not isinstance(request, dict) or request.get("event") != "request":
            continue
        summary = request.get("evidence_summary")
        if not isinstance(summary, dict) or not isinstance(summary.get("trial_evidence"), list):
            continue
        for evidence in summary["trial_evidence"]:
            if not isinstance(evidence, dict):
                continue
            trial_id = evidence.get("trial_id")
            if not isinstance(trial_id, str) or counts.get(trial_id) != 1:
                continue
            record = indexed[trial_id]
            candidate = record.get("candidate")
            if (not isinstance(candidate, dict) or candidate.get("family") != "llm_ensemble"
                    or record.get("status") in (None, "ok", "pending", "running")):
                continue
            comparable = [key for key in ("status", "score", "utility") if key in evidence]
            if not comparable or any(evidence[key] != record.get(key) for key in comparable):
                continue
            raw = record.get("error")
            if not isinstance(raw, str) or not raw:
                continue
            # The old auditor already accepts these cases without this extension.
            if evidence.get("error_sha256") in {sha_text(raw), sha_text(raw[-1200:]), sha_text(raw[-2500:])}:
                continue
            proof = verified_atomic_failure_feedback(record, request, events)
            if proof.get("passed") is True:
                removable.append({"call": request["call"], "trial_id": trial_id,
                                  "reason": "error_mismatch"})
    return removable
