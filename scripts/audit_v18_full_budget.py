#!/usr/bin/env python3
"""Audit saved agent behavior without models, API calls, predictions or outer labels.

Usage: python scripts/audit_v18_full_budget.py --root experiments/v18_full_budget_20261021 \
           --output-dir /tmp/v18_behavior_audit
Or --run-dir PATH for one executor run or raw frankenml_runs/<run_id> directory.
Only named JSON/JSONL evidence artifacts and public comparison schedules are
opened. No production modules, runner, input manifests, evaluator files, CSVs
or NPZ files are imported/read. Output
contains counts, IDs, hashes and measured inner gains, never raw LLM responses.
Missing/unused instrumentation is not a passing live demonstration. Numeric
citation acceptance is not verification of free-form reasoning or outer quality.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


RECIPE_KEYS = {"family", "params", "features", "target_transform", "class_weight_power",
               "max_class_weight", "feature_code_sha256", "feature_request"}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), default=str).encode()).hexdigest()


def recipe_digest(value):
    """The logged recipe hash uses spaced JSON, unlike this audit's digest."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    default=str).encode()).hexdigest()


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def scalar_equal(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def objects(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def mapping(value):
    return value if isinstance(value, dict) else {}


def observed(count, violations=0):
    return "not_observed" if not count else "observed_violation" if violations else "observed_pass"


class Evidence:
    def __init__(self):
        self.files, self.errors = [], []

    def read(self, path, default=None):
        path = Path(path)
        if not path.is_file():
            return copy.deepcopy(default)
        try:
            raw = path.read_bytes()
            self.files.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
            if path.suffix == ".jsonl":
                values = []
                for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
                    if line.strip():
                        try:
                            values.append(json.loads(line))
                        except (ValueError, UnicodeError):
                            self.errors.append({"path": str(path), "line": number, "reason": "invalid_jsonl_record"})
                return values
            return json.loads(raw)
        except (OSError, ValueError, UnicodeError) as exc:
            self.errors.append({"path": str(path), "reason": type(exc).__name__})
            return copy.deepcopy(default)

    def first(self, paths, default=None):
        for path in paths:
            if path.is_file():
                return self.read(path, default)
        return copy.deepcopy(default)


def resolve_work(run, evidence):
    """Only consider contained task run directories; do not follow report paths."""
    directories = sorted((run / "task" / "frankenml_runs").glob("*"))
    directories = [p for p in directories if p.is_dir() and p.resolve().is_relative_to(run.resolve())]
    if len(directories) == 1:
        return directories[0]
    if directories:
        runtime = mapping(evidence.read(run / "task" / "frankenml_runtime.json", {}))
        matching = [p for p in directories if p.name == runtime.get("run_id")]
        if len(matching) == 1:
            return matching[0]
        evidence.errors.append({"path": str(run), "reason": "ambiguous_raw_run_directories"})
    return run


def measured_recipe(record):
    """Independent reconstruction of the documented v18 context representation."""
    requested = record.get("candidate") or {}
    effective = record.get("effective_config")
    source = effective if isinstance(effective, dict) and effective.get("family") else requested
    recipe = {k: copy.deepcopy(v) for k, v in source.items() if k in RECIPE_KEYS}
    code = requested.get("feature_code")
    if isinstance(code, str) and code:
        recipe["feature_code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        recipe.pop("feature_request", None)
    elif requested.get("feature_code_sha256"):
        recipe["feature_code_sha256"] = requested["feature_code_sha256"]
    elif requested.get("feature_request"):
        recipe["feature_request"] = requested["feature_request"]
    if requested.get("parent_id"):
        recipe["parent_id"] = requested["parent_id"]
    return recipe


def ancestry(identifier, indexed):
    origins, missing, visited, active = set(), set(), set(), set()

    def visit(key):
        if key in active or key not in indexed:
            missing.add(str(key)); return
        if key in visited:
            return
        active.add(key)
        record = indexed[key]
        candidate = record.get("candidate") or {}
        origins.add(record.get("origin", candidate.get("origin", "unknown")))
        for parent in [candidate.get("parent_id"), *candidate.get("reference_ids", [])]:
            if isinstance(parent, str) and parent:
                visit(parent)
        active.remove(key); visited.add(key)

    visit(identifier)
    return {"contains_llm": "llm" in origins, "pure_builtin": origins == {"builtin"} and not missing,
            "unresolved": sorted(missing), "ancestor_ids": sorted(visited)}


def visible_records(payload):
    rows = []
    for key in ("evidence", "recent_experiments", "parents"):
        rows.extend(objects(payload.get(key)))
    if isinstance(payload.get("measured_parent"), dict):
        rows.append(payload["measured_parent"])
    for tool in objects(payload.get("research_results")):
        for key in ("experiment", "parent"):
            if isinstance(tool.get(key), dict):
                rows.append(tool[key])
    return rows


def delivered_ids(payload):
    """IDs in delivered schema fields, without inferring IDs from prose/history."""
    trials, research = set(), set()

    def add(target, value):
        if isinstance(value, str) and value:
            target.add(value)

    for row in visible_records(payload):
        add(trials, row.get("trial_id"))
    failure = mapping(payload.get("latest_execution_failure"))
    add(trials, failure.get("trial_id"))
    add(trials, failure.get("successful_parent_id"))
    for row in objects(payload.get("parent_comparisons")):
        for key in ("parent_id", "child_id"):
            add(trials, row.get(key))
    ledger = mapping(payload.get("experiment_ledger"))
    for key in ("best_by_family", "adverse_parent_comparisons", "failed_trials"):
        for row in objects(ledger.get(key)):
            add(trials, row.get("trial_id"))
            if key == "adverse_parent_comparisons":
                add(trials, row.get("parent_id"))
    for row in objects(payload.get("research_results")):
        add(research, row.get("trial_id"))
        for key in ("retrieved_trial_id", "baseline_trial_id"):
            add(trials, row.get(key))
        for key in ("trial_id", "baseline_trial_id"):
            add(trials, mapping(row.get("action")).get(key))
    return trials, research


def normalization_changes(requested, effective):
    """Reconstruct the documented bounded comparison from saved raw recipes.

    Type equality is deliberate: Python's 1 == 1.0 is insufficient for a
    count-or-fraction estimator setting. Added defaults are outside this scope.
    """
    changes, visited, truncated = [], 0, False

    def scalar(value):
        if value is None or isinstance(value, (bool, int, float)):
            return value if not isinstance(value, float) or math.isfinite(value) else str(value)
        return value[:120] if isinstance(value, str) else {"sha256": recipe_digest(value)}

    def visit(left, right, path, depth=0):
        nonlocal visited, truncated
        visited += 1
        if visited > 2048 or depth > 12:
            truncated = True
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() & right.keys(), key=lambda k: (k != "params", str(k))):
                visit(left[key], right[key], f"{path}.{key}" if path else str(key), depth + 1)
                if visited > 2048:
                    break
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right)):
                visit(a, b, f"{path}[{index}]", depth + 1)
                if visited > 2048:
                    break
        elif type(left) is not type(right) or left != right:
            changes.append({"path": path[:180], "requested": scalar(left), "effective": scalar(right),
                            "requested_type": type(left).__name__, "effective_type": type(right).__name__})

    visit(requested, effective, "")
    changes.sort(key=lambda row: (row["requested_type"] == row["effective_type"], row["path"]))
    return {"scope": "common_requested_effective_paths; added defaults excluded",
            "changes": changes[:4], "changes_found": len(changes), "scan_truncated": truncated}


def failed_execution(row):
    return (row.get("status") not in (None, "ok", "pending", "running")
            and bool(row.get("error") or row.get("failure")))


def audit_failures(contexts, indexed):
    """Verify the rev3 failure block. Its absence in rev2 is not a false pass."""
    observations, visibility = [], []
    history = list(indexed.values())
    instrumented = any(isinstance(mapping(e.get("payload")).get("latest_execution_failure"), dict)
                       for e in contexts)
    for event in contexts:
        payload = mapping(event.get("payload"))
        block = payload.get("latest_execution_failure")
        count = mapping(payload.get("experiment_ledger")).get("total_trials")
        prefix = history[:count] if type(count) is int and 0 <= count <= len(history) else None
        latest = next((r for r in reversed(prefix or []) if failed_execution(r)), None)
        if latest is not None:
            present = isinstance(block, dict) and block.get("trial_id") == latest.get("trial_id")
            visibility.append({"call": event.get("call"), "expected_trial_id": latest.get("trial_id"),
                "matches_latest": present, "history_length": count,
                "basis": "declared ledger history length matched against ordered saved primary trials"})
        if not isinstance(block, dict):
            continue
        identifier = block.get("trial_id")
        source = indexed.get(identifier) if isinstance(identifier, str) else None
        checks = {"source_is_failed_execution": bool(source and failed_execution(source))}
        detail = {"call": event.get("call"), "trial_id": identifier, "checks": checks,
                  "chronology_available": prefix is not None,
                  "latest_in_declared_history": (latest is not None and latest.get("trial_id") == identifier)
                                                  if prefix is not None else None}
        if source:
            requested = measured_recipe({"candidate": source.get("candidate")})
            effective = measured_recipe(source)
            failure = source.get("failure") or {}
            failure = failure if isinstance(failure, dict) else {"category": str(failure)}
            error = str(source.get("error") or failure.get("message") or failure.get("category", ""))
            exceptions = re.findall(r"(?:^|\n)([\w.]+(?:Error|Exception)):\s*([^\n]*)", error[-4096:])
            exception = exceptions[-1][0] if exceptions else str(failure.get("exception_type", "unknown"))
            missing = mapping(block.get("recipe_missing"))
            exact = block.get("recipe_complete") is True and digest(block.get("candidate")) == digest(requested)
            omitted = (block.get("candidate") is None and block.get("recipe_complete") is False
                       and missing.get("sha256") == recipe_digest(requested)
                       and missing.get("trial_id") == identifier and bool(missing.get("reason"))
                       and "use_exact_parent_override" not in missing)
            checks.update({
                "requested_recipe_hash": block.get("requested_recipe_sha256") == recipe_digest(requested),
                "effective_recipe_hash": block.get("effective_recipe_sha256") == recipe_digest(effective),
                "requested_recipe_exact_or_missing": (exact or omitted) and block.get("recipe_basis") == "requested_candidate",
                "error_hash": block.get("error_sha256") == hashlib.sha256(error.encode()).hexdigest(),
                "error_tail": isinstance(block.get("error"), str) and bool(block["error"]) and error.endswith(block["error"]),
                "exception_type": block.get("exception_type") == exception[-160:],
                "status": block.get("status") == str(source.get("status", "failed"))[:40],
                "failure_category": mapping(block.get("failure")).get("category") == str(failure.get("category", "execution"))[:80],
                "no_quality_claim": (block.get("quality_measured") is False
                    and mapping(block.get("failure")).get("quality_measured") is False
                    and not any(block.get(k) is not None for k in ("score", "utility"))),
            })
            actual_diff = mapping(block.get("requested_effective_diff"))
            expected_diff = normalization_changes(requested, effective)
            changes = actual_diff.get("changes")
            valid_changes = isinstance(changes, list) and all(isinstance(c, dict) for c in changes)
            number = len(changes) if valid_changes else -1
            checks["typed_normalization_diff"] = (valid_changes
                and 0 <= number <= len(expected_diff["changes"])
                and (number > 0 or not expected_diff["changes"])
                and digest(changes) == digest(expected_diff["changes"][:number])
                and all(actual_diff.get(k) == expected_diff[k] for k in ("scope", "changes_found", "scan_truncated"))
                and actual_diff.get("changes_omitted") == expected_diff["changes_found"] - number)
            parent_id = mapping(source.get("candidate")).get("parent_id")
            parent_history = {r.get("trial_id"): r for r in prefix} if prefix is not None else indexed
            parent = parent_history.get(parent_id) if isinstance(parent_id, str) else None
            parent_ok = bool(parent and parent.get("status") == "ok")
            recovery = mapping(block.get("parent_recovery"))
            checks["successful_parent_provenance"] = (block.get("parent_id") == parent_id
                and block.get("successful_parent_verified") is parent_ok
                and block.get("successful_parent_id") == (parent_id if parent_ok else None)
                and (block.get("parent_recipe_sha256") == recipe_digest(measured_recipe(parent)) if parent_ok
                     else "parent_recipe_sha256" not in block)
                and (not recovery or (parent_ok and recovery.get("use_exact_parent_override") ==
                     {"parent_id": parent_id, "overrides": {}})))
            detail.update({"recipe_representation": "exact_requested" if exact else "explicit_missing" if omitted else "invalid",
                "requested_recipe_sha256": recipe_digest(requested), "effective_recipe_sha256": recipe_digest(effective),
                "error_sha256": hashlib.sha256(error.encode()).hexdigest(),
                "typed_changes_visible": [{k: c.get(k) for k in ("path", "requested_type", "effective_type")}
                                          for c in objects(changes)],
                "changes_found": expected_diff["changes_found"], "scan_truncated": expected_diff["scan_truncated"]})
        if prefix is not None:
            checks["latest_in_declared_history"] = detail["latest_in_declared_history"]
        detail["passed"] = all(checks.values())
        observations.append(detail)
    return {"blocks_recorded": len(observations),
            "provenance_check": observed(len(observations), sum(not r["passed"] for r in observations)),
            "observations": observations, "visibility_observations": visibility,
            "latest_failure_delivery_check": observed(len(visibility) if instrumented else 0,
                                                       sum(not r["matches_latest"] for r in visibility)),
            "legacy_or_unused_instrumentation": not instrumented,
            "limitation": "No block is not a live pass. Chronology uses the recorded ledger count when available; hashes verify saved evidence, not model quality or reasoning."}


def audit_context(contexts, indexed):
    recipes, classes, payload_hashes = [], [], []
    for event in contexts:
        payload = event.get("payload") or {}
        actual_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, default=str).encode()).hexdigest()
        payload_hashes.append({"call": event.get("call"), "matches": actual_hash == event.get("payload_sha256")})
        for row in visible_records(payload):
            identifier = row.get("trial_id")
            source = indexed.get(identifier)
            if source is None:
                continue
            expected, candidate = measured_recipe(source), row.get("candidate")
            omitted = row.get("recipe_missing") or {}
            full = row.get("recipe_complete") is True and digest(candidate) == digest(expected)
            explicit = (candidate is None and row.get("recipe_complete") is False
                        and omitted.get("sha256") == hashlib.sha256(json.dumps(expected, sort_keys=True,
                            ensure_ascii=False, default=str).encode()).hexdigest()
                        and (source.get("status") != "ok" or omitted.get("use_exact_parent_override") ==
                             {"parent_id": identifier, "overrides": {}}))
            recipes.append({"call": event.get("call"), "trial_id": identifier,
                "status": "exact_recipe" if full else "explicit_omission" if explicit else "mismatch_or_unmarked_omission",
                "expected_sha256": digest(expected), "visible_sha256": digest(candidate),
                "selected_columns_expected": len((expected.get("features") or {}).get("selected_columns", [])),
                "max_class_weight_expected": expected.get("max_class_weight")})
            original = source.get("diagnostics") or {}
            original_classes = objects(original.get("weakest_classes", original.get("per_class")))
            if not original_classes:
                continue
            visible = objects((row.get("diagnostics") or {}).get("weakest_classes",
                              (row.get("diagnostics") or {}).get("per_class")))
            matched = True
            for cls in visible:
                match = next((r for r in original_classes if r.get("class_index") == cls.get("class_index")), None)
                if match is None or not all(k in cls and scalar_equal(cls[k], match[k]) for k in
                        ("support", "precision", "recall", "f1") if k in match):
                    matched = False
            classes.append({"call": event.get("call"), "trial_id": identifier,
                "available_classes": len(original_classes), "visible_classes": len(visible),
                "numeric_fields_exact": bool(visible) and matched,
                "scope": "bounded weakest-class subset; retaining every class is not required"})
    bad_recipes = sum(r["status"] == "mismatch_or_unmarked_omission" for r in recipes)
    return {"requests_with_saved_payload": len(contexts),
            "payload_hashes": payload_hashes, "payload_hash_check": observed(len(payload_hashes), sum(not r["matches"] for r in payload_hashes)),
            "recipe_check": observed(len(recipes), bad_recipes), "recipe_observations": recipes,
            "per_class_check": observed(len(classes), sum(not r["numeric_fields_exact"] for r in classes)),
            "per_class_observations": classes,
            "latest_execution_failure": audit_failures(contexts, indexed)}


def audit_review(payload, review):
    """Keep delivered scope, citation correctness and required coverage separate.

    Catalogue values come from the saved request. Matching them verifies a
    citation, not the validity of free-form explanation or a quality benefit.
    """
    unavailable = {key: None for key in ("independent_delivered_ids_valid", "independent_claims_valid",
        "independent_required_ids_covered", "independent_required_fact_coverage", "independent_contract_passed")}
    if not isinstance(payload, dict) or not isinstance(review.get("analysis"), dict):
        return {**unavailable, "check": "not_observed"}
    analysis = review["analysis"]
    visible_trials, visible_tools = delivered_ids(payload)
    requirements = mapping(payload.get("review_requirements"))
    facts = {r["fact_id"]: r.get("value") for r in objects(payload.get("observed_facts"))
             if isinstance(r.get("fact_id"), str) and
             (numeric(r.get("value")) or isinstance(r.get("value"), (str, bool)))}
    lists, required, malformed = {}, {}, []
    for key in ("reviewed_trial_ids", "reviewed_research_ids"):
        for source, target, label in ((analysis, lists, key), (requirements, required, "required_" + key)):
            value = source.get(key, [])
            if not isinstance(value, list) or any(not isinstance(i, str) or not i for i in value):
                malformed.append(label)
            target[key] = {i for i in value if isinstance(i, str) and i} if isinstance(value, list) else set()
    unknown_trials = sorted(lists["reviewed_trial_ids"] - visible_trials)
    unknown_tools = sorted(lists["reviewed_research_ids"] - visible_tools)
    required_not_delivered = sorted((required["reviewed_trial_ids"] - visible_trials) |
                                    (required["reviewed_research_ids"] - visible_tools))
    claims, checks, seen, valid = analysis.get("evidence_claims"), [], set(), set()
    if isinstance(claims, list):
        for index, claim in enumerate(claims):
            claim = mapping(claim)
            identifier, value = claim.get("fact_id"), claim.get("value")
            reason = None
            if not isinstance(identifier, str) or not identifier or "value" not in claim:
                reason = "malformed_claim"
            elif identifier not in facts:
                reason = "unknown_fact"
            elif identifier in seen:
                reason = "duplicate_claim"
            elif not (numeric(value) or isinstance(value, (str, bool))):
                reason = "nonfinite_or_nonscalar_claim"
            elif numeric(value) and numeric(facts[identifier]):
                if not math.isclose(value, facts[identifier], rel_tol=0., abs_tol=1e-6):
                    reason = "numeric_mismatch"
            elif not scalar_equal(value, facts[identifier]):
                reason = "value_or_type_mismatch"
            if isinstance(identifier, str):
                seen.add(identifier)
                if reason is None:
                    valid.add(identifier)
            checks.append({"claim_index": index, "fact_id": identifier if isinstance(identifier, str) else None,
                           "passed": reason is None, "reason": reason,
                           "exact_value_match": identifier in facts and scalar_equal(value, facts[identifier])
                                                if isinstance(identifier, str) else False})
    ids_valid = not malformed and not unknown_trials and not unknown_tools
    claims_valid = isinstance(claims, list) and (bool(claims) or not facts) and all(c["passed"] for c in checks)
    ids_covered = not malformed and all(required[k] <= lists[k] for k in required)
    fact_coverage = []
    for identifier in sorted(required["reviewed_trial_ids"] | required["reviewed_research_ids"]):
        available = {f for f in facts if f.startswith(identifier + ":")}
        fact_coverage.append({"id": identifier, "facts_available": len(available),
                              "valid_citations": len(available & valid),
                              "covered": not available or bool(available & valid)})
    covered = ids_covered and all(r["covered"] for r in fact_coverage)
    contract = ids_valid and claims_valid and covered and not required_not_delivered
    return {"check": "observed_pass" if contract else "observed_violation",
        "independent_delivered_ids_valid": ids_valid, "independent_claims_valid": claims_valid,
        "independent_required_ids_covered": ids_covered, "independent_required_fact_coverage": covered,
        "independent_contract_passed": contract,
        "delivered_trial_ids": sorted(visible_trials), "delivered_research_ids": sorted(visible_tools),
        "unknown_reviewed_trial_ids": unknown_trials, "unknown_reviewed_research_ids": unknown_tools,
        "required_but_undelivered_ids": required_not_delivered, "malformed_fields": malformed,
        "claim_checks": checks, "required_fact_coverage": fact_coverage,
        "accepted_with_independent_contract_failure": review.get("status") == "accepted" and not contract,
        "recorded_visible_ids_valid": review.get("visible_ids_valid"),
        "recorded_required_recent_evidence_covered": review.get("required_recent_evidence_covered"),
        "scope": "Delivered schema IDs and scalar facts only; numeric citation tolerance is 1e-6. Extra invalid IDs or unrelated bad citations do not erase separately measured required coverage."}


def audit_budget(requests, llm, report, review, contexts):
    checks = []
    usage = report.get("llm_usage") or {}
    configuration = next((r for r in llm if r.get("event") == "configuration"), {})
    loop = (report.get("llm_activity") or {}).get("loop", configuration.get("loop"))
    maximum = usage.get("max_calls", configuration.get("max_calls", 0))
    for event in requests:
        state = event.get("budget_status")
        if not isinstance(state, dict):
            continue
        purpose = event.get("purpose")
        reserved = state.get("calls_reserved_for_review", 0)
        extra = state.get("additional_reserved_calls", 0)
        # request is logged after incrementing calls but before charging tokens.
        calls_ok = (purpose == "review" or state.get("calls_remaining", -1) >= reserved + extra)
        reserve_expected = loop == "adaptive" and numeric(maximum) and maximum >= 2 and not state.get("final_review_attempted", False)
        reservation_present = not reserve_expected or reserved == 1
        tokens_ok = (purpose == "review" or not reserved or
                     state.get("output_tokens_remaining", -1) >= 2 * state.get("output_tokens_reserved_for_review", 0))
        checks.append({"call": event.get("call"), "purpose": purpose, "retry": event.get("retry"),
                       "reserved_calls": reserved, "extra_reserved_calls": extra,
                       "required_reservation_present": reservation_present,
                       "held_call_preserved": calls_ok, "soft_token_admission_met": tokens_ok})
    review_requests = [e for e in requests if e.get("purpose") == "review"]
    review_response = [e for e in llm if e.get("event") == "response" and e.get("purpose") == "review" and e.get("status") == "ok"]
    payloads = [e.get("payload", {}) for e in contexts if e.get("purpose") == "review"]
    review_checks = audit_review(payloads[-1] if payloads else None, review)
    return {"instrumented_requests": len(checks), "admission_check": observed(len(checks), sum(
                not (r["required_reservation_present"] and r["held_call_preserved"] and r["soft_token_admission_met"]) for r in checks)),
            "requests": checks, "soft_reserve_is_not_hard_provider_output_limit": True,
            "output_tokens_charged": usage.get("output_budget_charged"), "configured_output_budget": usage.get("max_output_tokens"),
            "review": {"method_attempt_recorded": bool(review) or bool((usage.get("budget_status") or {}).get("final_review_attempted")),
                       "http_attempts": len(review_requests), "schema_valid_responses": len(review_response),
                       "status": review.get("status", "not_recorded"), "accepted": review.get("status") == "accepted",
                       **review_checks,
                       "selection_changed": review.get("selection_changed"),
                       "freeform_reasoning_verified": False, "quality_improvement_established": False}}


def audit_research(research, requests, contexts):
    payload_by_call = {e.get("call"): e.get("payload", {}) for e in contexts}
    review_calls = [e["call"] for e in requests if e.get("purpose") == "review" and isinstance(e.get("call"), int)]
    first_review = min(review_calls) if review_calls else None
    observations = []
    for row in research:
        identifier = row.get("trial_id")
        seen, normal, review_seen, premature = [], [], [], []
        initiating = (row.get("evidence_audit") or {}).get("call")
        for event in requests:
            call = event.get("call")
            payload = payload_by_call.get(call, {})
            visible = objects(payload.get("research_results")) or objects((event.get("evidence_summary") or {}).get("research_result_evidence"))
            if not any(r.get("trial_id") == identifier for r in visible):
                continue
            seen.append(call)
            (review_seen if event.get("purpose") == "review" else normal).append(call)
            if isinstance(initiating, int) and isinstance(call, int) and call <= initiating:
                premature.append(call)
        audit = (row.get("diagnostics") or {}).get("validation_audit") or row.get("validation_audit") or {}
        observations.append({"result_id": identifier, "tool": row.get("tool"), "status": row.get("status"),
            "cached": bool(row.get("cached_from")), "initiating_call": initiating,
            "feedback_calls": seen, "normal_feedback_calls": normal, "final_review_calls": review_seen,
            "normal_feedback_before_final_review": any(isinstance(c, int) and first_review is not None and c < first_review for c in normal),
            "impossible_feedback_call_order": premature,
            "paired_folds": audit.get("paired_folds"), "mean_inner_utility_gain": audit.get("mean_utility_gain"),
            "min_inner_utility_gain": audit.get("min_utility_gain"),
            "negative_secondary_evidence": numeric(audit.get("min_utility_gain")) and audit["min_utility_gain"] < 0,
            "feedback_is_not_proof_of_understanding": True})
    return {"actions_recorded": len(research), "actions_status_ok": sum(r.get("status") == "ok" for r in research),
            "results_visible_in_later_requests": sum(bool(r["feedback_calls"]) for r in observations),
            "observations": observations}


def audit_run(run, mode=None, case=None):
    run = Path(run).resolve(); reader = Evidence(); work = resolve_work(run, reader)
    report = mapping(reader.first([work / "report.json", run / "report.json", run / "task" / "frankenml_report.json"], {}))
    runtime = mapping(reader.first([run / "runtime.json", run / "task" / "frankenml_runtime.json"], {}))
    trials = objects(reader.first([work / "trials.json", run / "trials.json"], []))
    events = objects(reader.first([work / "events.jsonl", run / "events.jsonl"], []))
    llm = objects(reader.first([work / "llm_events.jsonl", run / "llm_events.json"], []))
    research = objects(reader.first([work / "research_results.json", run / "research_results.json"], []))
    selection = mapping(reader.first([work / "selection.json", run / "selection.json"], report.get("selection") or {}))
    refits = objects(reader.first([work / "refits.json", run / "refits.json"], []))
    plan = mapping(reader.read(work / "refit_plan.json", {}))
    config = mapping(reader.read(work / "config.json", {}))
    review = reader.read(work / "llm_final_review.json", None)
    if review is None:
        review = next((r for r in reversed(llm) if r.get("event") == "final_review"), None)
    review = mapping(review or (report.get("llm_usage") or {}).get("final_review"))
    indexed = {r["trial_id"]: r for r in trials if r.get("trial_id")}
    requests = [e for e in llm if e.get("event") == "request"]
    contexts = [e for e in llm if e.get("event") == "request_context" and isinstance(e.get("payload"), dict)]
    members, llm_weight, unresolved_weight = [], 0., 0.
    for member in objects(selection.get("members")):
        lineage = ancestry(member.get("trial_id"), indexed)
        weight = member.get("weight", 0.)
        if not numeric(weight):
            continue
        llm_weight += weight if lineage["contains_llm"] else 0.
        unresolved_weight += weight if lineage["unresolved"] else 0.
        members.append({"trial_id": member.get("trial_id"), "weight": weight, **lineage})
    prior, beyond, llm_trials = [], [], []
    for row in trials:
        parent_id = (row.get("candidate") or {}).get("parent_id")
        successful = sorted([r for r in prior if r.get("status") == "ok" and numeric(r.get("utility"))], key=lambda r: -r["utility"])
        rank = next((i + 1 for i, r in enumerate(successful) if r.get("trial_id") == parent_id), None)
        parent = indexed.get(parent_id, {})
        gain = row["utility"] - parent["utility"] if numeric(row.get("utility")) and numeric(parent.get("utility")) and row.get("split_hash") == parent.get("split_hash") else None
        detail = {"trial_id": row.get("trial_id"), "parent_id": parent_id, "parent_rank_at_trial": rank,
                  "origin": row.get("origin"), "status": row.get("status"), "training_completed": row.get("training_completed", False),
                  "inner_utility_gain_from_parent": gain,
                  "selected_descendant_weight": sum(m["weight"] for m in members if row.get("trial_id") in m["ancestor_ids"])}
        if rank is not None and rank > 5 and row.get("origin") == "builtin":
            beyond.append(detail)
        if row.get("origin") == "llm":
            llm_trials.append(detail)
        prior.append(row)
    exhausted = [e for e in events if e.get("event") == "search_exhausted"]
    expansion = report.get("search_expansion") or (exhausted[-1].get("expansion", {}) if exhausted else {})
    guard_events = [e for e in events if e.get("event") == "refit_publication_rejected"]
    duplicates = Counter(r.get("semantic_fingerprint") for r in trials if r.get("semantic_fingerprint"))
    stopping = "explicit_search_exhausted" if exhausted else "trial_ceiling_inferred" if config.get("max_trials") and len(trials) >= config["max_trials"] else "not_explicitly_recorded"
    budget = audit_budget(requests, llm, report, review, contexts)
    review_payload = next((e["payload"] for e in reversed(contexts) if e.get("purpose") == "review"), None)
    last_llm = next((r.get("trial_id") for r in reversed(trials) if r.get("origin") == "llm"), None)
    review_trials, review_tools = delivered_ids(review_payload) if review_payload is not None else (set(), set())
    review_rows = {r.get("trial_id") for r in visible_records(review_payload)} if review_payload is not None else set()
    budget["review"].update({
        "latest_llm_trial_visible": (last_llm in review_trials
                                     if review_payload is not None and last_llm else None),
        "latest_llm_trial_record_visible": (last_llm in review_rows
                                           if review_payload is not None and last_llm else None),
        "latest_research_result_visible": (research[-1].get("trial_id") in review_tools
            if review_payload is not None and research else None),
        "latest_primary_trial_visible": (trials[-1].get("trial_id") in review_trials
                                         if review_payload is not None and trials else None),
        "latest_primary_trial_record_visible": (trials[-1].get("trial_id") in review_rows
                                                if review_payload is not None and trials else None),
        "visibility_scope": "visible means a delivered schema ID, not necessarily a full recipe; *_record_visible excludes the separately audited requested failure recipe"})
    original_score, final_score = selection.get("pre_refit_score"), selection.get("score")
    metric = report.get("metric")
    sign = -1 if metric in {"rmse", "mae", "rmsle", "log_loss", "davies_bouldin"} else 1
    refit_inner_not_worse = sign * (final_score - original_score) >= -1e-12 if numeric(original_score) and numeric(final_score) else None
    return {"case": case or run.name, "mode": mode, "run_directory": str(run), "work_directory": str(work),
        "status": runtime.get("status", report.get("status", "not_started_or_missing_evidence")),
        "completed_runtime_receipt": runtime.get("exit_code") is not None,
        "quality_improvement_established": False,
        "scope": "saved inner evidence only; no outer labels, predictions, fits or API calls",
        "inner_metric": report.get("selection_metric", report.get("metric")), "selected_inner_score": selection.get("score"),
        "search": {"trials_attempted": len(trials), "trials_successful": sum(r.get("status") == "ok" for r in trials),
            "expansion_instrumented": bool(expansion), "expansion": expansion,
            "children_of_parents_outside_top5": beyond,
            "outside_top5_attempts": len(beyond), "outside_top5_successful": sum(r["status"] == "ok" for r in beyond),
            "outside_top5_positive_inner_gains": sum(numeric(r["inner_utility_gain_from_parent"]) and r["inner_utility_gain_from_parent"] > 0 for r in beyond),
            "primary_semantic_duplicates": {k: n for k, n in duplicates.items() if n > 1},
            "mechanism_limit": "Parent rank proves a branch outside top5 was attempted; expansion counters identify the new scan, not causal quality benefit."},
        "context": audit_context(contexts, indexed), "budget": budget,
        "research": audit_research(research, requests, contexts),
        "llm_contribution": {"direct_trials": llm_trials, "direct_trials_attempted": len(llm_trials),
            "direct_trials_trained": sum(r["training_completed"] for r in llm_trials),
            "direct_positive_parent_gains": sum(numeric(r["inner_utility_gain_from_parent"]) and r["inner_utility_gain_from_parent"] > 0 for r in llm_trials),
            "selected_llm_ancestry_weight": llm_weight, "selected_unresolved_ancestry_weight": unresolved_weight,
            "members": members, "causal_contribution_established": False},
        "stopping": {"reason": stopping, "last_exhaustion": exhausted[-1] if exhausted else None,
            "review_skip_reasons": [e.get("reason") for e in events if e.get("event") == "llm_review_skipped"],
            "finished_event": next((e for e in reversed(events) if e.get("event") == "finished"), None)},
        "refit": {"attempts": len(refits), "successful": sum(r.get("status") == "ok" for r in refits),
            "completion_verified": sum((r.get("refit_completion") or {}).get("complete") is True for r in refits),
            "guard_trigger_count": len(guard_events), "guard_events": [{k: e.get(k) for k in
                ("reason", "trial_ids", "candidate_inner_score", "incumbent_inner_score", "elapsed_seconds")} for e in guard_events],
            "guard_live_demonstration": "trigger_observed" if guard_events else "not_triggered_or_not_instrumented",
            "published_inner_not_worse_than_pre_refit": refit_inner_not_worse,
            "plan_status": plan.get("status"), "published_trial_ids": plan.get("published_trial_ids"),
            "rejected_publications": plan.get("rejected_publications", []),
            "runtime_full_refit_complete": (runtime.get("submission_provenance") or {}).get("full_refit_complete"),
            "limitation": "Guard uses unchanged inner predictions; completed refit does not establish hidden-test quality."},
        "evidence_files": reader.files, "evidence_errors": reader.errors}


def markdown(result):
    lines = ["# Saved-run behavior audit", "", "Read-only audit of recorded inner evidence. No outer labels, predictions, model fits or API calls are used. An attempt, accepted citation, selected ancestry and measured quality gain are different outcomes.", "",
             "| Case / mode | Status | Beyond-top5 attempts / positive inner gains | Exact context | Review HTTP / accepted | LLM ancestry weight | Refit guard triggers |",
             "|---|---|---:|---|---|---:|---:|"]
    for row in result["runs"]:
        search, review = row["search"], row["budget"]["review"]
        lines.append(f"| {row['case']} / {row['mode']} | {row['status']} | {search['outside_top5_attempts']} / {search['outside_top5_positive_inner_gains']} | {row['context']['recipe_check']} | {review['http_attempts']} / {review['accepted']} | {row['llm_contribution']['selected_llm_ancestry_weight']:.3f} | {row['refit']['guard_trigger_count']} |")
    lines += ["", "`not_observed` is not a live pass. An untriggered guard is not proof that its rejection path worked. A final review can be attempted without reaching the provider; accepted scalar citations do not verify its free-form explanation. LLM ancestry is structural, not causal attribution. Inner gains are adaptive and do not establish outer gains.", "",
              "Runtime receipts and full refits establish execution evidence, not a quality improvement. Review ID scope, scalar citation correctness and required recent coverage are audited separately. The latest failed execution is checked against saved requested/effective recipes, including numeric types and explicit missing-recipe hashes; absent instrumentation is not a passing demonstration.", "",
              "See the JSON for exact artifact hashes, per-call checks, class-diagnostic retention, research feedback chronology, ancestry, stopping evidence and refit outcomes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    planned, metadata = [], {}
    if args.root:
        reader = Evidence(); plan = mapping(reader.read(args.root / "comparison_plan.json", {}))
        metadata = {"plan_evidence": reader.files, "plan_errors": reader.errors,
                    "archive_sha256": plan.get("archive_sha256"), "expected_runs": plan.get("expected_runs")}
        schedule = objects(plan.get("schedule"))
        if schedule:
            for row in schedule:
                case, mode = row.get("case"), row.get("mode")
                if not all(isinstance(v, str) and v and Path(v).name == v and v not in {".", ".."} for v in [case, mode]):
                    raise ValueError("Unsafe case/mode in comparison plan")
                planned.append((args.root / "runs" / mode / case, mode, case))
        else:
            planned = [(p, p.parent.name, p.name) for p in sorted((args.root / "runs").glob("*/*")) if p.is_dir()]
    else:
        planned = [(args.run_dir, None, args.run_dir.name)]
    result = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
              "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **metadata,
              "outer_labels_read": False, "models_fitted": False, "api_calls_made": False,
              "runs": [audit_run(path, mode, case) for path, mode, case in planned]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [args.output_dir / "behavior_audit.json", args.output_dir / "behavior_audit.md"]
    inputs = {Path(f["path"]).resolve() for row in result["runs"] for f in row["evidence_files"]}
    if any(p.resolve() in inputs for p in destinations):
        raise ValueError("Audit output must not overwrite source evidence")
    if any(p.exists() for p in destinations):
        raise ValueError("Existing audit output is immutable; choose a new output directory")
    destinations[0].write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    destinations[1].write_text(markdown(result))
    print(json.dumps({"runs_audited": len(result["runs"]), "outputs": [str(p) for p in destinations],
                      "evidence_errors": sum(len(r["evidence_errors"]) for r in result["runs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
