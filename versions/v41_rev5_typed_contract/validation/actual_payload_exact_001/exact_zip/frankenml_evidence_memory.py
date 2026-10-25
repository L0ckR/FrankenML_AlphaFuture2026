"""Standalone evidence ledger and exact code inspection. No fits or file/network IO.

Persist research_memory_archive() before delivering research_memory() to an LLM.
The archive is lossless for comparison evidence; the delivery view is explicitly
bounded and identifies omitted evidence. Historical prose is never interpreted
as a machine-checkable acceptance criterion.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

from frankenml_journal import json_default


class MemoryCapacityError(ValueError):
    """Valid protected evidence needs more space, not invalid source JSON."""

    def __init__(self, message, required_characters):
        super().__init__(message)
        self.required_characters = required_characters


def canonical_json(value):
    # Match the journal's supported in-memory scalar/array types. Stringifying
    # unknown objects would change evidence types and hide producer errors.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=json_default, allow_nan=False)


def sha256(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def secondary_history_binding(result, side, evaluation):
    """Identify a completed secondary diagnostic without inventing a result ID.

    This is an identity receipt, not proof that its producer is trustworthy.
    The independent reader must resolve its source SHA against the physical
    worker record with verify_secondary_history_fact() before accepting it.
    """
    if not isinstance(result, dict) or not isinstance(evaluation, dict):
        return None
    identity = evaluation.get("execution_identity")
    history = evaluation.get("temporal_history_diagnostics")
    strings = [result.get("trial_id"), evaluation.get("fold_id"), evaluation.get("fit_trial_id")]
    if (side not in {"candidate", "baseline"} or result.get("tool") != "validate_recipe_pair"
            or any(not isinstance(v, str) or not v or ":" in v for v in strings)
            or evaluation.get("status") != "ok"
            or (evaluation.get("completion_evidence") or {}).get("complete") is not True
            or not isinstance(identity, dict) or not isinstance(history, dict)
            or history.get("status") != "ok"
            or not _digest(evaluation.get("split_hash"))
            or not _digest(evaluation.get("source_record_sha256"))
            or identity.get("split_hash") != evaluation["split_hash"]
            or identity.get("time_cap_seconds") != evaluation.get("time_cap_seconds")):
        return None
    try:
        if sha256(identity) != evaluation.get("execution_identity_sha256"):
            return None
        return {"schema_version": 1, "result_id": result["trial_id"],
                "result_sha256": sha256(result), "side": side,
                "fold_id": evaluation["fold_id"], "fit_trial_id": evaluation["fit_trial_id"],
                "split_hash": evaluation["split_hash"], "evaluation_sha256": sha256(evaluation),
                "source_record_sha256": evaluation["source_record_sha256"],
                "execution_identity_sha256": evaluation["execution_identity_sha256"],
                "diagnostic_sha256": sha256(history)}
    except (TypeError, ValueError, OverflowError):
        return None


def visible_secondary_history_binding(result, fold):
    """Fail closed on incomplete or modified compact diagnostic receipts."""
    if not isinstance(result, dict) or not isinstance(fold, dict):
        return False
    binding = fold.get("provenance")
    history = fold.get("history")
    if (not isinstance(binding, dict) or type(binding.get("schema_version")) is not int
            or binding.get("schema_version") != 1
            or not isinstance(history, dict) or history.get("status") != "ok"
            or result.get("tool") != "validate_recipe_pair"
            or binding.get("result_id") != result.get("trial_id")
            or binding.get("result_sha256") != result.get("source_result_sha256")
            or binding.get("side") not in {"baseline", "candidate"}
            or any(binding.get(k) != fold.get(k) for k in ("side", "fold_id", "fit_trial_id"))
            or any(not isinstance(binding.get(k), str) or not binding[k] or ":" in binding[k]
                   for k in ("result_id", "fold_id", "fit_trial_id"))
            or any(not _digest(binding.get(k)) for k in ("result_sha256", "split_hash",
                   "evaluation_sha256", "source_record_sha256", "execution_identity_sha256",
                   "diagnostic_sha256", "projection_sha256"))):
        return False
    try:
        return binding["projection_sha256"] == sha256(history)
    except (TypeError, ValueError, OverflowError):
        return False


def physical_resources_match(settings, identity):
    """Exact resources, with numeric equality only for finite positive durations.

    JSON 40 and 40.0 describe the same duration. Seeds, threads and memory are
    strict integers; booleans, strings, nonfinite and missing values never match.
    No rounding or tolerance may hide a different execution budget.
    """
    if not isinstance(settings, dict) or not isinstance(identity, dict):
        return False
    for key, minimum in (("seed", 0), ("threads", 1), ("memory_mb", 1)):
        left, right = settings.get(key), identity.get(key)
        if type(left) is not int or type(right) is not int or left < minimum or left != right:
            return False
    left, right = settings.get("time_cap_seconds"), identity.get("time_cap_seconds")
    try:
        return (type(left) in (int, float) and type(right) in (int, float)
                and math.isfinite(left) and math.isfinite(right) and left > 0 and left == right)
    except (OverflowError, ValueError, TypeError):
        return False


def verify_secondary_history_fact(fact, delivered_result, saved_result, physical_records,
                                  verified_result_ids):
    """Replay a delivered secondary fact against independent physical evidence.

    Pure function: the caller supplies the exact delivered JSON, saved result,
    and physical evidence.json objects read independently from disk. Result
    verification (recipe ancestry, split construction, paired arithmetic) must
    already have succeeded; this function cannot waive those checks. Cached
    use resolves the *original* physical fit, never a made-up new worker ID.
    """
    def reject(reason):
        return {"passed": False, "reason": reason}
    try:
        if not all(isinstance(v, dict) for v in (fact, delivered_result, saved_result)):
            return reject("invalid_fact_inputs")
        result_id = saved_result.get("trial_id")
        if result_id not in verified_result_ids:
            return reject("result_not_independently_verified")
        if (delivered_result.get("trial_id") != result_id
                or delivered_result.get("source_result_sha256") != sha256(saved_result)):
            return reject("saved_result_identity_mismatch")
        fact_id = fact.get("fact_id")
        prefix = str(result_id) + ":secondary."
        if not isinstance(fact_id, str) or not fact_id.startswith(prefix):
            return reject("not_result_scoped_secondary_fact")
        # A fold ID can contain punctuation: identify it from the explicit
        # receipt rather than guessing identity from split('.') positions.
        visible = [f for f in delivered_result.get("temporal_history_folds", [])
                   if isinstance(f, dict) and fact_id.startswith(
                       prefix + str(f.get("side")) + "." + str(f.get("fold_id")) + ".temporal_history.")]
        if len(visible) != 1 or not visible_secondary_history_binding(delivered_result, visible[0]):
            return reject("missing_or_ambiguous_visible_binding")
        fold = visible[0]
        evaluations = (saved_result.get("evaluations") or {}).get(fold["side"], [])
        matches = [r for r in evaluations if isinstance(r, dict) and r.get("fold_id") == fold["fold_id"]]
        if len(matches) != 1:
            return reject("missing_or_ambiguous_saved_evaluation")
        evaluation = matches[0]
        expected = secondary_history_binding(saved_result, fold["side"], evaluation)
        if expected is None or canonical_json({k: v for k, v in fold["provenance"].items()
                                if k != "projection_sha256"}) != canonical_json(expected):
            return reject("evaluation_binding_mismatch")
        if isinstance(physical_records, dict):
            # Mapping keys are not evidence: validate the worker's own ID too.
            physical_records = list(physical_records.values())
        sources = [r for r in physical_records if isinstance(r, dict)
                   and r.get("trial_id") == evaluation["fit_trial_id"]]
        if len(sources) != 1:
            return reject("missing_or_ambiguous_physical_source")
        source = sources[0]
        if sha256(source) != evaluation["source_record_sha256"]:
            return reject("physical_source_hash_mismatch")
        from frankenml_secondary_budget import completed_secondary_fit
        if (not completed_secondary_fit(source) or source.get("training_started") is not True
                or source.get("training_completed") is not True
                or canonical_json(source.get("score")) != canonical_json(evaluation.get("score"))):
            return reject("physical_fit_incomplete")
        identity = evaluation["execution_identity"]
        if (source.get("split_hash") != evaluation["split_hash"]
                or canonical_json(source.get("effective_config")) != canonical_json(identity.get("recipe"))
                or not physical_resources_match(source.get("execution_settings"), identity)):
            return reject("physical_recipe_split_or_resources_mismatch")
        history = ((source.get("metadata") or {}).get("temporal_history") or {}).get("validation_diagnostics")
        if history != evaluation.get("temporal_history_diagnostics") or sha256(history) != expected["diagnostic_sha256"]:
            return reject("physical_diagnostic_mismatch")
        # Reuse exactly the producer's bounded projection and the fact
        # enumerator; no numerical tolerances or arbitrary JSON-path fallback.
        from frankenml_context import project_secondary_history
        projected = project_secondary_history(history)
        if canonical_json(fold["history"]) != canonical_json(projected):
            return reject("delivered_diagnostic_projection_mismatch")
        from frankenml_research import make_observed_facts
        actual = [r for r in make_observed_facts({"research_results": [delivered_result]})
                  if r.get("fact_id") == fact_id]
        if len(actual) != 1 or canonical_json(actual[0]) != canonical_json(fact):
            return reject("delivered_fact_value_mismatch")
        return {"passed": True, "fact_id": fact_id, "result_id": result_id,
                "fit_trial_id": evaluation["fit_trial_id"], "split_hash": evaluation["split_hash"],
                "result_sha256": expected["result_sha256"],
                "source_record_sha256": expected["source_record_sha256"]}
    except (TypeError, ValueError, KeyError, OverflowError):
        return reject("invalid_source_or_projection")


def _number(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _code(record):
    candidate = record.get("candidate") or {}
    source = candidate.get("feature_code")
    return source if isinstance(source, str) else None


def _code_identity(record):
    source = _code(record)
    reference = (record.get("candidate") or {}).get("feature_code_sha256")
    return {"source_available": source is not None,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None,
            "recorded_reference_sha256": reference,
            "reference_matches_source": (reference == hashlib.sha256(source.encode("utf-8")).hexdigest()
                                         if source is not None and reference else None)}


def _criterion(result, audit):
    action = result.get("action") or {}
    explicit = result.get("acceptance_criterion", action.get("acceptance_criterion"))
    reason = result.get("reason", action.get("reason"))
    value = {"freeform_reason": reason if isinstance(reason, str) else None,
             "freeform_reason_sha256": sha256(reason) if isinstance(reason, str) else None,
             "freeform_machine_interpreted": False,
             "structured": copy.deepcopy(explicit), "comparison": ">",
             "evaluation": "not_structured", "machine_evaluated": False}
    if explicit is None:
        return value
    valid = (isinstance(explicit, dict)
             and set(explicit) == {"minimum_utility_gain", "require_all_folds"}
             and _number(explicit["minimum_utility_gain"])
             and isinstance(explicit["require_all_folds"], bool))
    if not valid:
        value["evaluation"] = "invalid_structured_criterion"
        return value
    folds = audit.get("folds", [])
    if not isinstance(folds, list):
        value["evaluation"] = "insufficient_evidence"
        return value
    gains = [f.get("utility_gain") for f in folds if isinstance(f, dict)]
    paired = audit.get("paired_folds", len(folds))
    plan = result.get("validation_plan", result.get("plan"))
    planned = plan.get("folds_created") if isinstance(plan, dict) else None
    def count(value):
        return _number(value) and value >= 1 and value == int(value)
    plan_declared = "validation_plan" in result or "plan" in result
    plan_complete = (not plan_declared or
                     (isinstance(plan, dict) and count(planned) and planned == paired == len(folds)))
    if "folds" in action:
        plan_complete = (plan_complete and planned == action["folds"]
                         and audit.get("complete_requested_folds") is True)
    complete = (result.get("status") == "ok" and audit.get("available", True) is not False
                and result.get("budget_stopped_before_fold") is None
                and count(paired) and plan_complete
                and bool(gains) and len(gains) == len(folds)
                and all(_number(g) for g in gains)
                and not audit.get("missing_or_failed_folds", 0)
                and all(isinstance(f.get("fold_id"), str) and f["fold_id"] for f in folds)
                and len({f.get("fold_id") for f in folds}) == len(folds)
                and all(f.get("candidate_status", "ok") == "ok"
                        and f.get("parent_status", "ok") == "ok" for f in folds)
                and paired == len(folds))
    if not complete:
        value["evaluation"] = "insufficient_evidence"
        return value
    threshold = explicit["minimum_utility_gain"]
    passed = all(g > threshold for g in gains) if explicit["require_all_folds"] else sum(gains) / len(gains) > threshold
    value.update(evaluation="passed" if passed else "failed", machine_evaluated=True)
    return value


def _latest_llm(history):
    child = next((r for r in reversed(history) if r.get("origin", (r.get("candidate") or {}).get("origin")) == "llm"), None)
    if child is None:
        return None
    parent_id = (child.get("candidate") or {}).get("parent_id")
    parent = next((r for r in reversed(history) if parent_id is not None and r.get("trial_id") == parent_id), None)
    same_split = bool(parent and child.get("split_hash") and child.get("split_hash") == parent.get("split_hash"))
    comparable = bool(same_split and child.get("status") == "ok" and parent.get("status") == "ok"
                      and _number(child.get("utility")) and _number(parent.get("utility")))
    return {"trial_id": child.get("trial_id"), "parent_id": parent_id,
            "status": child.get("status"), "parent_status": parent.get("status") if parent else None,
            "score": child.get("score"), "parent_score": parent.get("score") if parent else None,
            "utility": child.get("utility"), "parent_utility": parent.get("utility") if parent else None,
            "same_split_proven": same_split, "comparison_available": comparable,
            "utility_delta": child["utility"] - parent["utility"] if comparable else None,
            "child_record_sha256": sha256(child), "parent_record_sha256": sha256(parent) if parent else None,
            "code_identity": _code_identity(child), "causal_effect_established": False}


def research_memory_archive(history, research_results):
    """Full deterministic ledger; persist this return value for durable retrieval.

    Every input record/result contributes to its canonical source hash. Distinct
    results and baselines retain distinct entries, including repeated IDs.
    """
    rows, others, nodes = [], [], []
    for index, result in enumerate(research_results):
        audit = (result.get("diagnostics") or {}).get("validation_audit", result.get("validation_audit"))
        if not isinstance(audit, dict):
            others.append({"source_index": index, "trial_id": result.get("trial_id"), "result_sha256": sha256(result)})
            continue
        action = result.get("action") or {}
        folds = copy.deepcopy(audit.get("folds", []))
        negative = any(_number(f.get("utility_gain")) and f["utility_gain"] < 0 for f in folds if isinstance(f, dict))
        negative |= any(_number(audit.get(k)) and audit[k] < 0 for k in ("min_utility_gain", "mean_utility_gain"))
        rows.append({"source_index": index, "trial_id": result.get("trial_id"), "result_sha256": sha256(result),
                     "candidate_trial_id": action.get("trial_id"),
                     "baseline_trial_id": result.get("baseline_record_id", result.get("baseline_trial_id", action.get("baseline_trial_id"))),
                     "candidate_record_sha256": result.get("candidate_record_sha256"),
                     "baseline_record_sha256": result.get("baseline_record_sha256"),
                     "baseline_source_kind": result.get("baseline_source_kind", "primary_trial_reference"),
                     "status": result.get("status"), "scope": audit.get("scope", result.get("scope")),
                     "contains_negative_gain": negative, "folds": folds,
                     "paired_folds": audit.get("paired_folds"), "missing_or_failed_folds": audit.get("missing_or_failed_folds"),
                     "mean_utility_gain": audit.get("mean_utility_gain"), "min_utility_gain": audit.get("min_utility_gain"),
                     "stability": audit.get("stability"), "statistical_significance_established": audit.get("statistical_significance_established", False),
                     "acceptance": _criterion(result, audit)})
    for record in history:
        candidate = record.get("candidate") or {}
        nodes.append({"trial_id": record.get("trial_id"), "record_sha256": sha256(record),
                      "origin": record.get("origin", candidate.get("origin")),
                      "parent_id": candidate.get("parent_id"), "reference_ids": copy.deepcopy(candidate.get("reference_ids", [])),
                      "code_identity": _code_identity(record)})
    return {"schema_version": 1, "history_sha256": sha256(history), "research_results_sha256": sha256(research_results),
            "primary_records": len(history), "research_records": len(research_results),
            "secondary_comparisons": rows, "other_result_identities": others,
            "latest_llm_parent_comparison": _latest_llm(history), "code_ancestry_nodes": nodes,
            "causal_contribution_established": False,
            "scope": "Supplied adaptive development evidence; no outer labels or independent significance inferred."}


def _compact_comparison(row, narrow=False):
    value = {k: copy.deepcopy(row[k]) for k in ("source_index", "trial_id", "result_sha256", "candidate_trial_id",
             "baseline_trial_id", "baseline_source_kind", "status", "contains_negative_gain", "paired_folds", "missing_or_failed_folds",
             "mean_utility_gain", "min_utility_gain", "stability")}
    value["folds"] = [{k: f.get(k) for k in ("fold_id", "split_hash", "utility_gain", "candidate_status", "parent_status")}
                      for f in row["folds"] if isinstance(f, dict)]
    acceptance = row["acceptance"]
    value["acceptance"] = {k: copy.deepcopy(acceptance[k]) for k in ("structured", "comparison", "evaluation",
                           "machine_evaluated", "freeform_reason_sha256", "freeform_machine_interpreted")}
    if acceptance["freeform_reason"] is not None:
        value["acceptance"]["freeform_reason_excerpt"] = acceptance["freeform_reason"][:160]
        value["acceptance"]["freeform_reason_truncated"] = len(acceptance["freeform_reason"]) > 160
    if narrow:
        value = {k: value[k] for k in ("source_index", "trial_id", "result_sha256", "candidate_trial_id",
                 "baseline_trial_id", "baseline_source_kind", "contains_negative_gain", "mean_utility_gain", "min_utility_gain", "paired_folds")}
        value["folds"] = [{"fold_id": f.get("fold_id"), "utility_gain": f.get("utility_gain")}
                          for f in row["folds"] if isinstance(f, dict)]
        value["acceptance"] = {k: copy.deepcopy(acceptance[k]) for k in
            ("structured", "evaluation", "machine_evaluated", "freeform_reason_sha256", "freeform_machine_interpreted")}
        value["details_in_archive"] = True
    return value


def research_memory(history, research_results, parent_ids=(), limit=4000):
    """Bounded JSON delivery (including ordinary json.dumps whitespace).

    All adverse evidence remains in the separately persisted archive. Omitted
    rows are counted and hashed, never represented as all visible. Latest LLM
    parent score/delta is protected even if that parent is not currently ranked.
    A tiny limit is rejected rather than silently dropping protected evidence.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1600:
        raise ValueError("limit must be an integer >=1600 for protected comparison evidence")
    archive = research_memory_archive(history, research_results)
    adverse = [r for r in archive["secondary_comparisons"] if r["contains_negative_gain"] or r["acceptance"]["evaluation"] == "failed"]
    relevant = set(parent_ids)
    ordered = sorted(adverse, key=lambda r: (not bool({r["candidate_trial_id"], r["baseline_trial_id"]} & relevant), -r["source_index"]))
    latest = copy.deepcopy(archive["latest_llm_parent_comparison"])
    view = {"schema_version": 1, "archive_sha256": sha256(archive),
            "history_sha256": archive["history_sha256"], "research_results_sha256": archive["research_results_sha256"],
            "scope": "Adaptive development only; ancestry is structural, not causal.",
            "latest_llm_parent_comparison": latest, "negative_secondary_comparisons": [],
            "secondary_comparisons_total": len(archive["secondary_comparisons"]), "adverse_comparisons_total": len(adverse),
            "adverse_comparisons_visible": 0, "all_adverse_comparisons_visible": not adverse,
            "omitted_adverse": {"count": len(adverse), "identity_sha256": "0" * 64,
                                "retrieval": "Persisted archive secondary_comparisons; no omitted outcome is assumed positive."}}
    selected = []
    if ordered:
        first = ordered[0]
        summary = {k: copy.deepcopy(first[k]) for k in ("source_index", "trial_id", "candidate_trial_id",
            "baseline_trial_id", "baseline_source_kind", "contains_negative_gain", "paired_folds",
            "mean_utility_gain", "min_utility_gain")}
        summary["acceptance"] = {k: first["acceptance"][k] for k in ("evaluation", "machine_evaluated")}
        summary.update(summary_only=True, fold_details_in_archive=True)
        view["negative_secondary_comparisons"] = [summary]
        view["adverse_comparisons_visible"] = 1
        selected = [first["source_index"]]
    view["visible_comparisons_with_fold_details_omitted"] = len(selected)

    def fits(value):
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False)) <= limit

    if not fits(view) and latest:
        latest.pop("code_identity", None)
        latest["code_identity_in_archive"] = True
    if not fits(view) and latest:
        for key in ("child_record_sha256", "parent_record_sha256"):
            latest.pop(key, None)
        latest["record_hashes_in_archive"] = True
    if not fits(view):
        for key in ("history_sha256", "research_results_sha256"):
            view.pop(key, None)
        view["source_hashes_in_archive"] = True
    if not fits(view):
        raise MemoryCapacityError("limit cannot hold the protected exact latest LLM parent comparison",
                                  len(json.dumps(view, ensure_ascii=False, allow_nan=False)))
    for row in ordered:
        for narrow in (False, True):
            trial = copy.deepcopy(view)
            replacement = _compact_comparison(row, narrow=narrow)
            if row["source_index"] in selected:
                index = next(i for i, r in enumerate(trial["negative_secondary_comparisons"])
                             if r["source_index"] == row["source_index"])
                trial["negative_secondary_comparisons"][index] = replacement
            else:
                trial["negative_secondary_comparisons"].append(replacement)
            # Reserve the final SHA and count changes before admission.
            trial["omitted_adverse"]["identity_sha256"] = "0" * 64
            trial["adverse_comparisons_visible"] = len(selected) + int(row["source_index"] not in selected)
            trial["visible_comparisons_with_fold_details_omitted"] = sum(
                r.get("summary_only", False) for r in trial["negative_secondary_comparisons"])
            if fits(trial):
                view = trial
                if row["source_index"] not in selected:
                    selected.append(row["source_index"])
                break
    omitted = [{"source_index": r["source_index"], "trial_id": r["trial_id"], "result_sha256": r["result_sha256"]}
               for r in adverse if r["source_index"] not in selected]
    view["adverse_comparisons_visible"] = len(selected)
    view["all_adverse_comparisons_visible"] = not omitted
    view["omitted_adverse"].update(count=len(omitted), identity_sha256=sha256(omitted))
    trial = copy.deepcopy(view)
    trial["omitted_adverse"]["identities"] = omitted
    if fits(trial):
        view = trial
    if not fits(view):
        raise MemoryCapacityError("limit cannot hold mandatory memory hashes and latest comparison",
                                  len(json.dumps(view, ensure_ascii=False, allow_nan=False)))
    return view


def compact_research_memory(history, research_results, parent_ids=(), *, current):
    """Find a feasible smaller view, bounded by an already valid memory view.

    Call lazily under context pressure. Only capacity failures are recoverable;
    malformed/nonfinite evidence must still fail strict canonical serialization.
    The current view is a safe endpoint, with its existing exact omission ledger.
    """
    maximum = max(1600, len(json.dumps(current, ensure_ascii=False, allow_nan=False)))
    limit = 1600
    for attempt in range(8):
        try:
            return research_memory(history, research_results, parent_ids, limit=limit)
        except MemoryCapacityError as error:
            if limit >= maximum:
                break
            # Measure the mandatory view instead of assuming all exact IDs,
            # float representations and adverse criteria fit a fixed minimum.
            limit = min(maximum, max(error.required_characters + 8,
                                     limit + 32 * (2 ** attempt)))
    return copy.deepcopy(current)


def compact_code_inspection(page, maximum=1500):
    """Bound an exact page without treating a source prefix as the full code.

    Code text is retained verbatim; trimming recalculates page hash, offsets and
    continuation. Hashes refer to UTF-8 source bytes, never to reconstructed code.
    """
    value = copy.deepcopy(page)
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 700:
        raise ValueError("Code inspection budget must be >=700 characters")
    if len(json.dumps(value, ensure_ascii=False)) <= maximum:
        return value
    full = value.get("code")
    value = {k: value[k] for k in ("available", "trial_id", "reason", "code_identity", "source_sha256",
        "recorded_reference_sha256", "reference_matches_source", "source_characters", "total_lines",
        "start_line", "start_column", "start_offset", "source_reconstructed", "feature_delta") if k in value}
    value["delivery_truncated"] = True
    if not isinstance(full, str):
        value["code"] = None
        return value
    # Numeric metadata stays useful, but verbose metadata must not displace code.
    if len(json.dumps(value, ensure_ascii=False)) > maximum - 400:
        delta = value.pop("feature_delta", {})
        value["feature_delta_sha256"] = sha256(delta)
        value["feature_delta_omitted"] = True
    start = page.get("start_offset", 0)
    def prefix(count):
        result = copy.deepcopy(value)
        text = full[:count]
        line, column = page.get("start_line", 1), page.get("start_column", 0)
        for piece in text.splitlines(keepends=True):
            if piece.endswith(("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")):
                line, column = line + 1, 0
            else:
                column += len(piece)
        # A cut immediately between CR and LF must continue on the same line.
        if text.endswith("\r") and len(full) > count and full[count] == "\n":
            line -= 1
            column = (page.get("start_column", 0) if line == page.get("start_line", 1) else 0) + len(text.rsplit("\n", 1)[-1])
        result.update(code=text, page_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            end_offset=start + count, truncated=start + count < page.get("source_characters", start + len(full)),
            continuation={"start_line": line, "start_column": column})
        if not result["truncated"]:
            result["continuation"] = None
        return result
    low, high = 0, len(full)
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(prefix(middle), ensure_ascii=False)) <= maximum:
            low = middle
        else:
            high = middle - 1
    result = prefix(low)
    if len(json.dumps(result, ensure_ascii=False)) > maximum:
        result = {"available": False, "code": None, "reason": "source_page_exceeds_delivery_budget",
                  "source_sha256": page.get("source_sha256"), "page_sha256": page.get("page_sha256"),
                  "source_reconstructed": False, "truncated": True,
                  "continuation": {"start_line": page.get("start_line", 1), "start_column": page.get("start_column", 0)}}
    return result


def inspect_generated_code(record, start_line=1, max_lines=40, chars=1600, *, start_column=0):
    """Exact source page; chars limits code text, not the metadata envelope.

    Line/column offsets count Unicode characters. SHA-256 hashes UTF-8 bytes.
    start_column supports continuation through a single line longer than chars.
    No source reconstruction, path lookup, execution or target access occurs.
    """
    for name, value, lower in (("start_line", start_line, 1), ("start_column", start_column, 0),
                               ("max_lines", max_lines, 1), ("chars", chars, 1)):
        if not isinstance(value, int) or isinstance(value, bool) or value < lower:
            raise ValueError(f"{name} must be an integer >={lower}")
    source = _code(record)
    identity = _code_identity(record)
    if source is None:
        return {"available": False, "trial_id": record.get("trial_id"), "reason": "exact_source_not_stored_in_record",
                "code_identity": identity, "code": None, "source_reconstructed": False}
    lines = source.splitlines(keepends=True)
    total_lines = len(lines)
    if start_line > total_lines + 1 or (start_line == total_lines + 1 and start_column):
        raise ValueError("start position is outside exact source")
    if start_line <= total_lines and start_column > len(lines[start_line - 1]):
        raise ValueError("start_column exceeds line length")
    max_lines, chars = min(max_lines, 200), min(chars, 16000)
    offset = sum(map(len, lines[:start_line - 1])) + start_column
    end_by_lines = sum(map(len, lines[:start_line - 1 + max_lines]))
    end = min(len(source), end_by_lines, offset + chars)
    page = source[offset:end]
    next_line, next_column, consumed = 1, 0, 0
    for line in lines:
        if consumed + len(line) > end:
            next_column = end - consumed
            break
        consumed += len(line)
        next_line += 1
    metadata = record.get("metadata") or {}
    feature_delta = record.get("feature_delta", metadata.get("feature_delta"))
    features = metadata.get("features") or {}
    summary = {k: features[k] for k in ("n_input_features", "n_output_features", "n_categorical_features") if k in features}
    summary.update({k: record[k] for k in ("feature_requested", "feature_executed", "feature_applied", "feature_cached") if k in record})
    if isinstance(feature_delta, dict):
        summary["recorded_delta"] = {str(k)[:80]: v for k, v in list(feature_delta.items())[:12]
                                      if v is None or isinstance(v, (bool, int, float))}
    summary["recorded_delta_available"] = isinstance(feature_delta, dict)
    summary["scope"] = "Recorded metadata; input/output counts are not causal feature utility."
    return {"available": True, "trial_id": record.get("trial_id"), "source_sha256": identity["source_sha256"],
            "recorded_reference_sha256": identity["recorded_reference_sha256"],
            "reference_matches_source": identity["reference_matches_source"],
            "page_sha256": hashlib.sha256(page.encode("utf-8")).hexdigest(), "source_characters": len(source),
            "total_lines": total_lines, "start_line": start_line, "start_column": start_column,
            "start_offset": offset, "end_offset": end, "code": page, "truncated": end < len(source),
            "continuation": {"start_line": next_line, "start_column": next_column} if end < len(source) else None,
            "applied_limits": {"max_lines": max_lines, "chars": chars}, "feature_delta": summary,
            "source_reconstructed": False}
