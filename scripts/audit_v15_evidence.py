#!/usr/bin/env python3
"""Independently replay completed v15 inner evidence, never opening outer labels.

Safe to rerun while the frozen suite progresses: only completed run receipts are
audited. This script imports no release, runner or model implementation, fits no
model, calls no API, and reads no pickle. Input labels come exclusively from the
provided task train.csv. Reference inner predictions were not retained by the
frozen runner; their recorded scores are not presented as independently replayed.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t
from sklearn.metrics import log_loss, ndcg_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-10


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def equal(a, b, tolerance=TOLERANCE):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance
    return type(a) is type(b) and a == b


def normalized_numbers(value):
    if isinstance(value, dict):
        return {key: normalized_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def exact_fingerprint(candidate):
    keys = ("family", "params", "features", "target_transform", "class_weight_power", "feature_code", "feature_request")
    value = {k: candidate[k] for k in keys if k in candidate
             and not (k == "feature_request" and candidate.get("feature_code"))}
    return hashlib.sha256(canonical(value).encode()).hexdigest()[:16]


def query_metrics(truth, prediction, groups, cutoff):
    """Independent task NDCG: exponential gains, mean ties, equal query weights."""
    truth, prediction, groups = np.asarray(truth, float), np.asarray(prediction, float).reshape(-1), np.asarray(groups)
    if len(truth) != len(prediction) or not np.isfinite(prediction).all():
        raise ValueError("Invalid stored ranking predictions")
    scores, informative = [], []
    for group in pd.unique(groups):
        ix = np.flatnonzero(groups == group)
        gains = np.exp2(truth[ix]) - 1.
        scores.append(1. if len(ix) == 1 or not gains.any() else float(ndcg_score(
            gains[None, :], prediction[ix][None, :], k=cutoff, ignore_ties=False)))
        informative.append(len(ix) > 1 and bool(np.ptp(truth[ix]) > 0))
    return np.asarray(scores), np.asarray(informative)


def query_normalize(prediction, groups):
    prediction, groups = np.asarray(prediction, float).reshape(-1), np.asarray(groups)
    normalized = np.empty_like(prediction)
    for group in pd.unique(groups):
        ix = np.flatnonzero(groups == group)
        normalized[ix] = rankdata(prediction[ix], method="average") / len(ix)
    return normalized


def scorer(meta, profile, train, valid):
    task, metric = meta["task_type"], meta["metric"]
    if task == "anomaly_detection":
        return lambda prediction: None
    truth = train[meta["target"]].to_numpy()[valid]
    if task == "classification":
        classes = [row["class_label"] for row in profile["target_summary"]["class_counts"]]
        mapping = {str(label): index for index, label in enumerate(classes)}
        truth = np.asarray([mapping[str(value)] for value in truth], dtype=int)
    groups = train[meta["group_column"]].to_numpy()[valid] if task == "ranking" else None

    def score(prediction):
        pred = np.asarray(prediction, float)
        if len(pred) != len(truth) or not np.isfinite(pred).all():
            raise ValueError("Invalid saved validation prediction")
        if task == "regression" and metric == "rmse":
            return float(np.sqrt(np.mean((truth.astype(float) - pred.reshape(-1)) ** 2)))
        if task == "classification":
            if pred.ndim == 1:
                pred = np.eye(len(classes))[pred.astype(int)]
            if pred.shape != (len(truth), len(classes)):
                raise ValueError("Classification probability shape mismatch")
            pred = np.clip(pred, 0., 1.)
            pred = pred / pred.sum(axis=1, keepdims=True)
            if metric == "roc_auc":
                return float(roc_auc_score(truth, pred[:, 1]))
            if metric == "log_loss":
                return float(log_loss(truth, pred, labels=np.arange(len(classes))))
        if task == "ranking":
            cutoff = int(re.search(r"(\d+)$", metric).group(1))
            return float(query_metrics(truth, pred, groups, cutoff)[0].mean())
        raise ValueError("No independent replay for this metric: " + metric)
    return score


def summarize(checks):
    for key, value in checks.items():
        if isinstance(value, np.bool_):
            checks[key] = bool(value)
    return {"passed": all(value is True for value in checks.values()),
            "failed_checks": [key for key, value in checks.items() if value is not True]}


def fact_value(fact_id, records):
    identity, field = fact_id.split(":", 1)
    row = records[identity]
    if field.startswith("parent_comparison."):
        parent_id = row["candidate"]["parent_id"]
        return parent_id if field.endswith("parent_id") else row["utility"] - records[parent_id]["utility"]
    path = field.split(".")
    if path[0] in {"anomaly", "paired_queries", "query_error_summary"}:
        path.insert(0, "diagnostics")
    for key in path:
        row = row[key]
    return row


def audit_feedback(events, records, report, mode):
    indexed = {row["trial_id"]: row for row in records}
    requests = [event for event in events if event.get("event") == "request"]
    successful = [event for event in events if event.get("event") == "response" and event.get("status") == "ok"]
    lookup, checks, details = {}, {}, []
    for request in requests:
        lookup[(request.get("call"), request.get("request_sha256"))] = request
        evidence = request.get("evidence_summary", {})
        item = {"call": request.get("call"), "purpose": request.get("purpose"), "checks": {}}
        for visible in evidence.get("trial_evidence", []):
            row = indexed.get(visible.get("trial_id"))
            item["checks"]["trial_" + str(visible.get("trial_id"))] = row is not None and all(
                equal(visible[key], row.get(key)) for key in ("status", "score", "utility") if key in visible)
        for comparison in evidence.get("parent_comparisons", []):
            parent, child = indexed.get(comparison.get("parent_id")), indexed.get(comparison.get("child_id"))
            item["checks"]["comparison_" + str(comparison.get("child_id"))] = bool(parent and child) and all((
                equal(comparison.get("parent_score"), parent.get("score")),
                equal(comparison.get("child_score"), child.get("score")),
                equal(comparison.get("utility_delta"), child["utility"] - parent["utility"])))
        facts = evidence.get("observed_facts")
        if facts is not None:
            item["checks"]["catalog_hash"] = hashlib.sha256(canonical(facts).encode()).hexdigest() == evidence.get("observed_facts_sha256")
            for fact in facts:
                try:
                    matches = equal(fact["value"], fact_value(fact["fact_id"], indexed), tolerance=1e-6)
                except (KeyError, TypeError, ValueError):
                    matches = False
                item["checks"]["fact_" + str(fact.get("fact_id"))] = matches
        # Saved summaries contain only visible scalar observations. Structural
        # split metadata can mention confirmation; outcome fields must not.
        encoded = canonical(evidence)
        item["checks"]["no_confirmation_outcomes_in_evidence"] = not any(term in encoded for term in (
            "reserved_confirmation_queries", "query_t_interval", "proposal_weights_locked_before_labels",
            "confirmation_score", "confirmation_pred", "y_confirmation", "confirmation_decision"))
        item.update(summarize(item["checks"]))
        details.append(item)
    claims = []
    for row in records:
        audit = row.get("evidence_audit")
        if not audit:
            continue
        request = lookup.get((audit.get("call"), audit.get("request_sha256")))
        catalog = (request or {}).get("evidence_summary", {}).get("observed_facts", [])
        known = {fact["fact_id"]: fact["value"] for fact in catalog}
        declared = row["candidate"].get("evidence_claims", [])
        checked = {"request_found": request is not None,
                   "catalog_hash_matches_audit": request is not None and audit.get("observed_facts_sha256") == request.get("evidence_summary", {}).get("observed_facts_sha256"),
                   "claims_present_when_catalog_nonempty": bool(declared) or not catalog,
                   "claims_visible_and_matching": all(claim.get("fact_id") in known and equal(
                       claim.get("value"), known[claim["fact_id"]], tolerance=1e-6) for claim in declared)}
        claims.append({"trial_id": row["trial_id"], "checks": checked, **summarize(checked)})
    checks["recorded_feedback_matches_measurements"] = all(item["passed"] for item in details)
    checks["audited_claims_bound_to_visible_request"] = all(item["passed"] for item in claims)
    checks["api_counts_match_report"] = (len(requests) == report.get("llm_usage", {}).get("calls", 0)
        and len(successful) == report.get("llm_usage", {}).get("successful_calls", 0))
    if mode != "adaptive":
        checks["offline_has_no_requests"] = not requests
    return {"checks": checks, **summarize(checks), "requests": details, "claims": claims,
            "request_count": len(requests), "successful_calls": len(successful),
            "limitation": "Audits persisted request evidence and hashes, not raw complete provider payloads or free-form hypothesis truth."}


def selected_code_ancestry(trials, members):
    """Separate direct proposal origin from inherited code and parent lineage.

    A code match requires exact bytes from an earlier (or the same) actually
    trained LLM-origin trial whose generated features were applied. A later
    matching LLM experiment cannot retrospectively receive credit. Matching
    source code establishes code provenance, never a causal quality gain.
    """
    indexed = {row["trial_id"]: row for row in trials}
    positions = {row["trial_id"]: i for i, row in enumerate(trials)}
    sources = {}
    for row in trials:
        code = row.get("candidate", {}).get("feature_code")
        if (isinstance(code, str) and code and row.get("origin") == "llm"
                and row.get("training_completed") is True and row.get("feature_applied") is True):
            key = hashlib.sha256(code.encode("utf-8")).hexdigest()
            sources.setdefault(key, []).append(row["trial_id"])
    details = []
    for member in members:
        identity = member["trial_id"]
        original = indexed.get(identity, {})
        code = original.get("candidate", {}).get("feature_code")
        key = hashlib.sha256(code.encode("utf-8")).hexdigest() if isinstance(code, str) and code else None
        prior_sources = [source for source in sources.get(key, [])
                         if positions[source] <= positions.get(identity, -1)
                         and indexed[source]["candidate"]["feature_code"] == code]
        chain, lineage_valid, current = [], identity in indexed, identity
        while current:
            if current not in indexed or current in chain:
                lineage_valid = False
                break
            chain.append(current)
            parent = indexed[current].get("candidate", {}).get("parent_id")
            if parent and (parent not in positions or positions[parent] >= positions[current]):
                lineage_valid = False
                break
            current = parent
        llm_lineage = [node for node in chain if indexed[node].get("origin") == "llm"]
        first_source = prior_sources[0] if prior_sources else None
        details.append({"trial_id": identity, "weight": member["weight"],
            "direct_origin": original.get("origin"), "direct_llm_origin": original.get("origin") == "llm",
            "feature_code_sha256": key, "earliest_trained_llm_code_source": first_source,
            "all_prior_trained_llm_exact_code_sources": prior_sources,
            "exact_llm_code_match": bool(prior_sources),
            "exact_llm_code_descendant": bool(prior_sources) and first_source != identity,
            "parent_chain": chain, "parent_chain_valid": lineage_valid,
            "llm_parent_chain_ids": llm_lineage,
            "has_llm_parent_ancestor": any(node != identity for node in llm_lineage)})
    def weight(field):
        return float(math.fsum(row["weight"] for row in details if row[field]))
    checks = {"all_selected_trial_ids_found": all(member["trial_id"] in indexed for member in members),
              "all_parent_chains_valid": all(row["parent_chain_valid"] for row in details),
              "selected_weights_sum_one": abs(math.fsum(row["weight"] for row in details) - 1.) < TOLERANCE}
    return {"checks": checks, **summarize(checks), "members": details,
            "direct_llm_origin_weight": weight("direct_llm_origin"),
            "exact_llm_code_weight": weight("exact_llm_code_match"),
            "exact_llm_code_descendant_weight": weight("exact_llm_code_descendant"),
            "llm_parent_ancestor_weight": weight("has_llm_parent_ancestor"),
            "llm_parent_chain_weight_including_self": float(math.fsum(row["weight"] for row in details if row["llm_parent_chain_ids"])),
            "interpretation": "Weights of selected score-producing members, not fractions of predictive quality or causal effects. Direct origin and inherited code are distinct and overlap; never add these weights together.",
            "scope": "Exact code bytes map only to earlier/same trained LLM trials with feature_applied=true. Parent links are checked separately; unrelated later matching code receives no attribution."}


def ranking_gate(meta, train, valid, confirmation, successes, predictions, confirmation_predictions, selection, task, profile):
    guard = selection.get("selection_guard", {})
    if not guard or guard.get("kind") != "single_reserved_query_confirmation":
        return {"status": "legacy_unavailable", "passed": True,
                "limitation": "Prior release does not implement a reserved confirmation gate; no such protection claimed."}
    checks = {"labels_not_used_for_search_flag": guard.get("confirmation_used_for_search") is False,
              "clean_baseline_declared": guard.get("clean_initial_baseline") is True}
    baseline_id = guard.get("baseline_trial_id")
    indexed = {row["trial_id"]: row for row in successes}
    baseline = indexed.get(baseline_id, {})
    checks["baseline_is_clean_initial_recipe"] = bool(baseline) and baseline.get("origin") == "builtin" and not any(
        baseline.get("candidate", {}).get(key) for key in ("feature_code", "feature_request", "parent_id"))
    weights = np.asarray(guard.get("proposal_weights_locked_before_labels", []), float)
    checks["locked_weights_valid"] = len(weights) == len(successes) and bool(np.isfinite(weights).all()) and bool(np.all(weights >= 0)) and abs(weights.sum() - 1) < TOLERANCE
    wanted = [row["trial_id"] for weight, row in zip(weights, successes) if weight > 1e-8]
    checks["locked_member_ids_match"] = wanted == guard.get("proposal_trial_ids")
    # Static audit of the exact hash-verified frozen engine; no release import.
    source = (task / "frankenml_engine.py").read_text()
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Engine")
    select = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "select")
    run = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    confirm_calls = [node for node in ast.walk(select) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ranking_confirmation_decision"]
    finalize_positions = [i for i, node in enumerate(run.body) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "finalize"]
    after = run.body[finalize_positions[-1] + 1:] if finalize_positions else run.body
    checks["frozen_select_has_one_confirmation_call_site"] = len(confirm_calls) == 1
    checks["frozen_select_locks_repeated_finalization"] = "_ranking_selection_lock" in ast.unparse(select) and "further adaptive selection is forbidden" in source
    checks["frozen_run_has_no_planner_after_finalize"] = bool(finalize_positions) and not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"_ask", "_coding_candidate", "propose", "propose_code", "code_features"}
        for statement in after for node in ast.walk(statement))
    checks["worker_payload_has_no_confirmation_labels"] = not any(
        isinstance(node, ast.Constant) and node.value == "y_confirmation" for node in ast.walk(cls))
    summary = profile.get("target_summary", {})
    checks["planner_target_summary_is_search_training_only"] = summary.get("scope") == "search_training_only"
    missing = [identity for identity in [baseline_id] + wanted if identity not in confirmation_predictions]
    if missing or not len(confirmation) or not checks["locked_weights_valid"]:
        return {"status": "incomplete", "checks": checks, **summarize(checks), "missing_confirmation_predictions": missing,
                "limitation": "Cannot independently replay the gate without all stored confirmation arrays."}
    groups = train[meta["group_column"]].to_numpy()
    truth = train[meta["target"]].to_numpy()
    cutoff = int(re.search(r"(\d+)$", meta["metric"]).group(1))
    challenger = sum(weight * confirmation_predictions[row["trial_id"]]
                     for weight, row in zip(weights, successes) if weight > 1e-8)
    child, informative = query_metrics(truth[confirmation], challenger, groups[confirmation], cutoff)
    parent, _ = query_metrics(truth[confirmation], confirmation_predictions[baseline_id], groups[confirmation], cutoff)
    delta = child - parent
    se = float(np.std(delta, ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None
    margin = float(student_t.ppf(.95, len(delta) - 1)) * se if se is not None else None
    interval = [float(delta.mean() - margin), float(delta.mean() + margin)] if margin is not None else None
    recomputed = {"candidate_score": float(child.mean()), "baseline_score": float(parent.mean()),
                  "queries": len(delta), "mean_delta": float(delta.mean()), "standard_error": se,
                  "informative_queries": int(informative.sum()), "improved_queries": int((delta > 1e-12).sum()),
                  "worsened_queries": int((delta < -1e-12).sum()), "unchanged_queries": int((np.abs(delta) <= 1e-12).sum()),
                  "accepted": bool(informative.sum() >= 10 and interval is not None and interval[0] > 1e-5)}
    decision = guard.get("decision", {})
    checks["exactly_one_comparison_declared"] = decision.get("comparison_count") == 1
    checks["decision_fields_recomputed"] = all(equal(value, decision.get(key)) for key, value in recomputed.items())
    checks["query_uncertainty_interval_recomputed"] = interval is not None and bool(np.allclose(interval, decision.get("query_t_interval", []), rtol=0, atol=TOLERANCE))
    valid_challenger = sum(weight * predictions[row["trial_id"]] for weight, row in zip(weights, successes) if weight > 1e-8)
    proposal_search_score = float(query_metrics(truth[valid], valid_challenger, groups[valid], cutoff)[0].mean())
    checks["locked_proposal_search_score_recomputed"] = equal(proposal_search_score, guard.get("proposal_search_score"))
    final_weights = weights if recomputed["accepted"] else np.asarray([float(row["trial_id"] == baseline_id) for row in successes])
    checks["final_weights_follow_gate"] = bool(np.allclose(final_weights, selection.get("weights", []), rtol=0, atol=TOLERANCE))
    return {"status": "replayed", "checks": checks, **summarize(checks), "recomputed": {**recomputed, "query_t_interval": interval},
            "baseline_trial_id": baseline_id, "proposal_trial_ids": wanted,
            "limitation": "One-call static control flow and persisted decision are audited. No independent runtime label-access instrumentation was recorded."}


def audit_run(protocol, protocol_path, mode, name, archives):
    case = protocol["cases"][name]
    meta, settings = case["metadata"], protocol["settings"]
    folder = protocol_path.parent / "runs" / mode / name
    result = read(folder / "result.json")
    task = (folder / "task").resolve()
    report = read(task / "frankenml_report.json")
    work = Path(report["run_directory"]).resolve()
    if not work.is_relative_to(task):
        raise ValueError("Run directory escaped its isolated task")
    profile = read(work / "profile.json")
    trials = read(work / "trials.json")
    refits = read(work / "refits.json")
    events = jsonl(work / "llm_events.jsonl")
    engine_events = jsonl(work / "events.jsonl")
    with np.load(work / "split.npz", allow_pickle=False) as split:
        fit, valid = split["train_idx"], split["valid_idx"]
        confirmation = split["confirmation_idx"] if "confirmation_idx" in split.files else np.asarray([], dtype=np.int64)
    # Explicitly read only the isolated, provided training table. Never follow
    # evaluator_path, source_files or any outer label metadata pointer.
    train = pd.read_csv(task / "data/train.csv", dtype={key: str for key in meta.get("id_columns", [])})
    replay = scorer(meta, profile, train, valid)
    archive_key = "previous" if mode == "previous_offline" else "current"
    archive = archives[archive_key]
    split_hash = hashlib.sha256(b"".join(np.asarray(part, np.int64).tobytes() for part in (fit, valid, confirmation))).hexdigest()
    checks = {"run_receipt_complete": result.get("completed") is True,
              "runner_protocol_checks_passed": result.get("passed_pre_outer") is True,
              "protocol_hash_matches": result.get("protocol_sha256") == digest(protocol_path),
              "archive_hash_matches": result.get("archive_sha256") == archive["sha256"] and archive["unchanged"],
              "sources_match_frozen_archive": all((task / file).read_bytes() == content for file, content in archive["files"].items()),
              "provided_inputs_unchanged": all(digest(task / file) == checksum for file, checksum in case["input_sha256"].items() if file != "metadata.json"),
              "outer_labels_declared_closed": result.get("outer_labels_opened") is False,
              "split_report_matches_arrays": split_hash == report.get("split_hash"),
              "row_partitions_disjoint_and_complete": np.array_equal(np.sort(np.concatenate((fit, valid, confirmation))), np.arange(len(train))),
              "selection_matches_saved_report": read(work / "selection.json") == report.get("selection"),
              "submission_checksum_matches": digest(task / "submission.csv") == result.get("submission_sha256"),
              "mode_matches_llm_enablement": report.get("llm_enabled") == (mode == "adaptive" and case.get("llm_eligible", True))}
    if meta["task_type"] == "ranking":
        group = train[meta["group_column"]].to_numpy()
        sets = [set(group[part]) for part in (fit, valid, confirmation)]
        checks["all_query_partitions_disjoint"] = not any(sets[i] & sets[j] for i in range(3) for j in range(i))
        if len(confirmation):
            summary = profile["target_summary"]
            values = train[meta["target"]].to_numpy(float)[fit]
            checks["llm_profile_target_moments_exclude_confirmation"] = all((
                equal(summary.get("mean"), float(values.mean())), equal(summary.get("std"), float(values.std()))))
    indexed = {row["trial_id"]: row for row in trials}
    positions = {row["trial_id"]: i for i, row in enumerate(trials)}
    predictions, confirmation_predictions, details, missing = {}, {}, [], []
    for record in trials:
        identity, candidate = record["trial_id"], record["candidate"]
        directory = work / "trials" / identity
        item_checks = {"candidate_record_matches": read(directory / "candidate.json") == candidate,
                       "exact_fingerprint_matches": exact_fingerprint(candidate) == record.get("fingerprint"),
                       "split_matches": record.get("split_hash") == split_hash}
        parent = candidate.get("parent_id")
        if parent:
            item_checks["parent_precedes_child"] = parent in positions and positions[parent] < positions[identity]
        if candidate.get("feature_code"):
            item_checks["generated_code_bytes_match"] = (directory / "features.py").read_text() == candidate["feature_code"]
        if record.get("effective_config") is not None:
            semantic = hashlib.sha256(canonical(normalized_numbers(record["effective_config"])).encode()).hexdigest()[:16]
            item_checks["semantic_hash_matches_saved_effective_config"] = semantic == record.get("semantic_fingerprint")
        if (directory / "request.json").is_file():
            request = read(directory / "request.json")
            item_checks["worker_recipe_matches"] = request["candidate"] == {k: v for k, v in candidate.items() if k != "feature_code"}
            item_checks["worker_controls_match"] = request.get("seed") == settings["seed"] and request.get("threads") == settings["threads"] and request.get("metric") == meta["metric"]
        item = {"trial_id": identity, "status": record["status"], "origin": record.get("origin"), "checks": item_checks,
                "semantic_audit": "saved_effective_config_hash" if record.get("effective_config") is not None else "unavailable_in_legacy_release"}
        if record["status"] == "ok":
            item_checks.update(training_confirmed=record.get("training_completed") is True,
                               training_rows_match=record.get("actual_training_rows") == len(fit),
                               training_target_rows_match=record.get("actual_training_target_rows") == (0 if meta["task_type"] == "anomaly_detection" else len(fit)),
                               validation_rows_match=record.get("actual_validation_rows") == len(valid))
            file = directory / "predictions.npz"
            if file.is_file():
                with np.load(file, allow_pickle=False) as saved:
                    pred = saved["valid_pred"]
                    if "confirmation_pred" in saved.files and len(confirmation):
                        confirmation_predictions[identity] = query_normalize(saved["confirmation_pred"], train[meta["group_column"]].to_numpy()[confirmation])
                if meta["task_type"] == "ranking":
                    pred = query_normalize(pred, train[meta["group_column"]].to_numpy()[valid])
                predictions[identity] = pred
                item_checks["validation_predictions_finite_aligned"] = len(pred) == len(valid) and bool(np.isfinite(pred).all())
                value = replay(pred)
                item.update(replayed_score=value, recorded_score=record.get("score"),
                            score_replay="unobservable_without_labels" if value is None else "recomputed")
                item_checks["score_matches"] = equal(value, record.get("score"))
                if value is not None:
                    item["absolute_metric_error"] = abs(value - record["score"])
                    item_checks["utility_direction_matches"] = equal(record.get("utility"), -value if meta["metric"] in {"rmse", "log_loss"} else value)
            else:
                missing.append(identity)
                item["score_replay"] = "unavailable_missing_predictions"
            if meta["task_type"] == "anomaly_detection":
                item_checks["anomaly_quality_not_fabricated"] = record.get("score") is None and record.get("utility") == 0.
        else:
            item_checks["failure_reported"] = bool(record.get("error"))
        item.update(summarize(item_checks))
        details.append(item)
    checks["trial_evidence_consistent"] = all(item["passed"] for item in details)
    checks["all_successful_inner_prediction_arrays_present"] = not missing
    selection = report.get("selection", {})
    selected_file = work / "selected_predictions.npz"
    selection_replay = {"status": "unavailable_missing_predictions"}
    if selected_file.is_file():
        with np.load(selected_file, allow_pickle=False) as saved:
            selected = saved["valid_pred"]
            checks["selection_validation_indices_match"] = np.array_equal(saved["valid_idx"], valid)
        value = replay(selected)
        checks["selected_inner_metric_recomputed"] = equal(value, selection.get("score"))
        selection_replay = {"status": "unobservable_without_labels" if value is None else "recomputed", "score": value,
                            "reported_score": selection.get("score")}
    else:
        checks["selected_prediction_arrays_present"] = False
    feedback = audit_feedback(events, trials, report, mode)
    checks["llm_feedback_evidence_consistent"] = feedback["passed"]
    successes = [row for row in trials if row["status"] == "ok"]
    gate = None
    if meta["task_type"] == "ranking":
        gate = ranking_gate(meta, train, valid, confirmation, successes, predictions,
                            confirmation_predictions, selection, task, profile)
        checks["ranking_gate_consistent"] = gate["passed"] and (mode == "previous_offline" or gate["status"] == "replayed")
    refit_index = {row["trial_id"]: row for row in refits}
    selected_refits = []
    for member in report.get("submission_provenance", {}).get("members", []):
        row = refit_index.get("refit_" + member["trial_id"], {})
        fit_checks = {"full_refit_completed": row.get("status") == "ok" and row.get("training_completed") is True,
                      "all_training_rows_used": row.get("actual_training_rows") == len(train),
                      "training_target_rows_correct": row.get("actual_training_target_rows") == (0 if meta["task_type"] == "anomaly_detection" else len(train)),
                      "feature_code_preserved_during_refit": row.get("candidate", {}).get("feature_code") == indexed[member["trial_id"]]["candidate"].get("feature_code"),
                      "evidence_hash_matches": digest(work / "refits" / ("refit_" + member["trial_id"]) / "evidence.json") == member.get("fit_evidence_sha256")}
        selected_refits.append({"trial_id": member["trial_id"], "weight": member["weight"], "checks": fit_checks, **summarize(fit_checks)})
    checks["selected_refits_consistent"] = bool(selected_refits) and all(row["passed"] for row in selected_refits)
    checks["selected_weights_sum_one"] = abs(sum(row["weight"] for row in selected_refits) - 1.) < TOLERANCE
    ancestry = selected_code_ancestry(trials, selected_refits)
    checks["selected_code_ancestry_consistent"] = ancestry["passed"]
    reported_direct = result.get("llm_audit", {}).get("selected_llm_weight")
    if reported_direct is not None:
        checks["frozen_selected_llm_weight_means_direct_origin_only"] = equal(reported_direct, ancestry["direct_llm_origin_weight"])
    # The engine has an independent event clock; use it to check completed
    # refits follow search, without comparing incompatible provider durations.
    search_positions = [i for i, row in enumerate(engine_events) if row.get("event") in {"trial_complete", "trial_failed"}]
    refit_positions = [i for i, row in enumerate(engine_events) if row.get("event") == "refit_complete"]
    checks["refits_follow_all_search_trials"] = bool(refit_positions) and (not search_positions or min(refit_positions) > max(search_positions))
    return {"mode": mode, "case": name, "checks": checks, **summarize(checks),
            "trial_evidence": details, "score_replays": sum(item.get("score_replay") == "recomputed" for item in details),
            "maximum_metric_error": max((item.get("absolute_metric_error", 0.) for item in details), default=0.),
            "missing_prediction_arrays": missing, "selection_replay": selection_replay,
            "feedback": feedback, "ranking_gate": gate, "selected_refits": selected_refits,
            "selected_code_ancestry": ancestry,
            "direct_llm_origin_weight": ancestry["direct_llm_origin_weight"],
            "exact_llm_code_weight": ancestry["exact_llm_code_weight"],
            "exact_llm_code_descendant_weight": ancestry["exact_llm_code_descendant_weight"],
            "llm_parent_ancestor_weight": ancestry["llm_parent_ancestor_weight"],
            "source_result_sha256": digest(folder / "result.json"), "split_hash": split_hash,
            "semantic_scope": "Checks saved effective-config hashes, not an independent reconstruction of every executor default."}, (fit, valid, confirmation)


def audit_references(protocol_path):
    protocol = read(protocol_path)
    rows = []
    for name, case in protocol["cases"].items():
        folder = protocol_path.parent / name
        if not (folder / "run_result.json").is_file():
            rows.append({"case": name, "status": "pending"})
            continue
        receipt, freeze = read(folder / "run_result.json"), read(folder / "prediction_freeze.json")
        meta, details = case["metadata"], freeze.get("details", {})
        checks = {"completed": receipt.get("completed") is True and freeze.get("completed") is True,
                  "protocol_hash_matches": receipt.get("protocol_sha256") == digest(protocol_path) == freeze.get("protocol_sha256"),
                  "outer_labels_declared_closed": receipt.get("outer_labels_opened") is False and freeze.get("outer_labels_opened") is False,
                  "prediction_hash_matches_freeze": digest(folder / "predictions.npz") == freeze.get("prediction_sha256"),
                  "primary_not_selected_using_outer": freeze.get("primary_selected_using_outer") is False,
                  "frozen_dependencies_unchanged": all(digest(file) == checksum for file, checksum in protocol["dependencies"].items())}
        candidates = details.get("candidates", [])
        if meta["task_type"] == "anomaly_detection":
            checks["primary_matches_preregistered_anomaly_recipe"] = freeze.get("primary_method") == case["recipe"]["primary_method"] and details.get("primary_fixed_before_fit") is True
            checks["anomaly_labels_not_used"] = details.get("labels_used_for_fit_or_selection") is False
            reason = "Anomaly quality is unobservable without evaluator-only labels."
        else:
            field = "inner_ndcg_at_10" if meta["task_type"] == "ranking" else "inner_score"
            measured = [row for row in candidates if isinstance(row.get(field), (int, float)) and math.isfinite(row[field])]
            chosen = (min if meta["metric"] in {"rmse", "log_loss"} else max)(measured, key=lambda row: row[field]) if measured else {}
            checks["primary_is_winner_of_recorded_inner_scores"] = chosen.get("method") == freeze.get("primary_method")
            reason = "Frozen reference runner saved outer predictions and inner scalar scores, but no inner prediction arrays; independent metric replay is unavailable."
        rows.append({"case": name, "status": "audited", "checks": checks, **summarize(checks),
                     "primary_method": freeze.get("primary_method"), "metric_replay": {"status": "unavailable", "reason": reason},
                     "reported_inner_scores": [{"method": row.get("method"), "score": row.get("inner_score", row.get("inner_ndcg_at_10"))} for row in candidates],
                     "outer_prediction_arrays_decoded": False})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "experiments/v15_holdout/agents/protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/v15_holdout/independent_evidence_audit.json")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    protocol_path, protocol = args.protocol.resolve(), read(args.protocol)
    archives = {}
    for key, filename, checksum in (("current", protocol["archive"], protocol["archive_sha256"]),
                                     ("previous", protocol["previous_archive"], protocol["previous_archive_sha256"])):
        with zipfile.ZipFile(filename) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
        archives[key] = {"sha256": checksum, "unchanged": digest(filename) == checksum, "files": files}
    runs, pending, paired = [], [], {}
    for mode in protocol["modes"]:
        for name in protocol["cases"]:
            receipt = protocol_path.parent / "runs" / mode / name / "result.json"
            if not receipt.is_file() or not read(receipt).get("completed"):
                pending.append(mode + "/" + name)
                continue
            try:
                row, split = audit_run(protocol, protocol_path, mode, name, archives)
                paired[(mode, name)] = split
                runs.append(row)
            except Exception as exc:
                # No table values or provider response text in failure reports.
                runs.append({"mode": mode, "case": name, "passed": False,
                             "audit_error": type(exc).__name__ + ": " + str(exc), "checks": {"audit_completed": False}})
    pairs = {}
    for name in protocol["cases"]:
        keys = [(mode, name) for mode in ("offline", "adaptive")]
        if all(key in paired for key in keys):
            pairs[name] = all(np.array_equal(a, b) for a, b in zip(*(paired[key] for key in keys)))
    reference_path = Path(protocol["reference_protocol"])
    references = audit_references(reference_path)
    frozen_reference = digest(reference_path) == protocol["reference_protocol_sha256"]
    passed = frozen_reference and all(row["passed"] for row in runs) and all(pairs.values()) and all(row.get("passed", True) for row in references)
    complete = not pending and all(row["status"] == "audited" for row in references)
    output = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Independent inner-evidence audit of completed frozen runs only. Supplied training labels are allowed; outer/evaluator arrays are never opened.",
              "complete": complete, "passed_so_far": passed, "passed": passed and complete,
              "pending_runs": pending, "protocol_sha256": digest(protocol_path),
              "reference_protocol_sha256": digest(reference_path), "reference_protocol_matches_frozen_agent_protocol": frozen_reference,
              "audit_script_sha256": digest(Path(__file__)), "archives": {k: {n: v[n] for n in ("sha256", "unchanged")} for k, v in archives.items()},
              "runs": runs, "references": references, "paired_current_inner_splits_identical": pairs,
              "replayed_trial_scores": sum(row.get("score_replays", 0) for row in runs),
              "evaluator_arrays_opened": False, "outer_prediction_arrays_decoded": False,
              "release_model_imports": False, "api_calls_made": 0, "retrained_models": 0,
              "limitations": ["This audits recorded evidence, not external predictive quality or Kaggle skill.",
                "Reference inner predictions were not saved; recorded reference scores cannot be independently recomputed.",
                "Prior-release trials lack effective configs and reserved ranking confirmation; missing legacy metadata is explicitly distinguished from a failed v15 check.",
                "A gate's static control flow and saved decision are checked, but runtime instrumentation of every label read was not recorded.",
                "Visible fact citations are checked; free-form hypotheses and causal reasoning remain unverified."]}
    output["limitations"].append("Frozen llm_audit.selected_llm_weight counts direct origin only. Builtin mutations can inherit LLM-written feature code; this audit reports exact code and parent ancestry separately, without interpreting weights as causal quality contribution.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"complete": complete, "passed_so_far": passed, "completed_runs": len(runs),
                      "pending_runs": len(pending), "replayed_trial_scores": output["replayed_trial_scores"],
                      "failed_runs": [{"mode": row["mode"], "case": row["case"], "failed_checks": row.get("failed_checks"),
                                       "audit_error": row.get("audit_error")} for row in runs if not row["passed"]]}))
    return 0 if passed and (complete or not args.require_complete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
