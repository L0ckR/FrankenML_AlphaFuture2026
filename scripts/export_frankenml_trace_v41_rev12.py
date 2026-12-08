#!/usr/bin/env python3
"""Export a bounded metadata snapshot to local Chrome Trace JSON.

No provider, data, prediction or model files are opened. Event payloads are never
copied recursively. Measured elapsed wall time is not training CPU time; a trace
cannot qualify a run. A separate strict observer supplies early-chain evidence.
The callable API permits an externally owned watcher; this module never starts
workers and never edits input artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

SCHEMA = "frankenml_metadata_trace_v1"
EVENTS = frozenset({"task_loaded", "trial_complete", "trial_failed", "trial_rejected", "refit_complete", "refit_publication_rejected",
    "screen_fit_complete", "screen_fit_failed", "llm_proposals", "llm_proposals_rejected", "llm_degraded",
    "llm_final_review", "llm_review_failed", "research_action_complete", "research_action_cached", "research_action_skipped",
    "family_transfer_action_compiled", "ensemble_action_compiled", "submission_written", "diagnostic_prior_written",
    "automatic_blend_primary_completed", "automatic_blend_deferred", "sequential_search_started", "sequential_search_stopped",
    "coding_phase_started", "coding_phase_failed", "coding_phase_skipped", "feature_module_checked", "finished"})
LLM_EVENTS = frozenset({"request", "request_context", "response", "error", "cancelled", "parse_error", "validation_error",
    "context_integrity_rejected", "context_budget_rejected", "semantic_admission_failure"})
CONTEXT_FAILURE_EVENTS = frozenset({"context_integrity_rejected", "context_budget_rejected"})
PURPOSES = frozenset({"planner", "review", "repair", "feature_hypothesis", "feature_coder", "feature_code_repair"})
CONTEXT_ERROR_TYPES = frozenset({"ValueError", "TypeError", "ContextPackingError"})
STATUSES = frozenset({"ok", "error", "failed", "FAIL", "PASS", "pending", "timeout", "cancelled", "unavailable", "rejected", "accepted"})
FAMILIES = frozenset({"lightgbm", "catboost", "xgboost", "tabm", "extra_trees", "linear", "histgb", "text_linear",
    "gaussian_nb", "linear_svm", "knn", "llm_ensemble", "kmeans", "minibatch_kmeans", "gaussian_mixture",
    "anomaly_ensemble", "isolation_forest", "ecod", "lof", "lightgbm_ranker", "catboost_ranker"})
TRIAL = re.compile(r"(?:t\d{3,}|refit(?:_t)?_?\d+|screen_\d+|research_\d+)(?:_[a-f0-9]{8,64})?\Z")
HASH = re.compile(r"[a-f0-9]{64}\Z")
NUMERIC = ("call", "retry", "score", "utility", "seconds", "elapsed_seconds", "best_iteration", "count",
    "accepted_count", "queued_count", "planning_round", "actual_training_rows", "actual_validation_rows")
FLAGS = ("worker_started", "training_started", "training_completed", "new_training_performed", "api_called")
FIT_EVENTS = frozenset({"trial_complete", "refit_complete", "screen_fit_complete"})


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def capacity_incomplete(value):
    if isinstance(value, dict):
        if (value.get("fit_capacity_complete") is False or value.get("cooperative_deadline_reached") is True
                or value.get("stop_reason") in ("deadline", "timeout", "time_budget_exhausted")):
            return True
        return any(capacity_incomplete(child) for child in value.values())
    return isinstance(value, list) and any(capacity_incomplete(child) for child in value)


def safe_fields(row):
    """No free-text values, arbitrary nested structures or paths can escape."""
    if not isinstance(row, dict): return {}
    clean = {key: row[key] for key in NUMERIC if finite(row.get(key))}
    clean.update({key: row[key] for key in FLAGS if type(row.get(key)) is bool})
    for key in ("trial_id", "parent_id"):
        if isinstance(row.get(key), str) and TRIAL.fullmatch(row[key]): clean[key] = row[key]
    for key in ("request_sha256", "payload_sha256", "wire_body_sha256"):
        if isinstance(row.get(key), str) and HASH.fullmatch(row[key]): clean[key] = row[key]
    if isinstance(row.get("status"),str) and row["status"] in STATUSES: clean["status"] = row["status"]
    if isinstance(row.get("family"),str) and row["family"] in FAMILIES: clean["family"] = row["family"]
    if row.get("origin") in ("builtin", "llm"): clean["origin"] = row["origin"]
    if isinstance(row.get("purpose"), str) and row["purpose"] in PURPOSES: clean["purpose"] = row["purpose"]
    if isinstance(row.get("error_type"), str) and row["error_type"] in CONTEXT_ERROR_TYPES: clean["error_type"] = row["error_type"]
    return clean


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out: raise ValueError("duplicate_key")
            out[key] = value
        return out
    def constant(_): raise ValueError("nonfinite_json")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def atomic_json(path, value):
    fd, temp = tempfile.mkstemp(prefix=".trace-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def export_snapshot(work_dir, output_dir, *, chain_report=None):
    work, out = Path(work_dir).resolve(), Path(output_dir).resolve()
    if out == work or work in out.parents:
        raise ValueError("Trace output must be outside the immutable run directory")
    out.mkdir(parents=True, exist_ok=True)
    owner = {"schema": SCHEMA, "source_directory_sha256": hashlib.sha256(str(work).encode()).hexdigest()}
    marker = out / ".trace_export_owner.json"
    if marker.exists():
        if strict_json(marker.read_bytes()) != owner: raise ValueError("Trace output is owned by another source")
    else:
        if (out / "trace.json").exists() or (out / "summary.json").exists():
            raise ValueError("Refusing to overwrite unowned trace files")
        with marker.open("x", encoding="utf-8") as stream: json.dump(owner, stream)
    anomalies, snapshots, raw_hashes = [], {}, {}

    def read(name, *, lines=False):
        path = work / name
        if not path.exists(): return []
        # A symlink must not repurpose an allowed metadata name as an external file.
        if path.is_symlink() or work not in path.resolve().parents:
            anomalies.append({"source": name, "kind": "metadata_path_rejected"}); return []
        try: raw = path.read_bytes()
        except OSError:
            anomalies.append({"source": name, "kind": "metadata_read_error"}); return []
        raw_hashes[name] = hashlib.sha256(raw).hexdigest()
        if lines:
            chunks = raw.splitlines(keepends=True)
            partial = bool(chunks and not chunks[-1].endswith(b"\n"))
            if partial: chunks.pop()
            rows = []
            for number, chunk in enumerate(chunks, 1):
                if not chunk.strip(): continue
                try:
                    row = strict_json(chunk)
                    if not isinstance(row, dict): raise ValueError("not_object")
                    rows.append(row)
                except (ValueError, UnicodeError):
                    anomalies.append({"source": name, "line": number, "kind": "malformed_complete_jsonl_line"})
            snapshots[name] = {"sha256": raw_hashes[name], "complete_records": len(rows), "trailing_partial_line_ignored": partial}
            return rows
        try: value = strict_json(raw)
        except (ValueError, UnicodeError):
            anomalies.append({"source": name, "kind": "malformed_json_snapshot"}); return []
        snapshots[name] = {"sha256": raw_hashes[name]}
        return value

    journal = read("events.jsonl", lines=True)
    llm = read("llm_events.jsonl", lines=True)
    trials = read("trials.json")
    research = read("research_results.json")
    if not isinstance(trials, list):
        anomalies.append({"source": "trials.json", "kind": "expected_list"}); trials = []
    if not isinstance(research, list):
        anomalies.append({"source": "research_results.json", "kind": "expected_list"}); research = []
    epoch_values = [row["wall_time"] for row in journal if finite(row.get("wall_time"))]
    epoch_values += [row["time"] for row in llm if finite(row.get("time"))]
    origin = min(epoch_values) if epoch_values else None
    trace, clock_counts, measured = [], {}, {"llm_elapsed_seconds": 0., "trial_wall_seconds": 0.,
        "refit_wall_seconds": 0., "screen_wall_seconds": 0., "research_action_wall_seconds_inclusive": 0.}
    counts = {"requests": 0, "responses_ok": 0, "responses_error": 0, "responses_cancelled": 0, "pending_calls": 0,
              "completed_physical_trials": 0, "capacity_incomplete_trials": 0, "execution_failure_events": 0,
              "quality_or_policy_rejection_events": 0, "refits_observed": 0, "fit_failure_events": 0,
              "context_integrity_rejection_events": 0, "context_budget_rejection_events": 0,
              "semantic_admission_failure_events": 0}
    epoch_ts = lambda value: (value-origin)*1e6

    def location(row, source):
        wall = row.get("wall_time") if source == "journal" else row.get("time")
        if finite(wall) and origin is not None: return 1, epoch_ts(wall), "unix_wall"
        if source == "journal" and finite(row.get("elapsed_seconds")):
            return 2, row["elapsed_seconds"]*1e6, "journal_relative_unaligned"
        return None

    def emit(name, row, source, *, duration=None):
        point = location(row, source)
        if point is None:
            anomalies.append({"source": "events.jsonl" if source=="journal" else "llm_events.jsonl", "kind": "missing_timestamp"})
            return
        pid, ts, clock = point
        clock_counts[clock] = clock_counts.get(clock, 0)+1
        item = {"name": name, "cat": source, "pid": pid, "tid": 1 if source=="journal" else 2,
                "ts": ts, "args": {**safe_fields(row), "clock_domain": clock}}
        if duration is not None and finite(duration) and duration >= 0:
            item.update(ph="X", ts=ts-duration*1e6, dur=duration*1e6)
            item["args"]["duration_basis"] = "measured_elapsed_wall_seconds"
        else: item.update(ph="i", s="t")
        trace.append(item)

    seen_fits, seen_research = set(), set()
    for row in journal:
        event = row.get("event")
        if not isinstance(event,str) or event not in EVENTS: continue
        duration = row.get("seconds") if event in FIT_EVENTS else None
        exported_row = row
        if event == "research_action_complete":
            result = row.get("result") if isinstance(row.get("result"),dict) else {}
            duration = result.get("elapsed_seconds")
            exported_row = {**row, **safe_fields(result), "elapsed_seconds":row.get("elapsed_seconds")}
            research_key = (safe_fields(result).get("trial_id"), row.get("wall_time") if finite(row.get("wall_time")) else None,
                            row.get("elapsed_seconds") if finite(row.get("elapsed_seconds")) else None)
            if research_key not in seen_research and finite(duration) and duration >= 0:
                measured["research_action_wall_seconds_inclusive"] += duration; seen_research.add(research_key)
        emit(event, exported_row, "journal", duration=duration)
        key = (event, safe_fields(row).get("trial_id"))
        if event in FIT_EVENTS and key not in seen_fits and finite(duration) and duration >= 0:
            seen_fits.add(key)
            measured[{"trial_complete":"trial_wall_seconds", "refit_complete":"refit_wall_seconds", "screen_fit_complete":"screen_wall_seconds"}[event]] += duration
            if event == "refit_complete": counts["refits_observed"] += 1
        if event in ("trial_failed", "screen_fit_failed", "llm_degraded", "llm_review_failed", "coding_phase_failed"):
            counts["execution_failure_events"] += 1
        if event in ("trial_failed", "screen_fit_failed"): counts["fit_failure_events"] += 1
        if event == "research_action_complete" and isinstance(row.get("result"),dict) and row["result"].get("status") in ("error","failed","timeout","cancelled"):
            counts["execution_failure_events"] += 1
        if event in ("llm_proposals_rejected", "refit_publication_rejected", "trial_rejected"):
            counts["quality_or_policy_rejection_events"] += 1
    requests, responses = set(), set()
    seen_responses, successful_responses, error_responses, cancelled_responses = set(), set(), set(), set()
    for row in llm:
        event = row.get("event")
        if not isinstance(event,str) or event not in LLM_EVENTS: continue
        if event == "semantic_admission_failure":
            counts["execution_failure_events"] += 1
            counts["semantic_admission_failure_events"] += 1
            marker = row.get("failure") if isinstance(row.get("failure"), dict) else {}
            # Only bounded numeric/enumerated/hash fields; never copy raw errors or recipes.
            emit("llm_semantic_admission_failure", {"time": row.get("time"), **safe_fields(marker)}, "llm")
            continue
        if event in CONTEXT_FAILURE_EVENTS:
            counts["execution_failure_events"] += 1
            counts[{"context_integrity_rejected": "context_integrity_rejection_events",
                    "context_budget_rejected": "context_budget_rejection_events"}[event]] += 1
            emit("llm_"+event, {key: row[key] for key in ("time", "purpose", "error_type", "api_called")
                              if key in row}, "llm")
            continue
        clean = safe_fields(row)
        key = (clean.get("call"), clean.get("request_sha256"))
        duration = row.get("elapsed_seconds") if event in ("response", "error", "cancelled") else None
        emit("llm_"+event, row, "llm", duration=duration)
        if event == "request": requests.add(key)
        if event in ("response", "error", "cancelled"):
            responses.add(key)
            if key not in seen_responses and finite(duration) and duration >= 0:
                measured["llm_elapsed_seconds"] += duration; seen_responses.add(key)
        if event == "response" and row.get("status") == "ok": successful_responses.add(key)
        if event == "cancelled" or (event == "response" and row.get("status") == "cancelled"): cancelled_responses.add(key)
        elif event == "error" or (event == "response" and row.get("status") in ("error","failed","timeout")): error_responses.add(key)
    counts.update(requests=len(requests), pending_calls=len(requests-responses), responses_ok=len(successful_responses),
                  responses_error=len(error_responses), responses_cancelled=len(cancelled_responses))
    safe_trials = []
    for row in trials:
        if not isinstance(row,dict): continue
        candidate = row.get("candidate") if isinstance(row.get("candidate"),dict) else {}
        safe = safe_fields({**row, "family": candidate.get("family"), "parent_id": candidate.get("parent_id")})
        execution = row.get("execution") if isinstance(row.get("execution"),dict) else {}
        returned = (row.get("status") == "ok" and all(row.get(k) is True for k in FLAGS[:3])
                    and execution.get("status") == "ok" and type(execution.get("returncode")) is int and execution["returncode"] == 0)
        limited = capacity_incomplete(row.get("metadata", {}))
        complete = returned and not limited
        safe["completed_physical_fit_metadata"] = complete
        safe["physical_fit_state"] = "completed" if complete else "returned_capacity_incomplete" if returned and limited else "not_confirmed"
        counts["completed_physical_trials"] += int(complete)
        counts["capacity_incomplete_trials"] += int(returned and limited)
        safe_trials.append(safe)
    early = {"status": "not_supplied", "successful_numeric_feedback_cycles": 0}
    if chain_report is not None:
        try:
            path = Path(chain_report)
            raw = path.read_bytes(); report = strict_json(raw)
            matching = report.get("source_snapshot_sha256", {})
            supplied = report.get("successful_numeric_feedback_cycles", 0)
            bound = (isinstance(matching,dict) and all(matching.get(k)==raw_hashes.get(k) and k in raw_hashes
                        for k in ("trials.json", "llm_events.jsonl")))
            valid = (report.get("schema") == "v41_rev12_early_live_chain_observer_v1" and report.get("status") == "chain_observed"
                     and report.get("issues") == [] and type(supplied) is int and supplied > 0
                     and isinstance(report.get("archive_sha256"),str) and HASH.fullmatch(report["archive_sha256"]))
            early = {"status": "early_chain_verified_by_separate_observer" if valid and bound else "stale_or_unverified_observer_report",
                     "successful_numeric_feedback_cycles": supplied if valid and bound else 0,
                     "report_sha256": hashlib.sha256(raw).hexdigest(), "matches_current_snapshot": bound}
        except (OSError, ValueError, TypeError, AttributeError):
            early = {"status": "observer_report_unreadable", "successful_numeric_feedback_cycles": 0}
    summary = {"schema": SCHEMA, "metadata_export_status": "anomalies" if anomalies else "ok",
        "source_snapshots": snapshots, "anomalies": anomalies, "counts": counts, "measured_wall_seconds": measured,
        "trial_metadata": safe_trials, "research_metadata": [safe_fields(r) for r in research if isinstance(r,dict)],
        "clock_domains": clock_counts, "epoch_origin_seconds": origin,
        "stages": {"llm_response": "observed" if counts["responses_ok"] else
                     "context_rejected_before_api" if counts["context_integrity_rejection_events"] or counts["context_budget_rejection_events"] else
                     "pending" if counts["pending_calls"] else
                     "error_or_cancelled" if counts["responses_error"] or counts["responses_cancelled"] else "unavailable",
            "physical_fit": "metadata_observed" if counts["completed_physical_trials"] else
                "capacity_incomplete" if counts["capacity_incomplete_trials"] else
                "execution_failure_observed" if counts["fit_failure_events"] else
                "pending" if journal and not any(r.get("event")=="finished" for r in journal) else "unavailable",
            "numeric_feedback": early["status"], "full_terminal_qualification": "not_verified_by_trace"},
        "early_chain_observer": early, "full_e2e_verified": False, "model_fits_performed": 0, "provider_calls_performed": 0,
        "scope": "Internal metadata only. Durations include worker/preprocessing/prediction overhead; no CPU-time or quality claim. Research action durations INCLUDE nested physical-fit spans and must not be added to trial totals. Relative clock domains are unaligned. Separate terminal qualification is required."}
    trace_doc = {"traceEvents": trace, "displayTimeUnit": "ms", "metadata": {"schema":SCHEMA,
        "epoch_origin_seconds": origin, "clock_domains": clock_counts, "full_e2e_verified": False}}
    atomic_json(out/"trace.json", trace_doc)
    atomic_json(out/"summary.json", summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chain-report", type=Path)
    args=parser.parse_args()
    result=export_snapshot(args.work_dir,args.output_dir,chain_report=args.chain_report)
    print(json.dumps({"status":result["metadata_export_status"],"counts":result["counts"],"stages":result["stages"]}))


if __name__=="__main__": main()
