"""Read-only, metadata-only request → fit → feedback observation.

This is an operator diagnostic, never a replacement for the frozen qualifier.
It does not read prediction arrays, labels, comparison files or raw response text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _json(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def observe(directory: Path) -> dict:
    requests, outcomes, feedback_requests = {}, {}, {}
    malformed_lines = 0
    path = directory / "llm_events.jsonl"
    with path.open() if path.exists() else open('/dev/null') as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except ValueError:
                malformed_lines += 1
                continue
            if not isinstance(item, dict):
                malformed_lines += 1
                continue
            event = item.get("event")
            call, request_hash = item.get("call"), item.get("request_sha256")
            if type(call) is not int or not isinstance(request_hash, str) or not request_hash:
                continue
            key = (call, request_hash)
            if event == "request":
                requests[key] = {"call": call, "request_sha256": request_hash}
                for trial in item.get("evidence_summary", {}).get("trial_evidence", []):
                    if not isinstance(trial, dict) or not isinstance(trial.get("trial_id"), str):
                        continue
                    feedback_requests.setdefault(trial["trial_id"], []).append((key, trial.get("status")))
            elif event == "request_outcome":
                outcomes[key] = {k: item.get(k) for k in ("status", "response_received", "elapsed_seconds")}
    traces = []
    for candidate_path in sorted((directory / "trials").glob("*/candidate.json")):
        candidate = _json(candidate_path)
        if not candidate or candidate.get("origin") != "llm":
            continue
        trial_id = candidate_path.parent.name
        evidence = _json(candidate_path.with_name("evidence.json")) or {}
        provenance = candidate.get("proposal_provenance", {})
        call, request_hash = provenance.get("call"), provenance.get("request_sha256")
        key = (call, request_hash) if type(call) is int and isinstance(request_hash, str) else None
        outcome = outcomes.get(key, {})
        execution = evidence.get("execution", {})
        training_complete = (evidence.get("status") == "ok"
            and evidence.get("worker_started") is True
            and evidence.get("training_started") is True
            and evidence.get("training_completed") is True
            and execution.get("status") == "ok" and type(execution.get("returncode")) is int
            and execution.get("returncode") == 0)
        feedback = []
        for feedback_key, status in feedback_requests.get(trial_id, []):
            if key is None or feedback_key[0] <= call:
                continue
            response = outcomes.get(feedback_key, {})
            feedback.append({**requests[feedback_key], "trial_status_delivered": status,
                "request_outcome": response.get("status"),
                "answered": response.get("status") == "ok" and response.get("response_received") is True})
        traces.append({"trial_id": trial_id, "family": candidate.get("family"),
            "proposal_call": call, "proposal_request_sha256": request_hash,
            "proposal_request_observed": key in requests,
            "proposal_response_success": key in requests and outcome.get("status") == "ok"
                and outcome.get("response_received") is True,
            "candidate_record_observed": True,
            "training_started": evidence.get("training_started") is True,
            "training_completed_with_execution_proof": training_complete,
            "trial_status": evidence.get("status"),
            "feedback_requests": feedback,
            "feedback_answered": any(x["answered"] for x in feedback)})
    return {"schema_version": 1, "qualification": "not_evaluated", "external_results_read": False,
        "request_count": len(requests),
        "successful_outcomes": sum(k in requests and v["status"] == "ok" and v["response_received"] is True
                                   for k, v in outcomes.items()),
        "pending_requests": sum(k not in outcomes for k in requests),
        "unparsed_jsonl_lines": malformed_lines,
        "unparsed_lines_are_not_automatically_failures": True,
        "trials": traces,
        "limits": ["Candidate records are not independent proposal validation.",
                   "Answered feedback proves receipt of evidence, not use or improvement.",
                   "Secondary checks, full refit and final qualification require their separate audits."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(observe(args.run_directory), ensure_ascii=False, indent=2))
