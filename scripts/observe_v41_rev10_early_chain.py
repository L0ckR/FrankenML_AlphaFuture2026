"""Read-only, metadata-only early LLM -> real worker -> feedback proof.

This is a progress observer, never a substitute for terminal qualification.
An unfinished feedback call is pending, not an experiment failure. Tool-origin
recipes use their exact action/evidence proof, not ordinary proposal fields.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_auditor():
    path = ROOT / "scripts/audit_v41_rev15_tools.py"
    spec = importlib.util.spec_from_file_location("_v41_rev10_early_qualifier", path)
    audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    audit.verify_dependencies()
    return audit


def numeric_feedback(row, events, initiating_call, *, completed_time=None):
    """A trial ID alone does not prove that its numeric outcome was delivered."""
    complete, delivered = [], []
    for event in events:
        if event.get("event") != "request_context" or event.get("call", 0) <= initiating_call:
            continue
        if completed_time is not None and (type(event.get("time")) not in (int, float)
                or event["time"] < completed_time):
            continue
        payload = event.get("payload", {})
        facts = payload.get("observed_facts", [])
        expected = {row["trial_id"] + ":" + key: row[key] for key in ("score", "utility")}
        matches = [f for f in facts if f.get("fact_id") in expected]
        if len(matches) != 2 or {f.get("fact_id") for f in matches} != set(expected) or any(type(f.get("value")) not in (int, float)
                or f["value"] != expected[f["fact_id"]] for f in matches):
            continue
        call = event["call"]
        requests = [e for e in events if e.get("event") == "request" and e.get("call") == call]
        if len(requests) != 1:
            continue
        request = requests[0]
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if digest != event.get("payload_sha256") or digest != request.get("payload_sha256"):
            continue
        detail = {"call": call, "request_sha256": request.get("request_sha256"),
            "delivered_score": row["score"], "delivered_utility": row["utility"]}
        delivered.append(detail)
        responses = [e for e in events if e.get("event") == "response" and e.get("call") == call
            and e.get("request_sha256") == request.get("request_sha256") and e.get("status") == "ok"
            and e.get("response_model") == "mimo-v2.6-flash"]
        if len(responses) == 1:
            complete.append(detail)
    return {"delivered": delivered, "successful_response": complete,
        "status": "complete" if complete else "delivered_response_pending_or_failed" if delivered else "pending_feedback"}


def singleton_snapshot_contract(events, audit, planner):
    """Check received replies immediately, without failing an append boundary.

    A trailing request may precede its request_context log write. Only that
    unresolved trailing request is deferred. A response or later request makes
    missing context a real contract error, never an indefinite pending state.
    """
    requests = [event for event in events if event.get("event") == "request"]
    if not requests:
        return {"status": "pending", "passed": True, "deferred_calls": [], "proof": None}
    deferred = []
    considered = events
    last = requests[-1]
    call = last.get("call")
    has_context = any(e.get("event") == "request_context" and e.get("call") == call for e in events)
    has_outcome = any(e.get("event") in {"response", "request_outcome"} and e.get("call") == call for e in events)
    if not has_context and not has_outcome:
        deferred = [call]
        considered = [e for e in events if e is not last]
    if not any(e.get("event") == "request" for e in considered):
        return {"status": "pending", "passed": True, "deferred_calls": deferred, "proof": None}
    contexts = [e for e in considered if e.get("event") == "request_context"]
    task = next((e.get("payload", {}).get("task") for e in contexts
                 if isinstance(e.get("payload", {}).get("task"), dict)), {})
    proof = audit.native_json_wire_audit(considered, planner, task=task)
    terminal = proof.get("atomic_planner_contract", {}).get("terminal_failure")
    # Correctly recording a fatal failure proves the latch, not a healthy run.
    healthy = proof["passed"] and terminal is None
    return {"status": "verified" if healthy else "needs_review",
            "passed": healthy, "deferred_calls": deferred, "proof": proof}


def audit_chain(work, archive):
    audit = load_auditor(); work, archive = Path(work).resolve(), Path(archive).resolve()
    digest = audit.ARCHIVE_SHA256["v41"]
    audit.require(audit.file_sha(archive) == digest, "early_observer_archive_changed")
    consumer = audit.consumer_module(); hashes = {}
    def read(name, default):
        path = work / name
        if not path.exists(): return default
        raw = path.read_bytes(); hashes[name] = hashlib.sha256(raw).hexdigest()
        if path.suffix == ".jsonl":
            # Snapshot only complete lines while the owner continues writing.
            lines = raw.splitlines(keepends=True)
            if lines and not lines[-1].endswith(b"\n"): lines.pop()
            return [consumer.strict_json(line.decode()) for line in lines if line.strip()]
        return consumer.strict_json(raw.decode())
    trials, events = read("trials.json", []), read("llm_events.jsonl", [])
    tools = audit.private_tools(digest); _, modern, _ = tools._readers(digest)
    modern._strict_intent_matches = modern._intent_matches
    indexed = {r["trial_id"]: r for r in trials}
    chains, issues = [], []
    with consumer.archive_modules(archive, digest) as (_, planner):
        from frankenml_ensemble_tools import resolve_ensemble_candidate
        from frankenml_transfer_tools import resolve_family_transfer_candidate
        from frankenml_research import validate_evidence_claims
        from frankenml_context import RECIPE_KEYS
        singleton_contract = singleton_snapshot_contract(events, audit, planner)
        if not singleton_contract["passed"]:
            issues.append({"reason": "planner_native_or_singleton_contract_failed",
                           "errors": singleton_contract["proof"]["errors"]})
        for position, row in enumerate(trials):
            candidate = row.get("candidate", {})
            if row.get("origin", candidate.get("origin")) != "llm": continue
            identifier = row["trial_id"]
            chain = {"trial_id": identifier, "family": candidate.get("family"), "worker_status": row.get("status")}
            try:
                parsed, wire, facts = modern._wire(candidate.get("evidence_audit", {}), events)
                values, actions = planner.validate_planner_envelope(parsed)
                audit.require(validate_evidence_claims(candidate, facts, require=True)["passed"], "candidate_citations_invalid")
                prior = trials[:position]
                if actions:
                    audit.require(len(actions) == 1, "ambiguous_tool_origin")
                    raw = actions[0]; tool = raw.get("tool")
                    task_type = next(e["payload"]["task"]["task_type"] for e in events if e.get("event") == "request_context" and e.get("call") == wire["call"])
                    if tool in {"propose_blend", "propose_stack"}:
                        rebuilt = resolve_ensemble_candidate(raw, prior, task_type, candidate.get("evidence_audit"))
                    elif tool == "propose_family_transfer":
                        rebuilt = resolve_family_transfer_candidate(raw, prior, task_type, candidate.get("evidence_audit"))
                    else:
                        raise ValueError("nontraining_tool_cannot_originate_candidate")
                    keys = set(RECIPE_KEYS) | {"ensemble", "parent_id", "reference_ids"}
                    audit.require({k:v for k,v in rebuilt.items() if k in keys} == {k:v for k,v in candidate.items() if k in keys},
                        "tool_compiled_recipe_or_weights_changed")
                    chain.update(origin_path="research_action", tool=tool,
                        member_ids=[m["trial_id"] for m in candidate.get("ensemble", {}).get("members", [])],
                        weights=candidate.get("ensemble", {}).get("weights"))
                else:
                    audit.require(isinstance(candidate.get("proposal_provenance"), dict), "ordinary_proposal_provenance_missing")
                    matches = [value for value in values if tools._normalization_match(value, candidate, indexed, events, modern)]
                    audit.require(len(matches) == 1, "ordinary_proposal_intent_mismatch")
                    chain["origin_path"] = "ordinary_candidate"
                chain.update(initiating_call=wire["call"], request_sha256=wire["request_sha256"], origin_verified=True)
                if row.get("status") == "ok":
                    evidence = read("trials/" + identifier + "/evidence.json", {})
                    audit.require(evidence == row, "physical_worker_record_differs_from_history")
                    audit.require(all(evidence.get(k) is True for k in ("worker_started", "training_started", "training_completed")), "physical_worker_flags_missing")
                    audit.require(evidence.get("execution", {}).get("status") == "ok"
                        and type(evidence.get("execution", {}).get("returncode")) is int
                        and evidence["execution"]["returncode"] == 0, "physical_worker_execution_failed")
                    audit.require(type(row.get("score")) in (float, int) and type(row.get("utility")) in (float, int), "numeric_worker_outcome_missing")
                    chain.update(worker_fit_verified=True, score=row["score"], utility=row["utility"],
                        physical_base_fits=(row.get("metadata", {}).get("ensemble") or {}).get("actual_base_fits"),
                        feedback=numeric_feedback(row, events, wire["call"],
                            completed_time=(work / "trials" / identifier / "evidence.json").stat().st_mtime))
                else:
                    chain.update(worker_fit_verified=False, feedback={"status": "worker_not_successfully_completed"})
            except (ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
                chain.update(origin_verified=False, observer_error=str(exc))
                issues.append({"trial_id": identifier, "reason": str(exc)})
            chains.append(chain)
    return {"schema": "v41_rev10_early_live_chain_observer_v1", "archive_sha256": digest, "workdir": str(work),
        "status": "needs_review" if issues else "chain_observed" if any(c.get("feedback", {}).get("status") == "complete" for c in chains) else "pending",
        "chains": chains, "issues": issues, "source_snapshot_sha256": hashes,
        "singleton_request_contract": singleton_contract,
        "llm_origin_rows": len(chains), "verified_real_fits": sum(c.get("worker_fit_verified") is True for c in chains),
        "successful_numeric_feedback_cycles": sum(c.get("feedback", {}).get("status") == "complete" for c in chains),
        "api_calls": 0, "fits": 0, "external_data_read": False,
        "scope": "Early internal chain only; pending feedback is not a failure and full terminal qualification remains required."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("work", type=Path); parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    result = audit_chain(args.work, args.archive)
    with args.output.open("x") as stream: json.dump(result, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps({k:result[k] for k in ("status", "llm_origin_rows", "verified_real_fits", "successful_numeric_feedback_cycles", "issues")}))
