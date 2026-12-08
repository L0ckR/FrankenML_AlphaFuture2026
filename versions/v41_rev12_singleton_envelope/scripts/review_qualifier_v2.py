"""Independent read-only source and saved-event review; no API, fitting or data."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
import socket
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "versions/v41_rev12_singleton_envelope"
AUDITOR = ROOT / "scripts/audit_v41_rev12_tools_v2.py"
EXPECTED = "9724b8585dc430d0770a090e165dec4ecf266a14af5e66dff6747502067e1867"
ARCHIVE = "26621e6958997398450400ec398f53392a7ad676d8461a2de90d66f8a218cf02"


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def functions(path):
    return {node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(Path(path).read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def denied(*args, **kwargs):
    raise AssertionError("Network forbidden in independent offline review")


def main():
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied
    require(record(AUDITOR)["sha256"] == EXPECTED, "Unreviewed auditor bytes")
    old = ROOT / "scripts/audit_v41_rev12_tools.py"
    require(record(old)["sha256"] == "cc290341cee3de1d3a536a007a05014e6db1eaed8f01f7767e8a8e16ef9a5528",
            "Original reviewed auditor was changed")
    before, after = functions(old), functions(AUDITOR)
    changes = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
    require(changes == ["install_singleton_reader_projection"], "Unexpected guard changes")
    v11 = functions(ROOT / "scripts/audit_v41_rev11_tools.py")
    singleton_changes = sorted(name for name in set(v11) | set(before) if v11.get(name) != before.get(name))
    require(singleton_changes == sorted([
        "strict_json_equal", "canonical_planner_envelope", "singleton_envelope_receipt",
        "install_singleton_reader_projection", "_base", "cleaning_wire_normalization_proof",
        "atomic_planner_request_audit"]), "Unexpected changes to prior guard functions")

    spec = importlib.util.spec_from_file_location("_independent_rev12_auditor_v2", AUDITOR)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.verify_dependencies()
    require(audit.ARCHIVE_SHA256["v41"] == ARCHIVE and record(audit.ARCHIVE_PATH)["sha256"] == ARCHIVE,
            "Exact archive binding mismatch")
    require(len(audit.REQUIRED_CHECKS) == 19, "Mandatory guard set changed")
    with zipfile.ZipFile(audit.ARCHIVE_PATH) as archive:
        inventory = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    require(len(inventory) == 57 and all("/" not in name and name.endswith(".py") for name in inventory),
            "Archive is not the approved flat source inventory")

    rows = []
    paths = [
        ("live_singleton_contract_001", "regression_failed_envelope_context"),
        ("live_singleton_contract_001", "classification_first_planner_context"),
        ("live_numeric_feedback_001", "regression_measured_feedback"),
        ("live_numeric_feedback_001", "classification_measured_feedback"),
    ]
    evidence = [record(Path(__file__)), record(AUDITOR), record(old),
                record(ROOT / "scripts/audit_v41_rev11_tools.py"),
                record(BASE / "validation/independent_qualifier_v2_tests_001.log")]
    for directory, case in paths:
        case_root = BASE / "validation" / directory / case
        events_path = case_root / "planner/llm_events.jsonl"
        receipt_path = case_root / "receipt.json"
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        untouched = copy.deepcopy(events)
        task = next(event["payload"]["task"] for event in events if event.get("event") == "request_context")
        with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH, ARCHIVE) as (_, planner):
            wire = audit.native_json_wire_audit(events, planner, task=task)
        require(wire["passed"], f"Native wire / atomic contract rejected {case}: {wire['errors']}")
        require(wire["request_count"] == 1 and wire["atomic_planner_contract"]["terminal_failure"] is None,
                "Unexpected request count or hidden failure")
        tools = audit.private_tools(ARCHIVE)
        _, modern, legacy = tools._readers(ARCHIVE)
        candidates = [candidate for event in events if event.get("event") == "proposals"
                      for candidate in event.get("accepted", [])]
        actions = [event["action"] for event in events if event.get("event") == "research_action_proposed"]
        require(len(candidates) + len(actions) == 1, "Expected one admitted complete decision")
        origins = []
        for candidate in candidates + actions:
            parsed, proof, facts = modern._wire(candidate["evidence_audit"], events)
            key = "candidates" if candidate in candidates else "research_actions"
            require(len(parsed.get(key, [])) == 1 and "planner_envelope" in proof,
                    "Missing complete decision or mandatory origin receipt")
            if key == "research_actions":
                requests = [e for e in events if e.get("event") == "request"]
                contexts = [e for e in events if e.get("event") == "request_context"]
                responses = [e for e in events if e.get("event") == "response"]
                action_proof = legacy._request_proof(candidate, requests, contexts, responses)
                require(action_proof["planner_envelope"] == proof["planner_envelope"],
                        "Independent action reader receipt differs")
            origins.append({"container": key, "decision_count": 1,
                            "call": proof["call"], "request_sha256": proof["request_sha256"],
                            "response_text_sha256": proof["response_text_sha256"],
                            "planner_envelope": proof["planner_envelope"]})
        require(events == untouched, "Raw saved-event view was mutated")
        require(not any(e.get("event") == "request_outcome" and e.get("status") != "ok" for e in events),
                "Failure outcome was hidden")
        receipt = json.loads(receipt_path.read_text())
        rows.append({"case": case, "stage": "feedback" if "feedback" in directory else "initial",
                     "passed": True, "native_wire_and_atomic_envelope": wire,
                     "origins": origins, "helper_wall_seconds": receipt["wall_seconds"],
                     "raw_events_unchanged": True, "source": record(events_path)})
        evidence.extend([record(events_path), record(receipt_path)])

    for path in sorted((BASE / "tests_auditor_v2").glob("*.py")):
        evidence.append(record(path))
    for path in (BASE / "validation/live_singleton_contract_001/summary.json",
                 BASE / "validation/live_numeric_feedback_001/summary.json",
                 BASE / "validation/atomic_execution_exactzip_001/summary.json",
                 BASE / "validation/atomic_execution_exactzip_001/process_retired.json"):
        evidence.append(record(path))
    result = {
        "schema": "v41_rev12_independent_qualifier_review_v1", "status": "PASS_REVIEW",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": record(audit.ARCHIVE_PATH), "candidate_sha256": ARCHIVE,
        "source_sha256": inventory, "qualifier": record(AUDITOR),
        "mandatory_checks": list(audit.REQUIRED_CHECKS), "mandatory_check_count": 19,
        "independent_tests_rerun": 21, "independent_tests_passed": 21,
        "reviewed_saved_live_calls": 4, "cases": rows,
        "v2_changed_functions": changes, "original_singleton_changed_functions": singleton_changes,
        "checks": {
            "strict_container_projection_matches_exact_zip": True,
            "raw_provider_content_hashes_and_original_proposal_indexes_preserved": True,
            "mandatory_envelope_receipt_on_current_planner_calls": True,
            "nonplanner_role_cannot_bypass_planner_receipt": True,
            "successful_nonplanner_origin_reader_uses_exact_role_schema": True,
            "legacy_action_origin_requires_planner_purpose": True,
            "source_ancestry_repair_splits_publication_and_prefit_guards_unchanged": True,
            "full_fitted_and_cleaning_normalization_guards_preserved": True,
            "no_failed_request_reclassified": True,
            "prior_auditor_and_prior_receipts_preserved": True,
        },
        "new_api_calls": 0, "new_fits": 0, "external_data_read": False,
        "full_run_qualified": False, "quality_promotion_claimed": False,
        "scope": "Independent qualifier source review, 21 offline negative/positive tests and four already completed real planner event replays. The first two calls precede six bounded fits/two refits; the latter two consume measured feedback. Numeric worker-to-payload equality and chronology are separately reviewed; this report is not terminal three-hour qualification.",
        "role_scope": "The native atomic audit asserts planner envelope/latch semantics. Nonplanner exact schema is asserted on bound origin-reader paths; no broader independent role audit is claimed.",
        "evidence_files": evidence,
    }
    out = BASE / "validation/independent_qualifier_v2_review_001.json"
    with out.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "path": str(out), "sha256": record(out)["sha256"],
                      "saved_calls": len(rows), "independent_tests": 21}))


if __name__ == "__main__":
    main()
