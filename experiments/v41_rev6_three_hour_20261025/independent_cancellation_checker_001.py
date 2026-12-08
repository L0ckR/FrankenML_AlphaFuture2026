"""Read-only, metadata-only independent cancellation and semantic replay."""
from pathlib import Path
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
import socket
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
EXPECTED_PLAN = "d7cde3205cb4bd23467ee679ae416e3072960eaacbb5205fc8e354b95dc0891f"
EXPECTED_ARCHIVE = "26621e6958997398450400ec398f53392a7ad676d8461a2de90d66f8a218cf02"
EXPECTED_AUDITOR = "9724b8585dc430d0770a090e165dec4ecf266a14af5e66dff6747502067e1867"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def utc(epoch):
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).isoformat()


def ident_key(value):
    return (int(value["pid"]), str(value["start_ticks"]), value["boot_id"], value["namespace"])


def observe(identity, host):
    assert identity["boot_id"] == host["boot_id"] and identity["namespace"] == host["namespace"]
    base = Path("/proc") / str(identity["pid"])
    try:
        stat = (base / "stat").read_text().rsplit(") ", 1)[1].split()
        current = {"pid": identity["pid"], "start_ticks": stat[19],
                   "namespace": os.readlink(base / "ns/pid"), "boot_id": host["boot_id"], "state": stat[0]}
    except FileNotFoundError:
        return {"expected": identity, "observed": None, "state": "absent", "exact_identity_alive": False}
    alive = ident_key(current) == ident_key(identity)
    return {"expected": identity, "observed": current,
            "state": "exact_identity_present" if alive else "pid_reused", "exact_identity_alive": alive}


def write_new(name, value):
    path = ROOT / name
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return record(path)


plan_path = ROOT / "comparison_three_hour/comparison_plan.json"
assert sha(plan_path) == EXPECTED_PLAN
plan = read(plan_path)
archive = Path(plan["archives"]["v41"]["path"])
assert sha(archive) == EXPECTED_ARCHIVE
dependencies = plan["dependency_sha256"]
assert not any(Path(p).name == "comparison.json" for p in dependencies)
assert all(sha(p) == digest for p, digest in dependencies.items())
intent_path = ROOT / "live_tracing/fail_stop_intent.json"
retired_path = ROOT / "live_tracing/fail_stop_retired.json"
registration_path = ROOT / "live_tracing/registration.json"
intent, retired, registration = map(read, [intent_path, retired_path, registration_path])
assert intent["plan_sha256"] == retired["plan_sha256"] == registration["protocol_sha256"] == EXPECTED_PLAN
assert retired["all_owned_processes_retired"] is True and retired["remaining"] == []
host = {"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "namespace": os.readlink("/proc/self/ns/pid"),
        "pid1_comm": Path("/proc/1/comm").read_text().strip()}
assert host == {"boot_id": "2e60b163-1e6e-4ab9-8cb2-66b9e2d21961", "namespace": "pid:[4026532217]",
                "pid1_comm": "systemd"}
host["verification_method"] = "Actual reader process namespace matches the registered host namespace, boot matches, and host PID 1 is systemd. PID 1 namespace symlink is permission-restricted for this user; it is not inferred as a separately read value."
owned = retired["owned_processes"]
all_ids = {ident_key(i): i for i in owned + [registration["process"]]}
assert len(owned) == 58 and len(all_ids) == 59
observations = [observe(i, host) for i in all_ids.values()]
assert not any(o["exact_identity_alive"] for o in observations)
launch_paths = [ROOT / "comparison_three_hour/detached_launch_000.json"] + sorted(
    (ROOT / "comparison_three_hour/launch_records").glob("s*__*.json"))
launch_paths = [p for p in launch_paths if not p.name.endswith(".intent.json")]
assert len(launch_paths) == 3
launch_keys = set()
for path in launch_paths:
    obj = read(path)
    assert obj["plan_sha256"] == EXPECTED_PLAN
    recorded_host = obj["host_namespace"]
    assert recorded_host["boot_id"] == host["boot_id"] and recorded_host["pid_namespace"] == host["namespace"]
    key = ident_key({**obj["process"], "boot_id": recorded_host["boot_id"], "namespace": recorded_host["pid_namespace"]})
    assert key in all_ids
    launch_keys.add(key)
assert {ident_key(i) for i in retired["registered_roots"]} == launch_keys
terminal_paths = list((ROOT / "comparison_three_hour/runs").rglob("harness_receipt.json"))
assert terminal_paths == []

llm_path = Path(intent["causes"][0]["metadata_path"])
llm_bytes = llm_path.read_bytes()
events = [json.loads(line) for line in llm_bytes.splitlines()]
cause_rows = []
for cause in intent["causes"]:
    line = llm_bytes[cause["byte_offset"]:].splitlines(keepends=True)[0]
    assert hashlib.sha256(line).hexdigest() == cause["line_sha256"]
    event = json.loads(line)
    assert event["event"] == cause["event"] and event["reason"] == "feature_request_schema"
    cause_rows.append({"event": event["event"], "epoch": event["time"], "utc": utc(event["time"]),
                       "reason": event["reason"], "error": event.get("error"),
                       "byte_offset": cause["byte_offset"], "line_sha256": cause["line_sha256"]})
response = next(e for e in events if e["event"] == "response" and e.get("call") == 12)
context = next(e for e in events if e["event"] == "request_context" and e.get("call") == 12)
next_request = next(e for e in events if e["event"] == "request" and e.get("call") == 13)
assert not any(e["event"] == "response" and e.get("call") == 13 for e in events)
trial_path = llm_path.parent / "trials.json"
trials = read(trial_path)
auditor_path = REPO / "scripts/audit_v41_rev12_tools_v2.py"
assert sha(auditor_path) == EXPECTED_AUDITOR
spec = importlib.util.spec_from_file_location("independent_cancelled_rev12_auditor", auditor_path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def no_network(*args, **kwargs):
    raise AssertionError("Network disabled for metadata replay")


with patch.object(socket.socket, "connect", no_network), patch.object(socket, "create_connection", no_network):
    audit.verify_dependencies()
    with audit.consumer_module().archive_modules(archive, EXPECTED_ARCHIVE) as (_, planner):
        raw = planner._extract_json(response["response"])
        proposals, actions = planner.validate_planner_envelope(raw)
        assert len(proposals) == 1 and not actions
        assert response["planner_envelope"] == planner.planner_envelope_receipt(raw)
        proposal = proposals[0]
        parent = next(t for t in trials if t.get("trial_id") == proposal["parent_id"])
        assert parent["candidate"]["family"] == "catboost"
        assert proposal["overrides"] == {"params": {"residual_loss": "fair"}}
        allowed = context["payload"]["response_constraints"]["family_params_allowed_keys"]
        assert "residual_loss" not in allowed["catboost"] and "residual_loss" in allowed["lightgbm"]
        canonical, normalization = planner.normalize_cleaning_wire_proposal(copy.deepcopy(proposal))
        assert canonical == proposal
        from frankenml_context import resolve_recipe_override
        from frankenml_research import validate_evidence_claims
        evidence = validate_evidence_claims(proposal, context["payload"]["observed_facts"], require=True)
        assert evidence["passed"] is True
        try:
            resolve_recipe_override(canonical, trials)
        except ValueError as error:
            reproduced_error = str(error)
        else:
            raise AssertionError("Expected the exact production family parameter rejection")
        assert reproduced_error == "Unsupported params controls: residual_loss"

rejection_epoch = cause_rows[0]["epoch"]
checks_scope = {"api_calls": 0, "model_fits": 0, "signals_sent": 0, "launches": 0,
                "external_labels_read": False, "prediction_contents_read": False, "comparison_results_read": False,
                "frozen_files_modified": False, "receipts_modified": False}
diagnosis = write_new("independent_contract_failure_diagnosis_001.json", {
    "schema": "v41_rev6_independent_contract_failure_diagnosis_v1", "status": "CONFIRMED_PRODUCTION_CONTRACT_FAILURE",
    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "protocol": record(plan_path),
    "archive": record(archive), "auditor": record(auditor_path), "checker": record(__file__),
    "llm_events": record(llm_path), "trials": record(trial_path), "fail_stop_intent": record(intent_path),
    "failed_call": 12, "request_sha256": response["request_sha256"],
    "response_sha256": hashlib.sha256(response["response"].encode()).hexdigest(),
    "transport_status": response["status"], "response_elapsed_seconds": response["elapsed_seconds"],
    "valid_singleton_envelope": True, "mandatory_envelope_receipt_matches": True, "citations_valid": True,
    "parent_id": proposal["parent_id"], "parent_family": parent["candidate"]["family"],
    "explicit_overrides": proposal["overrides"], "production_error": reproduced_error,
    "delivered_family_allowlist_excludes_parameter": True,
    "diagnosis": "The proposal applies LightGBM-only params.residual_loss to a CatBoost parent. The unchanged production resolver rejects it. This is not an observer false positive or a JSON-container error.",
    "rejection_events": cause_rows,
    "timing": {"rejection_epoch": rejection_epoch, "rejection_utc": utc(rejection_epoch),
               "stop_intent_epoch": intent["epoch"], "stop_intent_utc": utc(intent["epoch"]),
               "retired_epoch": retired["epoch"], "retired_utc": utc(retired["epoch"]),
               "rejection_to_stop_intent_seconds": intent["epoch"] - rejection_epoch,
               "rejection_to_retired_seconds": retired["epoch"] - rejection_epoch},
    "subsequent_pending_call": {"call": 13, "request_epoch": next_request["time"], "request_utc": utc(next_request["time"]),
                               "request_sha256": next_request["request_sha256"],
                               "seconds_after_rejection": next_request["time"] - rejection_epoch,
                               "response_recorded": False, "completed_response_claimed": False},
    "latch_limitation": "The transport request completed successfully; its post-response semantic rejection did not latch all future planner calls. A call 13 request was recorded before watcher retirement; no response was recorded.",
    "full_run_qualified": False, "scope": checks_scope})

retirement_proof = write_new("independent_cancellation_identity_verified_001.json", {
    "schema": "v41_rev6_independent_retirement_v1", "status": "PASS_RETIREMENT",
    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "protocol": record(plan_path),
    "archive": record(archive), "host": host, "host_namespace_verified": True,
    "checker": record(__file__), "stop_intent": record(intent_path), "stop_retirement": record(retired_path),
    "watcher_registration": record(registration_path), "launch_registrations": [record(p) for p in launch_paths],
    "watcher_wrapper": record(ROOT / "watcher_detached_launch_001.json"),
    "fast_monitor_completed": record(ROOT / "live_tracing/fast_monitor_completed.json"),
    "owned_identity_count": len(owned), "watcher_identity_count": 1, "unique_identity_count": len(observations),
    "observations": observations, "all_owned_and_watcher_retired": True, "remaining": [],
    "registered_root_count": 3, "all_registered_roots_covered": True,
    "terminal_receipt_count": 0, "terminal_receipts_fabricated": False,
    "frozen_dependency_hashes_verified": len(dependencies), "frozen_dependency_mismatches": [],
    "contract_failure_diagnosis": diagnosis, "full_run_qualified": False, "scope": checks_scope})
print(json.dumps({"diagnosis": diagnosis, "retirement": retirement_proof,
                  "identities": len(observations), "all_retired": True, "terminal_receipts": 0}))
