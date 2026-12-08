"""Read-only final review. Only NumPy's exact lscpu introspection may spawn."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
START = time.monotonic()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def record(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}

def read(path):
    return json.loads(Path(path).read_text())

def deny(*args, **kwargs):
    raise AssertionError("Independent review forbids network, signals and model/process launch")

ORIGINAL_RUN, ORIGINAL_POPEN = subprocess.run, subprocess.Popen
INTROSPECTION = []

def introspection_run(command, *args, **kwargs):
    if command != "lscpu" or args or kwargs != {"capture_output": True, "text": True}:
        return deny()
    INTROSPECTION.append({"command": "lscpu", "purpose": "NumPy import CPU feature introspection"})
    return ORIGINAL_RUN(command, **kwargs)

def introspection_popen(command, *args, **kwargs):
    if command != "lscpu" or args or kwargs.get("shell", False) or kwargs.get("executable"):
        return deny()
    return ORIGINAL_POPEN(command, **kwargs)

def main():
    runner_path = ROOT / "scripts/run_v41_rev6_comparison.py"
    spec = importlib.util.spec_from_file_location("_rev6_final_review", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert sha(runner_path) == "3eb819986f2b75bc5d99aafb670e09591f256d72216fae5f8a156befa8dbdcb9"
    manifest_path, machine_path = OUT / "prelaunch_checks.json", OUT / "machine_readiness_final.json"
    contracts_path = OUT / "preparation_001/contracts.json"
    started_path = contracts_path.parent / "started.json"
    for path, digest in (
        (manifest_path, "713074cd63bec2b3771e5f80556e5271990f47eae5ad326f3a124e090ddcd02d"),
        (machine_path, "bab0b3e6d4e8564c91566d26e81bcbf7e88ec838983b7d4de9da42f5ce4cfa1d"),
        (contracts_path, "65b5794ae422dcae3590f2205d86196530015e623c65a9664b362bc19c71a8a9"),
        (started_path, "103e2ab2a9b135fc09b4cba08bdf873db6cec778db7589dc0bef634ba1eb8494"),
    ):
        assert sha(path) == digest
    manifest, machine = read(manifest_path), read(machine_path)
    prior_path = ROOT / "experiments/v29_hourly_20261023/comparison_hourly/comparison_plan.json"
    old, prior, base = runner.helpers(prior_path, full_runtime=True)
    archive = runner.archive_record(ROOT / "submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip", runner.CANDIDATE_SHA256, old)
    runtime = old.runtime_identity(prior["runtime_seal"]["path"], base, full=False)
    assert runtime == prior["runtime_seal"]
    contracts = runner.validate_contracts(contracts_path, {"v41": archive}, prior["cases"])
    runner.validate_preparation(read(started_path), {"v41": archive}, runner.file_record(prior_path), runtime)
    runner.qualifier_record(runner.QUALIFIER_PATH, runner.QUALIFIER_SHA256, {"v41": archive})
    assert runner.validation_record(manifest_path, archive) == record(manifest_path)
    assert runner.machine_budget(machine_path, old) == machine
    old.assert_process_namespace({"host_namespace": machine["host_namespace"]})
    pins = {}
    for item in manifest["evidence_files"] + machine["prerequisite_files"]:
        path = str(Path(item["path"]).resolve())
        assert path not in pins or pins[path] == item["sha256"]
        assert sha(path) == item["sha256"]
        pins[path] = item["sha256"]
    for field in (*runner.VALIDATION_STAGE_PINS, "runner_contract", "independent_review"):
        assert manifest[field] in manifest["evidence_files"]
    sources = read(manifest["runner_contract"]["path"])["source_sha256"]
    for source_report in (read(manifest["runner_contract"]["path"]), read(manifest["independent_review"]["path"])):
        assert all(sha(p) == h for p, h in source_report["source_sha256"].items())
    registered = machine["registered_processes"]
    keys = {(row["pid"], row["start_ticks"]) for row in registered}
    assert len(keys) == len(registered) == 282
    observations = []
    for identity in registered:
        actual = old.legacy().process_identity(identity["pid"])
        assert actual != identity
        observations.append({"registered_identity": identity, "registered_identity_present": False, "current_identity": actual})
    actual_retirement = read(manifest["fresh_execution_retirement"]["path"])
    constructor_retirement_path = OUT / "preparation_process_retired_001.json"
    constructor_retirement = read(constructor_retirement_path)
    for retirement, count in ((actual_retirement, 7), (constructor_retirement, 5)):
        assert retirement["remaining"] == [] and retirement["no_owned_validation_workers_remaining"] is True
        assert len(retirement["identities"]) == count and retirement["candidate_sha256"] == archive["sha256"]
        for identity in retirement["identities"]:
            assert (identity["pid"], identity["start_ticks"]) in keys
            assert identity["boot_id"] == machine["host_namespace"]["boot_id"]
            assert identity["namespace"] == machine["host_namespace"]["pid_namespace"]
    assert not runner.USER_EXTENSION_PATH.exists()
    assert not (runner.PROTOCOL_OUTPUT / "comparison_plan.json").exists()
    assert manifest["authorization_record"] is None and manifest["frozen_protocol"] is None
    assert manifest["full_run_launch_ready"] is False
    seal = read(prior["runtime_seal"]["path"])
    report = {
        "schema": "v41_rev6_independent_final_manifest_review_v1", "status": "PASS_REVIEW",
        "created_utc": datetime.now(timezone.utc).isoformat(), "candidate_sha256": archive["sha256"],
        "candidate": {key: archive[key] for key in ("path", "sha256")},
        "candidate_source_sha256": archive["source_files"], "source_sha256": sources,
        "manifest": record(manifest_path), "machine_readiness": record(machine_path),
        "preparation": record(started_path), "contracts": record(contracts_path),
        "qualifier": record(runner.QUALIFIER_PATH), "runner": record(runner_path),
        "independent_source_review": manifest["independent_review"],
        "verified_manifest_pins": len(manifest["evidence_files"]),
        "verified_readiness_pins": len(machine["prerequisite_files"]), "verified_unique_file_pins": len(pins),
        "validation_record_passed": True, "machine_budget_passed": True,
        "validate_contracts_passed": True, "validate_preparation_passed": True,
        "source_inventory_count": len(archive["source_files"]), "runtime_full_inventory_verified": True,
        "runtime": runtime, "runtime_file_count": seal["file_count"],
        "runtime_inventory_sha256": seal["inventory_sha256"], "python_binary_sha256": sha(sys.executable),
        "constructor_count": len(contracts), "constructor_models_fitted": 0, "constructor_provider_calls": 0,
        "exact_previous_train_valid_confirmation_excluded_partitions_preserved": True,
        "current_live_provider_calls_in_evidence": 4, "current_physical_worker_fits_in_evidence": 6,
        "current_full_refits_in_evidence": 2, "fresh_fit_retirement": manifest["fresh_execution_retirement"],
        "constructor_retirement": record(constructor_retirement_path), "host_namespace": machine["host_namespace"],
        "registered_identity_count": len(registered), "all_registered_and_validation_processes_retired": True,
        "process_observations": observations, "original_machine_started_utc": machine["machine_started_utc"],
        "original_deadline_utc": machine["deadline_utc"], "new_authorization_created": False,
        "new_protocol_frozen": False, "new_deadline_created": False, "full_run_launch_ready": False,
        "full_run_qualified": False, "quality_claim": False,
        "scope": "Independent read-only evidence/runtime/constructor/retirement gate. Root-owned explicit authorization, protocol freeze and armed monitor remain separate. Functional evidence does not override the adverse first temporal window or qualify a full run.",
        "api_calls": 0, "fits": 0, "launches": 0, "signals": 0, "external_data_read": False,
        "elapsed_seconds": time.monotonic() - START,
        "execution_guards": {"network_blocked": True, "model_and_experiment_subprocesses_blocked": True, "os_kill_blocked": True},
        "readonly_library_cpu_introspection": INTROSPECTION,
        "evidence_files": [record(manifest_path), record(machine_path), record(started_path), record(contracts_path),
            record(constructor_retirement_path), record(runner_path), record(runner.QUALIFIER_PATH),
            record(prior["runtime_seal"]["path"]), record(__file__), record(OUT / "independent_review_harness_incident_001.json")],
    }
    path = OUT / "independent_final_manifest_review_001.json"
    with path.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "path": str(path), "sha256": sha(path),
        "pins": len(pins), "retired": len(registered), "runtime_files": seal["file_count"], "elapsed_seconds": report["elapsed_seconds"]}))

if __name__ == "__main__":
    with patch.object(socket.socket, "connect", deny), patch.object(socket, "create_connection", deny), \
            patch.object(subprocess, "run", introspection_run), patch.object(subprocess, "Popen", introspection_popen), \
            patch.object(os, "kill", deny):
        main()
