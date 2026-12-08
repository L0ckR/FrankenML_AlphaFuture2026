#!/usr/bin/env python3
"""Record the bounded rev12 fix evidence; never launches or evaluates a series."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
VERSION = ROOT / "versions/v41_rev12_singleton_envelope"
VALIDATION = VERSION / "validation"


def read(path):
    return json.loads(Path(path).read_text())


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_new(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    evidence = [
        ROOT / "experiments/v41_rev5_three_hour_20261025/cancellation_review_001.json",
        ROOT / "experiments/v41_rev5_three_hour_20261025/independent_cancellation_identity_verified_001.json",
        ROOT / "experiments/v41_rev5_three_hour_20261025/independent_call4_envelope_diagnosis_001.json",
        ROOT / "versions/v41_rev11_atomic_planner/validation/live_atomic_contract_001/summary.json",
        VALIDATION / "independent_singleton_review_001.json",
        VALIDATION / "live_singleton_contract_001/summary.json",
        VALIDATION / "independent_singleton_live_review_001.json",
        VALIDATION / "atomic_execution_exactzip_001/summary.json",
        VALIDATION / "atomic_execution_exactzip_001/process_retired.json",
        VALIDATION / "live_numeric_feedback_001/summary.json",
        VALIDATION / "independent_feedback_chain_review_001.json",
        VALIDATION / "singleton_auditor_validation_002.json",
        VALIDATION / "independent_qualifier_v2_review_001.json",
        VALIDATION / "observer_receipt_preservation_001.json",
        VALIDATION / "bounded_chain_measurements_001.json",
        ROOT / "scripts/audit_v41_rev12_tools_v2.py",
        Path(__file__),
    ]
    records = [pin(path) for path in evidence]
    chain = read(VALIDATION / "independent_feedback_chain_review_001.json")
    assert chain["status"] == "PASS" and len(chain["cases"]) == 2
    assert all(c["delivered_worker_score_utility_equal"] and c["fit_completed_before_new_request"] for c in chain["cases"])
    measure = read(VALIDATION / "bounded_chain_measurements_001.json")
    actual = read(VALIDATION / "atomic_execution_exactzip_001/summary.json")
    audit = read(VALIDATION / "singleton_auditor_validation_002.json")
    assert audit["test_count"] == 66 and audit["mandatory_check_count"] == 19
    assert actual["physical_worker_fits"] == 6 and actual["full_refit_workers"] == 2
    candidate = ROOT / "submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip"
    previous = ROOT / "submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip"
    assert pin(candidate)["sha256"] == "26621e6958997398450400ec398f53392a7ad676d8461a2de90d66f8a218cf02"
    with zipfile.ZipFile(candidate) as current, zipfile.ZipFile(previous) as old:
        names = current.namelist()
        assert len(names) == 57 and all("/" not in n and n.endswith(".py") for n in names)
        assert current.testzip() is None
        changed = [n for n in names if current.read(n) != old.read(n)]
        assert changed == ["frankenml_llm.py"]

    # Re-observe only already-owned identities, with boot/start/namespace matching.
    canceled = read(evidence[1])
    retired = read(VALIDATION / "atomic_execution_exactzip_001/process_retired.json")
    identities = [o["registered_identity"] for o in canceled["observations"]] + retired["identities"]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    namespace = os.readlink("/proc/self/ns/pid")
    assert boot == "2e60b163-1e6e-4ab9-8cb2-66b9e2d21961" and namespace == "pid:[4026532217]"
    observations = []
    for identity in identities:
        path = Path("/proc") / str(identity["pid"])
        observed = None
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            observed = {"start_ticks": fields[19], "namespace": os.readlink(path / "ns/pid"), "boot_id": boot}
        except FileNotFoundError:
            pass
        present = bool(observed and all(str(observed[k]) == str(identity[k]) for k in observed))
        assert not present, "Owned training process still present"
        observations.append({"registered_identity": identity, "registered_identity_present": present, "observation": observed})

    result = {
        "schema": "v41_rev12_bounded_fix_readiness_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_BOUNDED_EXECUTION_AND_FEEDBACK_NOT_FULL_RUN_QUALIFICATION",
        "candidate": pin(candidate), "previous_candidate": pin(previous),
        "flat_python_files": 57, "changed_modules_vs_rev10": changed,
        "fixes": [
            "One complete planner decision per response; reject a mixed or multi-decision envelope before any partial admission.",
            "Accept a nonempty singleton object or one-item array losslessly, recording exact raw/canonical envelope provenance; malformed/ambiguous cases remain rejected.",
            "Latch request/response failure immediately so the planner cannot start an automatic retry before the owned watcher stops the series.",
        ],
        "model_split_quality_guards_changed": False,
        "rev10_full_series": {"status": "CANCELED_EXECUTION_CONTRACT_ERROR", "external_evaluation": False, "retry_or_resume": False},
        "rev11_bounded_live_contract": {"status": "FAIL_1_OF_2", "raw_failure_preserved": True},
        "rev12_source_tests_passed": 24,
        "rev12_auditor_tests_passed": 66,
        "auditor_mandatory_check_count": 19,
        "actual_live_calls": measure["actual_live_calls"],
        "actual_live_provider": "OpenCode Go mimo-v2.6-flash",
        "live_openrouter_calls": 0,
        "median_measured_http_seconds": measure["median_http_seconds"],
        "sum_measured_http_seconds": measure["sum_http_seconds"],
        "schema_or_transport_errors_rev12": 0,
        "physical_fit_workers": actual["physical_worker_fits"],
        "full_refit_workers": actual["full_refit_workers"],
        "fit_suite_wall_seconds": actual["wall_seconds"],
        "fit_cases": measure["cases"],
        "quality_diagnostics": actual["quality_diagnostics"],
        "feedback_checks": [{"case": c["case"], "score": c["fresh_score"], "utility": c["fresh_utility"], "numeric_equality": c["delivered_worker_score_utility_equal"], "chronology_valid": c["fit_completed_before_new_request"], "next_action_kind": c["subsequent_action_kind"], "next_action_trained": False} for c in chain["cases"]],
        "targets": {"raw_rmse": 0.30, "macro_f1": 0.68, "achieved_in_bounded_checks": False, "outer_assessed": False},
        "external_labels_or_prediction_contents_read": False,
        "new_full_series_launched": False,
        "full_run_qualification": "unavailable",
        "submission_promoted": False,
        "new_authorization_created": False,
        "limitations": [
            "Fixed TRAIN-only contexts and a bounded real component chain, not an autonomous three-hour run.",
            "The regression candidate is worse on the first historical matched temporal window and is not promoted.",
            "The subsequent stack and feature recipe are proposals only, not trained or selected.",
            "All previously studied tasks remain development diagnostics, not independent holdout or SOTA proof.",
        ],
        "owned_process_observations": observations,
        "evidence_files": records,
    }
    output = VALIDATION / "release_readiness_001.json"
    write_new(output, result)
    print(json.dumps({"path": str(output), "sha256": pin(output)["sha256"], "status": result["status"], "owned_identities_gone": len(observations)}))


if __name__ == "__main__":
    main()
