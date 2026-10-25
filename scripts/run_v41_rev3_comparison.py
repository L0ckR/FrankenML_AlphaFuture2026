#!/usr/bin/env python3
"""One corrected V41 candidate: two original tasks, three hours each.

Only this new runner owns orchestration. Historical helpers are source-pinned
and imported privately, never edited. No external quality is read before both
terminal receipts and retirement of every registered worker process.
The supplied full qualifier is mandatory: the V33 secondary-fact consumer alone
cannot qualify a run. Preparation uses constructors only; execution is explicit.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts"
PRIOR_SHA = "d549ac22701ad8667058dca1f9b530ec38fc6b1f229ad5b891fe7c24f26641ec"
HELPER_SHA = "68911dba5c9da0a592be4f8ebec5ac60627779185014368ca8a4749c430037a0"
PROBE_SHA = "6bc9cd6e047a39441bb7c3773328ddd176fd00e256b204465dd62d3193f858a7"
HISTORICAL_SUMMARY_SHA = "a381a5f73f2876bf7bb46abd665243dc4f228247c6fe45b6bedae3fdc19e5334"
HISTORICAL_WIRE_LATENCY_SHA = "eeb2d96bf16bad9a31a117387f69fda0158addb322c8afa887ee4afddffe49af"
EXECUTION_EQUIVALENCE_SOURCE_SHA = "d7a6f26a5778494d8f59d1f7c20ba84483d2ee57e7fd4561962ea1b31c7595c4"
HISTORICAL_FILES = {
    "comparison.json": "f85cda6ced74d9ca0661ce5bb779c8f1cf671cd2e2b4e4c69a7f79ac0d18c78f",
    "runs/v28/original_regression/harness_receipt.json": "b6dc3361f35cb9e66d3dd20ba684f4061b671bf1176e1685815bc50e221fa1fb",
    "runs/v28/original_classification_shift/harness_receipt.json": "af4f87dae35446b5714f90c1db386c5735bd723ef488dc7a2eec2f4e75063640",
    "runs/v28/original_regression/evidence.json": "edd0f1cdb5ce53aeca8f7310828d6723a757a713d9d6608c83503523fd003adc",
    "runs/v28/original_classification_shift/evidence.json": "bce2e3005ccc972bb4b7a3dc2f134e5e39ea2e856b1613a848c8125be4d4287b"}
ARMS = ("v41",)
CASES = ("original_regression", "original_classification_shift")
SEEDS = (20261028,)
OUTER_WALL_SECONDS = 10800
SETTINGS = {"seconds": 10620, "threads": 8, "memory_mb": 24576,
    "policy": "portfolio", "refit": True, "trial_seconds": 720,
    "trials": 10000, "secondary_fits": 40000, "llm_max_calls": 1000,
    "llm_max_tokens": 16000000}
WIRE_POLICY = {"model": "mimo-v2.6-flash", "wire_limit_parameter": "max_completion_tokens",
    "wire_limit": 8192, "timeout_seconds": 120., "sdk_max_retries": 0,
    "wire_policy_requested": "fast_json", "wire_policy_effective": "fast_json",
    "response_format": {"type": "json_object"}, "thinking_mode": "default", "thinking_override_applied": True}
QUALIFIER_CHECKS = ("report_exists", "source_exact_archive", "input_exact_manifest",
    "split_exact_constructor", "effective_config_exact_job", "trained_publication_provenance",
    "prediction_contract", "runtime_prediction_hash", "exact_live_provider_wire",
    "llm_proposal_training_feedback", "research_evidence_integrity", "repair_provenance",
    "ensemble_evidence_integrity", "selected_ancestry_integrity", "confirmation_refit_integrity",
    "synchronous_sequential_execution", "component_publication_integrity", "native_json_wire_integrity",
    "prefit_rejection_integrity")
PROMOTION = {"all_2_qualified_required": True, "historical_nonworse_each_task": True,
    "target_rmse_raw": .30, "target_macro_f1": .68,
    "scope": "single_candidate_single_seed_development_check_not_robust_paired_comparison"}
CANCELLED_PLAN = ROOT / "experiments/v34_hourly_20261024/comparison_hourly/comparison_plan.json"
CANCELLED_PLAN_SHA = "dbfb2d3cd107103298b2efdc86dc492ad66339ef3b8ca678da15e1a443b60637"
CANCELLATION = CANCELLED_PLAN.parent / "observer_user_cancellation_20261024.json"
CANCELLATION_RETIRED = CANCELLED_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
SUPERSEDED_PLAN = ROOT / "experiments/v35_three_hour_20261024/comparison_three_hour/comparison_plan.json"
SUPERSEDED_PLAN_SHA = "401be99296c9b8d5210724a621912e497bc145050093e82e88563e5d42e534a1"
SUPERSEDED_CANCELLATION = SUPERSEDED_PLAN.parent / "observer_user_cancellation_20261024.json"
SUPERSEDED_CANCELLATION_RETIRED = SUPERSEDED_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
PREDECESSOR_PLAN = ROOT / "experiments/v36_three_hour_20261024/comparison_three_hour/comparison_plan.json"
PREDECESSOR_PLAN_SHA = "cf148c4a4ace943ae42d8c608c5aa75e8c17767a7fe9540f5530f1b2f1c30d7c"
PREDECESSOR_RUNNER = HERE / "run_v36_comparison.py"
PREDECESSOR_RUNNER_SHA = "a0ccdad7cba297e22416b6480f329bdcdd835f8c5c3aa6ddd5f37772d88c9f44"
PREDECESSOR_CANCELLATION = PREDECESSOR_PLAN.parent / "observer_user_cancellation_20261024.json"
PREDECESSOR_RETIRED = PREDECESSOR_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
MANUAL_ROOT = ROOT / "experiments/v37_source_reproduction_20261024"
MANUAL_CANCELLATION = MANUAL_ROOT / "observer_user_cancellation_20261024.json"
MANUAL_RETIRED = MANUAL_ROOT / "observer_user_cancellation_retired_20261024.json"
MANUAL_PLAN_SHA = "083bef429ff831efdfc2fc4e98e463aa94053fd95075a1a9f265dcda69a5fb41"
LATEST_PREDECESSOR_PLAN = ROOT / "experiments/v37_three_hour_20261024/comparison_three_hour/comparison_plan.json"
LATEST_PREDECESSOR_PLAN_SHA = "e6e36dd80134866c7fb4b5aa2f78a7537db1e0ecba5f75570b7f8757744acc3d"
LATEST_PREDECESSOR_RUNNER = HERE / "run_v37_comparison.py"
LATEST_PREDECESSOR_RUNNER_SHA = "b59dbb7a7d969cf8dbfa79fd51252d9213e2f29339cf2c380b859764b98111a5"
LATEST_CANCELLATION = LATEST_PREDECESSOR_PLAN.parent / "observer_user_cancellation_20261024.json"
LATEST_RETIRED = LATEST_PREDECESSOR_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
CURRENT_PREDECESSOR_PLAN = ROOT / "experiments/v38_three_hour_20261024/comparison_three_hour/comparison_plan.json"
CURRENT_PREDECESSOR_PLAN_SHA = "53d9601ddbb11cb5717f5e59d46a595a0ee2710c9f69aae2b079c0b66f609319"
CURRENT_PREDECESSOR_RUNNER = HERE / "run_v38_comparison.py"
CURRENT_PREDECESSOR_RUNNER_SHA = "c3d2555b69d7046b15f4e0ae230c5c7099320a10e9d6c0745d8a0aa7c83e891b"
CURRENT_CANCELLATION = CURRENT_PREDECESSOR_PLAN.parent / "observer_user_cancellation_20261024.json"
CURRENT_RETIRED = CURRENT_PREDECESSOR_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
LAST_PREDECESSOR_PLAN = ROOT / "experiments/v39_three_hour_20261024/comparison_three_hour/comparison_plan.json"
LAST_PREDECESSOR_PLAN_SHA = "697b43585a1e8c41a4514b4e62cbe7b279096274150d8390d3631e14fec52ba8"
LAST_PREDECESSOR_RUNNER = HERE / "run_v39_comparison.py"
LAST_PREDECESSOR_RUNNER_SHA = "b641cda1f9787bae1b48214c848f42ced1a160f52e3803e280d612a9c30f0ff6"
LAST_CANCELLATION = LAST_PREDECESSOR_PLAN.parent / "observer_user_cancellation_20261024.json"
LAST_RETIRED = LAST_PREDECESSOR_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
STOPPED_PREDECESSOR_PLAN = ROOT / "experiments/v40_three_hour_20261024/comparison_three_hour/comparison_plan.json"
STOPPED_PREDECESSOR_PLAN_SHA = "da52ebeac5e12228d00e41e44925a5cc6c9547cb3d63c3b2c6ff7285869555e5"
STOPPED_PREDECESSOR_RUNNER = HERE / "run_v40_comparison.py"
STOPPED_PREDECESSOR_RUNNER_SHA = "af70cdaf6d9b52b89d0fecbcc021936848cfe121185e05d4207cba6aea7a5da7"
STOPPED_CANCELLATION = STOPPED_PREDECESSOR_PLAN.parent / "observer_user_cancellation_20261024.json"
STOPPED_RETIRED = STOPPED_PREDECESSOR_PLAN.parent / "observer_user_cancellation_retired_20261024.json"
OBSERVED_PREDECESSOR_PLAN = ROOT / "experiments/v41_three_hour_20261024/comparison_three_hour/comparison_plan.json"
OBSERVED_PREDECESSOR_PLAN_SHA = "073adf51618be0d7da08643002e4e0b9d86ec037b5e03bbd12da3edca6f23d4d"
OBSERVED_PREDECESSOR_RUNNER = HERE / "run_v41_comparison.py"
OBSERVED_PREDECESSOR_RUNNER_SHA = "effb1be8d962761de7d76fa3e4bf8e358b8ed219236d615fa40653b89f5a867d"
OBSERVED_STOP_ROOT = OBSERVED_PREDECESSOR_PLAN.parent.parent / "observer_provenance_stop_001"
REVISION_PREDECESSOR_PLAN = ROOT / "experiments/v41_rev1_three_hour_20261024/comparison_three_hour/comparison_plan.json"
REVISION_PREDECESSOR_PLAN_SHA = "1756df8caf4916dab81ac432d39c5d080819eeeddd2d6b354889fa5e40ab01d8"
REVISION_PREDECESSOR_RUNNER = HERE / "run_v41_rev1_comparison.py"
REVISION_PREDECESSOR_RUNNER_SHA = "a2bfcaa9c5c96269e0f41c048dc5c6f32376f3af9b4b7c15e3dcaf2fb55df893"
REVISION_STOP_ROOT = REVISION_PREDECESSOR_PLAN.parent.parent / "observer_planner_contract_stop_001"
V41_PROVIDER_SOURCE_SHA = "e6796337bdd9208626a01f24ca65fbcbe24edd4b6f8cae656bd940af05b1d945"
NEXT_PREDECESSOR_PLAN = ROOT / "experiments/v41_rev2_three_hour_20261024/comparison_three_hour/comparison_plan.json"
NEXT_PREDECESSOR_PLAN_SHA = "69a7f4914d84c512b6bdf3fc7b99fb5098a61da7460ba487b1420b6ea221c4f2"
NEXT_PREDECESSOR_RUNNER = HERE / "run_v41_rev2_comparison.py"
NEXT_PREDECESSOR_RUNNER_SHA = "330cb68cde1bd67e632e49beb35abb3c610a1b789317db69231cafbe00479064"
NEXT_STOP_ROOT = NEXT_PREDECESSOR_PLAN.parent.parent / "live_tracing"
USER_EXTENSION_PATH = ROOT / "experiments/v41_rev3_three_hour_20261024/user_extension_authorization.json"
PROTOCOL_OUTPUT = ROOT / "experiments/v41_rev3_three_hour_20261024/comparison_three_hour"
CANDIDATE_SHA256 = "cd505d5f49312aecacb42e94b33d4a73ddede34839b9289425aaa90b66cfa197"

AUDIT_GRACE_SECONDS = 300
MANUAL_CLOCK_ANCHOR_PATH = ROOT / "experiments/v34_source_research_20261024/machine_budget_started.json"
MANUAL_CLOCK_ANCHOR_SHA256 = "e8c5be419750516cdee9a77a44390e530adf6c4965e85173af481aa6f999033b"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, "Duplicate JSON key")
            out[key] = value
        return out
    def number(value):
        parsed = float(value)
        require(math.isfinite(parsed), "Nonfinite JSON number")
        return parsed
    def invalid(value):
        raise ValueError("Nonfinite JSON constant")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_float=number, parse_constant=invalid)


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None, "Timezone required")
    return parsed.timestamp()


def file_record(path):
    path = Path(path).resolve()
    require(path.is_file(), "Required sealed file is missing")
    return {"path": str(path), "sha256": sha(path)}


def check_file(record):
    require(file_record(record["path"]) == record, "Sealed file changed")
    return Path(record["path"])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers(prior_path, *, full_runtime=False):
    require(sha(HERE / "run_v29_comparison.py") == HELPER_SHA, "Historical helper changed")
    require(sha(prior_path) == PRIOR_SHA, "Exact immutable input/runtime predecessor required")
    old = load_module("_v41_private_v29", HERE / "run_v29_comparison.py")
    prior, base = old.verify(prior_path, full_runtime=full_runtime)
    return old, prior, base


def job_id(job):
    require(job.get("arm") in ARMS and job.get("case") in CASES
            and type(job.get("seed")) is int and job["seed"] in SEEDS, "Unknown attempt coordinates")
    return f"s{job['seed']}/{job['arm']}/{job['case']}"


def schedule():
    """Exactly one candidate; both tasks run once in disjoint eight-CPU pools."""
    jobs=[]
    for pool, case in enumerate(CASES):
        job={"arm":"v41", "case":case, "seed":SEEDS[0], "replicate":0,
             "batch":0, "pool":pool, "cpus":list(range(8*pool,8*(pool+1)))}
        job["attempt_id"]=job_id(job); jobs.append(job)
    return jobs


def design():
    return {"schema_version":1, "purpose":"v41_rev3_temporal_admission_three_hour_original_tasks",
        "orchestration_revision":"v41_rev3", "model_revision":"v41_rev8",
        "settings":SETTINGS, "outer_wall_seconds":OUTER_WALL_SECONDS,
        "seeds":list(SEEDS), "schedule":schedule(), "attempt_count":2,
        "concurrency":2, "outer_read_barrier":2, "no_retry":True, "no_resume":True,
        "model_fallback":False, "fail_stop_monitor_required":True, "monitor_poll_seconds":2., "wire_policy":WIRE_POLICY, "promotion_rule":PROMOTION,
        "machine_budget_seconds":43200, "attempt_audit_grace_seconds":AUDIT_GRACE_SECONDS,
        "launch_entry_reserve_seconds":AUDIT_GRACE_SECONDS,
        "user_extension_policy":"explicit_record_only_one_wave_original_clock_retained",
        "planned_agent_wave_seconds":10800, "engine_budget_seconds":10620,
        "startup_and_publication_margin_seconds":180,
        "exposure_status":{case:"previously_exposed_development_diagnostics" for case in CASES},
        "preceding_series":"cancelled_by_explicit_user_request_preserved_not_resumed",
        "old_external_results_read_for_new_design":False,
        "historical_controls":"previously_pinned_qualified_v28_no_new_control_fits",
        "selected_llm_weight_required":False, "forced_tabm_or_ensemble":False,
        "causal_scope":"single_candidate_development_observation_no_component_attribution",
        "metric_scale":"original_raw_rmse_and_macro_f1_no_rescaling"}


def archive_record(path, expected, old):
    require(isinstance(expected, str) and len(expected) == 64
        and all(c in "0123456789abcdef" for c in expected), "Final candidate SHA256 required")
    path = Path(path).resolve()
    require(sha(path) == expected, "Archive differs from declared SHA256")
    files = old.legacy().archive_files(path)
    require(all(name.endswith(".py") for name in files), "Python-only flat archive required")
    require(not {"frankenml_harness.py", "frankenml_async.py"} & files.keys(), "Excluded production architecture")
    require({"solution.py", "frankenml_sequential.py", "frankenml_providers.py"} <= files.keys(), "Incomplete release")
    return {"path": str(path), "sha256": expected,
            "source_files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}


def historical_reference(prior_path, prior, snapshot=None):
    """Reuse the sealed predecessor snapshot; do not decode historical comparisons."""
    require(snapshot is not None, "Sealed predecessor historical snapshot is mandatory; external reread forbidden")
    root = Path(prior_path).resolve().parent
    files = {str((root / name).resolve()): digest for name, digest in HISTORICAL_FILES.items()}
    require(all(sha(path) == digest for path, digest in files.items()), "Historical qualified fallback evidence changed")
    metrics = snapshot["metrics"]
    metric_sha = hashlib.sha256(json.dumps(metrics, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    require(metric_sha == HISTORICAL_SUMMARY_SHA, "Historical summary differs from exact qualified results")
    record = {"arm": "v28", "archive": prior["archives"]["v28"], "source_files": files,
        "metrics": metrics, "summary_sha256": metric_sha,
        "scope": "previously_exposed_single_seed_historical_release_safety_gate; not_paired_causal_evidence"}
    require(snapshot == record, "Historical fallback binding changed")
    return record


def environment(plan, directory, job, old, *, provider_env=None, constructor=False):
    job_id(job)
    inherited = old.legacy()
    inherited.SETTINGS = {**SETTINGS, "seed": job["seed"]}
    inherited.ARM_MODE = {**inherited.ARM_MODE, "v26": {"execution": "sync", "budget_mode": "time"}}
    projected = {"provider": plan["provider"], "arm_context": {"v26": inherited.ARM_CONTEXT["v26"]}}
    env = inherited.environment(projected, directory, "v26", provider_env=provider_env, constructor=constructor)
    # Historical helper fixes the hourly value; this candidate has 177 minutes
    # inside the independent three-hour watchdog, including finalization.
    env["FRANKEN_SECONDS"] = str(SETTINGS["seconds"])
    env["FRANKEN_LLM_WIRE_POLICY"] = "fast_json"
    env["FRANKEN_LLM_THINKING"] = "default"
    if constructor:
        # The constructor is network-blocked and has no key, but the strict
        # native wire resolver still needs the real, nonsecret route identity.
        endpoint = "https://opencode.ai/inference/go/openai/v1"
        require(plan["provider"]["model"] == "mimo-v2.6-flash"
            and hashlib.sha256(endpoint.encode()).hexdigest() == plan["provider"]["base_url_sha256"],
            "Constructor public provider route differs")
        env.update(OPENAI_MODEL=plan["provider"]["model"], OPENAI_BASE_URL=endpoint)
        require("OPENAI_API_KEY" not in env, "Constructor must remain credential-free")
    require(env["FRANKEN_SEED"] == env["PYTHONHASHSEED"] == str(job["seed"]), "Seed propagation failed")
    return env


def validate_contracts(path, archives, cases):
    path = Path(path).resolve(); contracts = read(path)
    require(set(contracts) == {job_id(j) for j in schedule()}, "Both constructor contracts required")
    parts = {}
    for job in schedule():
        key = job_id(job); archive = archives[job["arm"]]; case = cases[job["case"]]
        record = contracts[key]
        expected_path = path.parent / "contracts" / key / "constructor.json"
        require(Path(record["path"]).resolve() == expected_path, "Constructor outside fresh attempt directory")
        report = read(check_file(record))
        require(report["case"] == job["case"] and report["arm"] == job["arm"]
            and report["archive_sha256"] == archive["sha256"] and report["source_files"] == archive["source_files"]
            and report["input_sha256"] == case["input_sha256"], "Constructor identity differs")
        require(report["worker_sha256"] == sha(HERE / "prepare_v26_constructor.py")
            and report["models_fitted"] == report["provider_calls"] == 0
            and all(report[k] is v for k, v in {"outer_labels_read": False,
                "credential_free": True, "network_blocked": True}.items()), "Constructor scope differs")
        common = report["common_split"]
        require(Path(common["path"]).resolve() == expected_path.parent / "split.json", "Partition path differs")
        require(sha(common["path"]) == common["sha256"], "Constructor partition changed")
        split = read(common["path"])
        require(split["seed"] == job["seed"]
            and split["source_train_sha256"] == case["input_sha256"]["data/train.csv"], "Constructor seed/data differs")
        arrays = [split[k] for k in ("train_indices", "valid_indices", "confirmation_indices", "excluded_indices")]
        require(all(isinstance(a, list) for a in arrays) and arrays[0] and arrays[1], "Empty partition")
        flat = sum(arrays, [])
        require(all(type(i) is int and i >= 0 for i in flat)
            and sorted(flat) == list(range(report["canonical_metadata"]["train_rows"])), "Invalid partition coverage")
        digest = hashlib.sha256(b"".join(struct.pack("<" + str(len(a)) + "q", *a) for a in arrays[:3])).hexdigest()
        require(digest == common["engine_split_hash"], "Partition identity differs")
        predecessor = revision_predecessor_plan()
        original_key = f"s{job['seed']}/v41/{job['case']}"
        original = read(check_file(predecessor["contracts"][original_key]))
        original_split = read(check_file({k: original["common_split"][k] for k in ("path", "sha256")}))
        require(all(split[k] == original_split[k] for k in
            ("train_indices", "valid_indices", "confirmation_indices", "excluded_indices", "seed", "source_train_sha256")),
            "V41 rev1 must reproduce the exact V41 partitions")
        expected = {"seconds": 10620, "threads": 8, "memory_mb": 24576, "seed": job["seed"],
            "policy": "portfolio", "refit": True, "llm": True, "llm_features": True,
            "trial_seconds": 720, "max_trials": 10000, "max_secondary_fits": 40000,
            "llm_execution": "sync", "budget_mode": "time"}
        require(all(report["effective_config"].get(k) == v for k, v in expected.items()), "Constructor effective configuration differs")
        require(report["planner_limits"]["max_calls"] == 1000
            and report["planner_limits"]["max_output_tokens"] == 16000000, "Planner caps differ")
        require(all(report["canonical_metadata"][k] == case["metadata"][k] for k in
            ("task_type", "metric", "target", "id_columns", "train_rows", "test_rows", "output_columns")), "Task contract differs")
        pair = (job["case"], job["seed"])
        if pair in parts:
            require(parts[pair] == arrays, "B/C partition arrays differ for task/seed")
        parts[pair] = arrays
    return contracts


def prepare(args):
    old, prior, base = helpers(args.prior, full_runtime=True)
    next_cancelled_series_evidence(old)
    runtime = old.runtime_identity(args.runtime_seal, base, full=True)
    require(runtime == prior["runtime_seal"], "Reuse exact CPU runtime; no reseal")
    archives = {"v41": archive_record(args.candidate, args.candidate_sha256, old)}
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    started = {"archives": archives, "prior": file_record(args.prior), "runtime_seal": runtime,
        "settings": SETTINGS, "seeds": list(SEEDS), "created_utc": utc(), "models_fitted": 0,
        "provider_calls": 0, "outer_labels_read": False}
    write_new(output / "started.json", started)
    for arm, archive in archives.items():
        source = output / "source" / arm; source.mkdir(parents=True)
        for name, data in old.legacy().archive_files(archive["path"]).items():
            (source / name).write_bytes(data)
    contracts = {}
    for job in schedule():
        key = job_id(job); archive = archives[job["arm"]]
        request = {"source": str(output / "source" / job["arm"]), "source_files": archive["source_files"],
            "case": job["case"], "arm": job["arm"], "case_directory": prior["cases"][job["case"]]["path"],
            "seed": job["seed"], "archive_sha256": archive["sha256"],
            "input_sha256": prior["cases"][job["case"]]["input_sha256"],
            "probe": str(output / "probes" / key), "output": str(output / "contracts" / key)}
        request_path = output / (key.replace("/", "__") + ".request.json")
        write_new(request_path, request)
        env = environment(prior, output / key, job, old, constructor=True)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        def limits():
            os.sched_setaffinity(0, {0}); os.nice(19)
        with request_path.with_suffix(".log").open("x") as log:
            result = subprocess.run([sys.executable, str(HERE / "prepare_v26_constructor.py"), "--request", str(request_path)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240, preexec_fn=limits)
        require(result.returncode == 0, "Constructor failed; artifacts retained; no automatic retry")
        contracts[key] = file_record(Path(request["output"]) / "constructor.json")
    write_new(output / "contracts.json", contracts)
    validate_contracts(output / "contracts.json", archives, prior["cases"])
    print(json.dumps({"contracts": str(output / "contracts.json"), "fits": 0, "api_calls": 0}))


def qualifier_record(path, expected, archives):
    require(sha(path) == expected, "Full qualifier SHA mismatch")
    module = load_module("_v41_bound_full_qualifier", Path(path).resolve())
    require(module.QUALIFIER_API_VERSION == 1 and module.FULL_RUN_QUALIFIER is True
        and callable(module.audit_attempt), "A narrow consumer cannot qualify complete runs")
    require(module.ARCHIVE_SHA256 == {a: v["sha256"] for a, v in archives.items()}, "Qualifier not bound to the exact candidate ZIP")
    deps = module.DEPENDENCY_SHA256
    require(isinstance(deps, dict) and deps, "Qualifier must declare pinned dependencies")
    require(all(str(Path(p).resolve()) == p and sha(p) == digest for p, digest in deps.items()), "Qualifier dependency changed")
    return {**file_record(path), "dependency_sha256": deps, "api_version": 1,
            "archive_sha256": module.ARCHIVE_SHA256}


def _inherited_machine_budget(path, old):
    item = read(path)
    require(item.get("schema_version") == 1 and item.get("manual_phase_completed") is True, "Completed manual readiness required")
    require(item.get("manual_budget_seconds") == 7200 and item.get("manual_cleanup_grace_seconds") == 30,
        "Manual fit ceiling is7200s; only30s cleanup grace is allowed within the same twelve hours")
    require(type(item.get("manual_wall_seconds")) in (int, float)
        and 0 <= item["manual_wall_seconds"] <= 7230, "Manual phase exceeds two hours plus cleanup grace")
    require(timestamp(item["deadline_utc"]) - timestamp(item["machine_started_utc"]) == 43200,
        "Machine deadline must be twelve hours from original research start")
    require(timestamp(item["machine_started_utc"]) <= time.time(), "Machine clock cannot start in the future")
    expected_anchor = {"path": str(MANUAL_CLOCK_ANCHOR_PATH.resolve()), "sha256": MANUAL_CLOCK_ANCHOR_SHA256}
    require(item.get("machine_clock_anchor") == expected_anchor, "Original machine clock anchor identity differs")
    anchor = read(check_file(expected_anchor))
    require(anchor.get("total_seconds") == 43200 and all(item.get(k) == anchor.get(k)
        for k in ("machine_started_utc", "deadline_utc", "host_namespace")),
        "Readiness must preserve original machine clock; reset forbidden")
    require(item["host_namespace"] == old.namespace_identity(), "Machine budget belongs to another host boot/namespace")
    require(isinstance(item.get("prerequisite_files"), list) and item["prerequisite_files"], "Manual readiness needs sealed source receipts")
    for row in item["prerequisite_files"]:
        check_file(row)
    require(isinstance(item.get("registered_processes"), list), "Prior process registry required")
    for row in item["registered_processes"]:
        require(valid_process_identity(row), "Invalid prior process identity")
    require(sha(CANCELLED_PLAN) == CANCELLED_PLAN_SHA, "Cancelled protocol changed")
    cancellation=read(CANCELLATION); retired=read(CANCELLATION_RETIRED)
    require(cancellation["status"] == "cancelled_by_explicit_user_request"
        and cancellation["old_plan_sha256"] == CANCELLED_PLAN_SHA
        and retired["cancellation_record_sha256"] == sha(CANCELLATION)
        and retired["process_tree_retired"] is True
        and retired["original_terminal_receipts_unchanged"] is True,
        "Explicit cancellation and retirement proof required")
    prerequisites={row["path"]:row["sha256"] for row in item["prerequisite_files"]}
    require(all(prerequisites.get(str(p.resolve())) == sha(p) for p in
        (CANCELLED_PLAN,CANCELLATION,CANCELLATION_RETIRED)), "Cancellation evidence not sealed")
    require(all(p in item["registered_processes"] for p in cancellation["owned_processes"]),
        "Cancelled owned processes absent from retirement barrier")
    for relative,digest in cancellation["preserved_terminal_receipt_hashes"].items():
        require(sha(CANCELLED_PLAN.parent/relative)==digest, "Cancelled terminal receipt changed")
    require(sha(SUPERSEDED_PLAN) == SUPERSEDED_PLAN_SHA, "Superseded V35 protocol changed")
    superseded = read(SUPERSEDED_PLAN)
    stopped = read(SUPERSEDED_CANCELLATION)
    gone = read(SUPERSEDED_CANCELLATION_RETIRED)
    require(stopped["status"] == "cancelled_by_explicit_user_request"
        and stopped["old_plan_sha256"] == SUPERSEDED_PLAN_SHA
        and gone["cancellation_record_sha256"] == sha(SUPERSEDED_CANCELLATION)
        and gone["process_tree_retired"] is True
        and gone["original_terminal_receipts_unchanged"] is True
        and gone["owned_live_processes_remaining"] == [],
        "Explicit V35 cancellation and complete retirement proof required")
    require(all(prerequisites.get(str(p.resolve())) == sha(p) for p in
        (SUPERSEDED_PLAN, SUPERSEDED_CANCELLATION, SUPERSEDED_CANCELLATION_RETIRED)),
        "V35 cancellation evidence not sealed")
    require(all(p in item["registered_processes"] for p in
        superseded["machine_budget"]["registered_processes"] + stopped["owned_processes"]),
        "Inherited or stopped V35 process missing from retirement barrier")
    registrations = [read(SUPERSEDED_PLAN.parent / "detached_launch_000.json")]
    registrations.extend(read(p) for p in (SUPERSEDED_PLAN.parent / "launch_records").glob("*.json")
                         if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))
    require(all(r.get("plan_sha256") == SUPERSEDED_PLAN_SHA
                and r.get("host_namespace") == item["host_namespace"]
                and valid_process_identity(r.get("process"))
                and r["process"] in item["registered_processes"] for r in registrations),
        "V35 registration not represented in predecessor process barrier")
    require(all(prerequisites.get(str(p.resolve())) == sha(p) for p in
        [SUPERSEDED_PLAN.parent / "detached_launch_000.json", *[
            p for p in (SUPERSEDED_PLAN.parent / "launch_records").glob("*.json")
            if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json")]]),
        "V35 launch registrations not sealed")
    for relative, digest in stopped["preserved_terminal_receipt_hashes"].items():
        require(sha(SUPERSEDED_PLAN.parent / relative) == digest, "Stopped V35 terminal receipt changed")
    return item


def predecessor_plan():
    require(sha(PREDECESSOR_PLAN) == PREDECESSOR_PLAN_SHA
        and sha(PREDECESSOR_RUNNER) == PREDECESSOR_RUNNER_SHA, "Frozen V36 predecessor changed")
    return read(PREDECESSOR_PLAN)


def cancelled_series_evidence(old):
    """Verify explicit cancellation without pretending cancelled fits completed."""
    predecessor = predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == predecessor["host_namespace"], "Cancellation proof belongs to another host")
    evidence_paths = [PREDECESSOR_PLAN, PREDECESSOR_RUNNER, check_file(predecessor["machine_budget_file"])]
    processes = list(predecessor["machine_budget"]["registered_processes"])
    for series, cancellation_path, retired_path in (
            ("v36", PREDECESSOR_CANCELLATION, PREDECESSOR_RETIRED),
            ("manual", MANUAL_CANCELLATION, MANUAL_RETIRED)):
        stopped, gone = read(cancellation_path), read(retired_path)
        evidence_paths.extend((cancellation_path, retired_path))
        require(stopped.get("series") == gone.get("series") == series
            and stopped.get("receipts_modified") is False and stopped.get("automatic_retry") is False
            and gone.get("all_registered_and_observed_owned_processes_retired") is True
            and gone.get("remaining") == [] and gone.get("receipts_modified") is False
            and gone.get("resume_forbidden") is True
            and stopped.get("processes") == gone.get("processes")
            and gone.get("process_count") == len(gone.get("processes", []))
            and gone.get("process_count", 0) > 0, "Explicit cancellation and retirement proof required for " + series)
        roots = stopped.get("registered_roots")
        require(isinstance(roots, list) and roots and all(r.get("expected") == r.get("observed")
            and r["expected"] in stopped["processes"] for r in roots), "Cancellation root ownership differs for " + series)
        require(stopped.get("terminal_receipts_at_cancellation") == 0,
            "This cancelled series had no terminal receipts; do not synthesize completion")
        for row in stopped["processes"]:
            require(set(row) == {"pid", "start_ticks", "boot_id", "namespace"}
                and valid_process_identity({k: row[k] for k in ("pid", "start_ticks")}) and row.get("boot_id") == namespace["boot_id"]
                and row.get("namespace") == namespace["pid_namespace"], "Cancelled process boot/namespace differs")
            identity = {k: row[k] for k in ("pid", "start_ticks")}
            require(old.legacy().process_identity(row["pid"]) != identity, "Cancelled owned process remains active")
            if identity not in processes: processes.append(identity)
        if series == "v36":
            paths = [PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
                p for p in (PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
                if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
            require(len(paths) == 3 and len(roots) == 3, "V36 supervisor and both runners required")
            registered = []
            for path in paths:
                record = read(path)
                require(record.get("plan_sha256") == PREDECESSOR_PLAN_SHA
                    and record.get("host_namespace") == namespace, "V36 registration identity differs")
                full = {**record["process"], "boot_id": namespace["boot_id"], "namespace": namespace["pid_namespace"]}
                require(full in [r["expected"] for r in roots], "Registered V36 root absent from cancellation")
                registered.append(record["process"])
            require(len({(r["pid"], r["start_ticks"]) for r in registered}) == 3, "Duplicate V36 roots")
            require(not list((PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
                "Cancelled V36 terminal receipts differ from stop record")
            evidence_paths.extend(paths)
        else:
            require(stopped.get("manual_original_fit_started") is False
                and not (MANUAL_ROOT / "all_phase_started.json").exists(), "Manual studies already started")
            require(sha(MANUAL_ROOT / "study_plan.json") == MANUAL_PLAN_SHA, "Cancelled manual plan changed")
            evidence_paths.append(MANUAL_ROOT / "study_plan.json")
            for name in ("queued_launch.json", "queue_started.json", "launch_intent.json"):
                path = MANUAL_ROOT / name; record = read(path); evidence_paths.append(path)
                require(record.get("plan_sha256") == MANUAL_PLAN_SHA, "Manual registration belongs to another plan")
                if name != "launch_intent.json":
                    require(record.get("process") in [r["expected"] for r in roots],
                        "Registered manual queue absent from cancellation")
    return predecessor, processes, [file_record(p) for p in evidence_paths]


def latest_predecessor_plan():
    require(sha(LATEST_PREDECESSOR_PLAN) == LATEST_PREDECESSOR_PLAN_SHA
        and sha(LATEST_PREDECESSOR_RUNNER) == LATEST_PREDECESSOR_RUNNER_SHA,
        "Frozen V37 predecessor changed")
    return read(LATEST_PREDECESSOR_PLAN)


def latest_cancelled_series_evidence(old):
    _, processes, evidence = cancelled_series_evidence(old)
    latest = latest_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == latest["host_namespace"], "V37 cancellation host differs")
    stopped, gone = read(LATEST_CANCELLATION), read(LATEST_RETIRED)
    require(stopped.get("series") == gone.get("series") == "v37"
        and stopped.get("receipts_modified") is False and stopped.get("automatic_retry") is False
        and gone.get("all_registered_and_observed_owned_processes_retired") is True
        and gone.get("remaining") == [] and gone.get("receipts_modified") is False
        and gone.get("resume_forbidden") is True and stopped.get("processes") == gone.get("processes")
        and gone.get("process_count") == len(gone.get("processes", []))
        and gone.get("process_count", 0) > 0 and stopped.get("terminal_receipts_at_cancellation") == 0,
        "Explicit V37 cancellation and retirement required without invented terminal receipts")
    roots = stopped.get("registered_roots")
    require(isinstance(roots, list) and len(roots) == 3 and all(r.get("expected") == r.get("observed")
        and r["expected"] in stopped["processes"] for r in roots), "V37 cancellation ownership differs")
    paths = [LATEST_PREDECESSOR_PLAN, LATEST_PREDECESSOR_RUNNER, LATEST_CANCELLATION,
             LATEST_RETIRED, check_file(latest["machine_budget_file"])]
    for row in stopped["processes"]:
        require(set(row) == {"pid", "start_ticks", "boot_id", "namespace"}
            and valid_process_identity({k: row[k] for k in ("pid", "start_ticks")})
            and row["boot_id"] == namespace["boot_id"] and row["namespace"] == namespace["pid_namespace"],
            "V37 cancelled process boot/namespace differs")
        identity = {k: row[k] for k in ("pid", "start_ticks")}
        require(old.legacy().process_identity(row["pid"]) != identity, "V37 cancelled process remains active")
        if identity not in processes: processes.append(identity)
    registrations = [LATEST_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (LATEST_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations) == 3, "V37 supervisor and both runner registrations required")
    registered = []
    for path in registrations:
        record = read(path)
        require(record.get("plan_sha256") == LATEST_PREDECESSOR_PLAN_SHA
            and record.get("host_namespace") == namespace, "V37 registration belongs to another plan/host")
        full = {**record["process"], "boot_id": namespace["boot_id"], "namespace": namespace["pid_namespace"]}
        require(full in [r["expected"] for r in roots], "V37 registered root absent from cancellation")
        registered.append(record["process"])
    require(len({(r["pid"],r["start_ticks"]) for r in registered}) == 3, "Duplicate V37 registered root")
    require(not list((LATEST_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "Cancelled V37 terminal receipts differ from stop record")
    paths.extend(registrations)
    require(all(row in processes for row in latest["machine_budget"]["registered_processes"]),
        "V37 inherited cancellation chain differs")
    return latest, processes, evidence + [file_record(p) for p in paths]


def current_predecessor_plan():
    require(sha(CURRENT_PREDECESSOR_PLAN) == CURRENT_PREDECESSOR_PLAN_SHA
        and sha(CURRENT_PREDECESSOR_RUNNER) == CURRENT_PREDECESSOR_RUNNER_SHA,
        "Frozen V38 predecessor changed")
    return read(CURRENT_PREDECESSOR_PLAN)


def current_cancelled_series_evidence(old):
    _, processes, evidence = latest_cancelled_series_evidence(old)
    latest = current_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == latest["host_namespace"], "V38 cancellation host differs")
    stopped, gone = read(CURRENT_CANCELLATION), read(CURRENT_RETIRED)
    require(stopped.get("series") == gone.get("series") == "v38"
        and stopped.get("receipts_modified") is False and stopped.get("automatic_retry") is False
        and gone.get("all_registered_and_observed_owned_processes_retired") is True
        and gone.get("remaining") == [] and gone.get("receipts_modified") is False
        and gone.get("resume_forbidden") is True and stopped.get("processes") == gone.get("processes")
        and gone.get("process_count") == len(gone.get("processes", []))
        and gone.get("process_count", 0) > 0 and stopped.get("terminal_receipts_at_cancellation") == 0,
        "Explicit V38 cancellation and retirement required without invented terminal receipts")
    roots = stopped.get("registered_roots")
    require(isinstance(roots, list) and len(roots) == 3 and all(r.get("expected") == r.get("observed")
        and r["expected"] in stopped["processes"] for r in roots), "V38 cancellation ownership differs")
    paths = [CURRENT_PREDECESSOR_PLAN, CURRENT_PREDECESSOR_RUNNER, CURRENT_CANCELLATION,
             CURRENT_RETIRED, check_file(latest["machine_budget_file"])]
    for row in stopped["processes"]:
        require(set(row) == {"pid", "start_ticks", "boot_id", "namespace"}
            and valid_process_identity({k: row[k] for k in ("pid", "start_ticks")})
            and row["boot_id"] == namespace["boot_id"] and row["namespace"] == namespace["pid_namespace"],
            "V38 cancelled process boot/namespace differs")
        identity = {k: row[k] for k in ("pid", "start_ticks")}
        require(old.legacy().process_identity(row["pid"]) != identity, "V38 cancelled process remains active")
        if identity not in processes: processes.append(identity)
    registrations = [CURRENT_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (CURRENT_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations) == 3, "V38 supervisor and both runner registrations required")
    registered = []
    for path in registrations:
        record = read(path)
        require(record.get("plan_sha256") == CURRENT_PREDECESSOR_PLAN_SHA
            and record.get("host_namespace") == namespace, "V38 registration belongs to another plan/host")
        full = {**record["process"], "boot_id": namespace["boot_id"], "namespace": namespace["pid_namespace"]}
        require(full in [r["expected"] for r in roots], "V38 registered root absent from cancellation")
        registered.append(record["process"])
    require(len({(r["pid"],r["start_ticks"]) for r in registered}) == 3, "Duplicate V38 registered root")
    require(not list((CURRENT_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "Cancelled V38 terminal receipts differ from stop record")
    paths.extend(registrations)
    require(all(row in processes for row in latest["machine_budget"]["registered_processes"]),
        "V38 inherited cancellation chain differs")
    return latest, processes, evidence + [file_record(p) for p in paths]


def last_predecessor_plan():
    require(sha(LAST_PREDECESSOR_PLAN) == LAST_PREDECESSOR_PLAN_SHA
        and sha(LAST_PREDECESSOR_RUNNER) == LAST_PREDECESSOR_RUNNER_SHA,
        "Frozen V39 predecessor changed")
    return read(LAST_PREDECESSOR_PLAN)


def last_cancelled_series_evidence(old):
    _, processes, evidence = current_cancelled_series_evidence(old)
    latest = last_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == latest["host_namespace"], "V39 cancellation host differs")
    stopped, gone = read(LAST_CANCELLATION), read(LAST_RETIRED)
    require(stopped.get("series") == gone.get("series") == "v39"
        and stopped.get("receipts_modified") is False and stopped.get("automatic_retry") is False
        and gone.get("all_registered_and_observed_owned_processes_retired") is True
        and gone.get("remaining") == [] and gone.get("receipts_modified") is False
        and gone.get("resume_forbidden") is True and stopped.get("processes") == gone.get("processes")
        and gone.get("process_count") == len(gone.get("processes", []))
        and gone.get("process_count", 0) > 0 and stopped.get("terminal_receipts_at_cancellation") == 0,
        "Explicit V39 cancellation and retirement required without invented terminal receipts")
    roots = stopped.get("registered_roots")
    require(isinstance(roots, list) and len(roots) == 3 and all(r.get("expected") == r.get("observed")
        and r["expected"] in stopped["processes"] for r in roots), "V39 cancellation ownership differs")
    paths = [LAST_PREDECESSOR_PLAN, LAST_PREDECESSOR_RUNNER, LAST_CANCELLATION,
             LAST_RETIRED, check_file(latest["machine_budget_file"])]
    for row in stopped["processes"]:
        require(set(row) == {"pid", "start_ticks", "boot_id", "namespace"}
            and valid_process_identity({k: row[k] for k in ("pid", "start_ticks")})
            and row["boot_id"] == namespace["boot_id"] and row["namespace"] == namespace["pid_namespace"],
            "V39 cancelled process boot/namespace differs")
        identity = {k: row[k] for k in ("pid", "start_ticks")}
        require(old.legacy().process_identity(row["pid"]) != identity, "V39 cancelled process remains active")
        if identity not in processes: processes.append(identity)
    registrations = [LAST_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (LAST_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations) == 3, "V39 supervisor and both runner registrations required")
    registered = []
    for path in registrations:
        record = read(path)
        require(record.get("plan_sha256") == LAST_PREDECESSOR_PLAN_SHA
            and record.get("host_namespace") == namespace, "V39 registration belongs to another plan/host")
        full = {**record["process"], "boot_id": namespace["boot_id"], "namespace": namespace["pid_namespace"]}
        require(full in [r["expected"] for r in roots], "V39 registered root absent from cancellation")
        registered.append(record["process"])
    require(len({(r["pid"],r["start_ticks"]) for r in registered}) == 3, "Duplicate V39 registered root")
    require(not list((LAST_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "Cancelled V39 terminal receipts differ from stop record")
    paths.extend(registrations)
    require(all(row in processes for row in latest["machine_budget"]["registered_processes"]),
        "V39 inherited cancellation chain differs")
    return latest, processes, evidence + [file_record(p) for p in paths]


def stopped_predecessor_plan():
    require(sha(STOPPED_PREDECESSOR_PLAN) == STOPPED_PREDECESSOR_PLAN_SHA
        and sha(STOPPED_PREDECESSOR_RUNNER) == STOPPED_PREDECESSOR_RUNNER_SHA, "Frozen V40 predecessor changed")
    return read(STOPPED_PREDECESSOR_PLAN)


def stopped_cancelled_series_evidence(old):
    _, processes, evidence = last_cancelled_series_evidence(old)
    previous = stopped_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == previous["host_namespace"], "V40 cancellation host differs")
    stopped, gone = read(STOPPED_CANCELLATION), read(STOPPED_RETIRED)
    require(stopped.get("schema") == "observer_user_cancellation_v1"
        and gone.get("schema") == "observer_user_cancellation_retired_v1"
        and stopped.get("plan_sha256") == gone.get("plan_sha256") == STOPPED_PREDECESSOR_PLAN_SHA
        and stopped.get("boot_id") == namespace["boot_id"] and stopped.get("pid_namespace") == namespace["pid_namespace"]
        and gone.get("host_namespace") == {k: namespace[k] for k in ("boot_id", "pid_namespace")}
        and gone.get("cancellation_sha256") == sha(STOPPED_CANCELLATION)
        and stopped.get("automatic_retry") is False and stopped.get("receipts_modified") is False
        and gone.get("receipts_modified") is False and gone.get("remaining") == []
        and stopped.get("outer_data_read") is False and gone.get("outer_data_read") is False
        and gone.get("terminal_receipts_count") == 0, "Exact V40 cancellation/retirement proof required")
    owned, observations, roots = stopped.get("owned_processes"), gone.get("observations"), stopped.get("roots")
    require(isinstance(owned, list) and owned and isinstance(observations, list)
        and len(owned) == gone.get("registered_and_descendant_process_count") == len(observations)
        and [o.get("expected") for o in observations] == owned
        and all(o.get("observed") is None for o in observations), "V40 retirement observations differ")
    require(isinstance(roots, list) and len(roots) == 3 and all(valid_process_identity(x) for x in roots),
        "V40 registered roots required")
    owned_ids = []
    for row in owned:
        identity = {k: row.get(k) for k in ("pid", "start_ticks")}
        require(valid_process_identity(identity) and old.legacy().process_identity(identity["pid"]) != identity,
            "V40 owned process remains active or identity invalid")
        owned_ids.append(identity)
        if identity not in processes: processes.append(identity)
    require(len({(x["pid"],x["start_ticks"]) for x in owned_ids}) == len(owned_ids)
        and all(x in owned_ids for x in roots), "V40 ownership duplicates or missing roots")
    registrations = [STOPPED_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (STOPPED_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations) == 3, "V40 supervisor and both runner registrations required")
    registered=[]
    for path in registrations:
        record=read(path)
        require(record.get("plan_sha256") == STOPPED_PREDECESSOR_PLAN_SHA
            and record.get("host_namespace") == namespace and record.get("process") in roots,
            "V40 registration belongs to another plan/host")
        registered.append(record["process"])
    require(len({(x["pid"],x["start_ticks"]) for x in registered}) == 3
        and not list((STOPPED_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "V40 duplicate roots or unexpected terminal receipts")
    require(all(x in processes for x in previous["machine_budget"]["registered_processes"]),
        "V40 inherited cancellation chain differs")
    paths=[STOPPED_PREDECESSOR_PLAN, STOPPED_PREDECESSOR_RUNNER, STOPPED_CANCELLATION,
        STOPPED_RETIRED, check_file(previous["machine_budget_file"]), *registrations]
    return previous, processes, evidence + [file_record(p) for p in paths]


def observed_predecessor_plan():
    require(sha(OBSERVED_PREDECESSOR_PLAN) == OBSERVED_PREDECESSOR_PLAN_SHA
        and sha(OBSERVED_PREDECESSOR_RUNNER) == OBSERVED_PREDECESSOR_RUNNER_SHA,
        "Frozen V41 predecessor changed")
    return read(OBSERVED_PREDECESSOR_PLAN)


def observed_cancelled_series_evidence(old):
    _, processes, evidence = stopped_cancelled_series_evidence(old)
    previous = observed_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == previous["host_namespace"], "V41 cancellation host differs")
    intent_path, retired_path = (OBSERVED_STOP_ROOT / name for name in
        ("fail_stop_intent.json", "fail_stop_retired.json"))
    watcher_path = OBSERVED_STOP_ROOT / "watcher_retired.json"
    intent, retired, watcher = read(intent_path), read(retired_path), read(watcher_path)
    require(intent.get("schema") == "v41_fail_stop_intent_v1"
        and retired.get("schema") == "v41_fail_stop_retirement_v1"
        and intent.get("plan_sha256") == retired.get("plan_sha256") == OBSERVED_PREDECESSOR_PLAN_SHA
        and intent.get("host_namespace") == retired.get("host_namespace") == namespace
        and retired.get("ownership_frozen") is True and retired.get("all_owned_processes_retired") is True
        and retired.get("remaining") == [] and retired.get("resume_forbidden") is True
        and all(x.get("automatic_retry") is False and x.get("receipts_modified") is False
                and x.get("external_data_read") is False for x in (intent, retired)),
        "Exact V41 observer stop/retirement proof required")
    roots, owned = retired.get("registered_roots"), retired.get("owned_processes")
    require(isinstance(roots,list) and len(roots)==3 and roots==intent.get("registered_roots")
        and isinstance(owned,list) and owned and all(x in owned for x in roots),
        "V41 owned root coverage differs")
    require(watcher.get("retired") is True and watcher.get("observed_after") is None
        and watcher.get("receipts_modified") is False, "V41 watcher retirement required")
    watcher_registration = OBSERVED_PREDECESSOR_PLAN.parent.parent / "live_tracing/registration.json"
    registered_watcher = read(watcher_registration)
    require(registered_watcher.get("protocol_sha256") == OBSERVED_PREDECESSOR_PLAN_SHA
        and registered_watcher.get("process") == watcher.get("expected"), "V41 watcher identity differs")
    for row in [*owned, watcher["expected"]]:
        identity = {k:row.get(k) for k in ("pid","start_ticks")}
        require(set(row)=={"pid","start_ticks","boot_id","namespace"}
            and row["boot_id"]==namespace["boot_id"] and row["namespace"]==namespace["pid_namespace"]
            and valid_process_identity(identity)
            and old.legacy().process_identity(identity["pid"]) != identity,
            "V41 owned process remains active or full host identity invalid")
        if identity not in processes: processes.append(identity)
    require(len({(x["pid"],x["start_ticks"]) for x in owned})==len(owned), "Duplicate V41 identity")
    registrations = [OBSERVED_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (OBSERVED_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations)==3, "V41 supervisor and both runner registrations required")
    registered=[]
    for path in registrations:
        item=read(path); small=item.get("process",{})
        full={**small,"boot_id":namespace["boot_id"],"namespace":namespace["pid_namespace"]}
        require(item.get("plan_sha256")==OBSERVED_PREDECESSOR_PLAN_SHA
            and item.get("host_namespace")==namespace and full in roots,
            "V41 registration belongs to another plan/host")
        registered.append(small)
    require(len({(x["pid"],x["start_ticks"]) for x in registered})==3
        and not list((OBSERVED_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "V41 duplicate roots or unexpected terminal receipts")
    for row in previous["machine_budget"]["registered_processes"]:
        require(valid_process_identity(row), "V41 inherited identity invalid")
        if row not in processes: processes.append(row)
    paths=[OBSERVED_PREDECESSOR_PLAN,OBSERVED_PREDECESSOR_RUNNER,intent_path,retired_path,
        watcher_path,watcher_registration,OBSERVED_STOP_ROOT / "chain_snapshot.json",
        check_file(previous["machine_budget_file"]),*registrations]
    return previous,processes,evidence+[file_record(p) for p in paths]


def revision_predecessor_plan():
    require(sha(REVISION_PREDECESSOR_PLAN) == REVISION_PREDECESSOR_PLAN_SHA
        and sha(REVISION_PREDECESSOR_RUNNER) == REVISION_PREDECESSOR_RUNNER_SHA,
        "Frozen V41 rev1 predecessor changed")
    return read(REVISION_PREDECESSOR_PLAN)


def revision_cancelled_series_evidence(old):
    _, processes, evidence = observed_cancelled_series_evidence(old)
    previous = revision_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == previous["host_namespace"], "V41 cancellation host differs")
    intent_path, retired_path = (REVISION_STOP_ROOT / name for name in
        ("fail_stop_intent.json", "fail_stop_retired.json"))
    watcher_path = REVISION_STOP_ROOT / "watcher_retired.json"
    intent, retired, watcher = read(intent_path), read(retired_path), read(watcher_path)
    require(intent.get("schema") == "v41_fail_stop_intent_v1"
        and retired.get("schema") == "v41_fail_stop_retirement_v1"
        and intent.get("plan_sha256") == retired.get("plan_sha256") == REVISION_PREDECESSOR_PLAN_SHA
        and intent.get("host_namespace") == retired.get("host_namespace") == namespace
        and retired.get("ownership_frozen") is True and retired.get("all_owned_processes_retired") is True
        and retired.get("remaining") == [] and retired.get("resume_forbidden") is True
        and all(x.get("automatic_retry") is False and x.get("receipts_modified") is False
                and x.get("external_data_read") is False for x in (intent, retired)),
        "Exact V41 observer stop/retirement proof required")
    roots, owned = retired.get("registered_roots"), retired.get("owned_processes")
    require(isinstance(roots,list) and len(roots)==3 and roots==intent.get("registered_roots")
        and isinstance(owned,list) and owned and all(x in owned for x in roots),
        "V41 owned root coverage differs")
    require(watcher.get("retired") is True and watcher.get("plan_sha256")==REVISION_PREDECESSOR_PLAN_SHA
        and watcher.get("external_data_read") is False, "V41 watcher retirement required")
    watcher_registration = REVISION_PREDECESSOR_PLAN.parent.parent / "live_tracing/registration.json"
    registered_watcher = read(watcher_registration)
    require(registered_watcher.get("protocol_sha256") == REVISION_PREDECESSOR_PLAN_SHA
        and registered_watcher.get("process") == watcher.get("process"), "V41 watcher identity differs")
    for row in [*owned, watcher["process"]]:
        identity = {k:row.get(k) for k in ("pid","start_ticks")}
        require(set(row)=={"pid","start_ticks","boot_id","namespace"}
            and row["boot_id"]==namespace["boot_id"] and row["namespace"]==namespace["pid_namespace"]
            and valid_process_identity(identity)
            and old.legacy().process_identity(identity["pid"]) != identity,
            "V41 owned process remains active or full host identity invalid")
        if identity not in processes: processes.append(identity)
    require(len({(x["pid"],x["start_ticks"]) for x in owned})==len(owned), "Duplicate V41 identity")
    registrations = [REVISION_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (REVISION_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations)==3, "V41 supervisor and both runner registrations required")
    registered=[]
    for path in registrations:
        item=read(path); small=item.get("process",{})
        full={**small,"boot_id":namespace["boot_id"],"namespace":namespace["pid_namespace"]}
        require(item.get("plan_sha256")==REVISION_PREDECESSOR_PLAN_SHA
            and item.get("host_namespace")==namespace and full in roots,
            "V41 registration belongs to another plan/host")
        registered.append(small)
    require(len({(x["pid"],x["start_ticks"]) for x in registered})==3
        and not list((REVISION_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "V41 duplicate roots or unexpected terminal receipts")
    for row in previous["machine_budget"]["registered_processes"]:
        require(valid_process_identity(row), "V41 inherited identity invalid")
        if row not in processes: processes.append(row)
    paths=[REVISION_PREDECESSOR_PLAN,REVISION_PREDECESSOR_RUNNER,intent_path,retired_path,
        watcher_path,watcher_registration,
        check_file(previous["machine_budget_file"]),*registrations]
    return previous,processes,evidence+[file_record(p) for p in paths]


def next_predecessor_plan():
    require(sha(NEXT_PREDECESSOR_PLAN) == NEXT_PREDECESSOR_PLAN_SHA
        and sha(NEXT_PREDECESSOR_RUNNER) == NEXT_PREDECESSOR_RUNNER_SHA,
        "Frozen V41 rev1 predecessor changed")
    return read(NEXT_PREDECESSOR_PLAN)


def next_cancelled_series_evidence(old):
    _, processes, evidence = revision_cancelled_series_evidence(old)
    previous = next_predecessor_plan(); namespace = old.namespace_identity()
    require(namespace == previous["host_namespace"], "V41 cancellation host differs")
    intent_path, retired_path = (NEXT_STOP_ROOT / name for name in
        ("fail_stop_intent.json", "fail_stop_retired.json"))
    watcher_path = ROOT / "experiments/v41_rev3_three_hour_20261024/predecessor_watcher_retired.json"
    intent, retired, watcher = read(intent_path), read(retired_path), read(watcher_path)
    require(intent.get("schema") == "v41_fail_stop_intent_v1"
        and retired.get("schema") == "v41_fail_stop_retirement_v1"
        and intent.get("plan_sha256") == retired.get("plan_sha256") == NEXT_PREDECESSOR_PLAN_SHA
        and intent.get("host_namespace") == retired.get("host_namespace") == namespace
        and retired.get("ownership_frozen") is True and retired.get("all_owned_processes_retired") is True
        and retired.get("remaining") == [] and retired.get("resume_forbidden") is True
        and all(x.get("automatic_retry") is False and x.get("receipts_modified") is False
                and x.get("external_data_read") is False for x in (intent, retired)),
        "Exact V41 observer stop/retirement proof required")
    roots, owned = retired.get("registered_roots"), retired.get("owned_processes")
    require(isinstance(roots,list) and len(roots)==3 and roots==intent.get("registered_roots")
        and isinstance(owned,list) and owned and all(x in owned for x in roots),
        "V41 owned root coverage differs")
    require(watcher.get("retired") is True and watcher.get("plan_sha256")==NEXT_PREDECESSOR_PLAN_SHA
        and watcher.get("external_data_read") is False, "V41 watcher retirement required")
    watcher_registration = NEXT_PREDECESSOR_PLAN.parent.parent / "live_tracing/registration.json"
    registered_watcher = read(watcher_registration)
    require(registered_watcher.get("protocol_sha256") == NEXT_PREDECESSOR_PLAN_SHA
        and registered_watcher.get("process") == watcher.get("process"), "V41 watcher identity differs")
    for row in [*owned, watcher["process"]]:
        identity = {k:row.get(k) for k in ("pid","start_ticks")}
        require(set(row)=={"pid","start_ticks","boot_id","namespace"}
            and row["boot_id"]==namespace["boot_id"] and row["namespace"]==namespace["pid_namespace"]
            and valid_process_identity(identity)
            and old.legacy().process_identity(identity["pid"]) != identity,
            "V41 owned process remains active or full host identity invalid")
        if identity not in processes: processes.append(identity)
    require(len({(x["pid"],x["start_ticks"]) for x in owned})==len(owned), "Duplicate V41 identity")
    registrations = [NEXT_PREDECESSOR_PLAN.parent / "detached_launch_000.json", *sorted(
        p for p in (NEXT_PREDECESSOR_PLAN.parent / "launch_records").glob("*.json")
        if not p.name.endswith(".intent.json") and not p.name.endswith(".retired.json"))]
    require(len(registrations)==3, "V41 supervisor and both runner registrations required")
    registered=[]
    for path in registrations:
        item=read(path); small=item.get("process",{})
        full={**small,"boot_id":namespace["boot_id"],"namespace":namespace["pid_namespace"]}
        require(item.get("plan_sha256")==NEXT_PREDECESSOR_PLAN_SHA
            and item.get("host_namespace")==namespace and full in roots,
            "V41 registration belongs to another plan/host")
        registered.append(small)
    require(len({(x["pid"],x["start_ticks"]) for x in registered})==3
        and not list((NEXT_PREDECESSOR_PLAN.parent / "runs").glob("**/harness_receipt.json")),
        "V41 duplicate roots or unexpected terminal receipts")
    for row in previous["machine_budget"]["registered_processes"]:
        require(valid_process_identity(row), "V41 inherited identity invalid")
        if row not in processes: processes.append(row)
    paths=[NEXT_PREDECESSOR_PLAN,NEXT_PREDECESSOR_RUNNER,intent_path,retired_path,
        watcher_path,watcher_registration,
        check_file(previous["machine_budget_file"]),*registrations]
    return previous,processes,evidence+[file_record(p) for p in paths]


def machine_budget(path, old):
    item = _inherited_machine_budget(path, old)
    predecessor, processes, evidence = next_cancelled_series_evidence(old)
    original = predecessor["machine_budget"]
    require(all(item.get(k) == original.get(k) for k in
        ("machine_started_utc", "deadline_utc", "machine_clock_anchor", "host_namespace",
         "manual_phase_completed", "manual_budget_seconds", "manual_cleanup_grace_seconds", "manual_wall_seconds")),
        "V41 must preserve the original machine clock and historical readiness")
    require(all(row in item["registered_processes"] for row in processes),
        "Inherited or cancelled V36/manual/V37/V38/V39/V40 identity missing from retirement barrier")
    prerequisites = {row["path"]: row["sha256"] for row in item["prerequisite_files"]}
    require(all(prerequisites.get(row["path"]) == row["sha256"] for row in evidence),
        "V36/manual/V37/V38/V39/V40 cancellation or registration evidence not sealed")
    return item


def validate_user_extension(path, archive, budget):
    """A fixed human authorization may extend one new wave; it never resets original time."""
    path = Path(path).resolve()
    require(path == USER_EXTENSION_PATH.resolve(), "Only the declared human authorization record is allowed")
    value = read(path)
    require(value.get("schema") == "v41_rev3_user_extension_v1"
        and value.get("authorization_origin") == "latest_direct_user_message"
        and value.get("user_explicitly_authorized") is True
        and isinstance(value.get("user_quote"), str) and value["user_quote"].strip()
        and value.get("candidate_sha256") == archive["sha256"] == CANDIDATE_SHA256
        and value.get("protocol_output_directory") == str(PROTOCOL_OUTPUT.resolve()),
        "A real explicit user extension for this exact candidate is required")
    require(value.get("original_machine_started_utc") == budget["machine_started_utc"]
        and value.get("original_deadline_utc") == budget["deadline_utc"]
        and value.get("wave_count") == 1 and value.get("attempt_count") == 2
        and value.get("attempt_seconds") == OUTER_WALL_SECONDS
        and value.get("audit_seconds") == AUDIT_GRACE_SECONDS
        and type(value.get("setup_seconds")) is int and 0 <= value["setup_seconds"] <= 300
        and value.get("no_retry") is True and value.get("no_resume") is True,
        "Extension scope must preserve one full bounded wave and no retries")
    authorized = timestamp(value["created_utc"])
    start = timestamp(value["extension_started_utc"])
    deadline = timestamp(value["extension_deadline_utc"])
    require(timestamp(budget["machine_started_utc"]) <= authorized <= start <= time.time()
        and deadline - start == OUTER_WALL_SECONDS + AUDIT_GRACE_SECONDS + value["setup_seconds"]
        and value.get("original_elapsed_seconds_at_extension") == start - timestamp(budget["machine_started_utc"]),
        "Extension clock must be fixed, explicit, and retain original elapsed time")
    return {"record": file_record(path), "effective_deadline_utc": value["extension_deadline_utc"],
        "original_machine_started_utc": budget["machine_started_utc"],
        "original_deadline_utc": budget["deadline_utc"], "original_elapsed_seconds_at_extension":
        value["original_elapsed_seconds_at_extension"], "wave_count":1}


def effective_deadline(plan):
    extension = plan.get("user_extension")
    return extension["effective_deadline_utc"] if extension is not None else plan["machine_budget"]["deadline_utc"]


def dependencies(prior, qualifier):
    result = dict(prior["dependency_sha256"])
    for path in (Path(__file__), HERE / "test_v41_rev3_comparison.py", HERE / "run_v29_comparison.py",
                 HERE / "prepare_v26_constructor.py", HERE / "probe_v41_rev3_provider.py", PREDECESSOR_RUNNER, LATEST_PREDECESSOR_RUNNER, CURRENT_PREDECESSOR_RUNNER, LAST_PREDECESSOR_RUNNER, STOPPED_PREDECESSOR_RUNNER,
                 HERE / "watch_v41_rev3_trace.py", HERE / "v41_rev3_monitor_safety.py", HERE / "observe_v41_rev3_early_chain.py",
                 HERE / "export_frankenml_trace_v41_rev3.py", OBSERVED_PREDECESSOR_RUNNER, REVISION_PREDECESSOR_RUNNER, NEXT_PREDECESSOR_RUNNER):
        result[str(path.resolve())] = sha(path)
    for path, digest in {**qualifier["dependency_sha256"], qualifier["path"]: qualifier["sha256"]}.items():
        require(path not in result or result[path] == digest, "Qualifier attempts to replace a pinned dependency")
        result[path] = digest
    require(sha(HERE / "probe_v41_rev3_provider.py") == PROBE_SHA, "Probe helper changed")
    return result


def validate_preparation(preparation, archives, prior_record, runtime):
    require(preparation["archives"] == archives and preparation["runtime_seal"] == runtime
        and preparation["prior"] == prior_record and preparation["seeds"] == list(SEEDS)
        and preparation["settings"] == SETTINGS and preparation["models_fitted"] == 0
        and preparation["provider_calls"] == 0 and preparation["outer_labels_read"] is False,
        "Preparation identity/scope differs")


def validation_record(path, archive):
    value = read(path)
    require(value.get("candidate_sha256") == archive["sha256"]
        and value.get("quality_claim") is False and type(value.get("live_provider_calls")) is int
        and value["live_provider_calls"] >= 47,
        "Preparatory validation scope/archive differs")
    required = {"scheduler_contract", "request_and_feedback_contract", "physical_resource_contract",
        "runner_contract", "exact_zip_real_fit_refit", "lossless_payload_contract", "actual_payload_contract",
        "semantic_contract", "preflight_contract", "wire_latency_contract", "planner_live_contract", "independent_review", "temporal_admission_contract"}
    checks = value.get("checks", {})
    require(set(checks) == required and all(v is True for v in checks.values()),
        "Every preparatory stage must pass before launch")
    files = value.get("evidence_files", [])
    require(isinstance(files, list) and files, "Preparatory evidence files required")
    for record in files:
        check_file(record)
    execution_sources = archive['source_files']
    actual_record = value.get("temporal_fit_refit_summary")
    require(isinstance(actual_record, dict) and actual_record in files,
        "Exact V41 temporal fit/refit proof must be sealed with validation")
    actual = read(check_file(actual_record))
    require(actual.get("schema") == "v41_semantic_admission_fit_refit_v1"
        and actual.get("status") == "PASS" and actual.get("archive_sha256") == archive["sha256"]
        and actual.get("source_sha256") == execution_sources
        and actual.get("api_calls") == 0 and actual.get("external_data_read") is False
        and actual.get("temporal_windows") == 2 and actual.get("primary_cases") == 2
        and actual.get("full_refits") == 3
        and actual.get("cold_window_prediction_identity") is True
        and actual.get("graph_candidate_materialized") is True,
        "Exact V41 temporal fit/refit proof failed")
    gate = actual.get("unchanged_gate_diagnostics", {})
    require(gate.get("candidate_secondary_confirmed") is True
        and gate.get("eligible_for_final_comparison") is True,
        "Unchanged production temporal admission gate must confirm the materialized candidate")
    require(sha(actual["archive_path"]) == archive["sha256"], "Actual temporal proof archive changed")
    required_cases = {"temporal_01_anchor", "temporal_01_candidate", "temporal_02_anchor", "temporal_02_candidate",
        "primary_anchor", "primary_candidate", "refit_after_window_01", "refit_after_window_02", "refit_full_train"}
    cases = actual.get("cases")
    require(isinstance(cases, list) and len(cases) == len(required_cases)
        and {r.get("name") for r in cases} == required_cases
        and all(r.get("status") == "PASS" and all(r.get(k) is True for k in
            ("fit_completed", "reload_prediction_equal", "finite_predictions")) for r in cases),
        "Every temporal/primary/materialized fit and reload case must pass")
    require(all(r.get("full_refit_complete") is True for r in cases if r["name"].startswith("refit_")),
        "Every full refit must complete")
    require(isinstance(actual.get("evidence_files"), list) and actual["evidence_files"],
        "Actual temporal worker evidence files required")
    materialization = actual.get('materialization_evidence')
    require(isinstance(materialization, dict) and materialization in actual['evidence_files'],
        "Production graph materialization evidence must be sealed")
    check_file(materialization)
    retired_path = Path(actual_record["path"]).parent / "process_retired.json"
    retired_record = file_record(retired_path)
    require(retired_record in files, "Actual temporal validation retirement file must be sealed")
    retired = read(check_file(retired_record))
    require(retired.get("summary_sha256") == actual_record["sha256"]
        and retired.get("no_owned_validation_workers_remaining") is True
        and retired.get("remaining") == [] and retired.get("original_task_processes_modified") is False,
        "Actual temporal validation workers not retired")
    def check_nested(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= value.keys():
                check_file({k: value[k] for k in ("path", "sha256")})
            for child in value.values(): check_nested(child)
        elif isinstance(value, list):
            for child in value: check_nested(child)
    check_nested(actual)
    lag_record=value.get('valid_lag_fit_refit_summary')
    require(isinstance(lag_record,dict) and lag_record in files, 'Exact valid-lag lifecycle proof required')
    lag=read(check_file(lag_record))
    require(lag.get('schema')=='v41_temporal_lag_lifecycle_v1' and lag.get('status')=='PASS'
        and lag.get('archive_sha256')==archive['sha256'] and lag.get('source_sha256')==archive['source_files']
        and sha(lag['archive_path'])==archive['sha256'] and lag.get('temporal_windows')==2
        and lag.get('primary_cases')==2 and lag.get('full_refits')==3
        and lag.get('base_recipe_materialized_by_production_graph') is True
        and lag.get('cold_window_prediction_identity') is True
        and lag.get('api_calls')==0 and lag.get('external_data_read') is False,
        'Valid temporal lag lifecycle must use the exact archive and both training windows')
    require(isinstance(lag.get('cases'),list) and len(lag['cases'])==9
        and {r.get('name') for r in lag['cases']}==required_cases
        and all(r.get('status')=='PASS' and all(r.get(k) is True for k in
            ('fit_completed','reload_prediction_equal','finite_predictions'))
            and (not r['name'].startswith('refit_') or r.get('full_refit_complete') is True) for r in lag['cases']),
        'Every fresh valid-lag fit/refit/reload case must pass')
    require(lag.get('unchanged_gate_diagnostics',{}).get('candidate_secondary_confirmed') is True
        and lag.get('unchanged_gate_diagnostics',{}).get('eligible_for_final_comparison') is True,
        'Valid-lag must pass unchanged temporal quality gate')
    lag_retired=file_record(Path(lag_record['path']).parent/'process_retired.json')
    require(lag_retired in files, 'Valid-lag retirement record must be sealed')
    lr=read(check_file(lag_retired));require(lr.get('summary_sha256')==lag_record['sha256']
        and lr.get('no_owned_validation_workers_remaining') is True and lr.get('remaining')==[],
        'Valid-lag validation actors still active')
    check_nested(lag)
    aggregate_record=value.get('actual_fit_aggregate')
    require(isinstance(aggregate_record,dict) and aggregate_record in files, 'Fresh actual aggregate must be sealed')
    aggregate=read(check_file(aggregate_record))
    require(aggregate.get('status')=='PASS' and aggregate.get('candidate_sha256')==archive['sha256']
        and aggregate.get('source_sha256')==archive['source_files']
        and aggregate.get('physical_base_fits')==33 and aggregate.get('full_refit_workers')==7
        and aggregate.get('all_owned_validation_workers_retired') is True,
        'New real-fit aggregate cannot be replaced by historical equivalence')
    require(aggregate.get('schema')=='v41_rev8_temporal_admission_actual_summary_v1'
        and aggregate.get('api_calls')==0 and aggregate.get('external_data_read') is False
        and aggregate.get('captured_invalid_recipe_rejected_before_worker') is True
        and aggregate.get('valid_lag_two_windows_primary_and_full_refit_reload') is True,
        'Actual aggregate scope or typed rejection proof differs')
    summaries=aggregate.get('source_summaries',[])
    require(len(summaries)==3 and actual_record in summaries and lag_record in summaries,
        'Aggregate must bind both exact lifecycle suites and whole blend')
    whole_record=next(r for r in summaries if r not in (actual_record,lag_record))
    whole=read(check_file(whole_record))
    whole_names=required_cases-{'refit_after_window_01','refit_after_window_02'}
    require(whole.get('schema')=='v41_locked_wholeblend_fit_refit_v1' and whole.get('status')=='PASS'
        and whole.get('archive_sha256')==archive['sha256'] and whole.get('source_sha256')==archive['source_files']
        and whole.get('temporal_windows')==2 and whole.get('full_refits')==1
        and {r.get('name') for r in whole.get('cases',[])}==whole_names
        and len(whole['cases'])==7 and all(r.get('status')=='PASS' and all(r.get(k) is True for k in
            ('fit_completed','reload_prediction_equal','finite_predictions'))
            and (r['name']!='refit_full_train' or r.get('full_refit_complete') is True) for r in whole['cases']),
        'Fresh whole-blend execution and reload proof required')
    retired_aggregate=read(check_file(aggregate['process_retired']))
    require(retired_aggregate.get('candidate_sha256')==archive['sha256']
        and retired_aggregate.get('source_summaries')==summaries
        and retired_aggregate.get('no_owned_validation_workers_remaining') is True
        and retired_aggregate.get('remaining')==[], 'Fresh aggregate validation actors not retired')
    check_nested(aggregate)
    payload_record = value.get("lossless_payload_contract")
    require(isinstance(payload_record, dict) and payload_record in files,
        "Lossless planner payload proof must be sealed with validation")
    payload = read(check_file(payload_record))
    require(payload.get("schema") == "v41_lossless_payload_contract_v1"
        and payload.get("status") == "PASS" and payload.get("candidate_sha256") == archive["sha256"]
        and payload.get("llm_source_sha256") == archive["source_files"].get("frankenml_llm.py")
        and payload.get("context_source_sha256") == archive["source_files"].get("frankenml_context.py")
        and payload.get("api_calls") == 0 and payload.get("external_data_read") is False,
        "Exact V41 lossless planner payload proof failed")
    payload_checks = {"adaptive_pending_recipes_exact_or_omitted", "legacy_parent_recipes_exact_or_omitted",
        "nested_tool_recipes_exact_or_omitted", "long_names_and_lists_preserved", "valid_null_preserved",
        "oversized_whole_omission_source_hash", "repeated_packing_source_binding", "measured_facts_unchanged",
        "global_context_budget_enforced", "effective_parent_diff_preserved_or_omitted"}
    require(isinstance(payload.get("checks"), dict) and payload_checks <= payload["checks"].keys()
        and all(v is True for v in payload["checks"].values())
        and isinstance(payload.get("evidence_files"), list) and payload["evidence_files"],
        "Lossless planner payload contract checks and evidence required")
    check_nested(payload)
    captured_record = value.get("actual_payload_contract")
    require(isinstance(captured_record, dict) and captured_record in files,
        "Actual production planner payload replay must be sealed with validation")
    captured = read(check_file(captured_record))
    require(captured.get("schema") == "v41_actual_production_payload_contract_v1"
        and captured.get("status") == "PASS" and captured.get("archive_sha256") == archive["sha256"]
        and captured.get("source_sha256") == archive["source_files"]
        and sha(captured["archive_path"]) == archive["sha256"]
        and captured.get("actual_context_cases") == 2
        and captured.get("all_delivered_recipes_exact_or_explicitly_omitted") is True
        and captured.get("actual_numeric_feedback_preserved") is True
        and captured.get("fits") == 0 and captured.get("api_calls") == 0
        and captured.get("external_data_read") is False
        and isinstance(captured.get("evidence_files"), list) and captured["evidence_files"],
        "Exact V41 actual production planner payload replay failed")
    check_nested(captured)
    for key, schema, required_checks in (
        ("semantic_contract", "v41_semantic_admission_source_contract_v1", {
            "inherited_residual_log_target_rejected", "explicit_baseline_reset_accepted",
            "successful_saved_recipes_unchanged", "rejection_feedback_preserved"}),
        ("preflight_contract", "v41_prefit_admission_contract_v1", {
            "exact_resource_limit_rejected_before_estimator", "insufficient_oof_rejected_before_estimator",
            "small_valid_fit_refit_passed", "unexpected_worker_exception_remains_error"})):
        record=value.get(key)
        require(isinstance(record,dict) and record in files, "Mandatory semantic/preflight contract must be sealed")
        contract=read(check_file(record))
        require(contract.get("schema")==schema and contract.get("status")=="PASS"
            and contract.get("candidate_sha256")== (EXECUTION_EQUIVALENCE_SOURCE_SHA if key=='preflight_contract' else archive["sha256"])
            and (contract.get("source_sha256")==archive["source_files"] if key!='preflight_contract' else
                set(contract.get("source_sha256",{}))==set(archive["source_files"]) and all(
                    contract["source_sha256"][name]==digest for name,digest in archive["source_files"].items()
                    if name not in {"frankenml_llm.py","frankenml_research.py","frankenml_candidates.py","frankenml_llm_vocabulary.py"}))
            and contract.get("api_calls")==0 and contract.get("external_data_read") is False
            and isinstance(contract.get("checks"),dict) and required_checks<=contract["checks"].keys()
            and all(contract["checks"].get(name) is True for name in required_checks)
            and isinstance(contract.get("evidence_files"),list) and contract["evidence_files"],
            "Exact semantic/preflight contract failed")
        check_nested(contract)
    latency_record=value.get("wire_latency_contract")
    require(isinstance(latency_record,dict) and latency_record in files
        and latency_record.get("sha256")==HISTORICAL_WIRE_LATENCY_SHA,
        "Exact historical transport benchmark must remain sealed without relabeling")
    latency=read(check_file(latency_record))
    require(latency.get("schema")=="v41_wire_latency_selection_v1" and latency.get("status")=="PASS"
        and latency.get("candidate_sha256")=="9dd255a2cecfa112393a4fa98817c9a3c19e446f37b69eef4b22c5b5627f7d40"
        and set(latency.get("source_sha256",{}))==set(archive["source_files"])
        and all(latency['source_sha256'][name]==digest for name,digest in archive['source_files'].items()
                if name not in {'frankenml_llm.py','frankenml_research.py','frankenml_candidates.py','frankenml_llm_vocabulary.py'})
        and latency.get("selected_policy")==WIRE_POLICY["wire_policy_effective"]=="fast_json"
        and latency.get("selected_live_calls")==12 and latency.get("total_diagnostic_live_calls")==24
        and latency.get("fast_cases")==6 and latency.get("fast_full_production_acceptance")==6
        and latency.get("final_guard_replay_passed") is True
        and all(type(latency.get(k)) in (int,float) and math.isfinite(latency[k]) and latency[k]>0
            for k in ("fast_median_wall_seconds","baseline_median_wall_seconds"))
        and latency["fast_median_wall_seconds"]<latency["baseline_median_wall_seconds"]
        and isinstance(latency.get("evidence_files"),list) and latency["evidence_files"],
        "Exact selected wire policy lacks accepted faster live evidence")
    check_nested(latency)
    failed_record=value.get('historical_failed_planner_contract_record')
    require(isinstance(failed_record,dict) and failed_record in files,
        'Superseded four-call planner failure must remain sealed')
    failed=read(check_file(failed_record))
    require(failed.get('schema')=='v41_rev2_planner_live_contract_v1' and failed.get('status')=='FAIL'
        and failed.get('candidate_sha256')=='2c352cb43814c86a087debf2d6b77dfba0e9be4e906ecfc29ffb75a798271b5d'
        and failed.get('live_provider_calls')==failed.get('actual_live_calls')==4
        and failed.get('all_production_accepted') is False and failed.get('raw_rejections')==1
        and failed.get('external_data_read') is False, 'Prior failed planner diagnostic cannot be hidden or relabeled')
    check_nested(failed)
    novelty_record=value.get('historical_failed_novelty_contract_record')
    require(isinstance(novelty_record,dict) and novelty_record in files,
        'Superseded three-call novelty failure must remain sealed')
    novelty=read(check_file(novelty_record))
    require(novelty.get('schema')=='v41_rev2_planner_live_contract_v1' and novelty.get('status')=='FAIL'
        and novelty.get('candidate_sha256')=='b31c0c0426f68f169a196008fbce4941e65116627f35e3a2fd0f87a3c48a0f25'
        and novelty.get('live_provider_calls')==novelty.get('actual_live_calls')==3
        and novelty.get('all_production_accepted') is False and novelty.get('raw_rejections')==0
        and novelty.get('schema_rejections')==0 and novelty.get('no_pending_duplicates') is False
        and novelty.get('external_data_read') is False, 'Prior novelty failure cannot be hidden or relabeled')
    check_nested(novelty)
    typed_record=value.get('historical_failed_typed_contract_record')
    require(isinstance(typed_record,dict) and typed_record in files,'Prior three-call typed-controls failure must be sealed')
    typed=read(check_file(typed_record))
    require(typed.get('schema')=='v41_rev2_planner_live_contract_v1' and typed.get('status')=='FAIL'
        and typed.get('candidate_sha256')==EXECUTION_EQUIVALENCE_SOURCE_SHA
        and typed.get('live_provider_calls')==typed.get('actual_live_calls')==3
        and typed.get('raw_rejections')==typed.get('schema_rejections')==1
        and typed.get('all_production_accepted') is False and typed.get('no_pending_duplicates') is True
        and typed.get('external_data_read') is False,'Prior typed failure cannot be hidden or relabeled')
    check_nested(typed)
    packed_record=value.get('historical_failed_packed_facts_contract_record')
    require(isinstance(packed_record,dict) and packed_record in files,'Prior two-call packed-facts failure must remain sealed')
    packed=read(check_file(packed_record))
    require(packed.get('schema')=='v41_rev2_planner_live_contract_v1' and packed.get('status')=='FAIL'
        and packed.get('candidate_sha256')=='20430cc2194db61c44dfed9e84a28e9102cb3ae18f01666767d5327f5a43ec59'
        and packed.get('live_provider_calls')==packed.get('actual_live_calls')==2
        and packed.get('raw_rejections')==packed.get('schema_rejections')==1
        and packed.get('all_production_accepted') is False and packed.get('no_pending_duplicates') is True
        and packed.get('external_data_read') is False,'Prior packed-facts failure cannot be hidden or relabeled')
    check_nested(packed)
    measured_record=value.get('historical_failed_measured_memory_contract_record')
    require(isinstance(measured_record,dict) and measured_record in files,'Prior four-call measured-memory failure must remain sealed')
    measured=read(check_file(measured_record))
    require(measured.get('schema')=='v41_rev2_planner_live_contract_v1' and measured.get('status')=='FAIL'
        and measured.get('candidate_sha256')=='f3d7911a49ae40da8bd7bbcdaecd3057bd5f0c5d72fc9eb26cc9eaf2fb33a4cb'
        and measured.get('live_provider_calls')==measured.get('actual_live_calls')==4
        and measured.get('raw_rejections')==measured.get('schema_rejections')==0
        and measured.get('all_production_accepted') is False and measured.get('no_pending_duplicates') is True
        and measured.get('external_data_read') is False
        and isinstance(measured.get('records'),list) and len(measured['records'])==4,
        'Prior measured-memory failure cannot be hidden or relabeled')
    failed_measured_reply=read(check_file(measured['records'][-1]))
    require(failed_measured_reply.get('passed') is False and failed_measured_reply.get('no_measured_duplicates') is False
        and failed_measured_reply.get('no_pending_duplicates') is True and failed_measured_reply.get('raw_rejections')==0,
        'Measured-memory failure needs its exact failed response receipt')
    check_nested(measured)
    planner_record=value.get('planner_live_contract')
    require(isinstance(planner_record,dict) and planner_record in files,
        'Fresh final-archive production planner contract must be sealed')
    planner=read(check_file(planner_record))
    require(planner.get('schema')=='v41_rev2_planner_live_contract_v1' and planner.get('status')=='PASS'
        and planner.get('candidate_sha256')==archive['sha256'] and planner.get('source_sha256')==archive['source_files']
        and planner.get('live_provider_calls')==planner.get('actual_live_calls')==1
        and value['live_provider_calls']==24+failed['live_provider_calls']+novelty['live_provider_calls']+typed['live_provider_calls']+packed['live_provider_calls']+measured['live_provider_calls']+6+planner['live_provider_calls']
        and planner.get('all_production_accepted') is True and planner.get('max_batch_obeyed') is True
        and planner.get('no_pending_duplicates') is True and planner.get('schema_rejections')==0
        and planner.get('external_data_read') is False
        and isinstance(planner.get('evidence_files'),list) and planner['evidence_files'],
        'Fresh production planner schema/count/citation acceptance failed')
    check_nested(planner)
    replay_record=value.get('temporal_admission_contract')
    require(isinstance(replay_record,dict) and replay_record in files, 'Exact temporal admission replay required')
    replay=read(check_file(replay_record))
    require(replay.get('schema')=='v41_rev8_independent_temporal_admission_replay_v1'
        and replay.get('status')=='PASS' and replay.get('archive_sha256')==archive['sha256']
        and replay.get('source_sha256')==archive['source_files']
        and replay.get('historical_live_archive_sha256')=='f906e16e3f27200ba46b27917b906f0e4a8a7b24712819d2bfa224e1e11954bd'
        and replay.get('new_api_calls')==0 and replay.get('new_fits')==0
        and replay.get('external_data_read') is False and replay.get('original_records_modified') is False,
        'Historical six responses must remain historical and be replayed against the current parser')
    historical=replay.get('historical_cases')
    require(isinstance(historical,list) and len(historical)==6
        and all(r.get('status')=='PASS' and all(r.get(k) is True for k in
            ('exact_accepted_recipe_provenance_unchanged','native_original_body_hash_verified',
             'actual_old_response_replayed_under_new_parser','citations_bound','complete_facts_regenerated',
             'measured_memory_unchanged')) for r in historical), 'All six strict old response replays required')
    failure=replay.get('actual_failure_replay',{})
    require(failure.get('status')=='PASS_REJECTED_BEFORE_QUEUE' and failure.get('accepted_candidates')==0
        and failure.get('new_rejections')==1 and failure.get('reason')=='incompatible_recipe_semantics'
        and failure.get('rejection_feedback_in_next_production_payload') is True
        and failure.get('candidate_input_unchanged') is True
        and failure.get('new_api_calls')==failure.get('new_worker_starts')==failure.get('new_fits')==0,
        'Captured t008 must reject before queue or worker with feedback, without rewriting its failed evidence')
    check_nested(replay)
    return file_record(path)


def freeze(args):
    old, prior, base = helpers(args.prior, full_runtime=True)
    require(args.output.resolve() == PROTOCOL_OUTPUT.resolve(), "One declared protocol directory prevents authorization reuse")
    require(not args.output.exists(), "New immutable protocol directory required")
    prep_path = args.contracts.resolve().parent / "started.json"; preparation = read(prep_path)
    archives = {"v41": archive_record(args.candidate, args.candidate_sha256, old)}
    contracts = validate_contracts(args.contracts, archives, prior["cases"])
    runtime = old.runtime_identity(args.runtime_seal, base, full=True)
    require(runtime == prior["runtime_seal"], "Exact predecessor runtime required")
    validate_preparation(preparation, archives, file_record(args.prior), runtime)
    require(all(archives[a]["source_files"]["frankenml_providers.py"] == V41_PROVIDER_SOURCE_SHA
        for a in ARMS), "Shared exact provider wire source required")
    qualifier = qualifier_record(args.qualifier, args.qualifier_sha256, archives)
    validation = validation_record(args.validation, archives["v41"])
    budget = machine_budget(args.machine_budget, old)
    env = old.legacy().credential_environment(args.credentials_env_file)
    require(old.legacy().public_provider_identity(env) == prior["provider"], "Provider route differs")
    namespace = old.namespace_identity(); old.assert_process_namespace({"host_namespace": namespace})
    extension = validate_user_extension(args.user_extension, archives["v41"], budget) if args.user_extension else None
    plan = {**design(), "archives": archives, "cases": {c: prior["cases"][c] for c in CASES},
        "provider": prior["provider"], "prior": file_record(args.prior), "runtime_seal": runtime,
        "preparation": file_record(prep_path), "contracts_file": file_record(args.contracts), "contracts": contracts,
        "qualifier": qualifier, "machine_budget_file": file_record(args.machine_budget), "machine_budget": budget,
        "preparatory_validation": validation, "user_extension": extension,
        "host_namespace": namespace, "dependency_sha256": dependencies(prior, qualifier),
        "historical_submission_reference": historical_reference(args.prior, prior, snapshot=next_predecessor_plan()["historical_submission_reference"]),
        "predecessor": file_record(NEXT_PREDECESSOR_PLAN),
        "python_binary_sha256": sha(sys.executable), "created_utc": utc()}
    args.output.mkdir(parents=True); write_new(args.output / "comparison_plan.json", plan)
    verify(args.output / "comparison_plan.json")
    print(json.dumps({"protocol": str(args.output / "comparison_plan.json"), "sha256": sha(args.output / "comparison_plan.json")}))


def verify(path, *, full_runtime=False):
    plan = read(path)
    require(all(plan.get(k) == v for k, v in design().items()), "Frozen V41 design differs")
    require(plan.get("predecessor") == file_record(NEXT_PREDECESSOR_PLAN), "Exact V41 predecessor binding differs")
    old, prior, base = helpers(check_file(plan["prior"]), full_runtime=full_runtime)
    require(plan["dependency_sha256"] == dependencies(prior, plan["qualifier"]), "Frozen dependency manifest changed")
    require(all(sha(p) == digest for p, digest in plan["dependency_sha256"].items()), "Frozen dependency changed")
    require(plan["archives"] == {a: archive_record(v["path"], v["sha256"], old) for a, v in plan["archives"].items()}
        and set(plan["archives"]) == set(ARMS), "Archive inventory changed")
    require(plan["cases"] == {c: prior["cases"][c] for c in CASES} and plan["provider"] == prior["provider"], "Public inputs/provider changed")
    historical_reference(plan["prior"]["path"], prior, snapshot=plan["historical_submission_reference"])
    require(plan["runtime_seal"] == prior["runtime_seal"]
        and old.runtime_identity(plan["runtime_seal"]["path"], base, full=full_runtime) == plan["runtime_seal"], "Runtime changed")
    validate_preparation(read(check_file(plan["preparation"])), plan["archives"], plan["prior"], plan["runtime_seal"])
    require(validate_contracts(check_file(plan["contracts_file"]), plan["archives"], plan["cases"]) == plan["contracts"], "Contracts changed")
    require(qualifier_record(plan["qualifier"]["path"], plan["qualifier"]["sha256"], plan["archives"]) == plan["qualifier"], "Full qualifier changed")
    require(validation_record(check_file(plan["preparatory_validation"]), plan["archives"]["v41"])
        == plan["preparatory_validation"], "Preparatory validation changed")
    require(machine_budget(check_file(plan["machine_budget_file"]), old) == plan["machine_budget"], "Machine budget/readiness changed")
    if plan.get("user_extension") is not None:
        require(validate_user_extension(check_file(plan["user_extension"]["record"]), plan["archives"]["v41"], plan["machine_budget"]) == plan["user_extension"], "Human extension record changed")
    require(plan["host_namespace"] == plan["machine_budget"]["host_namespace"], "Frozen process namespace differs")
    require(sha(sys.executable) == plan["python_binary_sha256"], "Interpreter changed")
    return plan, old, base


def require_monitor(protocol, plan):
    root=Path(protocol).resolve().parent
    output=root.parent / "live_tracing"
    registration=read(output / "registration.json"); armed=read(output / "armed.json")
    require(registration.get("protocol_sha256") == armed.get("protocol_sha256") == sha(protocol)
        and armed.get("armed") is True and registration.get("fail_stop_enabled") is True
        and registration.get("poll_seconds") == 2., "A source-bound fail-stop monitor must be armed before dispatch")
    process=registration.get("process", {})
    require(process.get("boot_id") == plan["host_namespace"]["boot_id"]
        and process.get("namespace") == plan["host_namespace"]["pid_namespace"], "Monitor host differs")
    safety=load_module("_v41_monitor_readiness", HERE / "v41_rev3_monitor_safety.py")
    observed = safety.process(process.get("pid"))
    require(safety.same_identity(observed, process) and observed.get("state") != "Z", "Monitor process not alive")
    require(-1 <= time.time()-armed.get("epoch", 0) <= 10., "Monitor heartbeat stale")
    expected_sources = {str((HERE / name).resolve()) for name in ("watch_v41_rev3_trace.py", "v41_rev3_monitor_safety.py",
        "observe_v41_rev3_early_chain.py", "export_frankenml_trace_v41_rev3.py")}
    require(set(registration.get("source_sha256", {})) == expected_sources and all(plan["dependency_sha256"].get(path) == digest
        and sha(path) == digest for path,digest in registration["source_sha256"].items()), "Monitor source differs from protocol")
    require(not (output / "fail_stop_intent.json").exists(), "Monitor already stopped this attempt")
    return file_record(output / "registration.json")


def ready(plan, old):
    old.assert_process_namespace(plan)
    return not any(old.legacy().process_identity(row["pid"]) == row
                   for row in plan["machine_budget"]["registered_processes"])


def lookup_job(plan, identity):
    jobs = [j for j in plan["schedule"] if j["attempt_id"] == identity]
    require(len(jobs) == 1 and job_id(jobs[0]) == identity, "Exactly one registered seed/arm/task job required")
    return jobs[0]


def registry_path(root, job):
    return root / "launch_records" / (job_id(job).replace("/", "__") + ".json")


def valid_process_identity(value):
    return (isinstance(value, dict) and set(value) == {"pid", "start_ticks"}
        and type(value["pid"]) is int and value["pid"] > 0
        and isinstance(value["start_ticks"], str) and value["start_ticks"].isdigit())


def remember_tree(snapshot, known):
    """Follow only already-owned PID/start identities and their descendants."""
    owned = {pid for pid, ticks in known.items() if snapshot.get(pid, {}).get("identity") == ticks}
    while True:
        grown = owned | {pid for pid, row in snapshot.items() if row["ppid"] in owned}
        if grown == owned:
            break
        owned = grown
    for pid in owned:
        known[pid] = snapshot[pid]["identity"]
    return {pid: snapshot[pid] for pid in owned}


def retire_tree(process, known, base):
    """Freeze owned parents, discover their final descendants, then retire them."""
    frozen = False
    try:
        for _ in range(100):
            members = remember_tree(base.proc_snapshot(), known)
            for pid in sorted(members, key=lambda p: p != process.pid):
                current = base.proc_snapshot().get(pid)
                if pid == os.getpid() or current is None or current["identity"] != known[pid]: continue
                try: os.kill(pid, signal.SIGSTOP)
                except ProcessLookupError: pass
            time.sleep(.01)
            latest = remember_tree(base.proc_snapshot(), known)
            states = []
            for pid in latest:
                try:
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    if int(fields[19]) == known[pid]: states.append(fields[0] in {"T", "t", "Z"})
                except (OSError, ValueError, IndexError): pass
            if set(latest) <= set(members) and all(states):
                frozen = True; break
    finally:
        # No SIGCONT/TERM window: a frozen parent cannot fork while its children die.
        members = remember_tree(base.proc_snapshot(), known)
        for pid in sorted(members, key=lambda p: p == process.pid):
            current = base.proc_snapshot().get(pid)
            if pid == os.getpid() or current is None or current["identity"] != known[pid]: continue
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass
    process.wait(timeout=2)
    require(frozen, "Could not establish frozen ownership closure before retirement")
    require(not remember_tree(base.proc_snapshot(), known), "Owned process tree did not retire")


def await_registration(path, expected, old, *, seconds=20.):
    until = time.monotonic() + seconds
    while not path.is_file() and time.monotonic() < until:
        time.sleep(.02)
    registration = read(path)
    require(all(registration.get(k) == v for k, v in expected.items())
        and registration.get("process") == old.legacy().process_identity(os.getpid()),
        "Launch registry identity differs")
    return registration


def audit_attempt(directory, job, plan, base, protocol_sha):
    module = load_module("_v41_full_qualifier_attempt", plan["qualifier"]["path"])
    result = module.audit_attempt(Path(directory), copy.deepcopy(job), copy.deepcopy(plan), base=base)
    require(isinstance(result, dict) and result.get("full_run_qualification_performed") is True, "Full audit unavailable")
    require(result.get("binding") == {"attempt_id": job_id(job), "seed": job["seed"],
        "archive_sha256": plan["archives"][job["arm"]]["sha256"],
        "constructor_sha256": plan["contracts"][job_id(job)]["sha256"]}, "Full audit identity differs")
    checks = result.get("checks")
    require(isinstance(checks, dict) and set(QUALIFIER_CHECKS) <= checks.keys()
        and all(type(v) is bool for v in checks.values()), "Incomplete/nonboolean full audit checks")
    require(type(result.get("diagnostic_scoring_allowed")) is bool, "Explicit structural diagnostic scoring decision required")
    require(isinstance(result.get("actual_llm_treatment"), dict)
        and type(result["actual_llm_treatment"].get("passed")) is bool, "Actual LLM treatment verdict required")
    # Protocol binding is supplied by the owner after the source-bound callback.
    result["protocol_sha256"] = protocol_sha
    return result


def terminal(directory, job, plan, protocol_sha, base, *, resource, evidence, checks, error, kind, started):
    prediction = directory / "task/submission.csv"
    write_new(directory / "evidence.json", evidence)
    receipt = {"schema_version": 1, "completed": True, "terminal_kind": kind, "job": job,
        "plan_sha256": protocol_sha, "archive": plan["archives"][job["arm"]], "completed_utc": utc(),
        "checks": checks, "passed": bool(checks) and all(v is True for v in checks.values()),
        "error": error, "resource_usage": resource, "wall_seconds_including_audit": time.monotonic() - started,
        "prediction_path": str(prediction) if prediction.is_file() else None,
        "prediction_sha256": sha(prediction) if prediction.is_file() else None,
        "outer_labels_opened": False, "retry_or_fallback": False,
        "artifact_sha256": base.artifacts(directory)}
    write_new(directory / "harness_receipt.json", receipt)
    return receipt


def attempt(args):
    import fcntl
    plan, old, base = verify(args.protocol); old.assert_process_namespace(plan)
    job = lookup_job(plan, args.attempt_id); root = args.protocol.resolve().parent; digest = sha(args.protocol)
    require(read(root / "launch_started.json")["plan_sha256"] == digest, "No registered suite launch")
    with (root / f".cpu_pool_{job['pool']}.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        registry = registry_path(root, job)
        await_registration(registry, {"job": job, "plan_sha256": digest,
            "host_namespace": plan["host_namespace"]}, old)
        directory = root / "runs" / job_id(job); directory.mkdir(parents=True, exist_ok=False)
        started = time.monotonic(); target = directory / "task"
        write_new(directory / "attempt_started.json", {"job": job, "plan_sha256": digest,
            "started_utc": utc(), "attempt": 1, "retry": False, "outer_labels_opened": False,
            "wall_limit_seconds": OUTER_WALL_SECONDS, "archive": plan["archives"][job["arm"]]})
        resource, evidence, checks, error = {}, {}, {}, None
        try:
            target.mkdir(); case = plan["cases"][job["case"]]
            for relative in base.legacy.INPUTS:
                dest = target / relative; dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(case["path"]) / relative, dest)
            for name, data in old.legacy().archive_files(plan["archives"][job["arm"]]["path"]).items():
                (target / name).write_bytes(data)
            env = environment(plan, directory, job, old)
            write_new(directory / "environment.json", {k: v for k, v in env.items()
                if k.startswith(("FRANKEN_", "OMP_", "OPENBLAS_", "MKL_", "NUMEXPR_", "PYTHON"))
                and k != "FRANKEN_LLM_PROVIDER_HEADERS"})
            require_monitor(args.protocol, plan)
            command = ["taskset", "-c", ",".join(map(str, job["cpus"])), sys.executable, "solution.py", "task.md"]
            resource = base.supervise(command, target, env, directory / "launch.log",
                started + OUTER_WALL_SECONDS, job["cpus"], SETTINGS["memory_mb"])
            write_new(directory / "resource_usage.json", resource)
            evidence = audit_attempt(directory, job, plan, base, digest)
            checks.update(evidence["checks"])
        except Exception as exc:
            error = base.safe_error(exc)
        checks.update(exit_zero=resource.get("returncode") == 0,
            shared_deadline=resource.get("deadline_exceeded") is False,
            aggregate_rss=resource.get("memory_exceeded") is False,
            resources_enforced=resource.get("samples", 0) > 0 and resource.get("resource_violation") is None,
            cpu_affinity=resource.get("affinity_verified") is True, all_audits_completed=error is None)
        receipt = terminal(directory, job, plan, digest, base, resource=resource, evidence=evidence,
            checks=checks, error=error, kind="executed", started=started)
        print(json.dumps({"attempt_id": job_id(job), "technical_pass": receipt["passed"]}))
        return 0 if receipt["passed"] else 1


def skipped(root, job, plan, digest, base, reason, *, returncode=None):
    directory = root / "runs" / job_id(job); directory.mkdir(parents=True, exist_ok=True)
    require(not (directory / "harness_receipt.json").exists(), "Terminal receipt already exists; no overwrite")
    # A crash can leave partial evidence. Preserve it under its original name;
    # the first final receipt references it without pretending the audit passed.
    if (directory / "evidence.json").exists():
        evidence = read(directory / "evidence.json")
        write_new(directory / "abnormal_termination.json", {"reason": reason, "returncode": returncode})
        receipt = {"schema_version": 1, "completed": True, "terminal_kind": reason, "job": job,
            "plan_sha256": digest, "archive": plan["archives"][job["arm"]], "completed_utc": utc(),
            "passed": False, "checks": {"attempt_and_full_audit_completed": False}, "error": reason,
            "resource_usage": {"returncode": returncode}, "prediction_path": None, "prediction_sha256": None,
            "outer_labels_opened": False, "retry_or_fallback": False, "artifact_sha256": base.artifacts(directory)}
        write_new(directory / "harness_receipt.json", receipt)
        return receipt
    return terminal(directory, job, plan, digest, base, resource={"returncode": returncode}, evidence={},
        checks={"attempt_and_full_audit_completed": False}, error=reason, kind=reason, started=time.monotonic())


def can_dispatch(deadline_utc, *, now=None):
    return timestamp(deadline_utc) - (time.time() if now is None else now) >= OUTER_WALL_SECONDS + AUDIT_GRACE_SECONDS


def wait_batch(pending, root, plan, digest, base):
    """Bound supervisor/audit time too; preserve raw receipts on later failures."""
    crashes = 0; next_monitor_check = 0.
    while pending:
        if (plan.get("fail_stop_monitor_required") is True and time.monotonic() >= next_monitor_check
                and any(item["process"].poll() is None for item in pending)):
            require_monitor(root / "comparison_plan.json", plan)
            next_monitor_check = time.monotonic() + 2.
        snapshot = base.proc_snapshot()
        for item in list(pending):
            process, job, known = item["process"], item["job"], item["known"]
            members = remember_tree(snapshot, known)
            reason = None
            if process.poll() is None and time.monotonic() >= item["deadline"]:
                reason = "attempt_supervisor_watchdog"
                retire_tree(process, known, base)
            elif process.poll() is not None:
                if remember_tree(base.proc_snapshot(), known):
                    reason = "orphan_processes_after_attempt"
                    retire_tree(process, known, base)
            if process.poll() is None:
                continue
            require(not remember_tree(base.proc_snapshot(), known), "Unretired owned processes")
            item["log"].close()
            retirement = {"plan_sha256": digest, "job": job, "process": item["identity"],
                "host_namespace": plan["host_namespace"], "retired_utc": utc(),
                "known_processes": [{"pid": pid, "start_ticks": str(ticks)} for pid, ticks in sorted(known.items())],
                "process_tree_retired": True, "watchdog_or_orphan_reason": reason,
                "returncode": process.returncode}
            write_new(root / "retirement_records" / (job_id(job).replace("/", "__") + ".json"), retirement)
            receipt_path = root / "runs" / job_id(job) / "harness_receipt.json"
            if not receipt_path.exists():
                skipped(root, job, plan, digest, base, reason or "crashed_without_receipt", returncode=process.returncode)
                crashes += 1
            pending.remove(item)
        if pending:
            time.sleep(.25)
    return crashes


def abort_pending(pending, root, plan, digest, base):
    """An infrastructure exception never leaves already-owned workers running."""
    for item in list(pending):
        retire_tree(item["process"], item["known"], base)
        item["log"].close()
        path = root / "retirement_records" / (job_id(item["job"]).replace("/", "__") + ".json")
        if not path.exists():
            write_new(path, {"plan_sha256": digest, "job": item["job"], "process": item["identity"],
                "host_namespace": plan["host_namespace"], "retired_utc": utc(),
                "known_processes": [{"pid": pid, "start_ticks": str(ticks)} for pid, ticks in sorted(item["known"].items())],
                "process_tree_retired": True, "watchdog_or_orphan_reason": "suite_infrastructure_failure",
                "returncode": item["process"].returncode})
        pending.remove(item)


def dispatch_batches(root, plan, protocol, digest, old, base, pending, machine_deadline):
    consecutive_crashes = 0; stop = None
    for batch in range(1):
        jobs = [j for j in plan["schedule"] if j["batch"] == batch]
        if stop is None and (not can_dispatch(effective_deadline(plan))
                or machine_deadline - time.monotonic() < OUTER_WALL_SECONDS + AUDIT_GRACE_SECONDS):
            stop = "not_started_machine_budget"
        if stop:
            for job in jobs:
                skipped(root, job, plan, digest, base, stop)
            continue
        for job in jobs:
            if stop is None and (not can_dispatch(effective_deadline(plan))
                    or machine_deadline-time.monotonic()<OUTER_WALL_SECONDS+AUDIT_GRACE_SECONDS):
                stop = "not_started_machine_budget"
            if stop:
                skipped(root, job, plan, digest, base, stop)
                continue
            registry = registry_path(root, job)
            require(not registry.exists() and not (root / "runs" / job_id(job)).exists(), "Attempt already dispatched; no retry")
            write_new(registry.with_suffix(".intent.json"), {"plan_sha256": digest, "job": job, "created_utc": utc()})
            log = (root / "launch_records" / (job_id(job).replace("/", "__") + ".log")).open("xb")
            process = None; known = {}
            try:
                dispatched = time.monotonic()
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "attempt",
                    "--protocol", str(protocol.resolve()), "--attempt-id", job_id(job)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                identity = old.legacy().process_identity(process.pid)
                require(valid_process_identity(identity), "Child exited before registration; no retry")
                known[process.pid] = int(identity["start_ticks"])
                write_new(registry, {"plan_sha256": digest, "job": job, "process": identity,
                    "host_namespace": plan["host_namespace"], "started_utc": utc()})
                pending.append({"job": job, "process": process, "log": log, "identity": identity,
                    "known": known, "deadline": min(machine_deadline, dispatched + OUTER_WALL_SECONDS + AUDIT_GRACE_SECONDS)})
            except Exception:
                if process is not None:
                    if known:
                        retire_tree(process, known, base)
                    else:
                        # No registration was published, so the child cannot fit.
                        # Popen has not reaped it; terminate uses its owned PID.
                        if process.poll() is None:
                            process.terminate()
                        process.wait(timeout=2)
                log.close()
                skipped(root, job, plan, digest, base, "launch_failure_without_retry")
                stop = "not_started_infrastructure"
        crashed = wait_batch(pending, root, plan, digest, base)
        consecutive_crashes = consecutive_crashes + crashed if crashed else 0
        if consecutive_crashes >= 3:
            stop = "not_started_infrastructure"


def suite(args):
    import fcntl
    plan, old, base = verify(args.protocol, full_runtime=True); root = args.protocol.resolve().parent
    digest = sha(args.protocol); require(ready(plan, old), "Prior registered processes still active")
    require_monitor(args.protocol, plan)
    require(read(root / "launch_started.json")["plan_sha256"] == digest, "Suite lacks launch registration")
    await_registration(root / "detached_launch_000.json", {"plan_sha256": digest,
        "host_namespace": plan["host_namespace"]}, old)
    machine_deadline = time.monotonic() + max(0., timestamp(effective_deadline(plan)) - time.time())
    with (root / ".suite.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_new(root / "all_phase_started.json", {"plan_sha256": digest, "started_utc": utc(), "resume": False})
        (root / "launch_records").mkdir(exist_ok=False)
        (root / "retirement_records").mkdir(exist_ok=False)
        pending = []
        try:
            dispatch_batches(root, plan, args.protocol, digest, old, base, pending, machine_deadline)
        except BaseException as exc:
            abort_pending(pending, root, plan, digest, base)
            clean = base.legacy.redactor([os.environ.get("OPENAI_API_KEY", "")])
            write_new(root / "suite_failed.json", {"plan_sha256": digest, "cause": clean(base.safe_error(exc)),
                "automatic_retry": False, "created_utc": utc()})
            for job in plan["schedule"]:
                if not (root / "runs" / job_id(job) / "harness_receipt.json").exists():
                    skipped(root, job, plan, digest, base, "suite_infrastructure_failure")
        write_new(root / "all_phase_completed.json", {"plan_sha256": digest, "attempt_count": 2,
            "all_phase_attempts_completed": True, "completed_utc": utc(), "outer_labels_read": False})
    return 0


def probe(args):
    plan, old, base = verify(args.protocol); root = args.protocol.resolve().parent
    old.assert_process_namespace(plan)
    require(args.output.resolve() == root / "preflight/provider.json", "Only the declared probe path is allowed")
    require(read(root / "launch_intent.json")["plan_sha256"] == sha(args.protocol)
        and not (root / "launch_started.json").exists() and not (root / "launch_failed.json").exists(), "Probe outside active launch")
    write_new(root / "probe_dispatch_claimed.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(), "attempts": 1})
    require(sha(HERE / "probe_v41_rev3_provider.py") == PROBE_SHA, "Provider probe helper changed")
    module = load_module("_v41_private_probe", HERE / "probe_v41_rev3_provider.py")
    require(module.CANDIDATE_SHA == plan["archives"]["v41"]["sha256"]
        and module.PROVIDER_SOURCE_SHA == plan["archives"]["v41"]["source_files"]["frankenml_providers.py"],
        "Probe must natively bind the exact V41 archive/source")
    return module.probe(Path(plan["archives"]["v41"]["path"]), args.credentials_env_file, args.output)


def validate_probe(path, plan, credentials, *, now=None):
    value = read(path); archive = plan["archives"]["v41"]
    probe_helper = load_module("_v41_receipt_native_body", HERE / "probe_v41_rev3_provider.py")
    expected = {**{k: v for k, v in plan["provider"].items() if k != "provider_headers"}, "candidate_sha256": archive["sha256"],
        "provider_source_sha256": archive["source_files"]["frankenml_providers.py"],
        "probe_source_sha256": PROBE_SHA, "credential_envmap_sha256": sha(credentials),
        "decoder_source_sha256": archive["source_files"]["frankenml_llm.py"],
        "response_decoder": "frankenml_llm._extract_json",
        "passed": True, "response_model": "mimo-v2.6-flash", "attempts": 1,
        "benchmark_rows_sent": False, "credentials_saved": False, "headers_saved": False,
        "provider_headers_sha256": hashlib.sha256(plan["provider"]["provider_headers"].encode()).hexdigest(),
        "native_wire_sha256": probe_helper.canonical_sha(probe_helper.NATIVE_BODY), "stop_reason": "stop",
        **{k: v for k, v in WIRE_POLICY.items() if k != "model"}}
    require(all(type(value.get(k)) is type(v) and value.get(k) == v for k, v in expected.items()), "Live probe identity/policy differs")
    require(not {"provider_headers", "headers", "OPENAI_API_KEY", "api_key", "response_text"}.intersection(value),
        "Probe receipt contains forbidden raw headers/credentials/text")
    age = (time.time() if now is None else now) - timestamp(value["completed_utc"])
    require(-60 <= age <= 3600, "Probe stale or future dated")
    return file_record(path)


def launch(args):
    import fcntl
    plan, old, base = verify(args.protocol, full_runtime=True); root = args.protocol.resolve().parent
    require(ready(plan, old), "Registered predecessor processes remain active")
    require_monitor(args.protocol, plan)
    require(can_dispatch(effective_deadline(plan)),
        "Insufficient wall for the two concurrent three-hour attempts and audit reserve")
    env = old.legacy().credential_environment(args.credentials_env_file)
    require(old.legacy().public_provider_identity(env) == plan["provider"], "Credential route/model differs")
    with (root / ".launch.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any((root / p).exists() for p in ("launch_intent.json", "launch_failed.json", "launch_started.json",
            "detached_launch_000.json", "all_phase_started.json", "evaluation_started.json")), "Launch already attempted; no resume/retry")
        write_new(root / "launch_intent.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(), "automatic_retry": False})
        process = None; known = {}
        try:
            old.legacy().resource_preflight(2)
            probe_path = root / "preflight/provider.json"; probe_path.parent.mkdir(exist_ok=False)
            with (root / "preflight/provider.log").open("x") as log:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "probe",
                    "--protocol", str(args.protocol.resolve()), "--credentials-env-file", str(args.credentials_env_file.resolve()),
                    "--output", str(probe_path)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=150)
            require(result.returncode == 0, "Live data-free preflight failed; no fits dispatched")
            probe_record = validate_probe(probe_path, plan, args.credentials_env_file)
            require(can_dispatch(effective_deadline(plan)),
                "Insufficient full attempt/audit budget after probe; no workers launched")
            write_new(root / "launch_started.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(),
                "provider_probe": probe_record, "outer_labels_read": False, "automatic_retry": False})
            with (root / "detached_000.log").open("xb") as log:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "suite", "--protocol", str(args.protocol.resolve())],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = old.legacy().process_identity(process.pid)
            require(valid_process_identity(identity), "Supervisor failed before registration")
            known[process.pid] = int(identity["start_ticks"])
            write_new(root / "detached_launch_000.json", {"plan_sha256": sha(args.protocol), "process": identity,
                "host_namespace": plan["host_namespace"], "started_utc": utc(),
                "attempt_count": 2, "resume": False, "credentials_saved": False})
        except Exception as exc:
            if process is not None:
                if known:
                    retire_tree(process, known, base)
                else:
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=2)
            cause = base.legacy.redactor([env.get("OPENAI_API_KEY", "")])(base.safe_error(exc))
            write_new(root / "launch_failed.json", {"plan_sha256": sha(args.protocol), "cause": cause, "automatic_retry": False})
            raise RuntimeError("Launch failed; retained metadata; no automatic retry") from None
    print(json.dumps({"detached": True, "pid": process.pid, "attempt_count": 2}))


def completed(protocol, plan, old, base):
    root = Path(protocol).resolve().parent; digest = sha(protocol)
    require(ready(plan, old), "Registered predecessor processes still active at observer barrier")
    marker = read(root / "all_phase_completed.json")
    require(marker.get("plan_sha256") == digest and marker.get("attempt_count") == 2
        and marker.get("all_phase_attempts_completed") is True, "Both terminal slots required")
    supervisor = read(root / "detached_launch_000.json")
    require(supervisor.get("plan_sha256") == digest and valid_process_identity(supervisor.get("process")), "Supervisor registration missing")
    registrations = [supervisor] + [read(p) for p in (root / "launch_records").glob("*.json") if ".intent." not in p.name]
    require(all(r.get("plan_sha256") == digest and r.get("host_namespace") == plan["host_namespace"]
        and valid_process_identity(r.get("process")) for r in registrations), "Process registry belongs to another plan/namespace")
    registered_jobs = [job_id(r["job"]) for r in registrations[1:]]
    require(len(set(registered_jobs)) == len(registered_jobs)
        and all(r["job"] == lookup_job(plan, job_id(r["job"])) for r in registrations[1:]), "Duplicate/unknown process registrations")
    require(not any(old.legacy().active_process(row) for row in registrations), "Registered processes still active")
    retired = {}
    for row in registrations[1:]:
        key = job_id(row["job"])
        record = read(root / "retirement_records" / (key.replace("/", "__") + ".json"))
        require(all(record.get(k) == row[k] for k in ("job", "process", "host_namespace", "plan_sha256"))
            and record.get("process_tree_retired") is True
            and isinstance(record.get("known_processes"), list) and row["process"] in record["known_processes"]
            and all(valid_process_identity(p) for p in record["known_processes"]), "Missing/invalid retirement proof")
        require(not any(old.legacy().process_identity(p["pid"]) == p for p in record["known_processes"]), "Registered descendant still active")
        retired[key] = record
    outcomes = {}
    for job in plan["schedule"]:
        directory = root / "runs" / job_id(job); receipt = read(directory / "harness_receipt.json")
        require(receipt.get("completed") is True and receipt.get("job") == job and receipt.get("plan_sha256") == digest
            and receipt.get("archive") == plan["archives"][job["arm"]]
            and receipt.get("outer_labels_opened") is False and receipt.get("retry_or_fallback") is False,
            "Terminal receipt identity/scope differs")
        require(receipt.get("passed") == (bool(receipt.get("checks")) and all(v is True for v in receipt["checks"].values())), "Terminal verdict differs")
        if receipt["terminal_kind"] == "executed":
            registration = read(registry_path(root, job))
            require(registration["job"] == job and registration["plan_sha256"] == digest, "Executed attempt lacks matching process registration")
        require(base.artifacts(directory) == receipt["artifact_sha256"], "Attempt artifacts changed after terminal receipt")
        if receipt.get("prediction_path") is not None:
            require(Path(receipt["prediction_path"]).resolve() == directory / "task/submission.csv"
                and sha(receipt["prediction_path"]) == receipt["prediction_sha256"], "Prediction identity changed")
        outcomes[job_id(job)] = {"receipt": receipt, "evidence": read(directory / "evidence.json"),
            "receipt_sha256": sha(directory / "harness_receipt.json"), "retirement": retired.get(job_id(job))}
    require(len(outcomes) == 2, "Incomplete observer barrier")
    return outcomes


def promotion(rows, historical=None):
    """A single observation can pass a release guard, not establish robustness."""
    require(len(rows)==2 and all(job_id(r)==r.get("attempt_id") for r in rows)
        and {(r["arm"],r["case"],r["seed"]) for r in rows}
        =={(j["arm"],j["case"],j["seed"]) for j in schedule()}, "Exact two candidate rows required")
    by_case={r["case"]:r for r in rows}
    qualified=all(r["metrics_status"]=="qualified_live_llm" for r in rows)
    targets={}; nonworse={}; details={}
    for case in CASES:
        metric="rmse" if case=="original_regression" else "macro_f1"
        value=by_case[case].get("metrics",{}).get(metric)
        finite=type(value) in (int,float) and math.isfinite(value)
        threshold=PROMOTION["target_rmse_raw"] if metric=="rmse" else PROMOTION["target_macro_f1"]
        targets[case]=finite and by_case[case]["metrics_status"]=="qualified_live_llm" and (value<=threshold if metric=="rmse" else value>=threshold)
        reference=(historical or {}).get("metrics",{}).get(case,{})
        if historical is not None:
            require(reference.get("metric")==metric and reference.get("metrics_status")=="qualified_live_llm",
                "Unqualified historical fallback")
        baseline=reference.get("value")
        nonworse[case]=finite and type(baseline) in (int,float) and (value<=baseline if metric=="rmse" else value>=baseline)
        details[case]={"metric":metric,"value":value,"historical_v28":baseline,
            "qualified_target_reached":targets[case],"historical_nonworse":nonworse[case]}
    promote=qualified and all(nonworse.values())
    return {"promote_v41":promote,"selected_submission_arm":"v41" if promote else "v28",
        "all_candidate_qualified":qualified,"both_targets_reached":all(targets.values()),
        "tasks":details,"scope":PROMOTION["scope"],"robustness_or_causal_claim":False}


def evaluate(args):
    plan, old, base = verify(args.protocol, full_runtime=True)
    outcomes = completed(args.protocol, plan, old, base); root = args.protocol.resolve().parent
    write_new(root / "evaluation_started.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(),
        "all_2_terminal_processes_retired": True, "receipt_sha256": {k: v["receipt_sha256"] for k, v in outcomes.items()}})
    # No outer label arrays or prediction contents are opened above this line.
    import numpy as np
    import pandas as pd
    rows = []
    for job in plan["schedule"]:
        saved = outcomes[job_id(job)]; receipt, evidence = saved["receipt"], saved["evidence"]
        case = plan["cases"][job["case"]]; meta = case["metadata"]
        metrics, error = {}, None
        allowed = evidence.get("diagnostic_scoring_allowed") is True and receipt["terminal_kind"] == "executed"
        if allowed:
            try:
                require(sha(case["evaluator_path"]) == case["evaluator_sha256"], "Outer evaluator changed")
                with np.load(case["evaluator_path"], allow_pickle=False) as labels:
                    truth, ids = labels["y_true"], labels["row_ids"].astype(str)
                train = pd.read_csv(Path(case["path"]) / "data/train.csv")
                pred, test, _, columns = base.scoring.prediction_frame(receipt["prediction_path"], case)
                require(np.array_equal(test[meta["id_columns"][0]].astype(str).to_numpy(), ids), "Outer row identity differs")
                metrics = base.scoring.metric_values(meta, truth, pred[columns].to_numpy(), train, test)
                require(all(math.isfinite(v) for v in metrics.values()), "Nonfinite metric")
            except Exception as exc:
                error = base.safe_error(exc)
        retirement = saved["retirement"]
        retired_normally = isinstance(retirement, dict) and retirement.get("watchdog_or_orphan_reason") is None
        qualified = (receipt["passed"] and retired_normally and error is None and meta["metric"] in metrics
            and evidence.get("actual_llm_treatment", {}).get("passed") is True)
        resources = receipt["resource_usage"]; wall = resources.get("supervised_wall_seconds")
        cpu = resources.get("cpu_seconds_lower_bound")
        utilization = {"cpu_seconds_is_lower_bound": True,
            "actual_wall_cpu_utilization_lower_bound": cpu/(8*wall) if type(cpu) in (int,float) and type(wall) in (int,float) and wall > 0 else None,
            "allocated_three_hour_cpu_utilization_lower_bound": cpu/(8*OUTER_WALL_SECONDS) if type(cpu) in (int,float) else None}
        rows.append({**job, "metrics": metrics, "metrics_status": ("qualified_live_llm" if qualified else "diagnostic_unqualified") if metrics else "unavailable",
            "passed_pre_outer": receipt["passed"], "error": error, "terminal_error": receipt["error"],
            "failed_checks": [k for k,v in receipt["checks"].items() if not v]
                + ([] if retired_normally else ["attempt_supervisor_retirement"]), "resource_usage": resources,
            "retirement": retirement,
            "utilization": utilization, "activity": evidence.get("activity"), "receipt_sha256": saved["receipt_sha256"],
            "prediction_sha256": receipt["prediction_sha256"], "diagnostic_scoring_allowed": allowed})
    result = {"schema_version": 1, "plan_sha256": sha(args.protocol), "all_2_terminal_before_outer_read": True,
        "scope": "previously_exposed_development_diagnostics", "attempts": rows,
        "promotion": promotion(rows, plan["historical_submission_reference"])}
    write_new(root / "comparison.json", result)
    write_new(root / "evaluation_completed.json", {"plan_sha256":sha(args.protocol),
        "comparison_sha256":sha(root / "comparison.json"),"completed_utc":utc()})
    print(json.dumps({"comparison": str(root / "comparison.json"), "promote_v41": result["promotion"]["promote_v41"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "freeze"):
        p = sub.add_parser(command)
        for name in ("prior", "candidate", "runtime-seal", "output"):
            p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--candidate-sha256", required=True)
        if command == "freeze":
            for name in ("contracts", "qualifier", "machine-budget", "credentials-env-file", "validation"):
                p.add_argument("--" + name, type=Path, required=True)
            p.add_argument("--qualifier-sha256", required=True)
            p.add_argument("--user-extension", type=Path)
    for command in ("verify", "launch", "suite", "attempt", "probe", "evaluate"):
        p = sub.add_parser(command); p.add_argument("--protocol", type=Path, required=True)
        if command in ("launch", "probe"):
            p.add_argument("--credentials-env-file", type=Path, required=True)
        if command == "probe": p.add_argument("--output", type=Path, required=True)
        if command == "attempt": p.add_argument("--attempt-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        verify(args.protocol, full_runtime=True); print(json.dumps({"verified": True, "fits_started": False})); return 0
    return globals()[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
