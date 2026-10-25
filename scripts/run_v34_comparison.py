#!/usr/bin/env python3
"""Sixteen fresh, immutable, paired-seed V33/V34 development attempts.

Only this new runner owns orchestration. Historical helpers are source-pinned
and imported privately, never edited. No external quality is read before all
sixteen terminal receipts and retirement of every registered worker process.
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

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts"
PRIOR_SHA = "d549ac22701ad8667058dca1f9b530ec38fc6b1f229ad5b891fe7c24f26641ec"
HELPER_SHA = "68911dba5c9da0a592be4f8ebec5ac60627779185014368ca8a4749c430037a0"
BASELINE_SHA = "fe4b910a609af90038b2b9dd16d8c15c1e22bae65524e9fc833a634fb5e01ea0"
PROBE_SHA = "98acb2ce4d2985b294b71af65d8bf5e97b14c4bc6d2fc900354acc30b46ff058"
HISTORICAL_SUMMARY_SHA = "a381a5f73f2876bf7bb46abd665243dc4f228247c6fe45b6bedae3fdc19e5334"
HISTORICAL_FILES = {
    "comparison.json": "f85cda6ced74d9ca0661ce5bb779c8f1cf671cd2e2b4e4c69a7f79ac0d18c78f",
    "runs/v28/original_regression/harness_receipt.json": "b6dc3361f35cb9e66d3dd20ba684f4061b671bf1176e1685815bc50e221fa1fb",
    "runs/v28/original_classification_shift/harness_receipt.json": "af4f87dae35446b5714f90c1db386c5735bd723ef488dc7a2eec2f4e75063640",
    "runs/v28/original_regression/evidence.json": "edd0f1cdb5ce53aeca8f7310828d6723a757a713d9d6608c83503523fd003adc",
    "runs/v28/original_classification_shift/evidence.json": "bce2e3005ccc972bb4b7a3dc2f134e5e39ea2e856b1613a848c8125be4d4287b"}
ARMS = ("v33", "v34")
CASES = ("original_regression", "original_classification_shift")
SEEDS = (20261028, 20261029, 20261030, 20261031)
SETTINGS = {"seconds": 3600, "threads": 8, "memory_mb": 24576,
    "policy": "portfolio", "refit": True, "trial_seconds": 720,
    "trials": 10000, "secondary_fits": 40000, "llm_max_calls": 1000,
    "llm_max_tokens": 16000000}
WIRE_POLICY = {"model": "mimo-v2.6-flash", "wire_limit_parameter": "max_completion_tokens",
    "wire_limit": 8192, "timeout_seconds": 120., "sdk_max_retries": 0}
QUALIFIER_CHECKS = ("report_exists", "source_exact_archive", "input_exact_manifest",
    "split_exact_constructor", "effective_config_exact_job", "trained_publication_provenance",
    "prediction_contract", "runtime_prediction_hash", "exact_live_provider_wire",
    "llm_proposal_training_feedback", "research_evidence_integrity", "repair_provenance",
    "ensemble_evidence_integrity", "selected_ancestry_integrity", "confirmation_refit_integrity",
    "synchronous_sequential_execution")
PROMOTION = {"all_16_qualified_required": True, "paired_nonworse_seeds_per_task": 3,
    "median_paired_gain_nonworse_each_task": True, "raw_metric_median_nonworse_each_task": True,
    "rmse_relative_practical_gain": .01,
    "macro_f1_absolute_practical_gain": .005, "rmse_worst_relative_loss": .02,
    "macro_f1_worst_absolute_loss": .01, "target_rmse_raw": 30.,
    "target_macro_f1": .68, "qualified_target_seeds_per_task": 3}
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
    old = load_module("_v34_private_v29", HERE / "run_v29_comparison.py")
    prior, base = old.verify(prior_path, full_runtime=full_runtime)
    return old, prior, base


def job_id(job):
    require(job.get("arm") in ARMS and job.get("case") in CASES
            and type(job.get("seed")) is int and job["seed"] in SEEDS, "Unknown attempt coordinates")
    return f"s{job['seed']}/{job['arm']}/{job['case']}"


def schedule():
    """Matched task/seed arms run together; task order and CPU assignments swap."""
    jobs = []
    for index, seed in enumerate(SEEDS):
        ordered = CASES if index % 2 == 0 else tuple(reversed(CASES))
        for position, case in enumerate(ordered):
            batch = 2 * index + position
            for arm_index, arm in enumerate(ARMS):
                pool = (index + CASES.index(case) + arm_index) % 2
                job = {"arm": arm, "case": case, "seed": seed, "replicate": index,
                    "batch": batch, "pool": pool, "cpus": list(range(pool * 8, (pool + 1) * 8))}
                job["attempt_id"] = job_id(job)
                jobs.append(job)
    return sorted(jobs, key=lambda job: (job["batch"], job["pool"]))


def design():
    return {"schema_version": 1, "purpose": "v34_v33_four_seed_original_development_comparison",
        "settings": SETTINGS, "seeds": list(SEEDS), "schedule": schedule(), "attempt_count": 16,
        "concurrency": 2, "outer_read_barrier": 16, "no_retry": True, "no_resume": True,
        "model_fallback": False, "wire_policy": WIRE_POLICY, "promotion_rule": PROMOTION,
        "machine_budget_seconds": 43200, "manual_budget_seconds": 7200,
        "manual_cleanup_grace_seconds": 30,
        "attempt_audit_grace_seconds": AUDIT_GRACE_SECONDS,
        "planned_agent_wave_seconds": 28800, "preparation_and_audit_reserve_seconds": 7200,
        "exposure_status": {case: "previously_exposed_development_diagnostics" for case in CASES},
        "predecessor_outer_results_read_for_design": True, "historical_controls_used_for_paired_promotion": False,
        "historical_v28_used_for_submission_safety_gate": True,
        "seed_scope": "pipeline_seed_including_inner_split; exact paired partitions_within_task_seed",
        "selected_llm_weight_required": False, "forced_tabm_or_ensemble": False,
        "causal_scope": "whole_version_by_default; task_disjoint_mechanisms_require_separate_source_proof",
        "metric_scale": "original_raw_rmse_and_macro_f1; no_rescaling_or_cross_metric_average"}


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
    """Decode old, already exposed results once at freeze; later verify hashes only."""
    root = Path(prior_path).resolve().parent
    files = {str((root / name).resolve()): digest for name, digest in HISTORICAL_FILES.items()}
    require(all(sha(path) == digest for path, digest in files.items()), "Historical qualified fallback evidence changed")
    if snapshot is None:
        comparison = read(root / "comparison.json")
        require(comparison["plan_sha256"] == PRIOR_SHA and comparison["all_twelve_terminal_before_outer_read"] is True,
            "Historical evaluator barrier/plan differs")
        metrics = {}
        for case in CASES:
            rows = [r for r in comparison["cases"] if r["case"] == case]
            require(len(rows) == 1, "Historical fallback task missing")
            row = rows[0]; arm = row["arms"]["v28"]
            receipt = read(root / "runs/v28" / case / "harness_receipt.json")
            receipt_sha = sha(root / "runs/v28" / case / "harness_receipt.json")
            require(arm["metrics_status"] == "qualified_live_llm" and arm["passed"] is True
                and arm["activity"]["actual_llm_treatment"]["passed"] is True
                and arm["receipt_sha256"] == receipt_sha and arm["prediction_sha256"] == receipt["prediction_sha256"]
                and receipt["passed"] is True and receipt["completed"] is True
                and receipt["plan_sha256"] == PRIOR_SHA and receipt["archive"] == prior["archives"]["v28"]
                and receipt["job"]["case"] == case and receipt["job"]["arm"] == "v28"
                and all(v is True for v in receipt["checks"].values()), "Historical V28 not qualified")
            metrics[case] = {"metric": row["metric"], "value": arm["outer_metrics"][row["metric"]],
                "metrics_status": arm["metrics_status"], "receipt_sha256": receipt_sha,
                "prediction_sha256": receipt["prediction_sha256"]}
    else:
        metrics = snapshot["metrics"]
    metric_sha = hashlib.sha256(json.dumps(metrics, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    require(metric_sha == HISTORICAL_SUMMARY_SHA, "Historical summary differs from exact qualified results")
    record = {"arm": "v28", "archive": prior["archives"]["v28"], "source_files": files,
        "metrics": metrics, "summary_sha256": metric_sha,
        "scope": "previously_exposed_single_seed_historical_release_safety_gate; not_paired_causal_evidence"}
    require(snapshot is None or snapshot == record, "Historical fallback binding changed")
    return record


def environment(plan, directory, job, old, *, provider_env=None, constructor=False):
    job_id(job)
    inherited = old.legacy()
    inherited.SETTINGS = {**SETTINGS, "seed": job["seed"]}
    inherited.ARM_MODE = {**inherited.ARM_MODE, "v26": {"execution": "sync", "budget_mode": "time"}}
    projected = {"provider": plan["provider"], "arm_context": {"v26": inherited.ARM_CONTEXT["v26"]}}
    env = inherited.environment(projected, directory, "v26", provider_env=provider_env, constructor=constructor)
    require(env["FRANKEN_SEED"] == env["PYTHONHASHSEED"] == str(job["seed"]), "Seed propagation failed")
    return env


def validate_contracts(path, archives, cases):
    path = Path(path).resolve(); contracts = read(path)
    require(set(contracts) == {job_id(j) for j in schedule()}, "All sixteen constructor contracts required")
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
        expected = {"seconds": 3600, "threads": 8, "memory_mb": 24576, "seed": job["seed"],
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
    runtime = old.runtime_identity(args.runtime_seal, base, full=True)
    require(runtime == prior["runtime_seal"], "Reuse exact CPU runtime; no reseal")
    archives = {"v33": archive_record(args.baseline, BASELINE_SHA, old),
                "v34": archive_record(args.candidate, args.candidate_sha256, old)}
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
    module = load_module("_v34_bound_full_qualifier", Path(path).resolve())
    require(module.QUALIFIER_API_VERSION == 1 and module.FULL_RUN_QUALIFIER is True
        and callable(module.audit_attempt), "A narrow consumer cannot qualify complete runs")
    require(module.ARCHIVE_SHA256 == {a: v["sha256"] for a, v in archives.items()}, "Qualifier not bound to both exact ZIPs")
    deps = module.DEPENDENCY_SHA256
    require(isinstance(deps, dict) and deps, "Qualifier must declare pinned dependencies")
    require(all(str(Path(p).resolve()) == p and sha(p) == digest for p, digest in deps.items()), "Qualifier dependency changed")
    return {**file_record(path), "dependency_sha256": deps, "api_version": 1,
            "archive_sha256": module.ARCHIVE_SHA256}


def machine_budget(path, old):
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
    return item


def dependencies(prior, qualifier):
    result = dict(prior["dependency_sha256"])
    for path in (Path(__file__), HERE / "test_v34_comparison.py", HERE / "run_v29_comparison.py",
                 HERE / "prepare_v26_constructor.py", HERE / "probe_v30_provider.py"):
        result[str(path.resolve())] = sha(path)
    for path, digest in {**qualifier["dependency_sha256"], qualifier["path"]: qualifier["sha256"]}.items():
        require(path not in result or result[path] == digest, "Qualifier attempts to replace a pinned dependency")
        result[path] = digest
    require(sha(HERE / "probe_v30_provider.py") == PROBE_SHA, "Probe helper changed")
    return result


def validate_preparation(preparation, archives, prior_record, runtime):
    require(preparation["archives"] == archives and preparation["runtime_seal"] == runtime
        and preparation["prior"] == prior_record and preparation["seeds"] == list(SEEDS)
        and preparation["settings"] == SETTINGS and preparation["models_fitted"] == 0
        and preparation["provider_calls"] == 0 and preparation["outer_labels_read"] is False,
        "Preparation identity/scope differs")


def freeze(args):
    old, prior, base = helpers(args.prior, full_runtime=True)
    require(not args.output.exists(), "New immutable protocol directory required")
    prep_path = args.contracts.resolve().parent / "started.json"; preparation = read(prep_path)
    archives = {"v33": archive_record(args.baseline, BASELINE_SHA, old),
                "v34": archive_record(args.candidate, args.candidate_sha256, old)}
    contracts = validate_contracts(args.contracts, archives, prior["cases"])
    runtime = old.runtime_identity(args.runtime_seal, base, full=True)
    require(runtime == prior["runtime_seal"], "Exact predecessor runtime required")
    validate_preparation(preparation, archives, file_record(args.prior), runtime)
    require(all(archives[a]["source_files"]["frankenml_providers.py"] == archives["v33"]["source_files"]["frankenml_providers.py"]
        for a in ARMS), "Shared exact provider wire source required")
    qualifier = qualifier_record(args.qualifier, args.qualifier_sha256, archives)
    budget = machine_budget(args.machine_budget, old)
    env = old.legacy().credential_environment(args.credentials_env_file)
    require(old.legacy().public_provider_identity(env) == prior["provider"], "Provider route differs")
    namespace = old.namespace_identity(); old.assert_process_namespace({"host_namespace": namespace})
    plan = {**design(), "archives": archives, "cases": {c: prior["cases"][c] for c in CASES},
        "provider": prior["provider"], "prior": file_record(args.prior), "runtime_seal": runtime,
        "preparation": file_record(prep_path), "contracts_file": file_record(args.contracts), "contracts": contracts,
        "qualifier": qualifier, "machine_budget_file": file_record(args.machine_budget), "machine_budget": budget,
        "host_namespace": namespace, "dependency_sha256": dependencies(prior, qualifier),
        "historical_submission_reference": historical_reference(args.prior, prior),
        "python_binary_sha256": sha(sys.executable), "created_utc": utc()}
    args.output.mkdir(parents=True); write_new(args.output / "comparison_plan.json", plan)
    verify(args.output / "comparison_plan.json")
    print(json.dumps({"protocol": str(args.output / "comparison_plan.json"), "sha256": sha(args.output / "comparison_plan.json")}))


def verify(path, *, full_runtime=False):
    plan = read(path)
    require(all(plan.get(k) == v for k, v in design().items()), "Frozen V34 design differs")
    old, prior, base = helpers(check_file(plan["prior"]), full_runtime=full_runtime)
    require(plan["dependency_sha256"] == dependencies(prior, plan["qualifier"]), "Frozen dependency manifest changed")
    require(all(sha(p) == digest for p, digest in plan["dependency_sha256"].items()), "Frozen dependency changed")
    require(plan["archives"]["v33"]["sha256"] == BASELINE_SHA, "Baseline changed")
    require(plan["archives"] == {a: archive_record(v["path"], v["sha256"], old) for a, v in plan["archives"].items()}
        and set(plan["archives"]) == set(ARMS), "Archive inventory changed")
    require(plan["cases"] == {c: prior["cases"][c] for c in CASES} and plan["provider"] == prior["provider"], "Public inputs/provider changed")
    historical_reference(plan["prior"]["path"], prior, snapshot=plan["historical_submission_reference"])
    require(plan["runtime_seal"] == prior["runtime_seal"]
        and old.runtime_identity(plan["runtime_seal"]["path"], base, full=full_runtime) == plan["runtime_seal"], "Runtime changed")
    validate_preparation(read(check_file(plan["preparation"])), plan["archives"], plan["prior"], plan["runtime_seal"])
    require(validate_contracts(check_file(plan["contracts_file"]), plan["archives"], plan["cases"]) == plan["contracts"], "Contracts changed")
    require(qualifier_record(plan["qualifier"]["path"], plan["qualifier"]["sha256"], plan["archives"]) == plan["qualifier"], "Full qualifier changed")
    require(machine_budget(check_file(plan["machine_budget_file"]), old) == plan["machine_budget"], "Machine budget/readiness changed")
    require(plan["host_namespace"] == plan["machine_budget"]["host_namespace"], "Frozen process namespace differs")
    require(sha(sys.executable) == plan["python_binary_sha256"], "Interpreter changed")
    return plan, old, base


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
    """Stop this dispatch only, with PID reuse protection on every signal."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        members = remember_tree(base.proc_snapshot(), known)
        # Children first; do not signal arbitrary members of a reused process group.
        for pid in sorted(members, key=lambda p: p == process.pid):
            current = base.proc_snapshot().get(pid)
            if pid == os.getpid() or current is None or current["identity"] != known[pid]:
                continue
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(.25)
    process.wait(timeout=2)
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
    module = load_module("_v34_full_qualifier_attempt", plan["qualifier"]["path"])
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
            "wall_limit_seconds": SETTINGS["seconds"], "archive": plan["archives"][job["arm"]]})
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
            command = ["taskset", "-c", ",".join(map(str, job["cpus"])), sys.executable, "solution.py", "task.md"]
            resource = base.supervise(command, target, env, directory / "launch.log",
                started + SETTINGS["seconds"], job["cpus"], SETTINGS["memory_mb"])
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
    return timestamp(deadline_utc) - (time.time() if now is None else now) >= SETTINGS["seconds"] + AUDIT_GRACE_SECONDS


def wait_batch(pending, root, plan, digest, base):
    """Bound supervisor/audit time too; preserve raw receipts on later failures."""
    crashes = 0
    while pending:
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
    for batch in range(8):
        jobs = [j for j in plan["schedule"] if j["batch"] == batch]
        if stop is None and (not can_dispatch(plan["machine_budget"]["deadline_utc"])
                or machine_deadline - time.monotonic() < SETTINGS["seconds"] + AUDIT_GRACE_SECONDS):
            stop = "not_started_machine_budget"
        if stop:
            for job in jobs:
                skipped(root, job, plan, digest, base, stop)
            continue
        for job in jobs:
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
                    "known": known, "deadline": min(machine_deadline, dispatched + SETTINGS["seconds"] + AUDIT_GRACE_SECONDS)})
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
    require(read(root / "launch_started.json")["plan_sha256"] == digest, "Suite lacks launch registration")
    await_registration(root / "detached_launch_000.json", {"plan_sha256": digest,
        "host_namespace": plan["host_namespace"]}, old)
    machine_deadline = time.monotonic() + max(0., timestamp(plan["machine_budget"]["deadline_utc"]) - time.time())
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
        write_new(root / "all_phase_completed.json", {"plan_sha256": digest, "attempt_count": 16,
            "all_phase_attempts_completed": True, "completed_utc": utc(), "outer_labels_read": False})
    return 0


def probe(args):
    plan, old, base = verify(args.protocol); root = args.protocol.resolve().parent
    old.assert_process_namespace(plan)
    require(args.output.resolve() == root / "preflight/provider.json", "Only the declared probe path is allowed")
    require(read(root / "launch_intent.json")["plan_sha256"] == sha(args.protocol)
        and not (root / "launch_started.json").exists() and not (root / "launch_failed.json").exists(), "Probe outside active launch")
    write_new(root / "probe_dispatch_claimed.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(), "attempts": 1})
    require(sha(HERE / "probe_v30_provider.py") == PROBE_SHA, "Provider probe helper changed")
    module = load_module("_v34_private_probe", HERE / "probe_v30_provider.py")
    module.CANDIDATE_SHA = plan["archives"]["v34"]["sha256"]
    module.PROVIDER_SOURCE_SHA = plan["archives"]["v34"]["source_files"]["frankenml_providers.py"]
    return module.probe(Path(plan["archives"]["v34"]["path"]), args.credentials_env_file, args.output)


def validate_probe(path, plan, credentials, *, now=None):
    value = read(path); archive = plan["archives"]["v34"]
    expected = {**plan["provider"], "candidate_sha256": archive["sha256"],
        "provider_source_sha256": archive["source_files"]["frankenml_providers.py"],
        "probe_source_sha256": PROBE_SHA, "credential_envmap_sha256": sha(credentials),
        "passed": True, "response_model": "mimo-v2.6-flash", "attempts": 1,
        "benchmark_rows_sent": False, "credentials_saved": False,
        **{k: v for k, v in WIRE_POLICY.items() if k != "model"}}
    require(all(type(value.get(k)) is type(v) and value.get(k) == v for k, v in expected.items()), "Live probe identity/policy differs")
    age = (time.time() if now is None else now) - timestamp(value["completed_utc"])
    require(-60 <= age <= 3600, "Probe stale or future dated")
    return file_record(path)


def launch(args):
    import fcntl
    plan, old, base = verify(args.protocol, full_runtime=True); root = args.protocol.resolve().parent
    require(ready(plan, old), "Registered predecessor processes remain active")
    require(timestamp(plan["machine_budget"]["deadline_utc"]) - time.time() >= 28800 + 3600,
        "Insufficient wall for all eight waves plus audit reserve; no partial series launch")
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
                "attempt_count": 16, "resume": False, "credentials_saved": False})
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
    print(json.dumps({"detached": True, "pid": process.pid, "attempt_count": 16}))


def completed(protocol, plan, old, base):
    root = Path(protocol).resolve().parent; digest = sha(protocol)
    require(ready(plan, old), "Registered predecessor processes still active at observer barrier")
    marker = read(root / "all_phase_completed.json")
    require(marker.get("plan_sha256") == digest and marker.get("attempt_count") == 16
        and marker.get("all_phase_attempts_completed") is True, "All sixteen terminal slots required")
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
    require(len(outcomes) == 16, "Incomplete observer barrier")
    return outcomes


def promotion(rows, historical=None):
    require(len(rows) == 16 and {r["attempt_id"] for r in rows} == {job_id(j) for j in schedule()}
        and all(job_id(r) == r["attempt_id"] for r in rows), "All correctly bound results required")
    indexed = {r["attempt_id"]: r for r in rows}; tasks = []
    all_qualified = all(row.get("metrics_status") == "qualified_live_llm" for row in rows)
    for case in CASES:
        metric = "rmse" if case == "original_regression" else "macro_f1"
        pairs, target_hits = [], 0
        for seed in SEEDS:
            left = indexed[job_id({"arm": "v33", "case": case, "seed": seed})]
            right = indexed[job_id({"arm": "v34", "case": case, "seed": seed})]
            b, c = left.get("metrics", {}).get(metric), right.get("metrics", {}).get(metric)
            good = all(type(v) in (int, float) and math.isfinite(v) for v in (b, c))
            gain = ((b-c) / max(abs(b), 1e-12) if metric == "rmse" else c-b) if good else None
            pairs.append({"seed": seed, "baseline": b, "candidate": c, "gain": gain,
                "gain_units": "relative_rmse_reduction" if metric == "rmse" else "absolute_macro_f1"})
            finite_candidate = type(c) in (int, float) and math.isfinite(c)
            if right.get("metrics_status") == "qualified_live_llm" and finite_candidate and (c <= 30. if metric == "rmse" else c >= .68):
                target_hits += 1
        values = [p["gain"] for p in pairs if p["gain"] is not None]
        median = statistics.median(values) if len(values) == 4 else None
        raw_baseline_median = statistics.median(p["baseline"] for p in pairs) if len(values) == 4 else None
        raw_candidate_median = statistics.median(p["candidate"] for p in pairs) if len(values) == 4 else None
        raw_nonworse = (raw_candidate_median is not None and (raw_candidate_median <= raw_baseline_median + 1e-12
            if metric == "rmse" else raw_candidate_median >= raw_baseline_median - 1e-12))
        margin = .01 if metric == "rmse" else .005; loss = .02 if metric == "rmse" else .01
        tasks.append({"case": case, "metric": metric, "pairs": pairs, "median_gain": median,
            "raw_baseline_median": raw_baseline_median, "raw_candidate_median": raw_candidate_median,
            "raw_metric_median_nonworse": raw_nonworse,
            "nonworse_seed_count": sum(v >= -1e-12 for v in values),
            "nonworse_and_consistent": median is not None and median >= -1e-12 and sum(v >= -1e-12 for v in values) >= 3,
            "no_catastrophic_seed": len(values) == 4 and min(values) >= -loss,
            "practical_gain": median is not None and median >= margin and sum(v > 1e-12 for v in values) >= 3,
            "qualified_target_seed_count": target_hits, "target_attained": target_hits >= 3})
    improved = (all_qualified and all(t["nonworse_and_consistent"] and t["raw_metric_median_nonworse"]
                and t["no_catastrophic_seed"] for t in tasks)
                and any(t["practical_gain"] for t in tasks))
    baseline_qualified = all(r.get("metrics_status") == "qualified_live_llm" for r in rows if r["arm"] == "v33")
    submission = {"evaluated": False, "recommended_arm": None, "reason": "no_bound_historical_reference"}
    if historical is not None:
        checks = []
        for task in tasks:
            reference = historical["metrics"][task["case"]]
            require(reference["metric"] == task["metric"] and reference["metrics_status"] == "qualified_live_llm",
                "Unqualified historical fallback")
            value, old = task["raw_candidate_median"], reference["value"]
            okay = value is not None and (value <= old + 1e-12 if task["metric"] == "rmse" else value >= old - 1e-12)
            checks.append({"case": task["case"], "candidate_median": value, "historical_value": old, "nonworse": okay})
        qualifies = improved and all(c["nonworse"] for c in checks)
        submission = {"evaluated": True, "recommended_arm": "v34" if qualifies else "v28", "checks": checks,
            "reason": "paired_promotion_and_historical_nonregression" if qualifies else "retain_qualified_historical_v28",
            "historical_scope": historical["scope"], "historical_summary_sha256": historical["summary_sha256"]}
    return {"all_16_qualified": all_qualified, "tasks": tasks, "promote_v34": improved,
        "recommended_arm": "v34" if improved else ("v33" if baseline_qualified else None),
        "retained_engineering_baseline": "v33" if not improved else None,
        "submission_release_gate": submission,
        "both_development_targets_attained": all(t["target_attained"] for t in tasks),
        "independent_holdout_claimed": False, "statistical_significance_claimed": False, "per_dataset_routing": False}


def evaluate(args):
    plan, old, base = verify(args.protocol, full_runtime=True)
    outcomes = completed(args.protocol, plan, old, base); root = args.protocol.resolve().parent
    write_new(root / "evaluation_started.json", {"plan_sha256": sha(args.protocol), "created_utc": utc(),
        "all_16_terminal_processes_retired": True, "receipt_sha256": {k: v["receipt_sha256"] for k, v in outcomes.items()}})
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
            "allocated_hour_cpu_utilization_lower_bound": cpu/28800 if type(cpu) in (int,float) else None}
        rows.append({**job, "metrics": metrics, "metrics_status": ("qualified_live_llm" if qualified else "diagnostic_unqualified") if metrics else "unavailable",
            "passed_pre_outer": receipt["passed"], "error": error, "terminal_error": receipt["error"],
            "failed_checks": [k for k,v in receipt["checks"].items() if not v]
                + ([] if retired_normally else ["attempt_supervisor_retirement"]), "resource_usage": resources,
            "retirement": retirement,
            "utilization": utilization, "activity": evidence.get("activity"), "receipt_sha256": saved["receipt_sha256"],
            "prediction_sha256": receipt["prediction_sha256"], "diagnostic_scoring_allowed": allowed})
    result = {"schema_version": 1, "plan_sha256": sha(args.protocol), "all_16_terminal_before_outer_read": True,
        "scope": "previously_exposed_development_diagnostics", "attempts": rows,
        "promotion": promotion(rows, plan["historical_submission_reference"])}
    write_new(root / "comparison.json", result)
    print(json.dumps({"comparison": str(root / "comparison.json"), "promote_v34": result["promotion"]["promote_v34"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "freeze"):
        p = sub.add_parser(command)
        for name in ("prior", "baseline", "candidate", "runtime-seal", "output"):
            p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--candidate-sha256", required=True)
        if command == "freeze":
            for name in ("contracts", "qualifier", "machine-budget", "credentials-env-file"):
                p.add_argument("--" + name, type=Path, required=True)
            p.add_argument("--qualifier-sha256", required=True)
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
