"""Controlled LLM-loop experiments on previously used development holdouts.

This harness never calls a provider itself. Only a run with an explicit
--key-file may give the agent a credential. No key, key-file path, environment
dump, or secret-bearing command line is saved. Scoring is a separate opt-in
operation after a committed internal comparison; these holdouts are NOT an
independent test set for the resulting agent.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = ROOT.parent / "alpha_automl"
TASKS = ("regression", "classification")
MAIN_VARIANTS = ("offline", "legacy", "adaptive")
VARIANTS = (*MAIN_VARIANTS, "adaptive_no_features")
INPUT_FILES = ("task.md", "train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv")
MODEL = "qwen3.8-max"
BASE_URL = "https://opencode.ai/inference/go/anthropic/v1"
SCOPE = "reused_development_holdout"
TIE_TOLERANCE = 0.002
DEFAULT_SERIES = "llm_comparison_v2"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def atomic_json(path, payload, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(f"Refusing to overwrite committed evidence: {path.relative_to(ROOT)}")
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2,
                      default=json_default, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive and path.exists():
            raise FileExistsError("Evidence appeared while preparing an exclusive write")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def source_hash(directory=None):
    directory = ROOT if directory is None else Path(directory)
    result = hashlib.sha256()
    for path in sorted([directory / "solution.py", *(directory / "frankenml").glob("*.py")]):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Tags and series must use letters, digits, underscores or hyphens")
    return value


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def within_root(path):
    result = Path(path)
    if not result.is_absolute():
        result = ROOT / result
    result = result.resolve()
    result.relative_to(ROOT)
    return result


def protocol_path(series):
    return ROOT / "validation" / f"protocol_{name(series)}.json"


def source_snapshot_path(series, requested=None):
    if requested is None:
        requested = ("benchmarks/frozen_llm_source" if series == "llm_comparison" else
                     "benchmarks/frozen_llm_source_v2" if series == "llm_comparison_v2" else
                     f"benchmarks/frozen_{name(series)}_source")
    path = Path(requested)
    if path.is_absolute() or ".." in path.parts or "\\" in str(requested):
        raise ValueError("Source snapshot must use a portable project-relative path")
    result = within_root(path)
    if result.parent != ROOT / "benchmarks":
        raise ValueError("Source snapshot must be a dedicated directory directly below benchmarks")
    return result


def check_source_snapshot(protocol):
    snapshot = source_snapshot_path(protocol["series"], protocol.get("source_snapshot"))
    if source_hash(snapshot) != protocol["source_sha256"]:
        raise RuntimeError("Frozen source snapshot differs from the committed source")
    current_files = [ROOT / "solution.py", *(ROOT / "frankenml").glob("*.py"), ROOT / "requirements.txt"]
    expected_paths = {path.relative_to(ROOT).as_posix() for path in current_files}
    actual_paths = {path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file()}
    if actual_paths != expected_paths or any(digest(snapshot / path.relative_to(ROOT)) != digest(path) for path in current_files):
        raise RuntimeError("Frozen source/requirements snapshot inventory differs")
    return snapshot


def create_source_snapshot(series, requested=None):
    snapshot = source_snapshot_path(series, requested)
    source = source_hash()
    record = {"series": series, "source_sha256": source, "source_snapshot": relative(snapshot)}
    if snapshot.exists():
        check_source_snapshot(record)
        return relative(snapshot)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source_snapshot_stage_", dir=snapshot.parent) as temporary:
        staging = Path(temporary)
        for path in [ROOT / "solution.py", *(ROOT / "frankenml").glob("*.py"), ROOT / "requirements.txt"]:
            destination = staging / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        if source_hash() != source or source_hash(staging) != source:
            raise RuntimeError("Core source changed while the freeze snapshot was being prepared")
        if snapshot.exists():
            raise FileExistsError("Source snapshot appeared during its preparation")
        os.replace(staging, snapshot)
    check_source_snapshot(record)
    return relative(snapshot)


def summary_path(tag):
    return ROOT / "benchmarks" / f"{name(tag)}_summary.json"


def comparison_path(series, outer=False):
    suffix = "development_comparison" if outer else "inner_comparison"
    return ROOT / "benchmarks" / f"{name(series)}_{suffix}.json"


def settings(args):
    return {"seconds": args.seconds, "max_trials": args.max_trials,
            "max_calls": args.max_calls, "max_output_tokens": args.max_output_tokens,
            "seed": 2026, "threads": 8, "memory_limit_mb": 6500,
            "policy": "portfolio", "refit": True, "ensemble": True,
            "temporal_history": True, "model_requested": MODEL,
            "base_url": BASE_URL, "api_format": "anthropic_messages",
            "thinking_mode": "disabled", "use_env_proxy": True}


def variant_settings(variant):
    return {"llm_enabled": variant != "offline",
            "loop": "legacy" if variant in {"offline", "legacy"} else "adaptive",
            "features_enabled": variant not in {"offline", "adaptive_no_features"}}


def input_hashes(directory):
    return {filename: digest(Path(directory) / filename) for filename in INPUT_FILES}


def reference_metadata(reference):
    reference = Path(reference).resolve()
    if reference == ROOT:
        raise ValueError("The reference project must be separate from the experimental project")
    manifest_path = reference / "benchmarks" / "manifest.json"
    manifest = read_json(manifest_path)
    tasks = {}
    for kind in TASKS:
        template = reference / "benchmarks" / "work" / kind / "template"
        old_report = read_json(reference / "benchmarks" / "work" / kind /
                               "eval_portfolio" / "frankenml_report.json")
        old = manifest["tasks"][kind]
        outer = reference / "benchmarks" / "sealed" / f"{kind}_outer.npz"
        tasks[kind] = {
            "template_directory": str(template), "input_sha256": input_hashes(template),
            "development_rows": old["development_rows"], "outer_rows": old["outer_rows"],
            "metric": old["metric"], "classes": old["classes"],
            "target": old_report["target"],
            "outer_structural_split_hash": old["outer_split"]["split_hash"],
            "expected_inner_split_hash": old_report["split_hash"],
            "expected_inner_split": old_report["split"],
            "outer_array_path": str(outer), "outer_array_sha256": digest(outer),
        }
    return {"reference_project": str(reference), "manifest_sha256": digest(manifest_path),
            "previous_prepare_source_sha256": manifest.get("source_sha256"), "tasks": tasks}


def check_reference(protocol):
    for spec in protocol["reference"]["tasks"].values():
        if input_hashes(spec["template_directory"]) != spec["input_sha256"]:
            raise RuntimeError("A reference template differs from its committed bytes")


def freeze_source(args):
    if args.pilot:
        raise ValueError("A pilot does not create a formal source freeze")
    if protocol_path(args.series).exists():
        raise FileExistsError("The series already has an immutable protocol; use a new --series")
    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "lightgbm", "catboost", "xgboost"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    reference = reference_metadata(args.reference_project)
    snapshot = create_source_snapshot(args.series, getattr(args, "source_snapshot", None))
    protocol = {
        "schema_version": 1, "series": args.series, "created_utc": utc_now(),
        "status": "source_and_protocol_frozen", "source_sha256": source_hash(),
        "source_snapshot": snapshot, "requirements_sha256": digest(ROOT / "requirements.txt"),
        "harness_sha256": digest(Path(__file__)),
        "protocol_document_sha256": digest(ROOT / "docs" / "llm_protocol.md"),
        "common_settings": settings(args), "variants": list(MAIN_VARIANTS),
        "optional_ablation": "adaptive_no_features", "tasks": list(TASKS),
        "expected_main_runs": 6, "maximum_main_http_attempts": 4 * args.max_calls,
        "reference": reference,
        "python": sys.version.split()[0], "package_versions": versions,
        "evaluation_scope": SCOPE, "independent_test": False,
        "previous_outer_was_used_for_release_selection": True,
        "selection_rule": {
            "name": "equal_task_signed_gain_relative_to_fresh_common_code_offline",
            "regression_gain": "(offline_rmse - candidate_rmse) / offline_rmse",
            "classification_gain": "(candidate_macro_f1 - offline_macro_f1) / (1 - offline_macro_f1)",
            "aggregate": "arithmetic mean of the two signed task gains; negative gains retained",
            "official_score": False, "tie_tolerance": TIE_TOLERANCE,
            "tie_break": ["lower_total_wall_seconds", "lower_observed_output_tokens", "variant_name"],
            "stage_1": "Select on internal scores and commit all six completed artifacts before outer scoring",
            "stage_2": "Select best observed development result on reused outer; preserve stage_1 selection",
            "final_selection_stage": "post_outer_development_selection",
            "eligibility": "Both tasks pass completion, budget, source, input, split and CSV gates; an LLM arm also executes at least one real LLM training proposal per task",
        },
    }
    atomic_json(protocol_path(args.series), protocol, exclusive=True)
    print(json.dumps({"protocol": relative(protocol_path(args.series)),
                      "source_sha256": protocol["source_sha256"],
                      "expected_main_runs": 6, "independent_test": False}))


def frozen_protocol(args):
    protocol = read_json(protocol_path(args.series))
    if protocol["source_sha256"] != source_hash() or protocol["harness_sha256"] != digest(Path(__file__)):
        raise RuntimeError("Source or harness differs from the formal freeze; start a new series")
    if protocol["common_settings"] != settings(args):
        raise RuntimeError("Run settings differ from the formal protocol; smaller runs require --pilot")
    if protocol["protocol_document_sha256"] != digest(ROOT / "docs" / "llm_protocol.md"):
        raise RuntimeError("The protocol document changed after the formal freeze")
    check_source_snapshot(protocol)
    check_reference(protocol)
    return protocol


@contextmanager
def runner_lock(tag):
    path = ROOT / "benchmarks" / ".llm_runner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise RuntimeError("Another benchmark owns the sequential-run lock; inspect it before removing a stale lock") from None
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump({"pid": os.getpid(), "tag": tag, "created_utc": utc_now()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def credential(key_file):
    if key_file is None:
        raise ValueError("LLM runs require an explicit --key-file; inherited credentials are not used")
    try:
        # The path and its contents deliberately never enter any evidence dict.
        raw = Path(key_file).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the supplied credential file") from None
    if not raw or len(raw) > 8192 or any(char.isspace() for char in raw):
        raise ValueError("The credential file must contain one nonempty token")
    return raw


def child_environment(common, variant, key):
    environment = {k: v for k, v in os.environ.items()
                   if not k.startswith(("FRANKEN_", "OPENAI_", "ANTHROPIC_"))}
    mode = variant_settings(variant)
    environment.update(
        FRANKEN_SECONDS=str(common["seconds"]), FRANKEN_MAX_TRIALS=str(common["max_trials"]),
        FRANKEN_THREADS="8", FRANKEN_MEMORY_MB="6500", FRANKEN_SEED="2026",
        FRANKEN_POLICY="portfolio", FRANKEN_REFIT="1", FRANKEN_ENSEMBLE="1",
        FRANKEN_TEMPORAL_HISTORY="1", FRANKEN_LLM="1" if mode["llm_enabled"] else "0",
        FRANKEN_LLM_LOOP=mode["loop"], FRANKEN_LLM_FEATURES="1" if mode["features_enabled"] else "0",
        FRANKEN_LLM_MAX_CALLS=str(common["max_calls"]),
        FRANKEN_LLM_MAX_TOKENS=str(common["max_output_tokens"]),
        FRANKEN_LLM_API_FORMAT=common["api_format"], FRANKEN_LLM_USE_ENV_PROXY="1",
        FRANKEN_LLM_THINKING=common["thinking_mode"],
        OPENAI_MODEL=common["model_requested"], OPENAI_BASE_URL=common["base_url"],
        PYTHONHASHSEED="2026", PYTHONDONTWRITEBYTECODE="1",
    )
    if mode["llm_enabled"]:
        if not key:
            raise ValueError("A live run requires an explicitly supplied credential")
        environment["OPENAI_API_KEY"] = key
    return environment


def read_events(path):
    events = []
    if Path(path).exists():
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    # A concurrently written final line is not a finished event.
                    continue
    return events


def live_checkpoint(directory):
    runs = sorted((Path(directory) / "frankenml_runs").glob("*"))
    if not runs:
        return {"observed_utc": utc_now(), "agent_initialized": False}
    run = runs[-1]
    events = read_events(run / "events.jsonl")
    llm_events = read_events(run / "llm_events.jsonl")
    last = events[-1] if events else {}
    requests = sum(e.get("event") == "request" for e in llm_events)
    responses = sum(e.get("event") == "response" for e in llm_events)
    return {"observed_utc": utc_now(), "agent_initialized": True,
            "run_directory": relative(run),
            "last_event": {k: last[k] for k in ("event", "elapsed_seconds", "trial_id", "family", "score", "status") if k in last},
            "trials_completed": sum(e.get("event") == "trial_complete" for e in events),
            "trials_failed": sum(e.get("event") == "trial_failed" for e in events),
            "http_attempts_observed": max(requests, responses),
            "http_attempts_observed_is_lower_bound": True,
            "http_responses_observed": responses,
            "http_in_flight_observed": max(0, requests - responses) if requests else None,
            "parsed_responses_observed": sum(e.get("event") == "response" and e.get("status") == "ok" for e in llm_events),
            "feature_modules_checked": sum(e.get("event") == "feature_module_checked" for e in events)}


def execute(directory, common, variant, key, log_path, checkpoint):
    started = time.monotonic()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "solution.py"), str(directory / "task.md")],
            cwd=ROOT, env=child_environment(common, variant, key), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            bufsize=1, start_new_session=True)

        def copy_output():
            for line in process.stdout:
                log.write(line.replace(key, "[REDACTED]") if key else line)
                log.flush()

        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                remaining = common["seconds"] + 45 - (time.monotonic() - started)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    process.wait(timeout=min(10.0, remaining))
                except subprocess.TimeoutExpired:
                    checkpoint(live_checkpoint(directory))
        finally:
            if process.poll() is None:
                # The supervisor handles SIGTERM and cooperatively stops workers.
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            reader.join(timeout=3)
    return {"returncode": process.returncode, "harness_timeout": timed_out,
            "harness_wall_seconds": round(time.monotonic() - started, 3)}


def check_submission(directory, spec):
    with (directory / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as stream:
        headers = next(csv.reader(stream))
    target = spec["target"]
    if target not in headers or len(set(headers)) != len(headers):
        raise ValueError("Unsupported or duplicated public submission columns")
    identifiers = [column for column in headers if column != target]
    classes = {str(value) for value in spec["classes"]}
    seen = set()
    count = 0
    with (directory / "test.csv").open(newline="", encoding="utf-8-sig") as input_stream, \
            (directory / "submission.csv").open(newline="", encoding="utf-8-sig") as output_stream:
        test, submission = csv.DictReader(input_stream), csv.DictReader(output_stream)
        if submission.fieldnames != headers:
            raise ValueError("Submission schema differs from the sample schema")
        for actual in test:
            predicted = next(submission, None)
            if predicted is None or None in predicted or any(value is None for value in predicted.values()):
                raise ValueError("Missing or malformed submission row")
            identity = tuple(actual[column] for column in identifiers)
            if tuple(predicted[column] for column in identifiers) != identity:
                raise ValueError(f"Lexical identifier/order mismatch at row {count}")
            if identifiers and identity in seen:
                raise ValueError("The public submission identifiers are not unique")
            seen.add(identity)
            value = predicted[target]
            if classes:
                if value not in classes:
                    raise ValueError("Submission contains an unknown class label")
            elif not math.isfinite(float(value)):
                raise ValueError("Submission contains a non-finite regression prediction")
            count += 1
        if next(submission, None) is not None or count != spec["outer_rows"]:
            raise ValueError("Submission row count differs from the committed test features")
    return {"valid": True, "rows": count, "columns": headers,
            "exact_identifier_order": True, "unique_identifiers": True,
            "all_values_valid": True, "sha256": digest(directory / "submission.csv")}


def compact_activity(run_directory, report):
    trials = read_json(run_directory / "trials.json")
    refits_path = run_directory / "refits.json"
    refits = read_json(refits_path) if refits_path.exists() else []
    events = read_events(run_directory / "events.jsonl")
    trial_rows = []
    for trial in trials:
        candidate = trial.get("candidate") or {}
        trial_rows.append({
            **{key: trial.get(key) for key in ("trial_id", "fingerprint", "status", "score", "elapsed_seconds")},
            "family": candidate.get("family"), "origin": trial.get("origin", candidate.get("origin", "unknown")),
            "feature_requested": bool(trial.get("feature_requested", candidate.get("feature_request"))),
            "feature_executed": trial.get("feature_executed") is True,
            "training_started": trial.get("training_started") is True,
            "feature_code_sha256": hashlib.sha256(candidate["feature_code"].encode()).hexdigest() if candidate.get("feature_code") else None,
        })
    activity = {
        "origin_instrumentation_complete": all(t["origin"] in {"builtin", "llm"} and
                                                "training_started" in original and "feature_executed" in original
                                                for t, original in zip(trial_rows, trials)),
        "llm_trials_attempted": sum(t["origin"] == "llm" for t in trial_rows),
        "llm_trials_trained": sum(t["origin"] == "llm" and t["training_started"] for t in trial_rows),
        "llm_trials_successful": sum(t["origin"] == "llm" and t["status"] == "ok" for t in trial_rows),
        "feature_requested_trials": sum(t["feature_requested"] for t in trial_rows),
        "feature_executed_trials": sum(t["feature_executed"] for t in trial_rows),
        "feature_trained_trials": sum(t["feature_executed"] and t["training_started"] for t in trial_rows),
        "feature_successful_trials": sum(t["feature_executed"] and t["status"] == "ok" for t in trial_rows),
        "feature_modules_checked": sum(e.get("event") == "feature_module_checked" for e in events),
        "report_activity": report.get("llm_activity"), "trials": trial_rows,
    }
    controls = [trial for trial, brief in zip(trials, trial_rows)
                if brief["origin"] == "builtin" and brief["family"] == "lightgbm"]
    first = controls[0] if controls else None
    if first:
        candidate = first["candidate"]
        meaningful = {key: candidate[key] for key in ("family", "params", "features", "target_transform",
                                                      "class_weight_power", "feature_code", "feature_request") if key in candidate}
        activity["first_builtin_lightgbm"] = {
            "trial_id": first["trial_id"], "status": first["status"], "score": first.get("score"),
            "recipe_sha256": hashlib.sha256(json.dumps(meaningful, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(),
        }
    else:
        activity["first_builtin_lightgbm"] = None
    selection = report.get("selection") or {}
    refitted = {r["trial_id"].removeprefix("refit_") for r in refits if r.get("status") == "ok"}
    activity["refit"] = {
        "attempted": len(refits), "successful": len(refitted),
        "seconds": sum(float(r.get("elapsed_seconds", 0)) for r in refits),
        "selected_members": len(selection.get("members", [])),
        "successfully_refitted_weight": sum(float(m["weight"]) for m in selection.get("members", []) if m["trial_id"] in refitted),
        "quality_delta": None, "quality_delta_reason": "No matched refit ablation on an independent set",
    }
    activity["selection"] = {key: selection.get(key) for key in
                              ("score", "single_best_score", "single_best_trial", "postprocess")}
    llm_events = read_events(run_directory / "llm_events.jsonl")
    activity["response_models_observed"] = sorted({str(e["response_model"]) for e in llm_events if e.get("response_model")})
    return activity


def gather(directory, spec, common, variant, launch, before, initial_inputs, key):
    report = read_json(directory / "frankenml_report.json")
    runtime = read_json(directory / "frankenml_runtime.json")
    run_directory = within_root(report["run_directory"])
    run_directory.relative_to(directory / "frankenml_runs")
    usage = report.get("llm_usage") or {}
    actual_config = read_json(run_directory / "config.json")
    activity = compact_activity(run_directory, report)
    mode = variant_settings(variant)
    output = check_submission(directory, spec)
    after = source_hash()
    actual_calls = usage.get("calls_attempted")
    actual_tokens = usage.get("output_budget_charged")
    code_leak = False
    if key:
        secret_bytes = key.encode()
        for path in run_directory.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".py", ".txt"}:
                if secret_bytes in path.read_bytes():
                    code_leak = True
                    break
    gates = {
        "completed": launch["returncode"] == 0 and not launch["harness_timeout"] and runtime.get("status") == "completed" and runtime.get("returncode") == 0,
        "source_unchanged": before == after,
        "inputs_unchanged": initial_inputs == input_hashes(directory) == spec["input_sha256"],
        "inner_split_fixed": report.get("split_hash") == spec["expected_inner_split_hash"],
        "duplicate_overlap_zero": (report.get("split") or {}).get("duplicate_overlap") == 0,
        "all_classes_represented": not (report.get("split") or {}).get("missing_validation_classes") and not (report.get("split") or {}).get("missing_train_classes"),
        "metric_fixed": report.get("metric") == spec["metric"],
        "common_config_matches": all(actual_config.get(field) == expected for field, expected in {
            "seconds": common["seconds"], "max_trials": common["max_trials"], "seed": 2026,
            "threads": 8, "memory_mb": 6500, "policy": "portfolio", "refit": True,
            "ensemble": True, "llm": mode["llm_enabled"],
        }.items()),
        "wall_budget": 0 <= runtime.get("wall_seconds", float("inf")) <= common["seconds"] + .5,
        "cpu_limit": runtime.get("threads") == 8 and len(runtime.get("affinity_cpus") or []) <= 8,
        "memory_limit": runtime.get("memory_limit_mb") == 6500 and runtime.get("memory_monitor_available") is True and runtime.get("peak_process_tree_rss_mb", float("inf")) <= 6500,
        "trial_budget": report.get("trials_attempted", float("inf")) <= common["max_trials"],
        "call_budget": isinstance(actual_calls, int) and 0 <= actual_calls <= common["max_calls"],
        "output_token_budget": isinstance(actual_tokens, (int, float)) and 0 <= actual_tokens <= common["max_output_tokens"],
        "configured_llm_limits": usage.get("max_calls") == common["max_calls"] and usage.get("max_output_tokens") == common["max_output_tokens"],
        "mode_matches": report.get("llm_enabled") == mode["llm_enabled"] and usage.get("loop") == mode["loop"] and usage.get("features_enabled") == mode["features_enabled"],
        "transport_matches": usage.get("api_format") == common["api_format"] and usage.get("proxy_enabled") is True and usage.get("thinking_mode") == common["thinking_mode"] and usage.get("model_requested") == common["model_requested"],
        "offline_zero_calls": mode["llm_enabled"] or actual_calls == 0,
        "no_features_execution_when_disabled": mode["features_enabled"] or activity["feature_executed_trials"] == 0,
        "origin_instrumented": activity["origin_instrumentation_complete"],
        "submission_valid": output["valid"], "no_credential_in_generated_text": not code_leak,
    }
    treatment = not mode["llm_enabled"] or (usage.get("successful_calls", 0) > 0 and activity["llm_trials_trained"] > 0)
    safe_usage = {key: value for key, value in usage.items() if key in {
        "configured", "enabled", "available", "api_format", "loop", "features_enabled", "proxy_enabled", "session_id",
        "thinking_mode", "model_requested", "response_models_observed",
        "calls", "calls_attempted", "http_successful_calls", "successful_calls", "calls_by_purpose",
        "proposals_accepted", "feature_codes_accepted", "repairs_accepted", "feature_codes_rejected",
        "features_disabled_rejections", "prompt_tokens_observed", "completion_tokens_observed",
        "input_category_tokens_observed", "cache_read_input_tokens_observed", "cache_creation_input_tokens_observed",
        "wall_seconds", "json_parsed_calls", "schema_errors", "truncated_responses", "calls_without_complete_usage",
        "output_budget_charged", "max_calls", "max_output_tokens", "consecutive_failures", "provider_rejected_configuration",
    }}
    prediction = run_directory / "final_test_predictions.npz"
    prediction_source = "full_or_partial_refit"
    if not prediction.exists():
        prediction = run_directory / "selected_predictions.npz"
        prediction_source = "validation_models"
    if not prediction.is_file():
        raise ValueError("No committed selected prediction artifact")
    evidence_paths = [directory / "frankenml_runtime.json", directory / "frankenml_report.json", directory / "submission.csv", prediction]
    evidence_paths += [run_directory / filename for filename in
                       ("report.json", "config.json", "trials.json", "refits.json", "events.jsonl", "llm_events.jsonl", "split.npz", "selection.json")
                       if (run_directory / filename).exists()]
    return {
        **launch, "status": "completed" if all(gates.values()) else "failed_gates",
        "finished_utc": utc_now(), "code_sha256": before, "code_sha256_after": after,
        "runtime": runtime, "metric": report["metric"], "internal_score": (report.get("selection") or {}).get("score"),
        "single_model_score": (report.get("selection") or {}).get("single_best_score"),
        "split": report["split"], "split_hash": report["split_hash"],
        "run_directory": relative(run_directory), "prediction_artifact": relative(prediction),
        "prediction_source": prediction_source, "submission_validation": output,
        "first_submission_seconds": report.get("first_submission_seconds"),
        "llm_usage": safe_usage, "activity": activity, "gates": gates,
        "completion_passed": all(gates.values()), "llm_treatment_verified": treatment,
        "feature_code_treatment_observed": activity["feature_trained_trials"] > 0,
        "selection_eligible": all(gates.values()) and treatment,
        "evidence_sha256": {relative(path): digest(path) for path in evidence_paths},
    }


def run(args):
    if not args.variant or not args.tag:
        raise ValueError("A run requires --variant and --tag")
    name(args.tag)
    if args.variant == "offline" and args.key_file:
        raise ValueError("An offline control does not accept a key file")
    key = credential(args.key_file) if args.variant != "offline" else None
    common = settings(args)
    if args.pilot:
        protocol = {"reference": reference_metadata(args.reference_project), "source_sha256": source_hash()}
    else:
        protocol = frozen_protocol(args)
    spec_by_kind = protocol["reference"]["tasks"]
    chosen = TASKS if args.task == "both" else (args.task,)
    output = summary_path(args.tag)
    payload = {
        "schema_version": 1, "tag": args.tag, "variant": args.variant, "series": args.series,
        "pilot": args.pilot, "common_settings": common, "variant_settings": variant_settings(args.variant),
        "source_sha256": protocol["source_sha256"], "harness_sha256": digest(Path(__file__)),
        "evaluation_scope": SCOPE, "independent_test": False, "outer_arrays_loaded": False,
        "created_utc": utc_now(), "runs": [],
    }
    if output.exists():
        previous = read_json(output)
        for field in ("tag", "variant", "series", "pilot", "common_settings", "variant_settings", "source_sha256", "harness_sha256"):
            if previous.get(field) != payload[field]:
                raise ValueError("Existing tag belongs to different settings or source; use a new tag")
        payload = previous
    with runner_lock(args.tag):
        for kind in chosen:
            if any(row["task"] == kind for row in payload["runs"]):
                raise FileExistsError("A task already exists under this tag; use a new tag rather than overwriting")
            destination = ROOT / "benchmarks" / "work" / kind / args.tag
            destination.mkdir(parents=True, exist_ok=False)
            spec = spec_by_kind[kind]
            for filename in INPUT_FILES:
                shutil.copyfile(Path(spec["template_directory"]) / filename, destination / filename)
            copied = input_hashes(destination)
            if copied != spec["input_sha256"]:
                raise RuntimeError("Copied inputs differ from the reference template")
            before = source_hash()
            if before != protocol["source_sha256"]:
                raise RuntimeError("Source changed between tasks; start a new experimental series")
            row = {"task": kind, "tag": args.tag, "variant": args.variant,
                   "status": "running", "started_utc": utc_now(),
                   "task_directory": relative(destination), "code_sha256": before,
                   "input_sha256": copied}
            payload["runs"].append(row)
            atomic_json(output, payload)

            def checkpoint(progress):
                row["checkpoint"] = progress
                atomic_json(output, payload)

            try:
                launch = execute(destination, common, args.variant, key,
                                 ROOT / "benchmarks" / f"{args.tag}_{kind}.log", checkpoint)
                row.update(gather(destination, spec, common, args.variant, launch, before, copied, key))
            except Exception as exc:
                message = str(exc)
                if key:
                    message = message.replace(key, "[REDACTED]")
                row.update(status="harness_error", error_type=type(exc).__name__, error=message[:2000],
                           code_sha256_after=source_hash(), completion_passed=False,
                           selection_eligible=False, finished_utc=utc_now())
                atomic_json(output, payload)
                raise RuntimeError(f"Experiment failed; inspect {relative(output)}") from None
            atomic_json(output, payload)
            print(json.dumps({k: row.get(k) for k in
                              ("task", "tag", "variant", "status", "internal_score", "harness_wall_seconds", "llm_treatment_verified", "feature_code_treatment_observed")}, ensure_ascii=False), flush=True)
            if not row["completion_passed"]:
                return 2
    return 0


def verify_evidence(row):
    for path, expected in row["evidence_sha256"].items():
        if digest(within_root(path)) != expected:
            raise RuntimeError(f"Committed evidence changed: {path}")
    if input_hashes(within_root(row["task_directory"])) != row["input_sha256"]:
        raise RuntimeError("A task input changed after its run")


def comparison_inputs(args):
    protocol = frozen_protocol(args)
    tags = [name(tag) for tag in args.compare_summaries]
    if len(tags) != len(set(tags)) or len(tags) != 3:
        raise ValueError("The primary comparison requires exactly three distinct tags")
    payloads = [read_json(summary_path(tag)) for tag in tags]
    if {p["variant"] for p in payloads} != set(MAIN_VARIANTS):
        raise ValueError("Primary comparison needs exactly offline, legacy and adaptive")
    rows = []
    for payload in payloads:
        if payload.get("pilot") or payload.get("series") != args.series:
            raise ValueError("Pilots and different series cannot enter the formal comparison")
        if payload.get("source_sha256") != protocol["source_sha256"] or payload.get("harness_sha256") != protocol["harness_sha256"]:
            raise RuntimeError("Compared summaries have different frozen source or harness")
        if payload["common_settings"] != protocol["common_settings"] or {r["task"] for r in payload["runs"]} != set(TASKS) or len(payload["runs"]) != 2:
            raise ValueError("Each tag must finish both tasks with the common protocol settings")
        for row in payload["runs"]:
            if row.get("status") == "running" or not row.get("evidence_sha256"):
                raise RuntimeError("All six runs must finish before committing their comparison")
            verify_evidence(row)
            if row["code_sha256"] != protocol["source_sha256"] or row["code_sha256_after"] != protocol["source_sha256"]:
                raise RuntimeError("An experiment changed source while running")
            rows.append(row)
    return protocol, tags, rows


def choose(rows, score_key):
    baseline = {r["task"]: r for r in rows if r["variant"] == "offline"}
    if any(kind not in baseline or not baseline[kind]["selection_eligible"] for kind in TASKS):
        raise RuntimeError("Both fresh offline controls must pass their gates")
    base_r = float(baseline["regression"][score_key])
    base_f = float(baseline["classification"][score_key])
    if not (math.isfinite(base_r) and base_r > 0 and math.isfinite(base_f) and 0 <= base_f < 1):
        raise ValueError("The normalized local proxy has a degenerate offline denominator")
    candidates = []
    for variant in MAIN_VARIANTS:
        selected = {r["task"]: r for r in rows if r["variant"] == variant}
        scores = {kind: selected[kind].get(score_key) for kind in TASKS}
        valid_scores = (all(isinstance(v, (int, float)) and math.isfinite(v) for v in scores.values())
                        and scores["regression"] >= 0 and 0 <= scores["classification"] <= 1)
        eligible = all(r["selection_eligible"] for r in selected.values()) and valid_scores
        gains = {"regression": (base_r - scores["regression"]) / base_r,
                 "classification": (scores["classification"] - base_f) / (1 - base_f)} if valid_scores else None
        candidates.append({"tag": selected["regression"]["tag"], "variant": variant,
                           "scores": scores, "signed_gains": gains,
                           "local_proxy": sum(gains.values()) / 2 if gains else None,
                           "selection_eligible": eligible,
                           "total_wall_seconds": sum(r.get("runtime", {}).get("wall_seconds", 0) for r in selected.values()),
                           "observed_output_tokens": sum(r.get("llm_usage", {}).get("completion_tokens_observed", 0) for r in selected.values())})
    eligible = [c for c in candidates if c["selection_eligible"]]
    best = max(c["local_proxy"] for c in eligible)
    tied = [c for c in eligible if c["local_proxy"] >= best - TIE_TOLERANCE]
    winner = min(tied, key=lambda c: (c["total_wall_seconds"], c["observed_output_tokens"], c["variant"]))
    return {"selected_tag": winner["tag"], "selected_variant": winner["variant"],
            "selected_local_proxy": winner["local_proxy"], "candidates": candidates,
            "official_score": False, "independent_test": False}


def compare(args):
    protocol, tags, rows = comparison_inputs(args)
    comparison = {"schema_version": 1, "created_utc": utc_now(), "series": args.series,
                  "source_sha256": protocol["source_sha256"], "tags": tags,
                  "evaluation_scope": "internal_validation_on_reused_development_data",
                  "selection_stage": "pre_outer_internal_selection",
                  "independent_test": False, "outer_arrays_loaded": False,
                  "summary_sha256": {tag: digest(summary_path(tag)) for tag in tags},
                  "selection_rule": protocol["selection_rule"], **choose(rows, "internal_score")}
    controls = {}
    for kind in TASKS:
        values = [{"tag": row["tag"], "control": row["activity"]["first_builtin_lightgbm"]} for row in rows if row["task"] == kind]
        recipes = {v["control"]["recipe_sha256"] for v in values if v["control"]}
        controls[kind] = {"same_recipe": len(recipes) == 1 and all(v["control"] for v in values), "runs": values}
    comparison["first_common_lightgbm_controls"] = controls
    comparison["runs"] = [{key: row.get(key) for key in
                            ("task", "tag", "variant", "internal_score", "single_model_score", "gates", "llm_treatment_verified", "feature_code_treatment_observed", "llm_usage", "activity", "runtime", "prediction_artifact", "evidence_sha256")}
                           for row in rows]
    atomic_json(comparison_path(args.series), comparison, exclusive=True)
    print(json.dumps({"comparison": relative(comparison_path(args.series)),
                      "selected_tag": comparison["selected_tag"], "selected_variant": comparison["selected_variant"],
                      "local_proxy": comparison["selected_local_proxy"], "official_score": False}, ensure_ascii=False))


def score_outer(args):
    protocol, tags, rows = comparison_inputs(args)
    frozen = read_json(comparison_path(args.series))
    if set(frozen["tags"]) != set(tags) or frozen["source_sha256"] != protocol["source_sha256"]:
        raise ValueError("Outer scoring must use the exact previously committed internal comparison")
    for tag, expected in frozen["summary_sha256"].items():
        if digest(summary_path(tag)) != expected:
            raise RuntimeError("A summary changed after the internal selection was committed")
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from frankenml.metrics import metric_summary, score_predictions, validate_predictions

    scored = []
    for row in rows:
        spec = protocol["reference"]["tasks"][row["task"]]
        if digest(spec["outer_array_path"]) != spec["outer_array_sha256"]:
            raise RuntimeError("Reference outer arrays changed from their committed bytes")
        # This is the only operation that loads the comparison labels.
        with np.load(spec["outer_array_path"], allow_pickle=False) as saved:
            y = saved["y"]
        with np.load(within_root(row["prediction_artifact"]), allow_pickle=False) as saved:
            pred = validate_predictions(saved["test_pred"], len(y), row["task"], len(spec["classes"]))
        with (within_root(row["task_directory"]) / "submission.csv").open(newline="", encoding="utf-8-sig") as stream:
            csv_values = [item[spec["target"]] for item in csv.DictReader(stream)]
        if row["task"] == "classification":
            labels = pred.argmax(axis=1) if pred.ndim == 2 else pred.astype(int)
            if csv_values != [str(spec["classes"][int(i)]) for i in labels]:
                raise RuntimeError("Prediction artifact does not reproduce the submitted labels")
        elif not np.allclose(np.asarray(csv_values, dtype=float), pred, atol=1e-10, rtol=1e-10):
            raise RuntimeError("Prediction artifact does not reproduce the submitted regression values")
        score = float(score_predictions(y, pred, spec["metric"], len(spec["classes"]) or None))
        scored.append({**row, "development_score": score, "development_rows": len(y),
                       "diagnostics": metric_summary(y, pred, row["task"], spec["metric"], spec["classes"]),
                       "prediction_matches_submission": True})
    result = {"schema_version": 1, "created_utc": utc_now(), "series": args.series,
              "source_sha256": protocol["source_sha256"], "tags": tags,
              "evaluation_scope": SCOPE, "selection_stage": "post_outer_development_selection",
              "independent_test": False, "independent_quality_estimate": None,
              "outer_arrays_loaded": True, "previous_outer_was_used_for_release_selection": True,
              "pre_outer_selected_tag": frozen["selected_tag"], "pre_outer_selected_variant": frozen["selected_variant"],
              "pre_outer_comparison_sha256": digest(comparison_path(args.series)),
              "selection_rule": protocol["selection_rule"], **choose(scored, "development_score"),
              "runs": [{key: row.get(key) for key in
                        ("task", "tag", "variant", "metric", "development_score", "development_rows", "internal_score", "prediction_source", "prediction_matches_submission", "diagnostics", "selection_eligible", "llm_treatment_verified", "feature_code_treatment_observed", "runtime", "llm_usage")}
                       for row in scored]}
    atomic_json(comparison_path(args.series, outer=True), result, exclusive=True)
    print(json.dumps({"comparison": relative(comparison_path(args.series, outer=True)),
                      "pre_outer_selected_tag": result["pre_outer_selected_tag"],
                      "selected_tag": result["selected_tag"], "local_proxy": result["selected_local_proxy"],
                      "selection_stage": result["selection_stage"], "official_score": False,
                      "independent_test": False}, ensure_ascii=False))


def status(args):
    tags = args.compare_summaries or ([args.tag] if args.tag else [])
    if not tags:
        raise ValueError("Status requires --tag or --compare-summaries")
    results = []
    for tag in tags:
        payload = read_json(summary_path(tag))
        for row in payload["runs"]:
            brief = {key: row.get(key) for key in ("task", "tag", "variant", "status", "internal_score", "harness_wall_seconds", "llm_treatment_verified", "feature_code_treatment_observed")}
            if row["status"] == "running":
                brief["checkpoint"] = live_checkpoint(within_root(row["task_directory"]))
            else:
                brief["calls_attempted"] = (row.get("llm_usage") or {}).get("calls_attempted")
                brief["failed_gates"] = [key for key, value in (row.get("gates") or {}).items() if not value]
            results.append(brief)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def fixture_checks():
    """Exercise harness gates with fabricated tiny artifacts, never real tasks/API."""
    global ROOT
    from contextlib import redirect_stdout
    import io
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np

    real_root, original_sys_path = ROOT, list(sys.path)
    sys.path.insert(0, str(real_root))
    # Load only metric functions; no planner, worker, data loading or fitting.
    import frankenml.metrics  # noqa: F401
    document = (real_root / "docs" / "llm_protocol.md").read_bytes()
    tests = []

    def passed(label, condition):
        if not condition:
            raise AssertionError(label)
        tests.append({"name": label, "status": "passed"})

    def rejected(label, operation, exception=Exception):
        try:
            operation()
        except exception:
            tests.append({"name": label, "status": "passed"})
        else:
            raise AssertionError(label)

    def table(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)

    started = time.monotonic()
    failure = None
    try:
        with tempfile.TemporaryDirectory(prefix="frankenml_harness_fixtures_") as temporary:
            ROOT = Path(temporary) / "experiment"
            reference = Path(temporary) / "reference"
            (ROOT / "frankenml").mkdir(parents=True)
            (ROOT / "docs").mkdir()
            (ROOT / "solution.py").write_text("# Synthetic source-hash fixture; never executed.\n")
            (ROOT / "frankenml" / "__init__.py").write_text("")
            (ROOT / "requirements.txt").write_text("# Synthetic dependency snapshot\n")
            (ROOT / "docs" / "llm_protocol.md").write_bytes(document)
            arguments = SimpleNamespace(series="fixture", seconds=900, max_trials=18,
                                        max_calls=12, max_output_tokens=18000, pilot=False,
                                        reference_project=reference, compare_summaries=[])
            manifests, labels = {}, {"regression": np.array([1., 2., 3., 4.]),
                                     "classification": np.array([0, 0, 1, 1])}
            ids = ["0010", "0001", "0100", "0000"]
            for kind in TASKS:
                template = reference / "benchmarks" / "work" / kind / "template"
                classes = ["A", "B"] if kind == "classification" else []
                metric = "macro_f1" if classes else "rmse"
                table(template / "train.csv", [["id", "x", "outcome"], *[[f"t{i:03}", i, classes[i % 2] if classes else i] for i in range(8)]])
                table(template / "test.csv", [["id", "x"], *[[identifier, i] for i, identifier in enumerate(ids)]])
                table(template / "sample_submission.csv", [["id", "outcome"], *[[identifier, "A" if classes else 0] for identifier in ids]])
                table(template / "data_dictionary.csv", [["column", "role"], ["id", "identifier"], ["x", "feature"], ["outcome", "target"]])
                (template / "task.md").write_text(f"Synthetic {kind}. Primary metric: {metric}.\n")
                split = {"kind": "stratified_group" if classes else "temporal_last_period",
                         "seed": 2026, "n_train": 4, "n_valid": 4, "duplicate_overlap": 0,
                         "split_hash": "synthetic_structural_hash", "missing_train_classes": [],
                         "missing_validation_classes": []}
                atomic_json(reference / "benchmarks" / "work" / kind / "eval_portfolio" / "frankenml_report.json",
                            {"target": "outcome", "split_hash": "synthetic_inner_hash", "split": split})
                sealed = reference / "benchmarks" / "sealed"
                sealed.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(sealed / f"{kind}_outer.npz", y=labels[kind])
                manifests[kind] = {"development_rows": 8, "outer_rows": 4, "metric": metric,
                                   "classes": classes, "outer_split": {"split_hash": "synthetic_outer_hash"}}
            atomic_json(reference / "benchmarks" / "manifest.json", {"source_sha256": "synthetic_previous_source", "tasks": manifests})
            with redirect_stdout(io.StringIO()):
                freeze_source(arguments)
            protocol = frozen_protocol(arguments)
            passed("source_snapshot_is_explicit_and_matches_frozen_code",
                   protocol["source_snapshot"] == "benchmarks/frozen_fixture_source"
                   and source_hash(check_source_snapshot(protocol)) == protocol["source_sha256"])
            common = settings(arguments)
            all_rows = []
            specs = protocol["reference"]["tasks"]
            pred_by_variant = {
                "offline": {"regression": np.zeros(4), "classification": np.array([0, 0, 0, 1])},
                "legacy": {"regression": labels["regression"] + 1, "classification": labels["classification"].copy()},
                "adaptive": {"regression": np.full(4, 10.), "classification": np.array([0, 1, 0, 1])},
            }
            internal = {"offline": {"regression": 20., "classification": .5},
                        "legacy": {"regression": 16., "classification": .45},
                        "adaptive": {"regression": 15., "classification": .75}}
            for variant in MAIN_VARIANTS:
                mode = variant_settings(variant)
                tag = f"fixture_{variant}"
                payload = {"tag": tag, "variant": variant, "series": arguments.series, "pilot": False,
                           "common_settings": common, "source_sha256": protocol["source_sha256"],
                           "harness_sha256": protocol["harness_sha256"], "runs": []}
                for kind in TASKS:
                    destination = ROOT / "benchmarks" / "work" / kind / tag
                    shutil.copytree(specs[kind]["template_directory"], destination)
                    run_directory = destination / "frankenml_runs" / "synthetic"
                    run_directory.mkdir(parents=True)
                    pred = pred_by_variant[variant][kind]
                    csv_values = [specs[kind]["classes"][int(p)] for p in pred] if kind == "classification" else pred
                    table(destination / "submission.csv", [["id", "outcome"], *zip(ids, csv_values)])
                    np.savez_compressed(run_directory / "selected_predictions.npz", test_pred=pred)
                    calls = int(mode["llm_enabled"])
                    usage = {"loop": mode["loop"], "features_enabled": mode["features_enabled"],
                             "api_format": common["api_format"], "proxy_enabled": True,
                             "thinking_mode": "disabled", "model_requested": MODEL,
                             "calls_attempted": calls, "successful_calls": calls,
                             "http_successful_calls": calls, "output_budget_charged": calls * 10,
                             "completion_tokens_observed": calls * 10,
                             "max_calls": 12, "max_output_tokens": 18000}
                    config = {"seconds": 900, "max_trials": 18, "seed": 2026, "threads": 8,
                              "memory_mb": 6500, "policy": "portfolio", "refit": True,
                              "ensemble": True, "llm": mode["llm_enabled"]}
                    trials = [{"trial_id": "t0", "candidate": {"family": "lightgbm", "params": {}},
                               "origin": "builtin", "status": "ok", "score": internal["offline"][kind],
                               "feature_executed": False, "training_started": True, "elapsed_seconds": 1.}]
                    if calls:
                        trials.append({"trial_id": "t1", "candidate": {"family": "catboost", "params": {}},
                                       "origin": "llm", "status": "ok", "score": internal[variant][kind],
                                       "feature_requested": variant == "adaptive", "feature_executed": variant == "adaptive",
                                       "training_started": True, "elapsed_seconds": 1.})
                    report = {"run_directory": str(run_directory), "task_type": kind, "target": "outcome",
                              "metric": specs[kind]["metric"], "llm_enabled": mode["llm_enabled"],
                              "llm_usage": usage, "trials_attempted": len(trials),
                              "split": specs[kind]["expected_inner_split"], "split_hash": "synthetic_inner_hash",
                              "selection": {"score": internal[variant][kind], "single_best_score": internal[variant][kind],
                                            "members": [{"trial_id": "t0", "weight": 1.}]}}
                    runtime = {"status": "completed", "returncode": 0, "wall_seconds": 10. + MAIN_VARIANTS.index(variant),
                               "threads": 8, "affinity_cpus": list(range(8)), "memory_limit_mb": 6500,
                               "memory_monitor_available": True, "peak_process_tree_rss_mb": 128.}
                    atomic_json(run_directory / "config.json", config)
                    atomic_json(run_directory / "trials.json", trials)
                    atomic_json(run_directory / "refits.json", [])
                    atomic_json(run_directory / "report.json", report)
                    atomic_json(destination / "frankenml_report.json", report)
                    atomic_json(destination / "frankenml_runtime.json", runtime)
                    (run_directory / "events.jsonl").write_text("")
                    (run_directory / "llm_events.jsonl").write_text(
                        json.dumps({"event": "request"}) + "\n" + json.dumps({"event": "response", "status": "ok"}) + "\n" if calls else "")
                    launch = {"returncode": 0, "harness_timeout": False, "harness_wall_seconds": 12.}
                    row = {"task": kind, "tag": tag, "variant": variant, "task_directory": relative(destination),
                           "input_sha256": specs[kind]["input_sha256"],
                           **gather(destination, specs[kind], common, variant, launch, source_hash(), specs[kind]["input_sha256"], None)}
                    payload["runs"].append(row)
                    all_rows.append(row)
                atomic_json(summary_path(tag), payload)
                arguments.compare_summaries.append(tag)
            passed("all_six_synthetic_runs_pass_resource_source_split_csv_and_treatment_gates", all(r["selection_eligible"] for r in all_rows))
            passed("feature_execution_is_separate_from_llm_execution", all(r["feature_code_treatment_observed"] == (r["variant"] == "adaptive") for r in all_rows))
            decision = choose(all_rows, "internal_score")
            passed("signed_negative_task_gain_is_not_clipped", next(c for c in decision["candidates"] if c["variant"] == "legacy")["signed_gains"]["classification"] < 0)
            passed("inner_proxy_selects_adaptive_fixture", decision["selected_variant"] == "adaptive")
            rejected("credential_is_required_before_a_live_run", lambda: credential(None), ValueError)
            source_path = ROOT / "solution.py"
            source_bytes = source_path.read_bytes()
            source_path.write_bytes(source_bytes + b"# changed\n")
            rejected("changed_source_is_rejected_before_formal_run", lambda: frozen_protocol(arguments), RuntimeError)
            source_path.write_bytes(source_bytes)
            tested = all_rows[0]
            directory = within_root(tested["task_directory"])
            config_path = within_root(tested["run_directory"]) / "config.json"
            config_bytes = config_path.read_bytes()
            config = read_json(config_path)
            config["seed"] = 99
            atomic_json(config_path, config)
            bad = gather(directory, specs[tested["task"]], common, tested["variant"], launch,
                         source_hash(), tested["input_sha256"], None)
            passed("unexpected_seed_fails_actual_config_gate", not bad["gates"]["common_config_matches"] and not bad["selection_eligible"])
            config_path.write_bytes(config_bytes)
            runtime_path = directory / "frankenml_runtime.json"
            runtime_bytes = runtime_path.read_bytes()
            runtime = read_json(runtime_path)
            runtime.update(wall_seconds=901, peak_process_tree_rss_mb=6501)
            atomic_json(runtime_path, runtime)
            bad = gather(directory, specs[tested["task"]], common, tested["variant"], launch,
                         source_hash(), tested["input_sha256"], None)
            passed("wall_and_memory_overruns_fail_even_with_returncode_zero", not bad["gates"]["wall_budget"] and not bad["gates"]["memory_limit"])
            runtime_path.write_bytes(runtime_bytes)
            live = next(r for r in all_rows if r["variant"] == "legacy")
            live_directory = within_root(live["task_directory"])
            report_path = live_directory / "frankenml_report.json"
            report_bytes = report_path.read_bytes()
            bad_report = read_json(report_path)
            bad_report["llm_usage"].update(calls_attempted=13, output_budget_charged=18001)
            atomic_json(report_path, bad_report)
            bad = gather(live_directory, specs[live["task"]], common, "legacy", launch,
                         source_hash(), live["input_sha256"], None)
            passed("HTTP_attempt_and_output_token_overruns_fail", not bad["gates"]["call_budget"] and not bad["gates"]["output_token_budget"])
            report_path.write_bytes(report_bytes)
            bad_report = read_json(report_path)
            bad_report["llm_usage"]["successful_calls"] = 0
            atomic_json(report_path, bad_report)
            bad = gather(live_directory, specs[live["task"]], common, "legacy", launch,
                         source_hash(), live["input_sha256"], None)
            passed("a_silent_LLM_fallback_is_not_a_verified_treatment", not bad["llm_treatment_verified"] and not bad["selection_eligible"])
            report_path.write_bytes(report_bytes)
            bad_report = read_json(report_path)
            bad_report["split_hash"] = "different_split"
            atomic_json(report_path, bad_report)
            bad = gather(live_directory, specs[live["task"]], common, "legacy", launch,
                         source_hash(), live["input_sha256"], None)
            passed("changed_inner_split_fails_comparability", not bad["gates"]["inner_split_fixed"])
            report_path.write_bytes(report_bytes)
            trial_path = within_root(tested["run_directory"]) / "trials.json"
            trial_bytes = trial_path.read_bytes()
            bad_trials = read_json(trial_path)
            bad_trials[0]["feature_executed"] = True
            atomic_json(trial_path, bad_trials)
            bad = gather(directory, specs[tested["task"]], common, "offline", launch,
                         source_hash(), tested["input_sha256"], None)
            passed("disabled_feature_execution_is_enforced", not bad["gates"]["no_features_execution_when_disabled"])
            trial_path.write_bytes(trial_bytes)
            submission = directory / "submission.csv"
            original_submission = submission.read_bytes()
            table(submission, [["id", "outcome"], *zip(ids[::-1], np.zeros(4))])
            rejected("lexical_identifier_order_mismatch_is_rejected", lambda: check_submission(directory, specs[tested["task"]]), ValueError)
            submission.write_bytes(original_submission)
            with patch("numpy.load", side_effect=AssertionError("Inner comparison must not load prediction/outer arrays")), redirect_stdout(io.StringIO()):
                compare(arguments)
            inner = read_json(comparison_path(arguments.series))
            passed("inner_comparison_never_loads_outer_arrays_and_never_claims_independence",
                   inner["outer_arrays_loaded"] is False and inner["independent_test"] is False and inner["selection_stage"] == "pre_outer_internal_selection")
            prediction_path = within_root(tested["prediction_artifact"])
            prediction_bytes = prediction_path.read_bytes()
            prediction_path.write_bytes(prediction_bytes + b"changed")
            with patch("numpy.load", side_effect=AssertionError("Tamper gate must run before label loading")):
                rejected("changed_prediction_is_rejected_before_outer_loading", lambda: score_outer(arguments), RuntimeError)
            prediction_path.write_bytes(prediction_bytes)
            with redirect_stdout(io.StringIO()):
                score_outer(arguments)
            outer = read_json(comparison_path(arguments.series, outer=True))
            passed("post_outer_selection_preserves_original_inner_choice_and_selects_observed_winner",
                   outer["pre_outer_selected_variant"] == "adaptive" and outer["selected_variant"] == "legacy")
            passed("post_outer_output_is_explicitly_development_and_not_independent",
                   outer["selection_stage"] == "post_outer_development_selection" and outer["evaluation_scope"] == SCOPE
                   and outer["independent_test"] is False and outer["independent_quality_estimate"] is None
                   and outer["official_score"] is False and all(r["prediction_matches_submission"] for r in outer["runs"]))
            rejected("committed_comparison_cannot_be_overwritten", lambda: atomic_json(comparison_path(arguments.series), {}, exclusive=True), FileExistsError)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        ROOT = real_root
        sys.path[:] = original_sys_path
    result = {"schema_version": 1, "created_utc": utc_now(),
              "status": "failed" if failure else "passed", "tests_passed": len(tests),
              "wall_seconds": round(time.monotonic() - started, 3),
              "training_runs": 0, "api_calls": 0, "real_outer_arrays_loaded": False,
              "fixtures": "Synthetic four-row arrays in an automatically removed temporary directory",
              "harness_sha256": digest(Path(__file__)), "tests": tests, "error": failure}
    output = real_root / "validation" / "protocol_fixture_tests.json"
    atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failure:
        raise RuntimeError("Synthetic harness checks failed; see validation/protocol_fixture_tests.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-source", action="store_true", help="Commit code, inputs and selection rule before formal runs")
    mode.add_argument("--score-outer", action="store_true", help="Explicitly score reused development labels after an internal comparison")
    mode.add_argument("--status", action="store_true", help="Read progress only; never starts a run or contacts a provider")
    mode.add_argument("--self-test", action="store_true", help="Check comparison and resource/CSV gates on tiny synthetic fixtures; no API or training")
    parser.add_argument("--compare-summaries", nargs="+", metavar="TAG", help="Commit the primary internal comparison of exactly three finished tags")
    parser.add_argument("--series", default=DEFAULT_SERIES)
    parser.add_argument("--source-snapshot", help="Freeze only: relative immutable source directory below benchmarks")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--tag")
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--max-trials", type=int, default=18)
    parser.add_argument("--max-calls", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=18000)
    parser.add_argument("--key-file", help="Credential input for a live run only; never recorded in metadata")
    parser.add_argument("--pilot", action="store_true", help="Exploratory tag with its own budget; excluded from the formal comparison")
    parser.add_argument("--reference-project", type=Path, default=REFERENCE_ROOT)
    args = parser.parse_args()
    name(args.series)
    if args.source_snapshot and not args.freeze_source:
        raise ValueError("--source-snapshot is accepted only for --freeze-source")
    if not (30 <= args.seconds <= 10620 and 1 <= args.max_trials <= 100 and 0 <= args.max_calls <= 12 and 0 <= args.max_output_tokens <= 18000):
        raise ValueError("Invalid bounds: seconds 30..10620, trials 1..100, HTTP attempts 0..12, output tokens 0..18000")
    read_only_mode = args.freeze_source or args.score_outer or args.status or args.compare_summaries or args.self_test
    if read_only_mode and args.key_file:
        raise ValueError("A credential is accepted only for an explicit live run")
    if args.score_outer and not args.compare_summaries:
        raise ValueError("--score-outer requires --compare-summaries with the committed tags")
    if args.self_test:
        fixture_checks()
    elif args.status:
        status(args)
    elif args.freeze_source:
        freeze_source(args)
    elif args.score_outer:
        score_outer(args)
    elif args.compare_summaries:
        compare(args)
    else:
        return run(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as error:
        print(f"llm_benchmark: {error}", file=sys.stderr)
        raise SystemExit(2)
