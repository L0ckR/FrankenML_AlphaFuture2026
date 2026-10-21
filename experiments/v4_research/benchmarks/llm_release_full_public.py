"""Run the explicit, separately hashed v3 solution on complete public inputs.

The v2 research root and primary harness remain unchanged. Behavioral budgets
and selected mode come from v3 defaults, not FRANKEN overrides. The recorded Go
transport/thinking/proxy and 6500 MiB resource overrides are research infrastructure.
No official-test labels or outer arrays are opened. Live execution requires an
explicit --key-file; --status/--inspect never read that file.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import build_llm_release as release
import llm_benchmark as harness
import llm_full_public as full_helpers

ROOT = Path(__file__).resolve().parents[1]
FULL_SCOPE = "official_unlabelled_test_prediction_run"
WORK_PREFIX = "benchmarks/release_full_public_work"
SAFE_USAGE = {
    "configured", "enabled", "available", "api_format", "loop", "features_enabled",
    "proxy_enabled", "session_id", "thinking_mode", "thinking_override_applied",
    "model_requested", "requested_model", "response_models_observed",
    "calls", "calls_attempted", "http_successful_calls", "successful_calls", "calls_by_purpose",
    "proposals_accepted", "feature_codes_accepted", "repairs_accepted", "feature_codes_rejected",
    "features_disabled_rejections", "prompt_tokens_observed", "completion_tokens_observed",
    "input_category_tokens_observed", "cache_read_input_tokens_observed",
    "cache_creation_input_tokens_observed", "wall_seconds", "json_parsed_calls",
    "schema_errors", "truncated_responses", "calls_without_complete_usage",
    "output_budget_charged", "max_calls", "max_output_tokens", "consecutive_failures",
    "provider_rejected_configuration",
}
FULL_GATES = {
    "completed", "source_unchanged", "benchmark_source_unchanged", "actual_release_code_path",
    "inputs_unchanged", "inner_split_fixed", "duplicate_overlap_zero", "all_classes_represented",
    "metric_fixed", "common_config_matches", "baked_behavior_defaults_used",
    "wall_budget", "cpu_limit", "memory_limit", "trial_budget", "call_budget",
    "output_token_budget", "configured_llm_limits", "mode_matches", "transport_matches",
    "actual_request_count_matches", "offline_zero_calls", "origin_instrumented",
    "no_features_execution_when_disabled", "submission_valid", "prediction_matches_submission",
    "full_training_row_count", "full_test_row_count", "all_selected_members_refitted",
    "full_refit_branch_confirmed", "worker_release_code_path", "final_selection_guard_observed",
    "selected_provenance_unchanged", "no_credential_in_generated_text",
}


def output_path(tag):
    return ROOT / "benchmarks" / (harness.name(tag) + "_release_full_public_results.json")


def common_settings(build, args):
    defaults = build["defaults"]
    config = defaults["config"]
    planner = defaults["planner"]
    requested = (args.seconds, args.max_trials, args.max_calls, args.max_output_tokens)
    expected = (config["seconds"], config["max_trials"], planner["max_calls"], planner["max_output_tokens"])
    release.require(requested == expected,
                    "Full-release CLI budgets assert baked defaults; they cannot override the tested release behavior")
    return {
        "seconds": config["seconds"], "max_trials": config["max_trials"],
        "max_calls": planner["max_calls"], "max_output_tokens": planner["max_output_tokens"],
        "seed": config["seed"], "threads": config["threads"], "memory_limit_mb": 6500,
        "policy": config["policy"], "refit": config["refit"], "ensemble": config["ensemble"],
        "temporal_history": True, **build["research_provider"],
    }


def provenance(build_path):
    build = release.verify_build(build_path)
    protocol = harness.read_json(harness.protocol_path(build["series"]))
    versions = {}
    for name, expected in protocol["package_versions"].items():
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
        release.require(versions[name] == expected, "Package version differs from frozen primary environment: " + name)
    used_versions = {}
    for name, expected in build["requirements"]["used_runtime_package_versions"].items():
        try:
            used_versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            used_versions[name] = None
        release.require(used_versions[name] == expected, "An actually used runtime package differs from the official version: " + name)
    release.require(sys.version.split()[0] == protocol["python"], "Python version differs from frozen primary environment")
    return {
        "release_id": build["release_id"], "series": build["series"],
        "build_path": release.relative(build_path), "build_sha256": release.digest(release.local(build_path)),
        "benchmark_source_sha256": build["benchmark_source_sha256"],
        "release_source_sha256": build["release_source_sha256"],
        "release_source": build["release_source"], "actual_code_path": build["actual_code_path"],
        "selected_tag": build["selected_tag"], "selected_variant": build["selected_variant"],
        "pre_outer_selected_tag": build["primary"]["pre_outer_selected_tag"],
        "selection_stage": "post_outer_development_selection",
        "independent_test": False, "independent_quality_estimate": None,
        "historical_v2_metrics_reassigned_to_release": False,
        "comparison_harness_sha256": build["primary"]["comparison_harness_sha256"],
        "release_full_harness_path": release.relative(Path(__file__)),
        "release_full_harness_sha256": release.digest(Path(__file__)),
        "safe_helper_sha256": {
            "benchmarks/build_llm_release.py": release.digest(Path(release.__file__)),
            "benchmarks/llm_full_public.py": release.digest(Path(full_helpers.__file__)),
        },
        "behavior_settings_source": "baked_release_defaults",
        "research_infrastructure_overrides": build["research_infrastructure_overrides"],
        "execution_environment_constants": {"PYTHONHASHSEED": "2026", "PYTHONDONTWRITEBYTECODE": "1"},
        "python": sys.version.split()[0], "package_versions": versions,
        "official_requirements_sha256": build["requirements"]["official_sha256"],
        "installed_used_package_versions": used_versions,
        "complete_official_environment_installation_claimed": False,
        "organizer_model_quality_measured": False,
    }, build


def child_environment(build, key):
    """Never set selected mode, search/refit flags, calls/tokens, or time/trials."""
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("FRANKEN_", "OPENAI_", "ANTHROPIC_"))
                   and name not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(build["research_infrastructure_overrides"])
    environment.update(OPENAI_MODEL=build["research_provider"]["model_requested"],
                       OPENAI_BASE_URL=build["research_provider"]["base_url"],
                       PYTHONHASHSEED="2026", PYTHONDONTWRITEBYTECODE="1")
    selected = release.mode(build["selected_variant"])
    if selected["llm_enabled"]:
        release.require(bool(key), "A live release run requires an explicitly supplied credential")
        environment["OPENAI_API_KEY"] = key
    else:
        release.require(key is None, "An offline release run does not accept a credential")
    actual = {name: value for name, value in environment.items() if name.startswith("FRANKEN_")}
    release.require(actual == release.INFRA_OVERRIDES, "Unexpected behavioral environment override")
    return environment


def execute_release(directory, build, common, key, log_path, checkpoint):
    """Explicit executable and import root; no mutation of the v2 harness ROOT."""
    source = release.local(build["release_source"])
    code = release.local(build["actual_code_path"])
    release.require(code == source / "solution.py", "The explicit release entrypoint is inconsistent")
    before = release.source_hash(source)
    release.require(before == build["release_source_sha256"], "Release code changed before process launch")
    started = time.monotonic()
    timed_out = False
    command = [sys.executable, "-B", "-u", str(code), str(directory / "task.md")]
    environment = child_environment(build, key)
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=source, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                   bufsize=1, start_new_session=True)

        def capture():
            for line in process.stdout:
                log.write(line.replace(key, "[REDACTED]") if key else line)
                log.flush()

        reader = threading.Thread(target=capture, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                remaining = common["seconds"] + 45 - (time.monotonic() - started)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    process.wait(timeout=min(10., remaining))
                except subprocess.TimeoutExpired:
                    checkpoint(harness.live_checkpoint(directory))
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            reader.join(timeout=3)
    return {
        "returncode": process.returncode, "harness_timeout": timed_out,
        "harness_wall_seconds": round(time.monotonic() - started, 3),
        "actual_code_path": release.relative(code), "actual_code_path_resolved": str(code),
        "process_working_directory": release.relative(source),
        "command_without_environment": [Path(sys.executable).name, "-B", "-u",
                                        release.relative(code), release.relative(directory / "task.md")],
        "behavioral_environment_overrides": {},
        "research_infrastructure_overrides": release.INFRA_OVERRIDES,
        "code_sha256_at_launch": before,
    }


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def completion_gates(report, runtime, config, usage, activity, common, variant, launch,
                     before, after, benchmark_after, build, spec, input_hashes):
    selected = release.mode(variant)
    guard = (report.get("selection") or {}).get("selection_guard") or {}
    actual_calls, actual_tokens = usage.get("calls_attempted"), usage.get("output_budget_charged")
    return {
        "completed": launch["returncode"] == 0 and not launch["harness_timeout"]
          and runtime.get("status") == "completed" and runtime.get("returncode") == 0,
        "source_unchanged": before == after == build["release_source_sha256"],
        "benchmark_source_unchanged": benchmark_after == build["benchmark_source_sha256"],
        "actual_release_code_path": launch.get("actual_code_path") == build["actual_code_path"]
          and launch.get("process_working_directory") == build["release_source"]
          and launch.get("code_sha256_at_launch") == build["release_source_sha256"],
        "inputs_unchanged": input_hashes == spec["input_sha256"],
        "inner_split_fixed": report.get("split_hash") == spec["expected_inner_split_hash"],
        "duplicate_overlap_zero": (report.get("split") or {}).get("duplicate_overlap") == 0,
        "all_classes_represented": not (report.get("split") or {}).get("missing_train_classes")
          and not (report.get("split") or {}).get("missing_validation_classes"),
        "metric_fixed": report.get("metric") == spec["metric"],
        "common_config_matches": all(config.get(name) == value for name, value in {
            "seconds": common["seconds"], "max_trials": common["max_trials"],
            "seed": common["seed"], "threads": common["threads"], "memory_mb": common["memory_limit_mb"],
            "policy": common["policy"], "ensemble": common["ensemble"], "refit": common["refit"],
            "llm": selected["llm_enabled"], "llm_loop": selected["loop"],
            "llm_features": selected["features_enabled"], "llm_api_format": common["api_format"],
        }.items()),
        "baked_behavior_defaults_used": launch.get("behavioral_environment_overrides") == {}
          and launch.get("research_infrastructure_overrides") == release.INFRA_OVERRIDES,
        "wall_budget": _finite(runtime.get("wall_seconds")) and 0 <= runtime["wall_seconds"] <= common["seconds"],
        "cpu_limit": runtime.get("threads") == 8 and 0 < len(set(runtime.get("affinity_cpus") or [])) <= 8,
        "memory_limit": runtime.get("memory_limit_mb") == common["memory_limit_mb"]
          and runtime.get("memory_monitor_available") is True
          and _finite(runtime.get("peak_process_tree_rss_mb"))
          and 0 < runtime["peak_process_tree_rss_mb"] <= common["memory_limit_mb"],
        "trial_budget": isinstance(report.get("trials_attempted"), int)
          and 0 < report["trials_attempted"] <= common["max_trials"],
        "call_budget": isinstance(actual_calls, int) and 0 <= actual_calls <= common["max_calls"],
        "output_token_budget": _finite(actual_tokens) and 0 <= actual_tokens <= common["max_output_tokens"],
        "configured_llm_limits": usage.get("max_calls") == common["max_calls"]
          and usage.get("max_output_tokens") == common["max_output_tokens"],
        "mode_matches": report.get("llm_enabled") == selected["llm_enabled"]
          and usage.get("loop") == selected["loop"] and usage.get("features_enabled") == selected["features_enabled"],
        "transport_matches": usage.get("api_format") == common["api_format"]
          and usage.get("proxy_enabled") is common["use_env_proxy"]
          and usage.get("thinking_mode") == common["thinking_mode"]
          and usage.get("model_requested") == common["model_requested"],
        "offline_zero_calls": selected["llm_enabled"] or actual_calls == 0,
        "no_features_execution_when_disabled": selected["features_enabled"] or activity["feature_executed_trials"] == 0,
        "origin_instrumented": activity["origin_instrumentation_complete"],
        "full_training_row_count": report.get("training_rows") == spec["training_rows"],
        "full_test_row_count": report.get("test_rows") == spec["test_rows"],
        "final_selection_guard_observed": guard.get("kind") == "final_only_builtin_pool_guard"
          and guard.get("chosen_pool") in {"all_origin", "builtin_only", "previous_incumbent"}
          and _finite(guard.get("gain_vs_all_pool")) and guard["gain_vs_all_pool"] >= -1e-10,
    }


def gather_release(directory, spec, common, build, launch, before, initial_inputs, key):
    report = harness.read_json(directory / "frankenml_report.json")
    runtime = harness.read_json(directory / "frankenml_runtime.json")
    run = release.local(report["run_directory"])
    release.require(run.parent == directory / "frankenml_runs", "Run report escaped its isolated release task directory")
    config = harness.read_json(run / "config.json")
    usage = report.get("llm_usage") or {}
    activity = harness.compact_activity(run, report)
    after = release.source_hash(release.local(build["release_source"]))
    gates = completion_gates(report, runtime, config, usage, activity, common, build["selected_variant"],
                             launch, before, after, release.source_hash(ROOT), build, spec,
                             harness.input_hashes(directory))
    gates["inputs_unchanged"] = gates["inputs_unchanged"] and initial_inputs == spec["input_sha256"]
    output = harness.check_submission(directory, spec)
    gates["submission_valid"] = output["valid"]
    trials, refits = [harness.read_json(run / name) for name in ("trials.json", "refits.json")]
    source = release.local(build["release_source"])
    request_paths = [run / folder / row["trial_id"] / "request.json"
                     for rows, folder in ((trials, "trials"), (refits, "refits")) for row in rows
                     if (run / folder / row["trial_id"] / "request.json").is_file()]
    gates["worker_release_code_path"] = bool(request_paths) and all(
        Path(harness.read_json(path)["package_root"]).resolve() == source for path in request_paths)
    members = (report.get("selection") or {}).get("members") or []
    by_id = {record["trial_id"]: record for record in refits}
    refit_rows = []
    for member in members:
        record = by_id.get("refit_" + member["trial_id"]) or {}
        refit_rows.append({"selected_trial_id": member["trial_id"], "weight": member["weight"],
                          "refit_status": record.get("status"), "split_hash": record.get("split_hash"),
                          "full_training_rows_expected": spec["training_rows"],
                          "seconds": record.get("elapsed_seconds")})
    refit_weight = sum(float(row["weight"]) for row in refit_rows if row["refit_status"] == "ok")
    gates["all_selected_members_refitted"] = bool(members) and len(refit_rows) == len(members) \
        and all(row["refit_status"] == "ok" for row in refit_rows) and abs(refit_weight - 1.) <= 1e-10
    gates["full_refit_branch_confirmed"] = bool(refit_rows) and all(row["split_hash"] == "full_training" for row in refit_rows)
    llm_events = harness.read_events(run / "llm_events.jsonl")
    requests = [event for event in llm_events if event.get("event") == "request"]
    responses = [event for event in llm_events if event.get("event") == "response"]
    gates["actual_request_count_matches"] = len(requests) == len(responses) == usage.get("calls_attempted") \
        and sum(event.get("status") == "ok" for event in responses) == usage.get("successful_calls")
    leak = False
    if key:
        secret = key.encode()
        for path in run.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".txt", ".py"} and secret in path.read_bytes():
                leak = True
                break
    gates["no_credential_in_generated_text"] = not leak
    prediction = run / "final_test_predictions.npz"
    release.require(prediction.is_file(), "Final full-refit prediction artifact is missing")
    row = {
        **launch, "code_sha256": before, "code_sha256_after": after,
        "benchmark_source_sha256": build["benchmark_source_sha256"],
        "benchmark_source_sha256_after": release.source_hash(ROOT),
        "finished_utc": harness.utc_now(), "runtime": runtime, "metric": report["metric"],
        "internal_score": (report.get("selection") or {}).get("score"),
        "single_model_score": (report.get("selection") or {}).get("single_best_score"),
        "split": report["split"], "split_hash": report["split_hash"],
        "run_directory": release.relative(run), "prediction_artifact": release.relative(prediction),
        "prediction_source": "all_selected_models_refit_on_complete_training_data",
        "submission_validation": output, "llm_usage": {name: value for name, value in usage.items() if name in SAFE_USAGE},
        "activity": activity, "gates": gates,
        "first_submission_seconds": report.get("first_submission_seconds"),
        "llm_treatment_verified": not release.mode(build["selected_variant"])["llm_enabled"]
          or usage.get("successful_calls", 0) > 0 and activity["llm_trials_trained"] > 0,
        "feature_code_treatment_observed": activity["feature_trained_trials"] > 0,
        "refit_verification": {"selected_members": len(members), "successful_weight": refit_weight,
                               "all_training_branch_confirmed": gates["full_refit_branch_confirmed"],
                               "rows": refit_rows, "quality_delta": None},
        "selection_guard": (report.get("selection") or {}).get("selection_guard"),
        "official_test_metric": None, "independent_test": False,
    }
    evidence = [directory / name for name in ("frankenml_runtime.json", "frankenml_report.json", "submission.csv")]
    evidence += [run / name for name in ("report.json", "profile.json", "config.json", "trials.json", "refits.json",
                 "events.jsonl", "llm_events.jsonl", "split.npz", "selection.json",
                 "selected_predictions.npz", "final_test_predictions.npz")]
    row["evidence_sha256"] = {release.relative(path): release.digest(path) for path in evidence}
    return row


def run(args):
    release.require(bool(args.tag), "A separate release full-public tag is required")
    harness.name(args.tag)
    initial, build = provenance(args.build)
    if args.variant:
        release.require(args.variant == build["selected_variant"], "CLI variant differs from the baked committed selection")
    common = common_settings(build, args)
    selected = build["selected_variant"]
    release.require(selected != "offline" or args.key_file is None, "Offline releases do not accept a key file")
    reference = full_helpers.full_reference(args.reference_project)
    # The interface check is no-network and does not alter release source files.
    baseline_check = release.interface_probe(release.local(build["release_source"]), selected)
    key = harness.credential(args.key_file) if selected != "offline" else None
    destination = output_path(args.tag)
    payload = {
        "schema_version": 1, "created_utc": harness.utc_now(), "tag": args.tag,
        "variant": selected, "release_id": "v3", "provenance": initial,
        "common_settings": common, "variant_settings": release.mode(selected),
        "baseline_interface_check": baseline_check,
        "evaluation_scope": FULL_SCOPE, "independent_test": False, "official_test_metric": None,
        "official_test_labels_available": False, "official_test_labels_loaded": False,
        "sealed_or_outer_arrays_loaded": False, "historical_v2_metrics_reassigned_to_release": False,
        "quality_scope": "New v3 internal validation on public training labels; official-test quality is unknown",
        "reference": {
            "previous_full_results_sha256": reference["previous_full_results_sha256"],
            "previous_release_source_sha256": reference["previous_release_source_sha256"],
            "tasks": {kind: {name: value for name, value in spec.items() if name not in {"outer_rows", "input_directory"}}
                      for kind, spec in reference["tasks"].items()},
        }, "runs": [],
    }
    if destination.exists():
        previous = harness.read_json(destination)
        for name in ("tag", "variant", "release_id", "provenance", "common_settings", "variant_settings", "reference"):
            release.require(previous.get(name) == payload[name], "This release tag belongs to another immutable configuration")
        payload = previous
    tasks = harness.TASKS if args.task == "both" else (args.task,)
    with harness.runner_lock("release_" + args.tag):
        for kind in tasks:
            release.require(not any(row["task"] == kind for row in payload["runs"]),
                            "This tag already contains the task; measurements cannot be overwritten")
            current, current_build = provenance(args.build)
            release.require(current == initial and current_build == build, "Release commitments changed between task runs")
            spec = reference["tasks"][kind]
            directory = ROOT / WORK_PREFIX / kind / args.tag
            directory.mkdir(parents=True, exist_ok=False)
            for name in harness.INPUT_FILES:
                shutil.copyfile(Path(spec["input_directory"]) / name, directory / name)
            copied = harness.input_hashes(directory)
            release.require(copied == spec["input_sha256"], "Full-public input bytes changed while copying")
            before = release.source_hash(release.local(build["release_source"]))
            row = {"task": kind, "tag": args.tag, "variant": selected, "status": "running",
                   "started_utc": harness.utc_now(), "task_directory": release.relative(directory),
                   "input_sha256": copied, "code_sha256": before,
                   "actual_code_path": build["actual_code_path"], "official_test_metric": None,
                   "evaluation_scope": FULL_SCOPE, "independent_test": False}
            payload["runs"].append(row)
            harness.atomic_json(destination, payload)

            def checkpoint(value):
                row["checkpoint"] = value
                harness.atomic_json(destination, payload)

            try:
                launch = execute_release(directory, build, common, key,
                                         ROOT / "benchmarks" / (args.tag + "_release_full_public_" + kind + ".log"), checkpoint)
                row.update(gather_release(directory, spec, common, build, launch, before, copied, key))
                row.update(full_helpers.check_prediction_csv(row, spec))
                row["gates"]["prediction_matches_submission"] = row["prediction_matches_submission"]
                row["gates"]["selected_provenance_unchanged"] = provenance(args.build)[0] == initial
                release.require(set(row["gates"]) == FULL_GATES, "Release full-public gate inventory differs")
                row["completion_passed"] = all(row["gates"].values())
                row["status"] = "completed" if row["completion_passed"] else "failed_gates"
                row["release_full_harness_sha256_after"] = release.digest(Path(__file__))
                row["training_rows"], row["test_rows"] = spec["training_rows"], spec["test_rows"]
            except Exception as exc:
                message = str(exc).replace(key, "[REDACTED]") if key else str(exc)
                row.update(status="harness_error", error_type=type(exc).__name__, error=message[:2000],
                           completion_passed=False, code_sha256_after=release.source_hash(release.local(build["release_source"])),
                           benchmark_source_sha256_after=release.source_hash(ROOT), finished_utc=harness.utc_now())
                harness.atomic_json(destination, payload)
                raise RuntimeError("Release full-public execution failed; inspect " + release.relative(destination)) from None
            payload["total_calls_attempted"] = sum(r.get("llm_usage", {}).get("calls_attempted", 0) for r in payload["runs"])
            payload["total_output_budget_charged"] = sum(r.get("llm_usage", {}).get("output_budget_charged", 0) for r in payload["runs"])
            payload["total_supervisor_wall_seconds"] = round(sum(r.get("runtime", {}).get("wall_seconds", 0) for r in payload["runs"]), 3)
            harness.atomic_json(destination, payload)
            print(json.dumps({name: row.get(name) for name in ("task", "tag", "variant", "status",
                              "code_sha256", "actual_code_path", "internal_score", "official_test_metric",
                              "runtime", "llm_treatment_verified", "refit_verification")}, ensure_ascii=False), flush=True)
            if not row["completion_passed"]:
                return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inspect", action="store_true", help="Validate source/default/input metadata only; no API/fitting")
    modes.add_argument("--status", action="store_true")
    parser.add_argument("--build", default=release.BUILD_NAME)
    parser.add_argument("--variant", choices=release.VARIANTS, help="Optional assertion of the baked selected mode")
    parser.add_argument("--tag")
    parser.add_argument("--task", choices=(*harness.TASKS, "both"), default="both")
    parser.add_argument("--seconds", type=int, default=10620)
    parser.add_argument("--max-trials", type=int, default=36)
    parser.add_argument("--max-calls", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=18000)
    parser.add_argument("--key-file", help="Explicit live credential; its path/content are never stored or printed")
    parser.add_argument("--reference-project", type=Path, default=harness.REFERENCE_ROOT)
    args = parser.parse_args()
    try:
        if args.status:
            release.require(bool(args.tag), "Status requires --tag")
            saved = harness.read_json(output_path(args.tag))
            rows = []
            for row in saved["runs"]:
                brief = {name: row.get(name) for name in ("task", "tag", "variant", "status", "internal_score",
                         "official_test_metric", "runtime", "llm_usage", "actual_code_path")}
                if row["status"] == "running":
                    brief["checkpoint"] = harness.live_checkpoint(release.local(row["task_directory"]))
                rows.append(brief)
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0
        if args.inspect:
            linked, build = provenance(args.build)
            common = common_settings(build, args)
            refs = full_helpers.full_reference(args.reference_project)
            print(json.dumps({"status": "ready", "provenance": linked, "common_settings": common,
                              "input_tasks": refs["tasks"], "api_calls": 0, "training_runs": 0,
                              "official_test_metric": None, "outer_arrays_loaded": False}, ensure_ascii=False, indent=2))
            return 0

        def stop(signum, frame):
            raise KeyboardInterrupt()

        signal.signal(signal.SIGTERM, stop)
        return run(args)
    except KeyboardInterrupt:
        print("Release run interrupted; the isolated child and runner lock were cleaned where possible.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print("Release full-public runner failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
