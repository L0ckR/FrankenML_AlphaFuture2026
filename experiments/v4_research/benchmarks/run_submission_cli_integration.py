"""Run two tiny, sequential, offline checks of the committed v4 entrypoint.

This wrapper trains models only when explicitly executed. It creates fresh input
copies and never overwrites earlier work or the requested final report. It does
not contact an API, decode official labels, or change any source/build artifact.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "validation/submission_cli_v4"
INPUT_NAMES = ("task.md", "train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv")
EXTRA_ARGV = {
    "regression": ["--unknown-platform-flag", "fixture", "--time-budget", "1"],
    "classification": ["ignored-extra-positional", "--offline", "--policy", "invalid", "--no-refit"],
}
CLEAN_ENV = {
    "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1",
    "FRANKEN_LLM": "0", "FRANKEN_SECONDS": "60", "FRANKEN_MAX_TRIALS": "2",
    "FRANKEN_THREADS": "1", "FRANKEN_MEMORY_MB": "1024",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(name):
    path = Path(name)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    require(path.is_relative_to(ROOT), "Artifact path is outside the project")
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def source_hash(source):
    result = hashlib.sha256()
    for path in sorted([source / "solution.py"] + list((source / "frankenml").glob("*.py"))):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def write_new_json(path, record):
    """Write once: existing reports are never replaced."""
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def csv_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def check_csv(directory, kind):
    header, rows = csv_table(directory / "submission.csv")
    expected_header, sample = csv_table(directory / "sample_submission.csv")
    _, test = csv_table(directory / "test.csv")
    _, train = csv_table(directory / "train.csv")
    ids = [row.get("id") for row in rows]
    try:
        valid_values = all(math.isfinite(float(row["target"])) for row in rows) if kind == "regression" else all(
            row["target"] in {record["target"] for record in train} for row in rows)
    except (ValueError, TypeError, KeyError):
        valid_values = False
    checks = {
        "csv_row_count": len(rows) == len(test) == len(sample) == 36,
        "csv_id_order": ids == [row["id"] for row in test] and len(set(ids)) == len(ids),
        "csv_values_valid": header == expected_header == ["id", "target"] and bool(rows) and valid_values,
    }
    return checks, {"rows": len(rows), "columns": header, "exact_identifier_order": checks["csv_id_order"],
                    "all_values_valid": checks["csv_values_valid"], "sha256": digest(directory / "submission.csv"),
                    "train_rows": len(train), "test_rows": len(test)}


def archive_evidence(directory):
    """Raw synthetic inputs are separately hashed; evidence excludes models/pickle."""
    result = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name in {"train.csv", "test.csv", "sample_submission.csv"}:
            continue
        if path.suffix in {".json", ".jsonl", ".log", ".md", ".py", ".npz"} or path.name in {
                "submission.csv", "data_dictionary.csv"}:
            result[relative(path)] = digest(path)
    return result


def launch(command, directory, source):
    # Use the unchanged, namespace-aware cleanup helpers from the actual final
    # source. The runner itself is the root of this small child process tree.
    sys.path.insert(0, str(source))
    from frankenml.sandbox import _process_tree, _proc_self_pid, _stop_processes
    parent_pid = _proc_self_pid()
    started = time.monotonic()
    status = "completed"
    observed = set()
    with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
        proc = subprocess.Popen(command, cwd=ROOT, env=dict(CLEAN_ENV), stdout=stdout, stderr=stderr,
                                start_new_session=True)
        try:
            while proc.poll() is None:
                _, descendants = _process_tree(parent_pid)
                observed = descendants or observed
                if time.monotonic() - started > 80:
                    status = "wrapper_timeout"
                    break
                time.sleep(.2)
        finally:
            if proc.poll() is None:
                _stop_processes(proc, observed - {parent_pid}, grace_seconds=1.5)
    return {"status": status, "returncode": proc.returncode,
            "wall_seconds": round(time.monotonic() - started, 6), "outer_timeout_seconds": 80}


def run_task(spec, work, build, source):
    kind = spec["task"]
    directory = work / kind
    directory.mkdir()
    original = local(spec["task_path"]).parent
    for name in INPUT_NAMES:
        require(digest(original / name) == spec["files_sha256"][name], "Prepared fixture changed: " + kind + "/" + name)
        shutil.copyfile(original / name, directory / name)
    initial_inputs = {name: digest(directory / name) for name in INPUT_NAMES}
    before = source_hash(source)
    require(before == build["submission_source_sha256"], "V4 source changed before launch")
    command = [sys.executable, "-B", str(source / "solution.py"), str(directory / "task.md"), *EXTRA_ARGV[kind]]
    row = {"task": kind, "status": "failed", "returncode": None,
           "actual_code_path": build["actual_code_path"], "source_sha256_before": before,
           "source_sha256_after": None, "extra_argv": EXTRA_ARGV[kind], "command": command,
           "task_directory": relative(directory), "environment": dict(CLEAN_ENV),
           "input_sha256": initial_inputs, "api_calls": None, "model_training_runs": 0, "checks": {}, "errors": []}
    try:
        execution = launch(command, directory, source)
        row.update(returncode=execution["returncode"], launch=execution)
        runtime = read_json(directory / "frankenml_runtime.json")
        report = read_json(directory / "frankenml_report.json")
        run = local(report["run_directory"])
        require(run.parent == directory / "frankenml_runs", "Engine run escaped its fresh fixture directory")
        config = read_json(run / "config.json")
        trials, refits = read_json(run / "trials.json"), read_json(run / "refits.json")
        row["model_training_runs"] = sum(record.get("training_completed") is True
            and (record.get("execution") or {}).get("status") == "ok"
            and (record.get("execution") or {}).get("returncode") == 0 for record in [*trials, *refits])
        row["actual_model_fits"] = row["model_training_runs"]
        usage = report.get("llm_usage") or {}
        llm_events = [json.loads(line) for line in (run / "llm_events.jsonl").read_text().splitlines() if line.strip()]
        request_count = sum(event.get("event") == "request" for event in llm_events)
        row["api_calls"] = usage.get("calls_attempted")
        csv_checks, submission = check_csv(directory, kind)
        workers = []
        for records, folder in ((trials, "trials"), (refits, "refits")):
            for record in records:
                trial = run / folder / record["trial_id"]
                require(trial.resolve().parent == run / folder, "Invalid trial ID")
                request = read_json(trial / "request.json")
                worker = read_json(trial / "execution.json")
                result = read_json(trial / "result.json")
                workers.append({"trial_id": record["trial_id"], "stage": folder, "status": record.get("status"),
                    "training_completed": record.get("training_completed") is True,
                    "package_root": request.get("package_root"), "work_dir": request.get("work_dir"),
                    "threads": request.get("threads"), "save_model": request.get("save_model"),
                    "worker_status": worker.get("status"), "worker_returncode": worker.get("returncode"),
                    "fit_seconds": result.get("fit_seconds"), "request_path": relative(trial / "request.json")})
        confirmed_fits = [worker for worker in workers if worker["training_completed"]
                          and worker["worker_status"] == "ok" and worker["worker_returncode"] == 0]
        row["model_training_runs"] = len(confirmed_fits)
        members = (report.get("selection") or {}).get("members") or []
        refits_by_id = {record["trial_id"]: record for record in refits}
        selected_refits = [refits_by_id.get("refit_" + member["trial_id"], {}) for member in members]
        full_refit_ok = bool(members) and all(record.get("status") == "ok" and record.get("training_completed") is True
            and record.get("split_hash") == "full_training" for record in selected_refits)
        after = source_hash(source)
        expected_config = config.get("seconds") == 60 and config.get("max_trials") == 2 and config.get("threads") == 1 \
            and config.get("memory_mb") == 1024 and config.get("llm") is False and config.get("refit") is True \
            and config.get("policy") == build["defaults"]["config"]["policy"]
        checks = {
            **csv_checks,
            "runtime_completed": execution["status"] == "completed" and execution["returncode"] == 0
                and runtime.get("status") == "completed" and runtime.get("returncode") == 0,
            "runtime_budget_and_threads": runtime.get("budget_seconds") == 60 and runtime.get("threads") == 1
                and runtime.get("memory_limit_mb") == 1024 and 0 < runtime.get("wall_seconds", 0) <= 60,
            "fresh_submission": runtime.get("submission_exists") is True,
            "two_trial_budget": expected_config and report.get("trials_attempted") == len(trials) == 2,
            "training_successful": len(trials) == 2 and report.get("trials_successful") == 2
                and all(record.get("status") == "ok" and record.get("training_completed") is True for record in trials),
            "full_refit_successful": config.get("refit") is True and full_refit_ok
                and len(confirmed_fits) == len(trials) + len(refits) and (run / "final_test_predictions.npz").is_file(),
            "worker_package_root_final_source": bool(workers) and all(Path(worker["package_root"]).resolve() == source
                and worker["threads"] == 1 and worker["save_model"] is (worker["stage"] == "refits") for worker in workers),
            "extra_args_ignored": expected_config and runtime.get("budget_seconds") == 60 and full_refit_ok,
            "source_unchanged": before == after == build["submission_source_sha256"],
            "inputs_unchanged": initial_inputs == {name: digest(directory / name) for name in INPUT_NAMES},
            "no_api_calls": config.get("llm") is False and usage.get("calls_attempted") == request_count == 0,
            "expected_task_shape": report.get("training_rows") == 120 and report.get("test_rows") == 36
                and report.get("task_type") == kind and report.get("metric") == spec["metric"],
        }
        row.update(status="completed" if all(checks.values()) else "failed", source_sha256_after=after,
            checks=checks, runtime=runtime, config=config, run_directory=relative(run), submission_validation=submission,
            trials_attempted=len(trials), trials_successful=report.get("trials_successful"), selected_members=len(members),
            refits_attempted=len(refits), refits_successful=sum(record.get("status") == "ok" for record in refits),
            workers=workers, actual_model_fits=len(confirmed_fits), llm_request_events=request_count,
            selected_full_refit_branches=[record.get("split_hash") for record in selected_refits])
        row["errors"] = ["Failed check: " + name for name, passed in checks.items() if not passed]
    except Exception as exc:
        row["source_sha256_after"] = source_hash(source)
        row["errors"].append(type(exc).__name__ + ": " + str(exc))
    row["evidence_sha256"] = archive_evidence(directory)
    evidence = work / (kind + "_integration_row.json")
    write_new_json(evidence, row)
    row["evidence_sha256"][relative(evidence)] = digest(evidence)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-record", default="validation/submission_build_v4.json")
    parser.add_argument("--output", default="validation/submission_cli_v4/integration_tests.json")
    args = parser.parse_args()
    output = local(args.output)
    require(output.is_relative_to(VALIDATION) and not output.exists(), "Output must be a new report inside submission_cli_v4")
    build_path = local(args.build_record)
    build = read_json(build_path)
    require(build.get("status") == "submission_source_frozen" and build.get("submission_id") == "v4", "V4 build is not committed")
    source = local(build["submission_source"])
    require(local(build["actual_code_path"]) == source / "solution.py", "V4 entrypoint path differs")
    require(source_hash(source) == build["submission_source_sha256"], "Committed v4 source hash differs")
    require(digest(source / "requirements.txt") == build["requirements_sha256"], "Requirements changed")
    prepared_path = VALIDATION / "integration_fixtures.json"
    prepared = read_json(prepared_path)
    specs = {row["task"]: row for row in prepared["runs"]}
    require(set(specs) == {"regression", "classification"}, "Exactly two prepared task types are required")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    work = VALIDATION / "integration_work" / run_id
    work.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    rows = []
    for kind in ("regression", "classification"):
        print(json.dumps({"status": "starting", "task": kind, "work": relative(work), "api_enabled": False}), flush=True)
        row = run_task(specs[kind], work, build, source)
        rows.append(row)
        print(json.dumps({"status": row["status"], "task": kind, "returncode": row["returncode"],
                          "model_training_runs": row["model_training_runs"], "errors": row["errors"]}), flush=True)
        if row["status"] != "completed":
            break
    report = {
        "schema_version": 1, "status": "passed" if len(rows) == 2 and all(row["status"] == "completed" for row in rows) else "failed",
        "source_sha256": build["submission_source_sha256"], "actual_code_path": build["actual_code_path"],
        "build_path": relative(build_path), "build_sha256": digest(build_path), "task_runs": len(rows),
        "api_calls": sum(row["api_calls"] for row in rows) if all(isinstance(row["api_calls"], int) for row in rows) else None,
        "model_training_runs": sum(row["model_training_runs"] for row in rows),
        "actual_model_fits": sum(row["model_training_runs"] for row in rows),
        "wall_seconds": round(time.monotonic() - started, 6), "work_directory": relative(work), "runs": rows,
        "runner_path": relative(Path(__file__)), "runner_sha256": digest(Path(__file__)),
        "prepared_fixtures_path": relative(prepared_path), "prepared_fixtures_sha256": digest(prepared_path),
        "independent_test": False, "official_test_metric": None, "full_public_v4_measured": False,
        "limitations": ["Two synthetic entry/process/training/refit/CSV checks; no official task quality or platform Docker equivalence is established.",
                        "Actual model fits count only successful worker results with training_completed; task_runs counts end-to-end invocations.",
                        "All runs are offline with clean environment. Measured full-public v3 times, metrics and CSV retain their original source role."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new_json(output, report)
    print(json.dumps({"status": report["status"], "report": relative(output), "task_runs": report["task_runs"],
                      "model_training_runs": report["model_training_runs"], "api_calls": report["api_calls"]}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
