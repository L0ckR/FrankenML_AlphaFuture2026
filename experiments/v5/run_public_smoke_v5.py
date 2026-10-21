"""Run the actual submission entrypoint against the two official public tasks.

This is a reduced-search, offline integration check, not a new quality benchmark.
The uploaded entrypoint still receives only the task path from the platform.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_inventory(source: Path) -> dict:
    return {str(p.relative_to(source)): digest(p)
            for p in sorted(source.rglob("*.py"))} | {
                "requirements.txt": digest(source / "requirements.txt")}


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    source, official, work = args.source.resolve(), args.official.resolve(), args.work.resolve()
    if work.exists():
        raise FileExistsError("Use a new work directory to exclude stale output")
    work.mkdir(parents=True)
    caller = work / "unrelated_cwd"
    caller.mkdir()
    before = source_inventory(source)
    summary = {
        "kind": "actual_public_data_offline_reduced_search_integration",
        "independent_quality_test": False,
        "platform_environment_reproduced": False,
        "expected_api_attempts": 0,
        "source_inventory_before": before,
        "config": {"seconds": 300, "max_trials": 4, "threads": 8,
                   "trial_seconds": 120, "memory_mb": 6500,
                   "llm": False, "refit": True},
        "runs": [],
    }
    started = time.monotonic()
    for task, target in [("regression", "site_eui"), ("classification", "attack_cat")]:
        taskdir = work / task
        taskdir.mkdir()
        task_path = taskdir / "task.md"
        shutil.copyfile(official / f"{task}_task.md", task_path)
        inputs = taskdir / task / "participants"
        inputs.mkdir(parents=True)
        input_paths = {}
        for name in ["train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv"]:
            (inputs / name).symlink_to(official / task / name)
            input_paths[name] = inputs / name
        input_hashes = {name: digest(p) for name, p in input_paths.items()}
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(work / "mpl_cache"),
            "FRANKEN_SECONDS": "300", "FRANKEN_THREADS": "8", "FRANKEN_MEMORY_MB": "6500",
            "FRANKEN_MAX_TRIALS": "4", "FRANKEN_TRIAL_SECONDS": "120",
            "FRANKEN_LLM": "0", "FRANKEN_REFIT": "1",
        }
        # Additional platform arguments must not mutate the actual configuration.
        command = [str(args.python.absolute()), "-B", str(source / "solution.py"),
                   str(task_path), "--unknown-platform-flag", "fixture",
                   "--time-budget", "1", "--no-refit"]
        wall_start, monotonic_start = time.time(), time.monotonic()
        timed_out = False
        with (taskdir / "stdout.log").open("w") as out, (taskdir / "stderr.log").open("w") as err:
            proc = subprocess.Popen(command, cwd=caller, env=env, stdout=out, stderr=err,
                                    start_new_session=True)
            try:
                returncode = proc.wait(timeout=330)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.send_signal(signal.SIGTERM)
                try:
                    returncode = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    returncode = proc.wait(timeout=10)
        elapsed = time.monotonic() - monotonic_start
        runtime = read_json(taskdir / "frankenml_runtime.json") or {}
        report = read_json(taskdir / "frankenml_report.json") or {}
        run_dir = Path(report["run_directory"]) if report.get("run_directory") else None
        config = read_json(run_dir / "config.json") if run_dir else {}
        refits = read_json(run_dir / "refits.json") if run_dir else []
        refits = refits or []
        output = taskdir / "submission.csv"
        with input_paths["test.csv"].open(newline="", encoding="utf-8-sig") as f:
            expected_ids = [r["id"] for r in csv.DictReader(f)]
        rows, columns = [], []
        if output.is_file():
            with output.open(newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                columns, rows = reader.fieldnames, list(reader)
        ids = [r.get("id") for r in rows]
        values = [r.get(target) for r in rows]
        if task == "regression":
            try:
                valid_values = all(math.isfinite(float(v)) for v in values)
            except (TypeError, ValueError):
                valid_values = False
        else:
            with input_paths["train.csv"].open(newline="", encoding="utf-8-sig") as f:
                classes = {r[target] for r in csv.DictReader(f)}
            valid_values = all(v in classes for v in values)
        members = (report.get("selection") or {}).get("members", [])
        successful_refits = {r["trial_id"] for r in refits
                             if r.get("status") == "ok" and r.get("split_hash") == "full_training"}
        expected_refits = {"refit_" + m["trial_id"] for m in members}
        checks = {
            "returncode_zero": returncode == 0,
            "within_300_seconds": elapsed < 300 and not timed_out,
            "fresh_output": output.is_file() and output.stat().st_mtime >= wall_start,
            "exact_headers": columns == ["id", target],
            "row_count": len(rows) == len(expected_ids) and len(rows) > 0,
            "exact_test_id_order": ids == expected_ids,
            "unique_ids": len(ids) == len(set(ids)),
            "all_values_valid": valid_values,
            "nonconstant_predictions": len(set(values)) > 1,
            "four_successful_trials": report.get("trials_attempted") == 4 and report.get("trials_successful") == 4,
            "selected_models_exist": bool(members),
            "all_selected_models_refitted_on_full_train": bool(expected_refits) and expected_refits <= successful_refits,
            "runtime_completed": runtime.get("status") == "completed",
            "threads_limit": runtime.get("threads") == 8,
            "time_config_not_overridden_by_extra_args": runtime.get("budget_seconds") == 300,
            "no_api_attempts": report.get("llm_usage", {}).get("calls", 0) == 0,
            "inputs_unchanged": input_hashes == {name: digest(p) for name, p in input_paths.items()},
            "source_unchanged": before == source_inventory(source),
            "official_task_exact_bytes": digest(task_path) == digest(official / f"{task}_task.md"),
            "official_requirements_exact_bytes": digest(source / "requirements.txt") == digest(official / "requirements.txt"),
        }
        result = {"task": task, "command": command, "cwd": str(caller),
                  "returncode": returncode, "elapsed_seconds": elapsed, "runtime": runtime,
                  "report_path": str(taskdir / "frankenml_report.json"),
                  "run_directory": str(run_dir) if run_dir else None,
                  "output_rows": len(rows), "output_sha256": digest(output) if output.is_file() else None,
                  "trials_attempted": report.get("trials_attempted"),
                  "trials_successful": report.get("trials_successful"),
                  "selected_models": len(members), "successful_full_refits": len(successful_refits),
                  "input_sha256": input_hashes, "checks": checks,
                  "passed": all(checks.values())}
        summary["runs"].append(result)
        (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ["task", "elapsed_seconds", "output_rows", "trials_successful", "successful_full_refits", "passed"]}), flush=True)
    summary["source_inventory_after"] = source_inventory(source)
    summary["elapsed_seconds"] = time.monotonic() - started
    summary["passed"] = all(r["passed"] for r in summary["runs"])
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
