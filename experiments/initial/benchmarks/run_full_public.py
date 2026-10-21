"""Run the final release policy on both complete public tasks, sequentially.

This measures executable/runtime/output behavior on the organizer's actual test
features. Test labels are unavailable; the run's score remains INTERNAL.
No sealed labels or outer_results.json are read by this script.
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
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def source_hash():
    digest = hashlib.sha256()
    for path in sorted([ROOT / "solution.py", *(ROOT / "frankenml").glob("*.py")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def check_submission(directory, report):
    target = report["target"]
    with (directory / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as stream:
        headers = next(csv.reader(stream))
    id_columns = [column for column in headers if column != target]
    if target not in headers:
        raise ValueError("These public tasks must use a target-label/value submission schema")
    classes = set()
    train_rows = 0
    with (directory / "train.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            train_rows += 1
            if report["task_type"] == "classification":
                classes.add(row[target])
    output = directory / "submission.csv"
    rows = 0
    with (directory / "test.csv").open(newline="", encoding="utf-8-sig") as test_stream, \
            output.open(newline="", encoding="utf-8-sig") as output_stream:
        test = csv.DictReader(test_stream)
        submission = csv.DictReader(output_stream)
        if submission.fieldnames != headers:
            raise ValueError(f"Submission columns differ: {submission.fieldnames} != {headers}")
        for actual in test:
            predicted = next(submission, None)
            if predicted is None:
                raise ValueError("Submission has too few rows")
            if any(actual[column] != predicted[column] for column in id_columns):
                raise ValueError(f"Identifier/order mismatch at test row {rows}")
            value = predicted[target]
            if report["task_type"] == "classification":
                if value not in classes:
                    raise ValueError(f"Unknown predicted class: {value!r}")
            elif not math.isfinite(float(value)):
                raise ValueError("Non-finite regression prediction")
            rows += 1
        if next(submission, None) is not None:
            raise ValueError("Submission has too many rows")
    if rows != report["test_rows"] or train_rows != report["training_rows"]:
        raise ValueError("Report/input row counts differ")
    return {
        "valid": True, "train_rows": train_rows, "test_rows": rows,
        "columns": headers, "identifier_columns": id_columns,
        "exact_identifier_order": True, "all_values_valid": True,
        "class_count": len(classes) if classes else None,
        "submission_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "submission_bytes": output.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=10620)
    parser.add_argument("--max-trials", type=int, default=36)
    args = parser.parse_args()
    frozen = json.loads((ROOT / "benchmarks/freeze.json").read_text())
    release = json.loads((ROOT / "benchmarks/release_selection.json").read_text())
    if release["benchmark_source_sha256"] != frozen["source_sha256"]:
        raise ValueError("Release selection does not reference the frozen benchmark")
    selected = [row for row in frozen["selection_evidence"] if row["tag"] == release["selected_tag"]]
    policies = {row["policy"] for row in selected}
    if len(selected) != 2 or len(policies) != 1:
        raise ValueError("Freeze must select one common policy for both tasks")
    policy = policies.pop()
    if policy != release["policy"] or source_hash() != release["source_sha256"]:
        raise RuntimeError("Source or policy differs from the final release selection")
    result_path = ROOT / "benchmarks/full_public_results.json"
    if result_path.exists():
        raise FileExistsError("Refusing to overwrite an existing full-public measurement")
    for kind in ("regression", "classification"):
        if (ROOT / "data" / kind / "frankenml_runtime.json").exists():
            raise FileExistsError(f"Refusing to mix full-public artifacts for {kind}")
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_tag": release["selected_tag"], "policy": policy,
        "pre_outer_selected_tag": frozen["selected_tag"],
        "selection_basis": release["selection_stage"],
        "outer_is_independent_for_final_selection": False,
        "code_sha256": source_hash(), "llm_mode": "offline",
        "quality_scope": "Internal validation only; actual public-test labels unavailable",
        "seconds_per_task": args.seconds, "max_trials_per_task": args.max_trials,
        "threads": 8, "memory_limit_mb": 6500, "runs": [],
    }
    for kind in ("regression", "classification"):
        directory = ROOT / "data" / kind
        environment = os.environ.copy()
        environment.update(FRANKEN_SECONDS=str(args.seconds), FRANKEN_MAX_TRIALS=str(args.max_trials),
                           FRANKEN_POLICY=policy, FRANKEN_THREADS="8", FRANKEN_MEMORY_MB="6500",
                           FRANKEN_LLM="0", FRANKEN_REFIT="1", FRANKEN_ENSEMBLE="1")
        log_path = ROOT / "benchmarks" / f"full_public_{kind}.log"
        command = [sys.executable, str(ROOT / "solution.py"), str(directory / "task.md")]
        started = time.monotonic()
        with log_path.open("w", encoding="utf-8") as output:
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=output,
                                       stderr=subprocess.STDOUT, timeout=args.seconds + 45)
        runtime = json.loads((directory / "frankenml_runtime.json").read_text())
        report = json.loads((directory / "frankenml_report.json").read_text())
        if completed.returncode or runtime.get("status") != "completed" or runtime.get("returncode") != 0:
            raise RuntimeError(f"Full run failed its completion gate: {kind}: {runtime}")
        if source_hash() != release["source_sha256"]:
            raise RuntimeError("Source changed during the full-public run")
        validation = check_submission(directory, report)
        row = {
            "task": kind, "harness_wall_seconds": round(time.monotonic() - started, 3),
            "runtime": runtime, "submission_validation": validation,
            "internal_score": report["selection"]["score"],
            "internal_single_best_score": report["selection"]["single_best_score"],
            "internal_split": report["split"], "metric": report["metric"],
            "trials_attempted": report["trials_attempted"],
            "trials_successful": report["trials_successful"],
            "first_submission_seconds": report["first_submission_seconds"],
            "run_directory": report["run_directory"], "llm_usage": report["llm_usage"],
            "remaining_to_three_hours_seconds": round(10800 - runtime["wall_seconds"], 3),
        }
        payload["runs"].append(row)
        write_json(result_path, payload)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
