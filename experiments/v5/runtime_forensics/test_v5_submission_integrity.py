"""Targeted real regressions for the v4 silent-success defect, without API."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "v5"
PINNED = ROOT.parent / "ml_env/bin/python"
BASE = ROOT / "v5_checks"
BASE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOURCE))
from frankenml.submission_state import inspect_submission, new_run_id, run_directory

def fixture(name, report_fault=False):
    directory = BASE / name
    directory.mkdir(parents=True, exist_ok=False)
    for filename in ("task.md", "train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv"):
        shutil.copyfile(ROOT / "missing_learner_fixture" / filename, directory / filename)
    if report_fault:
        (directory / "frankenml_report.json").mkdir()
    return directory

def launch(name, python, report_fault=False):
    directory = fixture(name, report_fault)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("OPENAI_", "FRANKEN_"))}
    env.update(FRANKEN_LLM="0", FRANKEN_SECONDS="60", FRANKEN_MAX_TRIALS="1", FRANKEN_THREADS="1", FRANKEN_MEMORY_MB="1024", PYTHONDONTWRITEBYTECODE="1")
    started_wall = time.time()
    started = time.monotonic()
    process = subprocess.run([str(python), "-B", str(SOURCE / "solution.py"), str(directory / "task.md"), "--unknown-platform-flag", "extra"], cwd=BASE, env=env, text=True, capture_output=True, timeout=65)
    (directory / "stdout.log").write_text(process.stdout)
    (directory / "stderr.log").write_text(process.stderr)
    runtime = json.loads((directory / "frankenml_runtime.json").read_text())
    run = run_directory(directory / "task.md", runtime["run_id"])
    state = json.loads((run / "submission_state.json").read_text())
    rows = []
    if (directory / "submission.csv").exists():
        with (directory / "submission.csv").open() as handle:
            rows = list(csv.DictReader(handle))
    result = {"name": name, "returncode": process.returncode,
              "started_wall": started_wall, "elapsed_seconds": time.monotonic()-started,
              "runtime": runtime, "provenance": state,
              "submission_rows": len(rows), "predictions_unique": len({r["target"] for r in rows}),
              "api_requests": sum(json.loads(line).get("event") == "request" for line in (run / "llm_events.jsonl").read_text().splitlines()),
              "top_level_failure_diagnostic": "FRANKEN_FAILURE=" in process.stderr}
    return directory, result

checks = []
failed_dir, failed = launch("missing_learner", sys.executable)
checks += [
    ("all_trials_failed_nonzero", failed["returncode"] != 0 and failed["runtime"]["status"] == "no_trained_submission"),
    ("no_prior_published_as_submission", failed["submission_rows"] == 0 and not (failed_dir / "submission.csv").exists()),
    ("prior_diagnostic_preserved", Path(failed["provenance"]["artifact_path"]).is_file() and not failed["provenance"]["trained_prediction"]),
    ("learner_error_visible_top_level", failed["top_level_failure_diagnostic"] and "ModuleNotFoundError" in (failed_dir / "stderr.log").read_text()),
]
success_dir, successful = launch("trained_success", PINNED)
checks += [
    ("trained_submission_success", successful["returncode"] == 0 and successful["runtime"]["submission_verified"]),
    ("trained_rows_and_values", successful["submission_rows"] == 20 and successful["predictions_unique"] > 1),
    ("selected_refit_confirmed", successful["runtime"]["submission_provenance"]["full_refit_complete"] and successful["runtime"]["training"]["refits_successful"] == 1),
]
error_dir, errored = launch("engine_error_after_training", PINNED, report_fault=True)
checks += [
    ("engine_error_preserves_nonzero", errored["returncode"] == errored["runtime"]["returncode"] == 1 and errored["runtime"]["status"] == "engine_error"),
    ("engine_error_not_masked_by_valid_csv", errored["runtime"]["submission_verified"] and errored["submission_rows"] == 20 and errored["top_level_failure_diagnostic"]),
]
run_id = successful["runtime"]["run_id"]
task = success_dir / "task.md"
output = success_dir / "submission.csv"
run = run_directory(task, run_id)
state_path = run / "submission_state.json"
state_bytes, csv_bytes = state_path.read_bytes(), output.read_bytes()
def inspect():
    return inspect_submission(task, output, run_id, successful["started_wall"])
tamper_results = {}
try:
    output.write_bytes(csv_bytes + b"\n")
    tamper_results["changed_csv"] = inspect()
finally:
    output.write_bytes(csv_bytes)
try:
    altered = json.loads(state_bytes)
    altered["trained_prediction"] = False
    state_path.write_text(json.dumps(altered))
    tamper_results["changed_manifest"] = inspect()
finally:
    state_path.write_bytes(state_bytes)
stale_id = new_run_id()
stale_dir = run_directory(task, stale_id)
stale_dir.mkdir()
(stale_dir / "submission_state.json").write_bytes(state_bytes)
tamper_results["old_run_manifest"] = inspect_submission(task, output, stale_id, successful["started_wall"])
for name, result in tamper_results.items():
    checks.append((name + "_rejected", not result["submission_ready"]))
checks.append(("restored_evidence_still_valid", inspect()["submission_ready"]))
checks.append(("no_api_calls", all(r["api_requests"] == 0 for r in (failed, successful, errored))))
checks.append(("official_requirements_unchanged", (SOURCE / "requirements.txt").read_bytes() == (SOURCE.parent / "v4/requirements.txt").read_bytes()))
report = {"passed": all(passed for _, passed in checks),
          "checks": [{"name":name,"passed":bool(passed)} for name,passed in checks],
          "runs":[failed,successful,errored], "tamper_checks":tamper_results,
          "source_files":{str(path.relative_to(SOURCE)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [SOURCE/"solution.py",SOURCE/"frankenml/engine.py",SOURCE/"frankenml/submission_state.py"]}}
(ROOT / "v5_integrity_tests.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"passed":report["passed"],"checks":report["checks"],"runs":[{"name":r["name"],"returncode":r["returncode"],"seconds":r["elapsed_seconds"],"status":r["runtime"]["status"]} for r in report["runs"]]},indent=2))
raise SystemExit(0 if report["passed"] else 1)
