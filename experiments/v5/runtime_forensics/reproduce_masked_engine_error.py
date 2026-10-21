"""Fault injection: block only final report path; verify actual v4 child rc propagation."""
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
SOURCE = ROOT.parent / "v4"
TASK = ROOT / "report_error_fixture"
TASK.mkdir(parents=True, exist_ok=True)
for name in ("task.md", "train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv"):
    shutil.copyfile(ROOT / "missing_learner_fixture" / name, TASK / name)
# This is a controlled output-filesystem fault, not a claim about the grader.
(TASK / "frankenml_report.json").mkdir(exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "FRANKEN_"))}
env.update(FRANKEN_LLM="0", FRANKEN_SECONDS="60", FRANKEN_MAX_TRIALS="1", FRANKEN_THREADS="1", FRANKEN_MEMORY_MB="1024", PYTHONDONTWRITEBYTECODE="1")
start = time.monotonic()
process = subprocess.run([sys.executable, "-B", str(SOURCE / "solution.py"), str(TASK / "task.md")], cwd=ROOT, env=env, text=True, capture_output=True, timeout=65)
runtime = json.loads((TASK / "frankenml_runtime.json").read_text())
(ROOT / "masked_engine_error_stdout.log").write_text(process.stdout)
(ROOT / "masked_engine_error_stderr.log").write_text(process.stderr)
result = {
    "source_sha256": hashlib.sha256((SOURCE / "solution.py").read_bytes()).hexdigest(),
    "fault": "Final frankenml_report.json path is a directory; atomic_json os.replace raises IsADirectoryError after fallback CSV was written",
    "fault_is_test_injection_not_observed_grader_state": True,
    "top_level_returncode": process.returncode,
    "runtime": runtime,
    "elapsed_seconds": time.monotonic() - start,
    "IsADirectoryError_in_stderr": "IsADirectoryError" in process.stderr,
    "engine_error_masked": process.returncode == 0 and runtime["status"] == "engine_error" and runtime["returncode"] != 0,
}
(ROOT / "masked_engine_error_result.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
