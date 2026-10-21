"""Reproduce v4 reporting success with an untrained prior, no source changes/API."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "v4"
TASK = ROOT / "missing_learner_fixture"
TASK.mkdir(parents=True, exist_ok=True)
def write(name, header, rows):
    with (TASK / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
write("train.csv", ["id", "feature", "target"], [[str(i), i / 200, 4 + 5 * i / 200] for i in range(200)])
write("test.csv", ["id", "feature"], [[str(i + 1000), i / 20] for i in range(20)])
write("sample_submission.csv", ["id", "target"], [[str(i + 1000), 0] for i in range(20)])
write("data_dictionary.csv", ["feature", "dtype", "role"], [["id", "int", "id"], ["feature", "float", "feature"], ["target", "float", "target"]])
(TASK / "task.md").write_text("# Regression\nPrimary metric: RMSE\nSave predictions to submission.csv.\n", encoding="utf-8")
env = os.environ.copy()
for name in list(env):
    if name.startswith("OPENAI_") or name.startswith("FRANKEN_"):
        env.pop(name)
env.update(FRANKEN_LLM="0", FRANKEN_SECONDS="60", FRANKEN_MAX_TRIALS="1", FRANKEN_THREADS="1", FRANKEN_MEMORY_MB="1024", PYTHONDONTWRITEBYTECODE="1")
started = time.monotonic()
process = subprocess.run([sys.executable, "-B", str(SOURCE / "solution.py"), str(TASK / "task.md")], cwd=ROOT, env=env, text=True, capture_output=True, timeout=65)
(ROOT / "missing_learner_stdout.log").write_text(process.stdout)
(ROOT / "missing_learner_stderr.log").write_text(process.stderr)
runtime = json.loads((TASK / "frankenml_runtime.json").read_text())
report = json.loads((TASK / "frankenml_report.json").read_text())
trials = json.loads((Path(report["run_directory"]) / "trials.json").read_text())
with (TASK / "submission.csv").open() as stream:
    rows = list(csv.DictReader(stream))
result = {
    "source_sha256": hashlib.sha256((SOURCE / "solution.py").read_bytes()).hexdigest(),
    "python": sys.executable,
    "lightgbm_available": importlib.util.find_spec("lightgbm") is not None,
    "command": [sys.executable, "-B", str(SOURCE / "solution.py"), str(TASK / "task.md")],
    "returncode": process.returncode,
    "elapsed_seconds": time.monotonic() - started,
    "runtime": runtime,
    "trials_attempted": report["trials_attempted"],
    "trials_successful": report["trials_successful"],
    "selection": report["selection"],
    "trial_errors": [x.get("error") for x in trials],
    "prediction_unique_values": sorted({row["target"] for row in rows}),
    "prediction_rows": len(rows),
    "api_attempts": report["llm_usage"]["calls"],
}
(ROOT / "silent_failure_result.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
