"""Reproduce the documented platform copy rule against an existing ZIP.

Only top-level .py files and requirements.txt are copied into a new task folder.
No dependencies are installed and no external API is called.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
import zipfile


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=workspace / "v6_investigation/deliverables/frankenml_solution_v6.zip")
    parser.add_argument("--python-dir", type=Path, default=workspace / "v6_investigation/venv/bin")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "v6_root_only")
    args = parser.parse_args()
    target = args.output_dir.resolve()
    target.mkdir(parents=True, exist_ok=False)
    copied, skipped = [], []
    with zipfile.ZipFile(args.zip) as archive:
        if archive.testzip() is not None:
            raise ValueError("Input ZIP CRC check failed")
        for item in archive.infolist():
            name = item.filename
            root_file = (not item.is_dir() and len(PurePosixPath(name).parts) == 1
                         and "/" not in name and "\\" not in name
                         and (name.endswith(".py") or name == "requirements.txt"))
            if root_file:
                (target / name).write_bytes(archive.read(item))
                copied.append(name)
            else:
                skipped.append(name)
    (target / "task.md").write_text("# Packaging reproduction\nPredict target and save submission.csv here.\n", encoding="utf-8")
    env = {
        "PATH": str(args.python_dir.resolve()) + os.pathsep + os.defpath,
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    command = ["python3", "solution.py", "task.md"]
    started = time.monotonic()
    result = subprocess.run(command, cwd=target, env=env, capture_output=True, text=True, timeout=30)
    wall = time.monotonic() - started
    (target / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (target / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    report = {
        "source_zip": str(args.zip.resolve()),
        "source_zip_sha256": hashlib.sha256(args.zip.read_bytes()).hexdigest(),
        "copy_rule": "Only root .py files and root requirements.txt",
        "command": command,
        "cwd": str(target),
        "python_dir": str(args.python_dir.resolve()),
        "environment_keys": sorted(env),
        "PYTHONPATH_present": "PYTHONPATH" in env,
        "external_llm_calls": 0,
        "copied_files": copied,
        "skipped_archive_members": skipped,
        "returncode": result.returncode,
        "wall_seconds": wall,
        "submission_created": (target / "submission.csv").exists(),
        "expected_missing_frankenml": "ModuleNotFoundError: No module named 'frankenml'" in result.stderr,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "scope": "Local reproduction of the newly supplied copy rule; not a platform log or proof of every previous score's cause.",
    }
    (target / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if result.returncode == 0 or not report["expected_missing_frankenml"]:
        raise RuntimeError("The expected packaging failure was not reproduced")


if __name__ == "__main__":
    main()
