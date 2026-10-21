#!/usr/bin/env python3
"""Prepare a public task directory for the platform's exact launch command.

This command only builds and copies files. It does not install dependencies,
contact an LLM, train models, or overwrite an existing task directory.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shlex
import sys
import tempfile
import zipfile

# Also support runtimes that omit the script directory from sys.path.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPTS_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))
from build_submission import BuildError, PROJECT_ROOT, build_submission  # noqa: E402

TASK_DIRECTORIES = {"regression": "regression", "classification": "multiclass"}
DATA_FILES = ("train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv")


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"Expected an original regular file: {path}")
    return path.read_bytes()


def prepare_public_task(task: str, output: Path | None = None) -> Path:
    if task not in TASK_DIRECTORIES:
        raise BuildError(f"Unknown public task: {task}")
    requested = Path(output) if output is not None else PROJECT_ROOT / "runs" / task
    if requested.exists() or requested.is_symlink():
        raise BuildError(f"Output already exists; choose a new directory: {requested}")
    output = requested.resolve()
    official = PROJECT_ROOT / "official"
    relative_data = Path(TASK_DIRECTORIES[task]) / "participants"
    files: dict[str, bytes] = {
        "task.md": _read_regular_file(official / f"{task}_task.md"),
    }
    for name in DATA_FILES:
        relative = relative_data / name
        files[relative.as_posix()] = _read_regular_file(official / relative)

    # Build from current src rather than trust an old ZIP in dist/ or submissions/.
    with tempfile.TemporaryDirectory(prefix="frankenml-public-build-") as temporary:
        archive_path = Path(temporary) / "submission.zip"
        build_submission(output=archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir() or "/" in member.filename or "\\" in member.filename:
                    raise BuildError(f"Submission is not flat: {member.filename}")
                files[member.filename] = archive.read(member)

    # mkdir is exclusive: even a concurrent creator is never overwritten.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    for name, contents in files.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(contents)
        if hashlib.sha256(destination.read_bytes()).digest() != hashlib.sha256(contents).digest():
            raise BuildError(f"Copy verification failed: {destination}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(TASK_DIRECTORIES))
    parser.add_argument("--output", type=Path,
                        help="New task directory (default: <project>/runs/<task>)")
    args = parser.parse_args(argv)
    try:
        output = prepare_public_task(args.task, args.output)
    except (BuildError, OSError, zipfile.BadZipFile) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Prepared: {output}")
    root_files = sum(path.is_file() and path.name != "task.md" for path in output.iterdir())
    print(f"{root_files} root submission files, task.md, and 4 original CSV files copied and verified.")
    print("Run in the configured Python environment:")
    print(f"cd {shlex.quote(str(output))}")
    print("python3 solution.py task.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
