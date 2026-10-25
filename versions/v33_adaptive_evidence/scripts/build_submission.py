#!/usr/bin/env python3
"""Build the platform's flat ZIP using only the Python standard library.

Run from any directory: python3 /path/to/repo/scripts/build_submission.py
The repository may contain directories; the submission must contain none.
V33 always contains Python files only; the organizer dependency list is still verified.
This builder packages already-flat sources. It never rewrites Python imports,
installs dependencies, imports the agent, or calls an LLM.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_ZIP_BYTES = 100_000_000
REQUIREMENTS_SHA256 = "9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6"
ZIP_TIMESTAMP = (2026, 10, 20, 0, 0, 0)
SOURCE_FILES = (
    "frankenml_config.py", "frankenml_data.py", "frankenml_domain.py", "frankenml_engine.py",
    "frankenml_ensemble.py", "frankenml_features.py", "frankenml_hypotheses.py",
    "frankenml_journal.py", "frankenml_llm.py", "frankenml_llm_vocabulary.py",
    "frankenml_metrics.py", "frankenml_models.py", "frankenml_paths.py",
    "frankenml_providers.py", "frankenml_sandbox.py", "frankenml_search.py",
    "frankenml_submission_state.py", "frankenml_supervised_features.py",
    "frankenml_worker.py", "solution.py",
    "frankenml_text.py", "frankenml_special_models.py",
    "frankenml_tabm.py", "frankenml_tabm_vendor.py",
    "frankenml_diagnostics.py", "frankenml_candidates.py", "frankenml_research.py",
    "frankenml_ranking.py", "frankenml_anomaly.py",
    "frankenml_validation.py", "frankenml_skills.py", "frankenml_ambiguity.py", "frankenml_context.py",
    "frankenml_exploration.py", "frankenml_fitted_transforms.py", "frankenml_evidence_memory.py",
    "frankenml_decisions.py", "frankenml_confirmation.py",
    "frankenml_cleaning.py", "frankenml_classical.py",
    "frankenml_tuning.py",
    "frankenml_threads.py", "frankenml_llm_recovery.py", "frankenml_request_policy.py",
    "frankenml_sequential.py", "frankenml_sequential_validation.py",
    "frankenml_screening.py", "frankenml_screening_runtime.py",
    "frankenml_context_budget.py", "frankenml_qwen_tokens.py", "frankenml_qwen_vocab.py",
    "frankenml_secondary_budget.py", "frankenml_transfer_tools.py", "frankenml_ensemble_tools.py", "frankenml_oof.py", "frankenml_stacking.py",
)


EXCLUDED_SOURCE_FILES = frozenset({"frankenml_async.py", "frankenml_harness.py"})


class BuildError(ValueError):
    """The source tree or resulting submission violates the build contract."""


def _regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"Expected a regular non-symlink file: {path}")
    return path.read_bytes()


def _check_module(module: str, available: set[str], filename: str) -> None:
    if module == "frankenml" or module.startswith("frankenml."):
        raise BuildError(f"{filename}: old package import is not flat: {module}")
    if module.startswith("frankenml_") and module not in available:
        raise BuildError(f"{filename}: missing local module: {module}")


def _check_python(filename: str, contents: bytes, available: set[str]) -> None:
    try:
        tree = ast.parse(contents, filename=filename)
    except (SyntaxError, ValueError) as exc:
        raise BuildError(f"Invalid Python source {filename}: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                raise BuildError(f"{filename}: relative imports require a package")
            _check_module(node.module or "", available, filename)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name, available, filename)
        elif isinstance(node, (ast.List, ast.Tuple)):
            # Entry points started with [python, '-m', '<module>', ...].
            for previous, current in zip(node.elts, node.elts[1:]):
                if (isinstance(previous, ast.Constant) and previous.value == "-m"
                        and isinstance(current, ast.Constant)
                        and isinstance(current.value, str)):
                    _check_module(current.value, available, filename)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else "")
            if name in {"import_module", "__import__"}:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    _check_module(argument.value, available, filename)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Includes the generated trial_program.py template.
            for match in re.finditer(
                    r"\b(?:from|import)\s+(frankenml(?:[._][A-Za-z_]\w*)*)", node.value):
                _check_module(match.group(1), available, filename)
            if re.search(r"\bfrankenml\.[A-Za-z_]", node.value):
                raise BuildError(f"{filename}: stale package name in a string")


def collect_sources(project_root: Path) -> dict[str, bytes]:
    project_root = Path(project_root).resolve()
    source = project_root / "src"
    if source.is_symlink() or not source.is_dir():
        raise BuildError(f"Missing regular source directory: {source}")
    expected = set(SOURCE_FILES)
    for entry in source.iterdir():
        if entry.name == "__pycache__" and entry.is_dir() and not entry.is_symlink():
            continue
        if entry.name in EXCLUDED_SOURCE_FILES and entry.is_file() and not entry.is_symlink():
            continue
        if entry.name not in expected or entry.is_symlink() or not entry.is_file():
            raise BuildError(f"Unexpected or nested source entry: {entry}")
    files = {name: _regular_file(source / name) for name in SOURCE_FILES}
    available = {Path(name).stem for name in SOURCE_FILES}
    for name, contents in files.items():
        _check_python(name, contents, available)
    requirements = _regular_file(project_root / "requirements.txt")
    original = _regular_file(project_root / "official" / "requirements.txt")
    if requirements != original:
        raise BuildError("Root requirements.txt differs from official/requirements.txt")
    if hashlib.sha256(original).hexdigest() != REQUIREMENTS_SHA256:
        raise BuildError("requirements.txt is not the provided original dependency list")
    files["requirements.txt"] = requirements
    return files


def verify_archive(path: Path, files: dict[str, bytes], max_bytes: int) -> None:
    size = path.stat().st_size
    if size > max_bytes:
        raise BuildError(f"Submission ZIP is {size} bytes; limit is {max_bytes}")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if sorted(x.filename for x in members) != sorted(files):
            raise BuildError("Submission contains missing, unexpected or duplicate members")
        for member in members:
            if (member.is_dir() or "/" in member.filename or "\\" in member.filename
                    or member.filename in {".", ".."}
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise BuildError(f"Submission member is not a flat regular file: {member.filename}")
            if archive.read(member) != files[member.filename]:
                raise BuildError(f"Submission differs from source: {member.filename}")
        if archive.testzip() is not None:
            raise BuildError("Submission failed its ZIP CRC check")


def build_submission(project_root: Path = PROJECT_ROOT, output: Path | None = None,
                     max_bytes: int = MAX_ZIP_BYTES, *, python_only: bool = True) -> dict[str, object]:
    project_root = Path(project_root).resolve()
    requested_output = Path(output) if output is not None else (
        project_root / "dist" / "frankenml_solution_v33_adaptive_evidence_candidate_flat.zip")
    if requested_output.is_symlink():
        raise BuildError("Refusing to overwrite a symlink output")
    output = requested_output.resolve()
    protected = {project_root / "requirements.txt", project_root / "official" / "requirements.txt"}
    if output in protected or output.is_relative_to(project_root / "src"):
        raise BuildError("Output must not overwrite or pollute the source tree")
    if not python_only:
        raise BuildError("V33 submission must contain Python files only")
    files = collect_sources(project_root)
    if python_only:
        # Dependencies are provisioned by the organizer. Still verify their
        # exact repository contract above, but submit Python sources only.
        files.pop("requirements.txt")
        if any(not name.endswith(".py") for name in files):
            raise BuildError("Python-only submission contains a non-Python member")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".submission-", suffix=".zip",
                                         dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9) as archive:
            for name, contents in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED,
                                 compresslevel=9)
        verify_archive(temporary, files, max_bytes)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        size = temporary.stat().st_size
        os.replace(temporary, output)
        temporary = None
        return {"path": str(output), "files": len(files), "bytes": size, "sha256": digest}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="Output ZIP; relative paths use the current working directory")
    parser.add_argument("--python-only", action="store_true", default=True,
                        help="Include only flat .py files; verify but do not include requirements.txt")
    args = parser.parse_args(argv)
    try:
        result = build_submission(output=args.output, python_only=args.python_only)
    except (BuildError, OSError, zipfile.BadZipFile) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        return 1
    print(f"Created: {result['path']}")
    print(f"Root files: {result['files']}; bytes: {result['bytes']}")
    print(f"SHA256: {result['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
