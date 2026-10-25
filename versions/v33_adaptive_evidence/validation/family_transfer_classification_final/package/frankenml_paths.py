"""Standard-library task paths shared by the loader and CLI supervisor.

Paths are local POSIX paths relative to task.md unless explicitly absolute.
No environment expansion, network lookup, or search outside the task tree is
performed. Explicit paths and local file symlinks may resolve outside that tree.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
from collections.abc import Mapping


INPUT_FILENAMES = ("train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv")
_CSV_TOKEN = re.compile(
    r'''`([^`\r\n]+?\.csv)`|"([^"\r\n]+?\.csv)"|'([^'\r\n]+?\.csv)'|'''
    r'''([^\s`"'<>\[\](){},;:=]+\.csv)(?![\w])''', re.IGNORECASE,
)
_OUTPUT_PREFIX = re.compile(
    r"(?:\b(?:output|submission|predictions?|results?)(?:[ _-]+(?:file|path|csv))?"
    r"\s*(?:[:=]|\b(?:is|to|at|in|as)\b)\s*"
    r"|\b(?:save|write|export|store)\s+(?:(?:the|your|final|test)\s+)*"
    r"(?:(?:predictions?|results?|output|submission)\s*)?"
    r"(?:(?:to|as|in|into)\s*)?(?:(?:a|the)\s+)?(?:file\s*)?"
    r"|\b(?:выходн\w*\s+(?:файл\w*|пут\w*)|файл\w*\s+(?:с\s+)?"
    r"(?:результат\w*|ответ\w*|предсказан\w*|прогноз\w*)|результат\w*|ответ\w*)"
    r"\s*[:=—-]\s*"
    r"|\b(?:сохран\w*|запиш\w*|записа\w*|выгруз\w*|экспортир\w*)\s+"
    r"(?:(?:итогов\w*|тестов\w*|ваш\w*)\s+)?"
    r"(?:(?:результат\w*|ответ\w*|предсказан\w*|прогноз\w*)\s+)?"
    r"в\s+(?:файл\s*)?)$", re.IGNORECASE,
)
_OUTPUT_HEADING = re.compile(
    r"\b(?:output|submission|results?|predictions?|результат\w*|ответ\w*|выходн\w*)\b",
    re.IGNORECASE,
)


def _tokens(text: str):
    for match in _CSV_TOKEN.finditer(text):
        value = next(group for group in match.groups() if group is not None)
        yield value.strip().replace("\\", "/"), match.start(), match.end()


def _local_path(task_dir: Path, token: str) -> Path:
    if "\x00" in token or token.startswith("//") or "://" in token:
        raise ValueError(f"Expected a local file path, got {token!r}.")
    if re.match(r"^[A-Za-z]:/", token):
        raise ValueError(f"Expected a POSIX file path, got {token!r}.")
    candidate = Path(token)
    return (candidate if candidate.is_absolute() else task_dir / candidate).resolve()


def resolve_input(task_dir: Path, description: str, basename: str) -> Path:
    """Prefer existing explicit declarations; otherwise search this task tree.

    Directory symlinks are followed only for an explicit path, never during the
    fallback walk. Local file symlinks in the task tree are valid input entries.
    """
    task_dir = Path(task_dir).resolve()
    declared = []
    qualified = False
    for token, _, _ in _tokens(description):
        if Path(token).name != basename or "/" not in token:
            continue
        qualified = True
        candidate = _local_path(task_dir, token)
        if candidate.is_file():
            declared.append(candidate)
    existing = sorted(set(declared))
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise ValueError(f"Several declared {basename} inputs exist: {existing}.")
    direct = task_dir / basename
    if not qualified and direct.is_file():
        return direct.resolve()
    matches = set()
    for directory, _, files in os.walk(task_dir, followlinks=False):
        if basename in files:
            candidate = Path(directory) / basename
            if candidate.is_file():
                matches.add(candidate.resolve())
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {basename} inside {task_dir}; found {len(matches)}.")
    return next(iter(matches))


def resolve_inputs(task_dir: Path, description: str) -> dict[str, Path]:
    return {name: resolve_input(task_dir, description, name) for name in INPUT_FILENAMES}


def resolve_output_path(task_path: Path, description: str | None = None,
                        input_paths: Mapping[str, Path] | None = None) -> Path:
    """Resolve simple RU/EN CSV output declarations, with the old default.

    Qualified submission.csv declarations are explicit even without a label.
    A bare submission.csv reference is an alias when a qualified version is
    declared. Other conflicting output declarations fail instead of guessing.
    The loader supplies all resolved inputs. The supervisor checks inputs that
    already exist; missing-input errors remain the loader's responsibility.
    """
    task_path = Path(task_path).resolve()
    task_dir = task_path.parent
    if description is None:
        description = task_path.read_text(encoding="utf-8-sig")
    declarations = []
    output_section = False
    previous_line = ""
    for line in description.splitlines():
        if re.match(r"^\s*#{1,6}\s", line):
            output_section = bool(_OUTPUT_HEADING.search(line))
        last_end = 0
        for token, start, end in _tokens(line):
            prefix = line[last_end:start].replace("*", "").strip()
            if not prefix and previous_line.rstrip().endswith(":"):
                prefix = previous_line.replace("*", "").strip()
            qualified_submission = Path(token).name == "submission.csv" and "/" in token
            labelled = bool(_OUTPUT_PREFIX.search(prefix + " "))
            section_file = output_section and bool(re.fullmatch(r"(?:[-+]\s*)?(?:файл|file)\s*:? *", prefix, re.I))
            if qualified_submission or labelled or section_file:
                declarations.append((token, _local_path(task_dir, token)))
            last_end = end
        if line.strip():
            previous_line = line
    if any(Path(token).name == "submission.csv" and "/" in token for token, _ in declarations):
        declarations = [(token, path) for token, path in declarations if token != "submission.csv"]
    destinations = sorted({path for _, path in declarations})
    if len(destinations) > 1:
        raise ValueError(f"Several CSV output paths are declared: {destinations}.")
    destination = destinations[0] if destinations else (task_dir / "submission.csv").resolve()
    if input_paths is None:
        input_paths = {}
        for name in INPUT_FILENAMES:
            try:
                input_paths[name] = resolve_input(task_dir, description, name)
            except FileNotFoundError:
                pass
    for name, path in input_paths.items():
        path = Path(path).resolve()
        if destination == path or (destination.exists() and path.exists() and os.path.samefile(destination, path)):
            raise ValueError(f"Output path would overwrite input {name}: {destination}.")
    return destination


def profile_input_path(path: Path, task_dir: Path) -> str:
    """Keep historical relative metadata; explicitly external files stay absolute."""
    path, task_dir = Path(path).resolve(), Path(task_dir).resolve()
    return str(path.relative_to(task_dir)) if path.is_relative_to(task_dir) else str(path)
