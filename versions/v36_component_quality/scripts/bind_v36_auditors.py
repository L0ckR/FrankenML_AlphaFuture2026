"""Prospectively bind new V36 readers to the reviewed final ZIP, before launch.

All archive/source and historical dependency checks precede any write. Old
auditors, frozen protocols and receipts are never modified or requalified.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assignment(source, name):
    matches = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if len(matches) != 1:
        raise ValueError("ambiguous_assignment:" + name)
    return matches[0]


def replace_assignment(source, name, value):
    node = assignment(source, name)
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [name + " = " + repr(value) + "\n"]
    return "".join(lines)


def bind(archive, expected_sha256, *, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    if archive.parent != root / "submissions" or "v36_" not in archive.name:
        raise ValueError("not_new_v36_archive")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256 or "") or digest(archive) != expected_sha256:
        raise ValueError("final_archive_hash_differs_from_reviewed_identity")
    for directory in (root / "experiments").glob("v36*/*"):
        if any(any(directory.glob(pattern)) for pattern in ("launch_intent*.json", "launch_started*.json",
                "launch_failed*.json", "provider_probe_started*.json", "all_phase_started*.json", "detached_launch*.json")):
            raise ValueError("v36_launch_already_registered")
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if len(names) != 56 or len(names) != len(set(names)) or any(
                Path(name).name != name or not name.endswith(".py") for name in names):
            raise ValueError("archive_not_exact_56_flat_python")
        inventory = {name: hashlib.sha256(zipped.read(name)).hexdigest() for name in names}
    src = root / "versions/v36_component_quality/src"
    if inventory != {path.name: digest(path) for path in src.glob("*.py")}:
        raise ValueError("archive_differs_from_reviewed_v36_sources")
    full = root / "scripts/audit_v36_tools.py"
    atomic = root / "scripts/audit_v36_atomic_ensemble.py"
    reader = root / "versions/v36_component_quality/scripts/audit_v36_tool_reader.py"
    resource = reader.with_name("resource_contract.py")
    original = {path: path.read_text() for path in (full, atomic, reader)}
    deps = ast.literal_eval(assignment(original[full], "DEPENDENCY_SHA256").value)
    owned = {str(path) for path in (atomic, reader, resource)}
    for name, expected in deps.items():
        if name not in owned and digest(name) != expected:
            raise ValueError("historical_dependency_changed:" + name)
    prepared = dict(original)
    prepared[reader] = replace_assignment(prepared[reader], "V32_ARCHIVE_SHA256", expected_sha256)
    prepared[reader] = replace_assignment(prepared[reader], "RESOURCE_CONTRACT_SHA256", digest(resource))
    prepared[atomic] = replace_assignment(prepared[atomic], "V36_ARCHIVE_SHA256", expected_sha256)
    prepared[atomic] = replace_assignment(prepared[atomic], "TOOL_READER_SHA256",
        hashlib.sha256(prepared[reader].encode()).hexdigest())
    source_pins = ast.literal_eval(assignment(prepared[atomic], "ATOMIC_SOURCE_SHA256").value)
    prepared[atomic] = replace_assignment(prepared[atomic], "ATOMIC_SOURCE_SHA256",
        {name: inventory[name] for name in source_pins})
    prepared[full] = replace_assignment(prepared[full], "ARCHIVE_SHA256", {"v36": expected_sha256})
    deps.update({str(path): hashlib.sha256(prepared[path].encode()).hexdigest() for path in (atomic, reader)})
    deps[str(resource)] = digest(resource)
    prepared[full] = replace_assignment(prepared[full], "DEPENDENCY_SHA256", deps)
    for path, value in prepared.items():
        ast.parse(value)
        if path.read_text() != original[path]:
            raise ValueError("auditor_changed_during_binding:" + path.name)
    if digest(archive) != expected_sha256 or inventory != {path.name: digest(path) for path in src.glob("*.py")}:
        raise ValueError("archive_or_source_changed_during_binding")
    for path, value in prepared.items():
        path.write_text(value)
    return {"archive": str(archive), "archive_sha256": expected_sha256,
        "qualifier_sha256": digest(full), "atomic_sha256": digest(atomic),
        "reader_sha256": digest(reader), "resource_sha256": digest(resource),
        "historical_dependencies_checked_before_writes": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(bind(args.archive, args.expected_sha256), indent=2))


if __name__ == "__main__":
    main()
