#!/usr/bin/env python3
"""Retain compact, credential-screened run evidence without input/model arrays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


PATTERNS = [re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
            re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
            re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/-]{20,}")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def export(task: Path, output: Path):
    task = task.resolve()
    report_file = task / "frankenml_report.json"
    report = json.loads(report_file.read_text())
    work = Path(report["run_directory"]).resolve()
    if not work.is_relative_to(task) or report.get("status") != "completed":
        raise ValueError("Only a completed run inside its task may be exported")
    sources = {"report.json": report_file, "runtime.json": task / "frankenml_runtime.json",
               **{name: work / name for name in ("trials.json", "refits.json", "llm_events.jsonl", "events.jsonl")}}
    for path in sorted((work / "trials").glob("*/features.py")):
        if path.stat().st_size > 16000:
            raise ValueError("Generated module exceeds the executor source limit")
        sources[f"generated/{path.parent.name}.py"] = path
    contents, flagged = {}, []
    for name, path in sources.items():
        if not path.is_file():
            continue
        content = path.read_bytes()
        text = content.decode("utf-8")
        if any(pattern.search(text) for pattern in PATTERNS):
            flagged.append(name)
            continue
        if name in {"trials.json", "refits.json"}:
            rows = json.loads(text)
            for row in rows:
                row.pop("path", None)
                row.pop("execution", None)
            content = (json.dumps(rows, indent=2, ensure_ascii=False) + "\n").encode()
        contents[name] = (content, path)
    if flagged:
        # Names only: never print a matching credential or surrounding text.
        return {"exported": False, "credential_pattern_files": sorted(flagged)}
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "run_id": report["run_id"], "exported": True,
                "source_task": str(task), "credential_pattern_files": [],
                "included": "Report/runtime, measured trials/refits, provider and engine events, bounded generated feature source",
                "omitted": "All input tables, labels, arrays, predictions, fitted models, provider config, raw process stdout/stderr; execution/path fields removed from compact trial records",
                "credential_scan_limit": "Common credential patterns only; exact-key verification is a separate root audit",
                "files": {}}
    for name, (content, source) in contents.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace different evidence: {name}")
        path.write_bytes(content)
        manifest["files"][name] = {"bytes": len(content), "sha256": sha(content),
                                    "source_sha256": sha(source.read_bytes()),
                                    "source_relative_to_task": str(source.relative_to(task))}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"exported": True, "files": len(contents), "bytes": sum(len(item[0]) for item in contents.values()),
            "credential_pattern_files": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.task, args.output)
    print(json.dumps(result))
    return 0 if result["exported"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
