"""Build a separate transport-only candidate; never overwrite a release."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "versions/v41_rev9_openrouter_reasoning"
PARENT = ROOT / "submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip"
PARENT_SHA = "cd505d5f49312aecacb42e94b33d4a73ddede34839b9289425aaa90b66cfa197"
OUT = ROOT / "submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    if sha(PARENT.read_bytes()) != PARENT_SHA:
        raise ValueError("Parent archive differs from the reviewed release")
    if OUT.exists() or (HERE / "release.json").exists():
        raise FileExistsError("Release already exists; do not replace it")
    files = {p.name: p.read_bytes() for p in (HERE / "src").glob("*.py")}
    with zipfile.ZipFile(PARENT) as archive:
        if len(files) != 57 or set(files) != set(archive.namelist()):
            raise ValueError("Flat Python inventory changed")
        changed = sorted(name for name, value in files.items() if archive.read(name) != value)
    if changed != ["frankenml_llm.py", "frankenml_providers.py"]:
        raise ValueError("Unexpected changes outside provider transport and its telemetry")
    available = {Path(name).stem for name in files}
    for name, value in files.items():
        tree = ast.parse(value, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    raise ValueError("Relative import in flat archive")
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            if any(module.startswith("frankenml_") and module not in available for module in modules):
                raise ValueError("Missing local module")
    with zipfile.ZipFile(OUT, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, value)
    with zipfile.ZipFile(OUT) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != 57:
            raise ValueError("Invalid archive")
        if any(archive.read(name) != value for name, value in files.items()):
            raise ValueError("Archive differs from source")
    report = {
        "schema": "v41_rev9_openrouter_transport_candidate_v1",
        "status": "candidate_pending_live_openrouter_validation",
        "archive": str(OUT), "archive_sha256": sha(OUT.read_bytes()),
        "parent_archive": str(PARENT), "parent_sha256": PARENT_SHA,
        "flat_python_files": len(files), "changed_files": changed,
        "files": {name: sha(value) for name, value in sorted(files.items())},
        "model_math_engine_splits_selection_refit_unchanged": True,
        "prior_fit_evidence_is_historical_not_fresh_rev9_training": True,
        "reasoning_default": "medium, provisional; not an empirically selected winner",
        "live_openrouter_calls": 0, "new_ml_fits": 0, "outer_data_read": False,
        "promoted_submission": False,
        "qualifier_note": "Historical V41 qualifiers bind older archives and MiMo wire; they do not qualify this candidate.",
        "scope": "Exact OpenRouter/Qwen capability, reasoning-on effort control, native JSON object requests and truthful metadata. Endpoint/model/key still supplied by the platform.",
    }
    with (HERE / "release.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("archive", "archive_sha256", "flat_python_files", "status")}))


if __name__ == "__main__":
    main()
