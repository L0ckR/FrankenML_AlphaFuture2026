"""Build the reviewed transport-only candidate from the pinned V36 archive."""
from pathlib import Path
import ast
import hashlib
import json
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "versions/v37_structured_transport"
BASE = ROOT / "submissions/frankenml_solution_v36_component_quality_candidate_flat.zip"
OUT = ROOT / "submissions/frankenml_solution_v37_structured_transport_candidate_flat.zip"
EXPECTED_BASE = "1a3fe5fe4906dcac0a24189046eb629aa952f6481be81f05dc597b5926ee1a54"
CHANGED = {"frankenml_providers.py", "frankenml_llm.py"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert sha(BASE.read_bytes()) == EXPECTED_BASE
    assert not OUT.exists(), "Candidate already built; do not overwrite"
    review_path = ROOT / "experiments/v37_transport_research_20261024/implementation_review_003.json"
    review = json.loads(review_path.read_text())
    for entry in review["files"]:
        assert sha((ROOT / entry["path"]).read_bytes()) == entry["sha256"]
    with zipfile.ZipFile(BASE) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 56
        assert all("/" not in name and name.endswith(".py") for name in names)
        payload = {name: (HERE / "src" / name).read_bytes() for name in names}
        differences = {name for name in names if archive.read(name) != payload[name]}
        assert differences == CHANGED, differences
        for name, body in payload.items():
            ast.parse(body, filename=name)
        with zipfile.ZipFile(OUT, "x", compression=zipfile.ZIP_DEFLATED) as result:
            for name in sorted(names):
                info = zipfile.ZipInfo(name, date_time=(2026, 10, 24, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                result.writestr(info, payload[name])
    with zipfile.ZipFile(OUT) as archive:
        assert archive.testzip() is None
        assert {name: sha(archive.read(name)) for name in names} == {name: sha(payload[name]) for name in names}
    release = {
        "status": "candidate_transport_contract_verified_task_quality_unmeasured",
        "base_archive": str(BASE.relative_to(ROOT)), "base_sha256": EXPECTED_BASE,
        "archive": str(OUT.relative_to(ROOT)), "archive_sha256": sha(OUT.read_bytes()),
        "flat_python_files": len(names), "changed_files": sorted(CHANGED),
        "files": {name: sha(payload[name]) for name in sorted(names)},
        "implementation_review": str(review_path.relative_to(ROOT)),
        "implementation_review_sha256": sha(review_path.read_bytes()),
        "offline_tests_passed": review["tests_total"],
        "default_policy": "JSON object mode for exact MiMo Flash routes; preserve provider reasoning",
        "fast_json": "explicit opt-in, not recommended by current semantic acceptance evidence",
        "three_hour_agent_launch": False, "outer_results_read": False,
        "model_tools_or_selection_changed": False,
        "licenses": "All existing flat source license notices retained byte-for-byte except the two reviewed transport modules; no external method source added.",
        "limitations": ["JSON mode is not strict JSON Schema enforcement", "Timeout cause remains unknown", "Small replay sample is not a quality comparison", "Running V36 unchanged"],
    }
    with (HERE / "release.json").open("x") as handle:
        json.dump(release, handle, indent=2); handle.write("\n")
    print(json.dumps({key: release[key] for key in ["archive", "archive_sha256", "flat_python_files", "changed_files", "status"]}))


if __name__ == "__main__":
    main()
