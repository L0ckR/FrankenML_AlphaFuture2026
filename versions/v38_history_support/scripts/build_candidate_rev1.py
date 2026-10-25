"""Build the isolated historical-support correction from the pinned V37 ZIP."""
from pathlib import Path
import ast
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "versions/v38_history_support"
BASE = ROOT / "submissions/frankenml_solution_v37_structured_transport_candidate_flat.zip"
OUT = ROOT / "submissions/frankenml_solution_v38_rev1_history_support_candidate_flat.zip"
BASE_SHA = "08fde29c40282d601238ac8984ffae0d2b18ecbfba072f4a6b77849cab68488c"
CHANGED = {"frankenml_models.py", "frankenml_supervised_features.py",
           "frankenml_context.py", "frankenml_research.py"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert sha(BASE.read_bytes()) == BASE_SHA
    assert not OUT.exists(), "Candidate exists; do not overwrite"
    with zipfile.ZipFile(BASE) as old:
        names = old.namelist()
        assert len(names) == len(set(names)) == 56
        assert all("/" not in n and n.endswith(".py") for n in names)
        payload = {n: (HERE / "src" / n).read_bytes() for n in names}
        changed = {n for n in names if old.read(n) != payload[n]}
        assert changed == CHANGED, changed
        for name, body in payload.items():
            ast.parse(body, filename=name)
        with zipfile.ZipFile(OUT, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(names):
                info = zipfile.ZipInfo(name, date_time=(2026, 10, 24, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payload[name])
    with zipfile.ZipFile(OUT) as archive:
        assert archive.testzip() is None
        assert {n: sha(archive.read(n)) for n in names} == {n: sha(payload[n]) for n in names}
    release = {
        "status": "candidate_built_pending_exact_archive_real_training_validation",
        "base_archive": str(BASE.relative_to(ROOT)), "base_sha256": BASE_SHA,
        "archive": str(OUT.relative_to(ROOT)), "archive_sha256": sha(OUT.read_bytes()),
        "flat_python_files": len(names), "changed_files": sorted(CHANGED),
        "files": {n: sha(payload[n]) for n in sorted(names)},
        "change": "Fit-defined no-warm-history residual fallback, persisted inference mode and explicit planner feedback.",
        "selection_guards_changed": False, "temporal_splits_changed": False,
        "provider_policy_changed": False, "default_family_changed": False,
        "three_hour_agent_launch": False, "outer_results_read": False,
        "licenses": "Existing license notices retained; no external article or repository code copied.",
        "limitations": ["Build validity does not establish quality.",
                       "Zero-support fallback is a correctness guard, not a general guarantee for scarce history.",
                       "Exact temporal fit, refit, serialization and functional proofs are required before launch."],
    }
    with (HERE / "release_rev1.json").open("x") as stream:
        json.dump(release, stream, indent=2); stream.write("\n")
    print(json.dumps({k: release[k] for k in ("archive", "archive_sha256", "changed_files", "flat_python_files")}))


if __name__ == "__main__":
    main()
