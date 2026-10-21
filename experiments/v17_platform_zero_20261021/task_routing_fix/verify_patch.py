"""Apply the deferred patch only to a temporary exact-rev3 extraction.

No API, model fits, real CSV arrays, evaluator labels or production edits.
The only real-task inputs opened are eight Markdown descriptions + metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "submissions/frankenml_solution_v18_rev3_flat.zip"
MANIFEST = ROOT / "experiments/v18_rev3_full_budget_20261022/input_manifest.json"
EXPECTED_ARCHIVE = "9d84250104f060de0f0ee6aa362a43840dbfd1b06cdca885449ecfba8bfa8765"
EXISTING = [
    "test_task_routes_v12.TaskRouteTests.test_unsupervised_loader_ignores_annotation_and_needs_no_target",
    "test_task_routes_v12.TaskRouteTests.test_ndcg_aliases_and_explicit_linear_gain_rejection",
    "test_task_routes_v12.TaskRouteTests.test_query_identifiers_preserve_na_and_leading_zeros_but_reject_blank",
    "test_positive_class_v11.PositiveClassPunctuationTests",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def documents():
    result = []
    for name, kind, metric in [("official_classification", "classification", "macro_f1"),
                               ("official_regression", "regression", "rmse")]:
        path = ROOT / "official" / (name.removeprefix("official_") + "_task.md")
        result.append({"name": name, "path": str(path), "sha256": sha(path),
                       "description": path.read_text(encoding="utf-8-sig"),
                       "expected_task_type": kind, "expected_metric": metric})
    for case in json.loads(MANIFEST.read_text())["cases"]:
        meta = case["metadata"]
        path = Path(case["case_directory"]) / "task.md"
        if sha(path) != meta["task_sha256"]:
            raise ValueError("Frozen Markdown hash mismatch")
        result.append({"name": meta["name"], "path": str(path), "sha256": sha(path),
                       "description": path.read_text(), "expected_task_type": meta["task_type"],
                       "expected_metric": meta["metric"]})
    return result


def parse_worker(source):
    for key in list(os.environ):
        if key.startswith("FRANKEN_"):
            del os.environ[key]
    sys.path.insert(0, source)
    from frankenml_data import _infer_metric, _task_kind
    results = {}
    for doc in json.load(sys.stdin):
        metric = _infer_metric(doc["description"])
        results[doc["name"]] = {"metric": metric, "task_type": _task_kind(doc["description"], metric)}
    print(json.dumps(results))


def main(output_name="verification.json"):
    if Path(output_name).name != output_name:
        raise ValueError("Choose a new evidence filename inside this proposal directory")
    output = HERE / output_name
    if output.exists():
        raise SystemExit("Refusing to overwrite saved verification")
    if sha(ARCHIVE) != EXPECTED_ARCHIVE:
        raise ValueError("Expected exact frozen rev3 archive")
    docs = documents()
    protected = list((ROOT / "src").glob("*.py")) + [ARCHIVE, MANIFEST]
    before_hashes = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    environment = {k: v for k, v in os.environ.items() if not k.startswith("FRANKEN_")}
    result = {"scope": "off-production parser patch, pure parsing and synthetic loader tests only",
              "api_calls": False, "model_fits": False, "real_data_arrays_read": False,
              "outer_labels_read": False, "archive_sha256": sha(ARCHIVE),
              "patch_sha256": sha(HERE / "explicit_task_contract.patch"),
              "focused_tests_sha256": sha(HERE / "test_explicit_task_contract.py"),
              "verification_script_sha256": sha(Path(__file__)), "manifest_sha256": sha(MANIFEST),
              "documents": [{k: v for k, v in d.items() if k != "description"} for d in docs],
              "existing_test_selection": EXISTING,
              "existing_test_source_hashes": {n: sha(ROOT / "tests" / n) for n in
                                               ("test_task_routes_v12.py", "test_positive_class_v11.py")}}
    with tempfile.TemporaryDirectory(prefix="frankenml_deferred_route_fix_") as temporary:
        workspace = Path(temporary)
        source = workspace / "src"
        source.mkdir()
        tests = workspace / "tests"
        tests.mkdir()
        with zipfile.ZipFile(ARCHIVE) as archive:
            for name in archive.namelist():
                if Path(name).name != name:
                    raise ValueError("Only flat audited archives are supported")
                if name.endswith(".py"):
                    (source / name).write_bytes(archive.read(name))
        result["unpatched_source_sha256"] = sha(source / "frankenml_data.py")
        shutil.copy2(HERE / "test_explicit_task_contract.py", tests)
        for name in ("test_task_routes_v12.py", "test_positive_class_v11.py"):
            shutil.copy2(ROOT / "tests" / name, tests)
        environment["PYTHONPATH"] = os.pathsep.join([str(source), str(tests)])
        environment["PYTHONDONTWRITEBYTECODE"] = "1"

        def parse():
            run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--parse", str(source)],
                                 input=json.dumps(docs), text=True, capture_output=True,
                                 env=environment, cwd=workspace, check=True)
            return json.loads(run.stdout)

        def unit(names):
            run = subprocess.run([sys.executable, "-m", "unittest", "-v", *names],
                                 capture_output=True, text=True, env=environment, cwd=workspace)
            return {"returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr}

        result["before_parse"] = parse()
        result["before_focused_tests"] = unit(["test_explicit_task_contract"])
        subprocess.run(["git", "apply", "--check", str(HERE / "explicit_task_contract.patch")], cwd=workspace, check=True)
        subprocess.run(["git", "apply", str(HERE / "explicit_task_contract.patch")], cwd=workspace, check=True)
        result["patched_source_sha256"] = sha(source / "frankenml_data.py")
        result["after_parse"] = parse()
        result["after_focused_and_existing_tests"] = unit(["test_explicit_task_contract", *EXISTING])
    result["markdown_parsing_unchanged"] = result["before_parse"] == result["after_parse"]
    result["markdown_matches_declared_contract"] = all(
        result["after_parse"][d["name"]] == {"metric": d["expected_metric"], "task_type": d["expected_task_type"]}
        for d in docs)
    result["protected_source_archive_manifest_unchanged"] = all(sha(ROOT / p) == digest for p, digest in before_hashes.items())
    result["protected_before_hashes"] = before_hashes
    result["success"] = (result["before_focused_tests"]["returncode"] != 0 and
                         result["after_focused_and_existing_tests"]["returncode"] == 0 and
                         result["markdown_parsing_unchanged"] and result["markdown_matches_declared_contract"] and
                         result["protected_source_archive_manifest_unchanged"])
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"success": result["success"], "output": str(output), "sha256": sha(output)}))
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--parse":
        parse_worker(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "--output":
        main(sys.argv[2])
    else:
        main()
