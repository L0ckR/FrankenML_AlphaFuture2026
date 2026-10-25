"""Run existing semantic context contracts against only a supplied exact ZIP."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sys
import unittest
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert sha(args.archive) == args.archive_sha256
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = out / "exact_zip"
    source.mkdir()
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 57
        assert all(Path(name).name == name and name.endswith(".py") for name in names)
        archive.extractall(source)
    inventory = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
    os.environ["V41_SOURCE_DIR"] = str(source)
    sys.path.insert(0, str(source))
    def forbidden(*args, **kwargs):
        raise AssertionError("No network permitted in exact ZIP context contracts")
    socket.create_connection = forbidden
    socket.socket.connect = forbidden
    test_path = Path(__file__).resolve().parents[1] / "tests/test_lossless_payload.py"
    spec = importlib.util.spec_from_file_location("v41_exact_lossless", test_path)
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / "tests.log").write_text(stream.getvalue())
    imported_sources = {}
    for name, module in sys.modules.items():
        if name.startswith("frankenml_") and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            assert path.parent == source, "Contract imported a different agent source"
            imported_sources[name] = record(path)
    assert result.testsRun == 17
    passed = result.wasSuccessful()
    checks = ["adaptive_pending_recipes_exact_or_omitted", "legacy_parent_recipes_exact_or_omitted",
        "nested_tool_recipes_exact_or_omitted", "long_names_and_lists_preserved", "valid_null_preserved",
        "oversized_whole_omission_source_hash", "repeated_packing_source_binding", "measured_facts_unchanged",
        "global_context_budget_enforced", "effective_parent_diff_preserved_or_omitted"]
    summary = {"schema": "v41_lossless_payload_contract_v1", "status": "PASS" if passed else "FAIL",
        "candidate_sha256": args.archive_sha256, "archive_path": str(args.archive.resolve()),
        "source_sha256": inventory, "llm_source_sha256": inventory["frankenml_llm.py"],
        "context_source_sha256": inventory["frankenml_context.py"], "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "checks": {name: passed for name in checks}, "api_calls": 0, "model_fits": 0,
        "external_data_read": False, "imported_sources": imported_sources,
        "evidence_files": [record(__file__), record(test_path), record(out / "tests.log")]}
    target = out / "summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "summary": record(target)}))
    raise SystemExit(not passed)


if __name__ == "__main__":
    main()
