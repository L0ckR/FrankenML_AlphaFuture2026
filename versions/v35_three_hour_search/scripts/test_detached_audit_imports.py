"""Detached V35 metadata audits must not depend on repository PYTHONPATH."""
import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


class DetachedAuditImportTests(unittest.TestCase):
    def test_changed_pinned_import_rejected_before_execution(self):
        path = ROOT / "versions/v35_three_hour_search/scripts/resource_contract.py"
        spec = importlib.util.spec_from_file_location("_test_pinned_resource_contract", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        original = Path.read_bytes
        changed = ROOT / "scripts/audit_v29_tools.py"
        def modified_read(current):
            raw = original(current)
            return raw + b"\n# simulated changed dependency\n" if current == changed else raw
        with mock.patch.object(Path, "read_bytes", modified_read):
            with self.assertRaisesRegex(ValueError, "pinned_metadata_import_changed:audit_v29_tools"):
                module.load_pinned_v30_reader()

    def test_isolated_and_unrelated_working_directory(self):
        code = r'''
import importlib.util, json, sys
from pathlib import Path
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("_detached_v35_qualifier", root / "scripts/audit_v35_tools.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
audit.verify_dependencies()
sha = audit.ARCHIVE_SHA256["v35"]
tools = audit.private_tools(sha)
base, modern, legacy = tools._readers(sha)
assert base._v35_physical_contract["replacement_count"] == 1
archive = root / "submissions/frankenml_solution_v35_three_hour_search_candidate_flat.zip"
fixture = root / "versions/v35_three_hour_search/validation/exact_zip_whole_blend_001"
positive = next((fixture / "positive/task/frankenml_runs").iterdir())
negative = next((fixture / "negative/task/frankenml_runs").iterdir())
ensemble, tool, atomic = audit.audit_tool_metadata(positive, archive, sha)
assert ensemble["integrity"]["passed"] and atomic["integrity"]["passed"]
assert tool["integrity"] == {"passed": False, "errors": [{"reason": "missing_required_evidence", "file": "report.json"}]}
rejected = audit.audit_tool_metadata(negative, archive, sha)
assert all(row["integrity"]["passed"] is False for row in rejected)
print(json.dumps({"passed": True, "source_bound_readers": True,
 "positive_atomic_physical_proof": True, "positive_full_tool_missing_report_preserved": True,
 "negative_rejected": True, "fits": 0, "api_calls": 0}))
'''
        with tempfile.TemporaryDirectory(prefix="v35_detached_audit_") as directory:
            # These modules must never be imported, even with a hostile cwd.
            for name in ("audit_v30_tools", "audit_v29_tools", "audit_v27_ensembles", "resource_contract"):
                (Path(directory) / (name + ".py")).write_text("raise RuntimeError('untrusted_import_path_used')\n")
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], cwd=directory,
                env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
