"""The final source-bound audit must work from a clean detached interpreter."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


class DetachedAuditTests(unittest.TestCase):
    def test_changed_historical_import_fails_before_execution(self):
        path = ROOT / "versions/v36_component_quality/scripts/resource_contract.py"
        spec = importlib.util.spec_from_file_location("_v36_resource_import_test", path)
        resource = importlib.util.module_from_spec(spec); spec.loader.exec_module(resource)
        original = Path.read_bytes
        changed = ROOT / "scripts/audit_v29_tools.py"
        def altered(path):
            value = original(path)
            return value + b"\n# changed historical source\n" if path == changed else value
        with patch.object(Path, "read_bytes", altered):
            with self.assertRaisesRegex(ValueError, "pinned_metadata_import_changed:audit_v29_tools"):
                resource.load_pinned_v30_reader()

    def test_final_bound_readers_and_actual_refit_metadata_from_hostile_cwd(self):
        code = r'''
import importlib.util, json, socket, sys
from pathlib import Path
root = Path(sys.argv[1])
def blocked(*args, **kwargs):
    raise RuntimeError("provider_or_network_call_forbidden")
socket.socket.connect = blocked
spec = importlib.util.spec_from_file_location("_detached_v36_qualifier", root / "scripts/audit_v36_tools.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
audit.verify_dependencies()
digest = audit.ARCHIVE_SHA256["v36"]
tools = audit.private_tools(digest)
base, modern, legacy = tools._readers(digest)
assert base._v35_physical_contract["replacement_count"] == 1
archive = root / "submissions/frankenml_solution_v36_component_quality_candidate_flat.zip"
fixture = root / "versions/v36_component_quality/validation/real_fit_003"
verification = json.loads((fixture / "verification.json").read_text())
assert verification["passed"] and verification["archive_sha256"] == digest
consumer = audit.consumer_module()
proofs = []
for state_path in sorted(fixture.glob("*/task/frankenml_runs/*/submission_state.json")):
    work = state_path.parent
    state = consumer.strict_json(state_path.read_text())
    primary = consumer.strict_json((work / "trials" / state["members"][0]["trial_id"] / "evidence.json").read_text())
    proof = audit.component_publication_audit(work, state,
        primary_split_hash=primary["split_hash"], strict_json=consumer.strict_json)
    assert proof["passed"], proof
    assert state["source"] == "full_data_refit" and state["full_refit_complete"] is True
    proofs.append(proof)
assert len(proofs) == 10
positive = next((fixture / "whole_blend_positive/task/frankenml_runs").iterdir())
negative = next((fixture / "whole_blend_negative/task/frankenml_runs").iterdir())
ensemble, tool, atomic = audit.audit_tool_metadata(positive, archive, digest)
assert ensemble["integrity"]["passed"] and atomic["integrity"]["passed"]
assert atomic["selected_atomic_ids"]
assert tool["integrity"] == {"passed": False, "errors": [{"reason": "missing_required_evidence", "file": "report.json"}]}
rejected = audit.audit_tool_metadata(negative, archive, digest)
assert all(record["integrity"]["passed"] is False for record in rejected)
try:
    audit.private_tools("89e68d46e41dee54d0993c327710a7b59642d187b7fc6e915b093612539f6631")
except ValueError:
    pass
else:
    raise AssertionError("old_archive_aliased_to_v36")
print(json.dumps({"passed": True, "actual_refit_publications": len(proofs),
    "positive_atomic_proof": True, "raw_missing_report_fail_retained": True,
    "negative_incomplete_harness_not_qualified": True, "new_models_fitted": 0,
    "provider_calls": 0, "full_live_qualification_claim": False}))
'''
        with tempfile.TemporaryDirectory(prefix="v36_audit_hostile_cwd_") as temporary:
            for name in ("audit_v30_tools", "audit_v29_tools", "audit_v27_ensembles", "resource_contract"):
                (Path(temporary) / (name + ".py")).write_text("raise RuntimeError('untrusted_import_used')\n")
            env = os.environ.copy(); env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], cwd=temporary,
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
