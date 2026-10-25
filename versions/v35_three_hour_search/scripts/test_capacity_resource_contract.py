"""JSON-only capacity diagnostics retain strict physical-fit identities."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from versions.v35_three_hour_search.scripts import audit_v35_tool_reader as audit
import test_v32_capacity_audit as fixture_module


class CapacityResourceContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="v35_capacity_metadata_")
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        binding = patch.object(fixture_module.audit, "V32_ARCHIVE_SHA256", fixture_module.ARCHIVE)
        binding.start(); self.addCleanup(binding.stop)

    def fixture(self, change=None):
        _, _, pair = fixture_module.capacity_fixture(self.path)
        row = pair["evaluations"]["baseline"][0]
        path = self.path / "research_fits" / row["fit_trial_id"] / "evidence.json"
        fit = json.loads(path.read_text())
        # Same finite duration, distinct but legitimate JSON number types.
        cap = int(row["execution_identity"]["time_cap_seconds"])
        row["execution_identity"]["time_cap_seconds"] = cap
        fit["execution_settings"]["time_cap_seconds"] = float(cap)
        if change:
            change(row, fit)
        row["execution_identity_sha256"] = audit.canonical_sha(row["execution_identity"])
        row["source_record_sha256"] = audit.canonical_sha(fit)
        fixture_module.write(path, fit)
        results = json.loads((self.path / "research_results.json").read_text())
        fixture_module.write(self.path / "research_results.json", [results[0], pair])
        before = {str(p): p.read_bytes() for p in self.path.rglob("*") if p.is_file()}
        original = fixture_module.legacy_pipeline(self.path)
        raw = copy.deepcopy(original)
        result = audit.supplement_research_audit(original, self.path, archive_sha256=audit.V32_ARCHIVE_SHA256)
        self.assertEqual(original, raw)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.path.rglob("*") if p.is_file()})
        return result

    def test_equal_numeric_duration_is_truthful_ineligible_capacity_evidence(self):
        result = self.fixture()
        self.assertTrue(result["research_audit"]["passed"], result["research_audit"])
        proof = audit.audit_run(self.path, archive_sha256=audit.V32_ARCHIVE_SHA256)
        self.assertFalse(proof["whole_recipe_admission"]["verified_own_admission"])

    def test_changed_duration_and_integer_resources_fail_even_with_coherent_hashes(self):
        for key, value in (("time_cap_seconds", 40.5), ("time_cap_seconds", "40"),
                           ("time_cap_seconds", True), ("time_cap_seconds", 0),
                           ("threads", 2), ("threads", 1.0), ("memory_mb", 1024.0), ("seed", True)):
            with self.subTest(key=key, value=value):
                result = self.fixture(lambda row, fit: fit["execution_settings"].__setitem__(key, value))
                self.assertFalse(result["research_audit"]["passed"])

    def test_completion_cache_and_source_contract_fail(self):
        changes = {
            "completion": lambda row, fit: row["completion_evidence"].__setitem__("complete", True),
            "cache": lambda row, fit: row.__setitem__("cached_fit", True),
            "physical_deadline_missing": lambda row, fit: fit["metadata"].pop("cooperative_deadline_reached"),
            "training_incomplete": lambda row, fit: fit.__setitem__("training_completed", False),
            "split": lambda row, fit: fit.__setitem__("split_hash", "wrong_split"),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                result = self.fixture(change)
                self.assertFalse(result["research_audit"]["passed"])


if __name__ == "__main__":
    unittest.main()
