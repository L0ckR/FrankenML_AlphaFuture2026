"""Metadata-only V36 qualification contracts; no model, API or outer reads."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


audit = load("_v36_full_auditor_test", ROOT / "scripts/audit_v36_tools.py")
binder = load("_v36_binder_test", ROOT / "versions/v36_component_quality/scripts/bind_v36_auditors.py")
atomic = load("_v36_atomic_test", ROOT / "scripts/audit_v36_atomic_ensemble.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False))
    return sha(path)


class ComponentPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.identity = "t001_aabbccdd"

    def fixture(self, full=True):
        identity = ("refit_" if full else "") + self.identity
        self.path = self.work / ("refits" if full else "trials") / identity / "evidence.json"
        row = {"trial_id": identity, "status": "ok", "worker_started": True,
            "training_started": True, "training_completed": True,
            "execution": {"status": "ok", "returncode": 0},
            "split_hash": "full_training" if full else "primary-split",
            "purpose": "full_refit" if full else "primary_search", "metadata": {},
            "worker_isolation": {"sandboxed": True, "filesystem_isolated": True, "network_isolated": True},
            "refit_completion": {"complete": True, "full_training_rows": True,
                "fit_capacity_complete": True, "cooperative_deadline_reached": False}}
        state = {"source": "full_data_refit" if full else "selected_validation_models",
            "trained_prediction": True, "full_refit_complete": full, "refits_successful": int(full),
            "members": [{"trial_id": self.identity, "weight": 1., "full_data_refit": full,
                "fit_evidence_sha256": save(self.path, row)}]}
        return row, state

    def check(self, row, state):
        state["members"][0]["fit_evidence_sha256"] = save(self.path, row)
        return audit.component_publication_audit(self.work, state,
            primary_split_hash="primary-split", strict_json=json.loads)

    def test_real_execution_contract_accepts_full_and_validation_sources(self):
        for full in (True, False):
            with self.subTest(full=full):
                row, state = self.fixture(full)
                proof = self.check(row, state)
                self.assertTrue(proof["passed"], proof)
                self.assertEqual(proof["verified"][0]["full_data_refit"], full)
                self.assertFalse(proof["historical_failures_waived"])

    def test_each_worker_flag_is_affirmative_not_truthy(self):
        for field in ("worker_started", "training_started", "training_completed"):
            for value in (None, False, 1, "true"):
                with self.subTest(field=field, value=value):
                    row, state = self.fixture(); row[field] = value
                    self.assertFalse(self.check(row, state)["passed"])

    def test_execution_must_be_exact_success_and_integer_zero(self):
        for value in ({}, {"status": "ok", "returncode": False}, {"status": "ok", "returncode": 0.},
                {"status": "ok", "returncode": 1}, {"status": "error", "returncode": 0}):
            with self.subTest(value=value):
                row, state = self.fixture(); row["execution"] = value
                self.assertFalse(self.check(row, state)["passed"])

    def test_split_purpose_identity_and_source_cannot_be_resealed(self):
        for full in (True, False):
            for field, value in (("split_hash", "other"), ("purpose", "secondary_validation"),
                    ("trial_id", "t002_ccddeeff")):
                with self.subTest(full=full, field=field):
                    row, state = self.fixture(full); row[field] = value
                    self.assertFalse(self.check(row, state)["passed"])
        row, state = self.fixture(); state["members"][0]["full_data_refit"] = False
        self.assertFalse(self.check(row, state)["passed"])

    def test_full_refit_requires_all_completion_flags(self):
        for field in ("complete", "full_training_rows", "fit_capacity_complete"):
            for value in (False, None, 1):
                with self.subTest(field=field, value=value):
                    row, state = self.fixture(); row["refit_completion"][field] = value
                    self.assertFalse(self.check(row, state)["passed"])
        row, state = self.fixture(); row.pop("refit_completion")
        self.assertFalse(self.check(row, state)["passed"])

    def test_nested_capacity_and_explicit_leakage_cannot_be_erased(self):
        for metadata in ({"members": [{"fit_capacity_complete": False}]},
                {"members": [{"nested": {"cooperative_deadline_reached": True}}]},
                {"validity": {"valid": False}}, {"outer_labels_used_for_fit": True},
                {"feature_isolation": {"input_contains_labels": True}}):
            with self.subTest(metadata=metadata):
                row, state = self.fixture(); row["metadata"] = metadata
                self.assertFalse(self.check(row, state)["passed"])

    def test_worker_isolation_failure_or_absence_rejected(self):
        for value in (None, {}, {"sandboxed": True, "filesystem_isolated": True, "network_isolated": False}):
            with self.subTest(value=value):
                row, state = self.fixture(); row["worker_isolation"] = value
                self.assertFalse(self.check(row, state)["passed"])
        row, state = self.fixture(); row["metadata"]["worker_isolation"] = {"network_isolated": False}
        self.assertFalse(self.check(row, state)["passed"])

    def test_selected_hash_invalid_weights_and_flags_fail(self):
        row, state = self.fixture(); state["members"][0]["fit_evidence_sha256"] = "0" * 64
        proof = audit.component_publication_audit(self.work, state, primary_split_hash="primary-split", strict_json=json.loads)
        self.assertFalse(proof["passed"])
        for value in (True, 0., -1., .4, "1"):
            row, state = self.fixture(); state["members"][0]["weight"] = value
            self.assertFalse(self.check(row, state)["passed"])
        row, state = self.fixture(); state["refits_successful"] = True
        self.assertFalse(self.check(row, state)["passed"])

    def test_only_selected_metadata_is_opened(self):
        row, state = self.fixture()
        original_read, original_bytes = Path.read_text, Path.read_bytes
        def allowed_text(path, *args, **kwargs):
            self.assertEqual(path, self.path)
            return original_read(path, *args, **kwargs)
        def allowed_bytes(path, *args, **kwargs):
            self.assertEqual(path, self.path)
            return original_bytes(path, *args, **kwargs)
        with patch.object(Path, "read_text", allowed_text), patch.object(Path, "read_bytes", allowed_bytes):
            result = audit.component_publication_audit(self.work, state,
                primary_split_hash="primary-split", strict_json=json.loads)
        self.assertTrue(result["passed"])


class StrictQualificationTests(unittest.TestCase):
    def test_exact_schema_supplement_preserves_unknown_and_repair_failures(self):
        raw = {"integrity": {"passed": False, "errors": [{"reason": "known_schema"},
            {"reason": "missing_repair_provenance"}, {"reason": "unknown_failure"}]}}
        before = copy.deepcopy(raw)
        result = audit.remove_exact_errors(raw, [{"reason": "known_schema"}], proof_passed=True, scope="fixture")
        self.assertEqual(raw, before)
        self.assertFalse(result["integrity"]["passed"])
        self.assertEqual(result["raw_before_v36_exact_schema_supplement"], before)
        self.assertEqual(result["integrity"]["errors"], before["integrity"]["errors"][1:])

    def test_missing_repair_source_is_still_fail(self):
        tools = SimpleNamespace(_readers=lambda _: (None, SimpleNamespace(), None),
            compact_payload_module=lambda *args, **kwargs: SimpleNamespace())
        proof = audit.repair_provenance_audit(
            [{"trial_id": "failed", "status": "error", "error": "explicit failure"}],
            [{"event": "repair_proposal", "failed_trial_id": "failed", "candidate": {}}],
            tools, "unused", {"trained_claim_replay": []})
        self.assertFalse(proof["passed"])
        self.assertIn({"reason": "missing_fresh_repair_audit", "failed_trial_id": "failed"}, proof["errors"])

    def test_selected_ancestry_missing_or_future_stays_fail(self):
        trial = {"trial_id": "child", "status": "ok", "worker_started": True,
            "training_completed": True, "candidate": {"parent_id": "missing"}}
        proof = audit.selected_ancestry_audit([trial], {"members": [{"trial_id": "child", "weight": 1.}]})
        self.assertFalse(proof["passed"])
        self.assertTrue(any(row["reason"] == "selected_ancestor_missing" for row in proof["errors"]))

    def test_component_gate_mandatory_and_no_legacy_failure_removed(self):
        value = {"checks": {"unknown_legacy_failure": False}, "v36_tools_audit": {
            "whole_recipe_admission": {"integrity": {"passed": True}}}}
        yes = {"passed": True}
        kwargs = dict(publication=yes, wire=yes, treatment=yes, ancestry=yes, repair=yes, sequential=yes,
            response_contract=yes, config_match=True, split_match=True, secondary_budget=yes)
        checks = audit.finalize_checks(value, **kwargs, component_publication={"passed": False})
        self.assertFalse(checks["component_publication_integrity"])
        self.assertFalse(checks["unknown_legacy_failure"])
        self.assertIn("component_publication_integrity", audit.REQUIRED_CHECKS)
        self.assertEqual(audit.ARCHITECTURES, {"v36": "sequential_v35"})


class BinderTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "versions/v36_component_quality/src"
        source.mkdir(parents=True)
        names = ["module_%02d.py" % index for index in range(56)]
        archive = root / "submissions/candidate_v36_fixture.zip"
        archive.parent.mkdir()
        with zipfile.ZipFile(archive, "w") as zipped:
            for name in names:
                (source / name).write_text("VALUE = 1\n")
                zipped.write(source / name, name)
        full = root / "scripts/audit_v36_tools.py"; full.parent.mkdir()
        atomic_path = full.with_name("audit_v36_atomic_ensemble.py")
        reader = source.parent / "scripts/audit_v36_tool_reader.py"; reader.parent.mkdir()
        resource = reader.with_name("resource_contract.py"); resource.write_text("VALUE = 2\n")
        historical = root / "legacy.py"; historical.write_text("FROZEN = True\n")
        full.write_text("ARCHIVE_SHA256 = {'v36': 'unbound'}\nDEPENDENCY_SHA256 = " + repr({
            str(historical): sha(historical), str(atomic_path): "old", str(reader): "old", str(resource): "old"}) + "\n")
        atomic_path.write_text("V36_ARCHIVE_SHA256 = 'unbound'\nTOOL_READER_SHA256 = 'old'\nATOMIC_SOURCE_SHA256 = {'module_00.py': 'old'}\n")
        reader.write_text("V32_ARCHIVE_SHA256 = 'unbound'\nRESOURCE_CONTRACT_SHA256 = 'old'\n")
        return archive, (full, atomic_path, reader), historical

    def test_bind_requires_exact_reviewed_hash_and_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archive, paths, historical = self.fixture(root)
            before = {path: path.read_bytes() for path in (*paths, historical)}
            with self.assertRaisesRegex(ValueError, "final_archive_hash"):
                binder.bind(archive, "0" * 64, root=root)
            self.assertEqual(before, {path: path.read_bytes() for path in before})
            (root / "versions/v36_component_quality/src/module_00.py").write_text("CHANGED = True\n")
            with self.assertRaisesRegex(ValueError, "archive_differs"):
                binder.bind(archive, sha(archive), root=root)
            self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_historical_dependency_rejected_before_any_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archive, paths, historical = self.fixture(root)
            before = {path: path.read_bytes() for path in paths}
            historical.write_text("CHANGED = True\n")
            with self.assertRaisesRegex(ValueError, "historical_dependency_changed"):
                binder.bind(archive, sha(archive), root=root)
            self.assertEqual(before, {path: path.read_bytes() for path in paths})

    def test_success_binds_only_new_sources_and_preserves_old_dependency(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archive, paths, historical = self.fixture(root)
            before = historical.read_bytes()
            receipt = binder.bind(archive, sha(archive), root=root)
            self.assertEqual(receipt["archive_sha256"], sha(archive))
            self.assertEqual(historical.read_bytes(), before)
            full = paths[0].read_text()
            pins = ast.literal_eval(binder.assignment(full, "DEPENDENCY_SHA256").value)
            self.assertTrue(all(sha(path) == value for path, value in pins.items()))

    def test_cannot_rebind_after_any_launch_registration(self):
        for name in ("launch_intent.json", "launch_started.json", "launch_failed.json",
                "provider_probe_started.json", "all_phase_started.json", "detached_launch_000.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); archive, paths, _ = self.fixture(root)
                registration = root / "experiments/v36_three_hour_20261024/comparison_three_hour" / name
                registration.parent.mkdir(parents=True); registration.write_text("{}")
                before = {path: path.read_bytes() for path in paths}
                with self.assertRaisesRegex(ValueError, "launch_already_registered"):
                    binder.bind(archive, sha(archive), root=root)
                self.assertEqual(before, {path: path.read_bytes() for path in paths})


if __name__ == "__main__":
    unittest.main()
