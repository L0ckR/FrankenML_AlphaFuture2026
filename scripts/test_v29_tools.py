"""Synthetic JSON audit regressions; never reads labels/models or calls a provider."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_v29_tools as audit

spec = importlib.util.spec_from_file_location("v27_audit_fixtures", Path(__file__).resolve().parents[1] / "tests/test_audit_v27_ensembles.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
write = old.write


def complete(path):
    write(path / "report.json", {"status": "completed", "metric": "rmse", "requested_llm": True})
    write(path / "events.jsonl", [{"event": "finished"}])


def neural_metadata(*, epochs=2, full=False):
    return {"tabm": {"model": "TabM", "neural_model_trained": True, "device": "cpu", "no_runtime_downloads": True,
        "best_epoch": epochs, "epochs_completed": epochs, "fixed_epochs_requested": epochs if full else None,
        "validation_labels_used": not full, "full_refit": full,
        "stop_reason": "fixed_epochs_completed" if full else "max_epochs",
        "preprocessing": {"fit_rows_source": "training_only"}}}


def neural_fixture(path):
    candidate = {"family": "tabm", "params": {"k": 2, "max_epochs": 3}, "features": {},
        "target_transform": "none", "class_weight_power": 0., "parent_id": None,
        "hypothesis": "Synthetic bounded neural experiment", "evidence_claims": [{"fact_id": "a:score", "value": .6}]}
    facts = copy.deepcopy(candidate["evidence_claims"])
    events = old.wire(1, {"observed_facts": facts})
    events.append({"event": "response", "call": 1, "request_sha256": "1" * 64,
        "status": "ok", "response_model": "synthetic-live", "response": json.dumps({"candidates": [candidate]})})
    receipt = {"call": 1, "request_sha256": "1" * 64, "observed_facts_sha256": audit.sha(facts), "passed": True}
    candidate.update(origin="llm", evidence_audit=receipt)
    events.append({"event": "proposals", "accepted": [copy.deepcopy(candidate)]})
    baseline = {"trial_id": "a", "status": "ok", "origin": "builtin", "candidate": old.recipe(1.),
        "worker_started": True, "training_completed": True, "score": .6, "utility": -.6, "split_hash": "inner"}
    trial = {"trial_id": "neural", "candidate": candidate, "status": "ok", "origin": "llm",
        "worker_started": True, "training_completed": True, "purpose": "primary_search",
        "best_iteration": 2, "score": .5, "utility": -.5, "split_hash": "inner", "metadata": neural_metadata()}
    write(path / "trials.json", [baseline, trial]); write(path / "research_results.json", [])
    write(path / "llm_events.jsonl", events)
    write(path / "submission_state.json", {"trained_prediction": True, "source": "selected_validation_models",
        "members": [{"trial_id": "neural", "weight": 1., "full_data_refit": False}]})
    complete(path)
    return [baseline, trial], events


class ToolAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)

    def check(self):
        result = audit.audit_run(self.path)
        self.assertTrue(result["integrity"]["passed"], result["integrity"])
        json.dumps(result, allow_nan=False)
        return result

    def test_empty_directory_is_not_clean_no_tool_evidence(self):
        result = audit.audit_run(self.path)
        self.assertFalse(result["integrity"]["passed"])
        self.assertIn("report.json", result["completeness"]["missing_required_files"])

    def test_complete_no_tool_run_is_a_valid_zero(self):
        old.fixture(self.path, "inspect_ensemble")
        write(self.path / "research_results.json", [])
        write(self.path / "llm_events.jsonl", [{"event": "response", "status": "error", "call": 1, "http_status": 503}])
        complete(self.path)
        result = self.check()
        self.assertEqual(result["counts"]["direct_live_llm_tabm_trials"], 0)
        self.assertEqual(result["counts"]["verified_tool_actions"], {})
        self.assertEqual(result["provider_failures"][0]["http_status"], 503)

    def test_live_wire_proposal_training_and_selection_are_separate(self):
        neural_fixture(self.path)
        result = self.check()
        self.assertEqual(result["counts"]["raw_tabm_proposals"], 1)
        self.assertEqual(result["counts"]["verified_accepted_tabm_proposals"], 1)
        self.assertEqual(result["counts"]["tabm_primary_neural_trained"], 1)
        self.assertEqual(result["final_selection"]["members"][0]["leaf_weights"],
            [{"trial_id": "neural", "effective_weight": 1., "family": "tabm"}])

    def test_inherited_audit_never_forges_fresh_llm_mutant(self):
        trials, _ = neural_fixture(self.path)
        child = copy.deepcopy(trials[1]); child.update(trial_id="mutant", origin="builtin")
        child["candidate"].update(parent_id="neural", origin="builtin")
        child["candidate"]["params"]["k"] = 4
        trials.append(child); write(self.path / "trials.json", trials)
        result = self.check()
        self.assertEqual(result["counts"]["direct_live_llm_tabm_trials"], 1)
        self.assertEqual(result["counts"]["builtin_tabm_mutants"], 1)
        self.assertEqual(result["tabm_trials"][1]["live_llm_tabm_ancestor_ids"], ["neural"])

    def test_tampered_provider_intent_or_stale_request_cannot_pass(self):
        for mutation in ("raw", "request", "claims", "duplicate_response"):
            with self.subTest(mutation=mutation):
                _, events = neural_fixture(self.path)
                if mutation == "raw":
                    raw = json.loads(events[2]["response"]); raw["candidates"][0]["params"]["k"] = 8
                    events[2]["response"] = json.dumps(raw)
                elif mutation == "request":
                    events[3]["accepted"][0]["evidence_audit"]["call"] = 9
                elif mutation == "claims":
                    events[3]["accepted"][0]["evidence_claims"][0]["value"] = .1
                else:
                    events.append(copy.deepcopy(events[2]))
                write(self.path / "llm_events.jsonl", events)
                self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_constant_shortcut_is_not_neural_training(self):
        trials, _ = neural_fixture(self.path)
        trials[1]["metadata"] = {"tabm": {"model": "constant_single_training_class", "neural_model_trained": False}}
        write(self.path / "trials.json", trials)
        result = self.check()
        self.assertEqual(result["counts"]["tabm_primary_neural_trained"], 0)
        self.assertTrue(result["tabm_trials"][0]["training"]["constant_single_class"])

    def test_neural_success_requires_checkpoint_and_training_scope(self):
        for field, value in (("device", "cuda"), ("best_epoch", 3), ("preprocessing", {"fit_rows_source": "all_rows"})):
            trials, _ = neural_fixture(self.path)
            trials[1]["metadata"]["tabm"][field] = value
            write(self.path / "trials.json", trials)
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"], field)

    def test_fixed_blend_oof_and_stack_preserve_actual_fit_contract(self):
        for tool, oof in (("propose_blend", False), ("propose_blend", True), ("propose_stack", False)):
            with self.subTest(tool=tool, oof=oof):
                old.fixture(self.path, tool, oof); complete(self.path)
                result = self.check()
                self.assertEqual(result["counts"]["successful_primary_atomic_trials"], 1)
                self.assertLess(result["recorded_inner_comparisons"][0]["utility_delta"], 0.)

    def test_partial_oof_or_label_use_is_integrity_failure(self):
        for field, value in (("actual_oof_base_fits", 1), ("primary_validation_labels_used_for_fit", True)):
            trials, _, _ = old.fixture(self.path, "propose_stack"); complete(self.path)
            trials[-1]["metadata"][field] = value; write(self.path / "trials.json", trials)
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_pinned_legacy_adapter_adds_only_tabm_without_mutating_old_auditor(self):
        trials, _, _ = old.fixture(self.path); complete(self.path)
        member = trials[0]
        member.update(best_iteration=2, metadata=neural_metadata())
        member["candidate"] = {"family": "tabm", "params": {"max_epochs": 3}, "features": {},
                               "target_transform": "none", "class_weight_power": 0., "origin": "builtin"}
        locked = {key: value for key, value in member["candidate"].items() if key != "origin"}
        locked = copy.deepcopy(locked); locked["params"]["best_iteration"] = 2
        ensemble = trials[-1]
        ensemble["candidate"]["ensemble"]["members"][0]["recipe"] = locked
        ensemble["metadata"] = old.metadata(ensemble["candidate"]["ensemble"])
        for fit in ensemble["metadata"]["base_fit_records"]:
            if fit["member_index"] == 0:
                fit["family"] = "tabm"
        write(self.path / "trials.json", trials)
        raw = audit.previous.audit_run(self.path)
        self.assertFalse(raw["integrity"]["passed"])
        adapted = audit.audit_ensembles(self.path, archive_sha256=audit.V29_ARCHIVE_SHA256, raw_audit=raw)
        self.assertTrue(adapted["integrity"]["passed"], adapted["integrity"])
        self.assertEqual(adapted["raw_before_tabm_family_extension"], raw)
        self.assertNotIn("tabm", audit.previous.BASES)
        self.check()
        locked["params"]["max_epochs"] = 5
        ensemble["candidate"]["ensemble"]["members"][0]["recipe"] = locked
        write(self.path / "trials.json", trials)
        self.assertFalse(audit.audit_ensembles(self.path, archive_sha256=audit.V29_ARCHIVE_SHA256)["integrity"]["passed"])
        with self.assertRaises(ValueError):
            audit.audit_ensembles(self.path, archive_sha256="0" * 64)

    def test_publication_uses_refit_oof_weights_not_primary_weights(self):
        trials, _, _ = old.fixture(self.path, "propose_blend", True); complete(self.path)
        refit = copy.deepcopy(trials[-1]); refit.update(trial_id="refit_c", purpose="full_refit")
        refit["metadata"]["learned_weights"] = [.2, .8]
        write(self.path / "refits.json", [refit])
        write(self.path / "submission_state.json", {"members": [{"trial_id": "c", "weight": 1., "full_data_refit": True}]})
        result = self.check()
        self.assertEqual([row["effective_weight"] for row in result["final_selection"]["members"][0]["leaf_weights"]], [.2, .8])

    def test_selected_stack_does_not_invent_scalar_leaf_weights(self):
        old.fixture(self.path, "propose_stack"); complete(self.path)
        write(self.path / "submission_state.json", {"members": [{"trial_id": "c", "weight": 1.}]})
        member = self.check()["final_selection"]["members"][0]
        self.assertIsNone(member["leaf_weights"])
        self.assertIn("no scalar", member["weight_interpretation"])

    def test_incomplete_neural_refit_cannot_claim_final_execution(self):
        trials, _ = neural_fixture(self.path)
        refit = copy.deepcopy(trials[1]); refit.update(trial_id="refit_neural", purpose="full_refit")
        refit["metadata"] = neural_metadata(full=True)
        refit["metadata"]["tabm"]["epochs_completed"] = 1
        write(self.path / "refits.json", [refit])
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_no_predictions_labels_or_arbitrary_paths_are_read(self):
        neural_fixture(self.path)
        (self.path / "outer_labels.csv").write_text("must not read")
        (self.path / "model.pkl").write_bytes(b"must not unpickle")
        original = Path.read_bytes
        def guarded(path):
            if path.suffix not in {".json", ".jsonl", ".py"}:
                raise AssertionError("Unexpected data read")
            return original(path)
        with patch.object(Path, "read_bytes", guarded):
            self.check()
        with tempfile.TemporaryDirectory() as outside:
            external = Path(outside) / "foreign.json"; write(external, [])
            (self.path / "research_results.json").unlink()
            (self.path / "research_results.json").symlink_to(external)
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_corrupt_json_bad_schema_and_ancestry_cycles_fail_closed(self):
        neural_fixture(self.path)
        (self.path / "llm_events.jsonl").write_text('{"broken":')
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])
        trials, events = neural_fixture(self.path)
        events[3]["accepted"][0]["parent_id"] = {"invalid": "type"}
        write(self.path / "llm_events.jsonl", events)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])
        trials, _ = neural_fixture(self.path)
        trials[1]["candidate"]["parent_id"] = "neural"
        write(self.path / "trials.json", trials)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_post_barrier_outer_deltas_are_directional_not_winner_selection(self):
        keys = [f"arm{i // 4}/case{i % 4}" for i in range(12)]
        scores = [{"run_key": keys[0], "component_id": component, "metric": "rmse", "score": score}
                  for component, score in (("submission", 1.), ("tabm", 1.5))]
        with self.assertRaises(ValueError):
            audit.outer_diagnostics(scores, expected_keys=keys, terminal_keys=keys[:-1])
        with self.assertRaises(ValueError):
            audit.outer_diagnostics(scores, expected_keys=keys, terminal_keys=keys[:-1] + [keys[0]])
        result = audit.outer_diagnostics(scores, expected_keys=keys, terminal_keys=keys)
        self.assertEqual(result["deltas"][0]["submission_minus_component_utility"], .5)
        self.assertFalse(result["publication_authorized"])
        self.assertNotIn("winner", result)


if __name__ == "__main__":
    unittest.main()
