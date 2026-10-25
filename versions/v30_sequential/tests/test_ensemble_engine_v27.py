"""Real Engine ensemble admission with synthetic records and mocked workers.

No API, estimator fitting, external data, labels or prediction artifacts are
read. Resolution, eligibility and compile receipts are production functions.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import test_confirmation_engine_v20 as fixture
from frankenml_decisions import build_decision_state
from frankenml_ensemble_tools import resolve_ensemble_candidate
from frankenml_evidence_memory import sha256


class EnsembleEngineTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def make(self, directory, *, confirmed=True, code=False):
        engine = fixture.selection_engine(directory, confirmed=confirmed)
        engine.config = replace(engine.config, llm_features=True, refit=True, trial_seconds=300.)
        engine.graph = Mock()
        engine.graph.expected_cost.return_value = 5.
        engine.remaining = Mock(return_value=1000.)
        engine._review_wall_reserve = Mock(return_value=20.)
        engine.run_trial = Mock(side_effect=AssertionError("Compile must not fit a model"))
        for record in engine.records:
            record.update(training_completed=True, worker_started=True, purpose="primary_search")
        if code:
            source = "def transform(X):\n    return X.copy()\n"
            child = engine.records[1]
            child["candidate"]["feature_code"] = source
            child["candidate"]["feature_code_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            child.update(feature_applied=True, feature_code_sha256=hashlib.sha256(source.encode()).hexdigest())
            child["feature_isolation"] = {"filesystem_denied": True, "network_denied": True,
                                          "input_contains_labels": False}
            engine.research_results = []  # Standalone code efficacy remains untested.
        return engine

    def action(self, *, stack=False, audit=False):
        value = {"tool": "propose_stack" if stack else "propose_blend",
                 "member_ids": ["base", "child"], "reason": "Test complementary observed models",
                 "evidence_claims": []}
        if stack:
            value.update(folds=3, meta={"kind": "ridge", "alpha": 1.})
        else:
            value["weights"] = [2., 1.]
        if audit:
            # The real Planner attaches this after validating the LLM response.
            value["evidence_audit"] = {"call": 3, "request_id": "planner_003", "valid": True}
        return value

    def candidate(self, engine, *, stack=False):
        return resolve_ensemble_candidate(self.action(stack=stack), engine.records, "regression")

    def test_compilation_binds_history_and_records_no_quality_or_publication_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            before_records = copy.deepcopy(engine.records)
            before_successes = len(engine.successes)
            candidate = engine._compile_ensemble_action(self.action())
            self.assertIsNotNone(candidate, engine.research_results[-1])
            self.assertEqual(candidate["family"], "llm_ensemble")
            self.assertEqual(candidate["origin"], "llm")
            self.assertEqual(set([candidate["parent_id"], *candidate["reference_ids"]]), {"base", "child"})
            by_id = {member["trial_id"]: member["recipe"] for member in candidate["ensemble"]["members"]}
            for record in engine.records:
                self.assertEqual(by_id[record["trial_id"]]["params"]["best_iteration"], record["best_iteration"])
            self.assertEqual(engine.records, before_records)
            self.assertEqual(len(engine.successes), before_successes)
            engine.run_trial.assert_not_called()
            engine._write.assert_not_called()
            engine.graph.enqueue.assert_not_called()
            receipt = engine.research_results[-1]
            self.assertEqual(receipt["status"], "compiled")
            self.assertIsNone(receipt["score"])
            self.assertIsNone(receipt["utility"])
            self.assertFalse(receipt["new_training_performed"])
            self.assertFalse(receipt["ensemble_proposal"]["publication_authorized"])
            self.assertTrue(receipt["ensemble_proposal"]["requires_primary_and_secondary_validation"])
            self.assertEqual(json.loads((Path(directory) / "research_results.json").read_text())[-1], receipt)

    def test_real_prepared_action_keeps_audit_without_rejecting_internal_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            action = self.action(audit=True)
            candidate = engine._compile_ensemble_action(action)
            self.assertIsNotNone(candidate, engine.research_results[-1])
            self.assertEqual(candidate["evidence_audit"], action["evidence_audit"])
            self.assertEqual(engine.research_results[-1]["evidence_audit"], action["evidence_audit"])
            self.assertNotIn("evidence_audit", engine.research_results[-1]["action"])

    def test_same_prepared_stack_action_has_atomic_locked_meta_and_no_oof_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            candidate = engine._compile_ensemble_action(self.action(stack=True, audit=True))
            self.assertIsNotNone(candidate, engine.research_results[-1])
            self.assertEqual(candidate["ensemble"]["method"], "stack")
            self.assertEqual(candidate["ensemble"]["folds"], 3)
            self.assertEqual(candidate["ensemble"]["meta"], {"kind": "ridge", "alpha": 1.})
            engine.run_trial.assert_not_called()

    def test_unknown_failed_or_untrained_members_preserve_failed_receipt(self):
        for change in ("unknown", "failed", "untrained", "duplicate_history", "screening"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                engine = self.make(directory)
                action = self.action()
                if change == "unknown":
                    action["member_ids"][1] = "not_observed"
                elif change == "duplicate_history":
                    engine.records.append(copy.deepcopy(engine.records[1]))
                elif change == "screening":
                    engine.records[1]["purpose"] = "hypothesis_screening"
                elif change == "untrained":
                    engine.records[1]["training_completed"] = False
                else:
                    engine.records[1]["status"] = "failed"
                self.assertIsNone(engine._compile_ensemble_action(action))
                self.assertEqual(engine.research_results[-1]["status"], "unavailable")
                self.assertFalse(engine.research_results[-1]["new_training_performed"])
                engine.run_trial.assert_not_called()
                engine._write.assert_not_called()

    def test_no_untrusted_member_recipe_or_ancestry_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            candidate = self.candidate(engine)
            mutations = []
            item = copy.deepcopy(candidate)
            item["ensemble"]["members"][0]["recipe"]["params"]["num_leaves"] += 1
            mutations.append(item)
            item = copy.deepcopy(candidate)
            item["reference_ids"] = []
            mutations.append(item)
            item = copy.deepcopy(candidate)
            item["parent_id"] = "not_observed"
            mutations.append(item)
            for value in mutations:
                with self.assertRaises(ValueError):
                    engine._validate_ensemble_candidate(value)
            # A history record changing after the candidate was compiled is stale.
            engine.records[0]["best_iteration"] += 1
            with self.assertRaises(ValueError):
                engine._validate_ensemble_candidate(candidate)

    def test_unconfirmed_component_can_enter_new_whole_recipe_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory, confirmed=False)
            candidate = self.candidate(engine)
            self.assertTrue(engine._ensemble_members_eligible(candidate))
            self.assertIsNotNone(engine._compile_ensemble_action(self.action()))
            engine.research_results.append(fixture.paired(engine.records[1], engine.records[0]))
            self.assertTrue(engine._ensemble_members_eligible(candidate))
            self.assertIsNotNone(engine._compile_ensemble_action(self.action()))

    def test_new_quality_negative_does_not_invalidate_valid_component(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            candidate = self.candidate(engine)
            self.assertTrue(engine._ensemble_members_eligible(candidate))
            adverse = fixture.paired(engine.records[1], engine.records[0])
            adverse["trial_id"] = "research_negative"
            for side, rows in adverse["evaluations"].items():
                for record in rows:
                    record["score"] = 3. if side == "candidate" else 2.
            for fold in adverse["diagnostics"]["validation_audit"]["folds"]:
                fold["utility_gain"] = -1.
            engine.research_results.append(adverse)
            self.assertTrue(engine._ensemble_members_eligible(candidate))
            engine._validate_ensemble_candidate(candidate)
            self.assertIsNotNone(engine._compile_ensemble_action(self.action()))

    def test_generated_component_safety_is_distinct_from_standalone_ablation_efficacy(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory, code=True)
            # A positive vs-baseline recipe check still does not establish code value.
            engine.research_results.append(fixture.paired(engine.records[1], engine.records[0]))
            candidate = self.candidate(engine)
            self.assertTrue(engine._ensemble_members_eligible(candidate))
            self.assertIsNotNone(engine._compile_ensemble_action(self.action()))
            receipt = engine.research_results[-1]
            self.assertIsNone(receipt["score"])
            engine.records[1]["feature_isolation"]["network_denied"] = False
            self.assertFalse(engine._ensemble_members_eligible(candidate))
            self.assertIsNone(engine._compile_ensemble_action(self.action()))

    def test_generated_features_disabled_cannot_be_reenabled_by_blend(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory, code=True)
            engine.config = replace(engine.config, llm_features=False)
            candidate = self.candidate(engine)
            # Isolate the separate global switch after member evidence admission.
            with patch.object(engine, "_ensemble_members_eligible", return_value=True):
                with self.assertRaisesRegex(ValueError, "Generated ensemble member features are disabled"):
                    engine._validate_ensemble_candidate(candidate)

    def test_complete_fit_and_refit_budget_checked_without_spending_primary(self):
        for expected, remaining, message in ((301., 10_000., "per-trial"),
                                              (50., 200., "full refit reserve"),
                                              (float("inf"), 10_000., "per-trial")):
            with self.subTest(expected=expected, remaining=remaining), tempfile.TemporaryDirectory() as directory:
                engine = self.make(directory)
                engine.graph.expected_cost.return_value = expected
                engine.remaining.return_value = remaining
                self.assertIsNone(engine._compile_ensemble_action(self.action()))
                self.assertIn(message, engine.research_results[-1]["error"])
                engine.run_trial.assert_not_called()
                engine._write.assert_not_called()

    def test_frames_pack_raw_and_member_views_with_consistent_positional_alignment(self):
        from frankenml_stacking import unpack_ensemble_views
        with tempfile.TemporaryDirectory() as directory:
            task = fixture.synthetic_task(Path(directory))
            engine = fixture.construct(task)
            # Frame materialization does not require eligibility; no code executes.
            engine.records = self.make(directory).records
            candidate = self.candidate(engine)
            frames = engine._frames(candidate, allowance=30.)
            self.assertEqual(len(frames), 4)
            expected = [engine.task.X.iloc[engine.train_idx], engine.task.X.iloc[engine.valid_idx],
                        engine.task.X.iloc[engine.confirmation_idx], engine.task.X_test]
            for packed, original in zip(frames, expected):
                raw, views = unpack_ensemble_views(packed)
                self.assertEqual(len(views), 2)
                np.testing.assert_array_equal(raw.to_numpy(), original.to_numpy())
                for view in views:
                    self.assertTrue(view.index.equals(raw.index))
                    np.testing.assert_array_equal(view.to_numpy(), raw.to_numpy())


if __name__ == "__main__":
    unittest.main()
