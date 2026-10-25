"""Independent whole-ensemble lifecycle tests, synthetic evidence only.

No provider, estimator, existing predictions or outer labels are accessed.
"""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from frankenml_decisions import candidate_decision
from frankenml_ensemble_tools import resolve_ensemble_candidate
from frankenml_metrics import score_predictions
from frankenml_sequential import SequentialSearch
import test_ensemble_engine_v27 as ensemble_fixture
import test_confirmation_engine_v20 as fixture
import test_sequential_validation_v28 as temporal_fixture


class WholeEnsembleLifecycleTests(unittest.TestCase):
    def engine(self, directory, *, code=False):
        engine = ensemble_fixture.EnsembleEngineTests().make(directory, confirmed=False, code=code)
        engine._admission_anchor_id = "base"
        engine._secondary_plan = lambda action=None: (
            [{"split_hash": "secondary_0"}, {"split_hash": "secondary_1"}], {})
        child = engine.records[1]
        child.update(score=3., utility=-3.)
        engine.successes[1] = (child, engine.y_valid + 3., np.full(2, 3.))
        engine.confirmation_predictions["child"] = engine.task.y[engine.confirmation_idx] + 3.
        negative = fixture.paired(child, engine.records[0])
        for row in negative["evaluations"]["candidate"]:
            row["score"] = 3.
        for fold in negative["diagnostics"]["validation_audit"]["folds"]:
            fold["utility_gain"] = -1.
        engine.research_results = [negative]
        if code:
            without = copy.deepcopy(child)
            without["trial_id"] = "without_code"
            without["candidate"].pop("feature_code")
            without["candidate"].pop("feature_code_sha256", None)
            ablation = fixture.paired(child, without)
            ablation.update(trial_id="negative_ablation", tool="ablate_feature_code",
                action={"tool": "ablate_feature_code", "trial_id": "child"},
                baseline_record_id="without_code", baseline_recipe=without["candidate"])
            for row in ablation["evaluations"]["candidate"]:
                row["score"] = 3.
            for fold in ablation["diagnostics"]["validation_audit"]["folds"]:
                fold["utility_gain"] = -1.
            engine.research_results.append(ablation)
            child["feature_isolation"] = {"sandboxed": True, "filesystem_denied": True,
                "network_denied": True, "input_contains_labels": False}
        return engine

    @staticmethod
    def measured_pair(engine, record, baseline):
        result = fixture.paired(record, baseline)
        result["trial_id"] = record["trial_id"] + "_pair"
        for side, primary in (("candidate", record), ("baseline", baseline)):
            for row in result["evaluations"][side]:
                identity = row["execution_identity"]
                identity["recipe"] = fixture.effective_config(primary["candidate"],
                    task_type=engine.task.task_type, metric=engine.task.metric, task_metadata={})
                row.update(score=primary["score"], metric=engine.task.metric,
                    execution_identity_sha256=fixture.sha256(identity))
        for fold in result["diagnostics"]["validation_audit"]["folds"]:
            fold["utility_gain"] = record["utility"] - baseline["utility"]
        return result

    @staticmethod
    def action():
        return {"tool": "propose_blend", "member_ids": ["base", "child"],
                "weights": [2., 1.], "reason": "Measure a complete complementary recipe"}

    def atomic(self, engine, *, identity="atomic", score=.5, confirmed=True):
        candidate = resolve_ensemble_candidate(self.action(), engine.records, "regression")
        record = {"trial_id": identity, "candidate": candidate, "origin": "llm", "status": "ok",
            "worker_started": True, "training_completed": True, "purpose": "primary_search",
            "split_hash": "primary", "score": score, "utility": -score, "elapsed_seconds": 2.}
        engine.records.append(record)
        engine.successes.append((record, engine.y_valid + score, np.full(2, score)))
        engine.confirmation_predictions[identity] = engine.task.y[engine.confirmation_idx] + score
        if confirmed:
            result = fixture.paired(record, engine.records[0])
            result["trial_id"] = identity + "_paired"
            engine.research_results.append(result)
        return record

    def test_quality_rejected_component_can_be_compiled_without_becoming_standalone_eligible(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            receipt = candidate_decision(engine.records[1]["candidate"], engine._cached_decision_state())
            self.assertEqual(receipt["state"], "rejected")
            self.assertFalse(receipt["eligible_for_final_comparison"])
            candidate = engine._compile_ensemble_action(self.action())
            self.assertIsNotNone(candidate, engine.research_results[-1])
            self.assertNotIn(1, engine._selection_pools()[1])
            engine.run_trial.assert_not_called()
            engine._write.assert_not_called()

    def test_safe_generated_component_with_negative_ablation_can_contribute_to_whole_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, code=True)
            receipt = candidate_decision(engine.records[1]["candidate"], engine._cached_decision_state())
            self.assertEqual(receipt["code_ablation_state"], "rejected")
            candidate = engine._compile_ensemble_action(self.action())
            self.assertIsNotNone(candidate, engine.research_results[-1])
            member = next(m for m in candidate["ensemble"]["members"] if m["trial_id"] == "child")
            self.assertTrue(member["recipe"]["feature_code"])
            self.assertFalse(receipt["eligible_for_final_comparison"])
            self.atomic(engine)
            selected = engine.select(final=True)
            self.assertEqual([m["trial_id"] for m in selected["members"]], ["atomic"])

    def test_invalid_execution_or_missing_predictions_never_becomes_a_component(self):
        changes = ("leakage", "invalid", "isolation", "failed", "untrained", "missing_prediction", "different_split")
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory)
                child = engine.records[1]
                if change == "leakage": child["target_leakage_detected"] = True
                elif change == "invalid": child["validity"] = {"valid": False}
                elif change == "isolation": child["feature_isolation"] = {"network_denied": False}
                elif change == "failed": child["status"] = "error"
                elif change == "untrained": child["training_completed"] = False
                elif change == "missing_prediction": engine.successes.pop()
                else: child["split_hash"] = "different"
                self.assertIsNone(engine._compile_ensemble_action(self.action()))
                engine.run_trial.assert_not_called()

    def test_bad_generated_hash_and_explicit_code_disable_fail_closed(self):
        for change in ("hash", "application", "disabled"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory, code=True)
                if change == "hash": engine.records[1]["feature_code_sha256"] = "0" * 64
                elif change == "application": engine.records[1]["feature_applied"] = False
                else: engine.config = replace(engine.config, llm_features=False)
                self.assertIsNone(engine._compile_ensemble_action(self.action()))

    def test_recursive_invalid_reference_missing_reference_and_cycle_are_not_quality_rejections(self):
        for change in ("invalid_reference", "missing_reference", "cycle"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory)
                child = engine.records[1]
                if change == "invalid_reference":
                    ancestor = copy.deepcopy(engine.records[0])
                    ancestor.update(trial_id="bad_ancestor", target_leakage_detected=True)
                    ancestor["candidate"]["params"]["num_leaves"] = 11
                    engine.records.append(ancestor)
                    child["candidate"]["reference_ids"] = ["bad_ancestor"]
                elif change == "missing_reference":
                    child["candidate"]["reference_ids"] = ["missing"]
                else:
                    child["candidate"]["reference_ids"] = ["child"]
                self.assertIsNone(engine._compile_ensemble_action(self.action()))

    def test_atomic_recipe_needs_its_own_pair_and_weight_changes_cannot_reuse_it(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            record = self.atomic(engine, confirmed=False)
            self.assertFalse(candidate_decision(record["candidate"], engine._cached_decision_state())["eligible_for_final_comparison"])
            engine.research_results.append(fixture.paired(record, engine.records[0]))
            state = engine._cached_decision_state()
            self.assertTrue(candidate_decision(record["candidate"], state)["eligible_for_final_comparison"])
            self.assertIn(2, engine._selection_pools()[1])
            changed = copy.deepcopy(record["candidate"])
            changed["ensemble"]["weights"] = [.5, .5]
            self.assertFalse(candidate_decision(changed, state)["eligible_for_final_comparison"])
            self.assertNotIn(1, engine._selection_pools()[1])

    def test_complementary_weak_component_can_win_as_whole_but_harmful_whole_cannot(self):
        for kind in ("regression", "classification"):
            for complementary in (True, False):
                with self.subTest(kind=kind, complementary=complementary), tempfile.TemporaryDirectory() as directory:
                    engine = self.engine(directory)
                    if kind == "classification":
                        engine.task.task_type, engine.task.metric = kind, "log_loss"
                        engine.task.y = np.arange(len(engine.task.y)) % 2
                        engine.task.classes = [0, 1]
                        engine.y_valid = engine.task.y[engine.valid_idx]
                    def predictions(y, child=False):
                        if kind == "regression":
                            return y + (-3. if child and complementary else 3. if child else 2.)
                        correct = np.tile([.05, .95] if child and complementary else
                            [.05, .05] if child else [.99, .10], len(y) // 2)
                        positive = np.where(y == 1, correct, 1. - correct)
                        return np.column_stack([1. - positive, positive])
                    engine.successes, engine.confirmation_predictions = [], {}
                    for i, row in enumerate(engine.records):
                        valid = predictions(engine.y_valid, bool(i))
                        test = predictions(np.array([0, 1]), bool(i))
                        row["score"] = score_predictions(engine.y_valid, valid, engine.task.metric)
                        row["utility"] = -row["score"]
                        engine.successes.append((row, valid, test))
                        engine.confirmation_predictions[row["trial_id"]] = predictions(
                            engine.task.y[engine.confirmation_idx], bool(i))
                    base, child = engine.records
                    self.assertGreater(child["score"], base["score"])
                    engine.research_results = [self.measured_pair(engine, child, base)]
                    candidate = engine._compile_ensemble_action(self.action())
                    self.assertIsNotNone(candidate)
                    valid = (2 * engine.successes[0][1] + engine.successes[1][1]) / 3
                    test = (2 * engine.successes[0][2] + engine.successes[1][2]) / 3
                    score = score_predictions(engine.y_valid, valid, engine.task.metric)
                    record = {"trial_id": "atomic", "candidate": candidate, "origin": "llm", "status": "ok",
                        "worker_started": True, "training_completed": True, "purpose": "primary_search",
                        "split_hash": "primary", "score": score, "utility": -score, "elapsed_seconds": 2.}
                    engine.records.append(record)
                    engine.successes.append((record, valid, test))
                    engine.confirmation_predictions["atomic"] = (
                        2 * engine.confirmation_predictions["base"] + engine.confirmation_predictions["child"]) / 3
                    engine.research_results.append(self.measured_pair(engine, record, base))
                    self.assertEqual(candidate_decision(candidate, engine._cached_decision_state())[
                        "eligible_for_final_comparison"], complementary)
                    selected = engine.select(final=True)
                    self.assertEqual([m["trial_id"] for m in selected["members"]],
                        ["atomic"] if complementary else ["base"])

    def test_materialized_generated_component_does_not_gain_oof_or_stack_permission(self):
        for method in ("oof", "stack"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory, code=True)
                action = self.action()
                if method == "oof":
                    action.update(weight_mode="oof", folds=3)
                else:
                    action.pop("weights")
                    action.update(tool="propose_stack", folds=3, meta={"kind": "ridge", "alpha": 1.})
                self.assertIsNone(engine._compile_ensemble_action(action))
                engine.run_trial.assert_not_called()

    def test_temporal_fallback_checks_whole_recipe_windows_without_component_quality_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            self.atomic(engine, confirmed=False)
            _, _, _, info, plan = temporal_fixture.temporal_plan()
            hashes = [fold["split_hash"] for fold in plan[0]]
            negative = temporal_fixture.pair_on_plan(engine.records, plan, gains=(-1., -1.), identity="child_pair")
            whole = temporal_fixture.pair_on_plan(engine.records, plan, candidate="atomic", identity="atomic_pair")
            options = dict(proposal_trial_ids=["atomic"], baseline_score=2., proposal_score=.5,
                split_info=info, anchor_trial_id="base", admission_split_hashes=hashes)
            # Only the whole recipe has trusted temporal reconstruction. Its
            # weak component does not need independent positive rolling gains.
            accepted = temporal_fixture.guard(engine.records, [negative, whole],
                trusted_secondary_plans={"atomic_pair": plan}, **options)
            self.assertTrue(accepted["accepted"], accepted)
            rejected = temporal_fixture.guard(engine.records, [negative, whole], **options)
            self.assertFalse(rejected["accepted"], rejected)

    def test_whole_recipe_secondary_pass_cannot_override_new_component_validity_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            record = self.atomic(engine)
            self.assertIn(2, engine._selection_pools()[1])
            engine.records[1]["validity"] = {"valid": False}
            self.assertFalse(engine._ensemble_members_eligible(record["candidate"]))
            self.assertNotIn(2, engine._selection_pools()[1])

    def test_ensemble_beating_weak_anchor_does_not_replace_stronger_admitted_incumbent(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            strong = copy.deepcopy(engine.records[0])
            strong.update(trial_id="strong", score=.25, utility=-.25)
            strong["candidate"]["params"]["num_leaves"] = 7
            engine.records.append(strong)
            engine.successes.append((strong, engine.y_valid + .25, np.full(2, .25)))
            engine.confirmation_predictions["strong"] = engine.task.y[engine.confirmation_idx] + .25
            positive = fixture.paired(strong, engine.records[0]); positive["trial_id"] = "strong_pair"
            engine.research_results.append(positive)
            before = engine.select(final=False)
            self.assertEqual([m["trial_id"] for m in before["members"]], ["strong"])
            self.atomic(engine, score=.5)
            after = engine.select(final=False)
            self.assertEqual([m["trial_id"] for m in after["members"]], ["strong"])
            final = engine.select(final=True)
            self.assertEqual([m["trial_id"] for m in final["members"]], ["strong"])

    def test_selected_atomic_recipe_refits_as_a_whole_and_failed_refit_keeps_locked_selection(self):
        for complete in (True, False):
            with self.subTest(complete=complete), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory)
                record = self.atomic(engine)
                engine.refit_records, engine.refitted_models = [], {}
                calls = []
                def worker(candidate, identity, allowance, *, full):
                    calls.append(copy.deepcopy(candidate))
                    self.assertTrue(full)
                    self.assertEqual(candidate["ensemble"], record["candidate"]["ensemble"])
                    if not complete: return {"status": "timeout"}, None, None
                    return {"status": "ok", "trial_id": identity, "actual_training_rows": len(engine.task.X),
                        "actual_training_target_rows": len(engine.task.X), "actual_validation_rows": 0,
                        "metadata": {"cooperative_deadline_reached": False}}, None, np.full(2, .5)
                engine.run_trial = worker
                engine.finalize()
                self.assertEqual(len(calls), 1)
                self.assertEqual([m["trial_id"] for m in engine.best_state["members"]], ["atomic"])
                writes = [call.args[1] for call in engine._write.call_args_list]
                self.assertEqual("full_data_refit" in writes, complete)
                self.assertTrue(engine._supervised_confirmation_consumed)

    def test_emitted_report_matches_actual_controller_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = fixture.construct(fixture.synthetic_task(Path(directory)))
            row = {"trial_id": "synthetic", "candidate": {"family": "linear", "params": {}, "features": {}},
                   "origin": "builtin", "status": "ok", "score": 1., "utility": -1.}
            engine.records = [row]
            engine.successes = [(row, np.zeros(len(engine.valid_idx)), np.zeros(len(engine.task.X_test)))]
            engine.planner = SimpleNamespace(summary=lambda: {"successful_calls": 0})
            engine.sequential_search = SequentialSearch(engine)
            for method in ("_run_sync_search", "_automatic_recipe_checks", "_final_review", "finalize"):
                setattr(engine, method, Mock())
            engine.run()
            report = json.loads((engine.directory / "report.json").read_text())
            self.assertEqual(report["architecture"], "sequential_v32")
            self.assertEqual(report["architecture"], report["sequential_search"]["architecture"])


if __name__ == "__main__":
    unittest.main()
