"""Research actions must preserve isolation, budgets and primary search state."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_llm import Planner, compact_experiment, request_evidence_summary
from frankenml_skills import experiment_ledger, validate_research_action, research_skills


def records():
    return [{"trial_id": f"t{i}", "status": "ok", "score": 3. - i / 10,
             "utility": -3. + i / 10, "training_completed": True, "elapsed_seconds": 1.,
             "candidate": {"family": "linear", "params": {"alpha": 1. + i}, "features": {},
                           "parent_id": f"t{i-1}" if i else None}}
            for i in range(3)]


class PlannerResearchTests(unittest.TestCase):
    def test_skill_tools_match_task_routes(self):
        for task_type in ("ranking", "anomaly_detection", "clustering"):
            cards = research_skills({"task_type": task_type}, {"shift": {"numeric": [{}]}})
            tools = {tool for card in cards for tool in card["tools"]}
            self.assertNotIn("validate_recipe_pair", tools)
            self.assertNotIn("domain_weighting", tools)
        cards = research_skills({"task_type": "classification"}, {"shift": {"numeric": [{}]}})
        self.assertIn("semantic_feature_ablation", {c["id"] for c in cards})
        self.assertIn("domain_weighting", {tool for card in cards for tool in card["tools"]})

    def test_tool_citation_keeps_visible_provenance(self):
        row = {"trial_id": "research_000", "tool": "inspect_trial", "status": "ok", "score": 3.,
               "action": {"tool": "inspect_trial", "trial_id": "t0"}, "retrieved_trial_id": "t0"}
        facts = [{"fact_id": "research_000:score", "value": 3.}]
        summary = request_evidence_summary({"research_results": [row], "observed_facts": facts})
        self.assertEqual(summary["research_result_evidence"], [row])
        self.assertEqual(summary["observed_facts"], facts)

    def planner(self, directory):
        return Planner({"task_type": "regression", "metric": "rmse", "description": "A regression task",
                        "research_contract": "verified_evidence_v1"}, Path(directory),
                       time.monotonic() + 60, enabled=False, loop="adaptive")

    def test_action_is_checked_against_visible_evidence_and_not_a_candidate(self):
        history = records()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = self.planner(directory)
            def reply(purpose, payload, **kwargs):
                fact = next(r for r in payload["observed_facts"] if r["fact_id"] == "t2:score")
                return {"research_actions": [{"tool": "validate_recipe_pair", "trial_id": "t2",
                    "baseline_trial_id": "t1", "reason": "Check split sensitivity", "evidence_claims": [fact]}]}
            with patch.object(planner, "_chat", side_effect=reply):
                self.assertEqual(planner.propose({}, history, history[-2:], 30), [])
            self.assertEqual(len(planner.pending_research_actions), 1)
            action = planner.pending_research_actions[0]
            self.assertEqual(action["trial_id"], "t2")
            self.assertTrue(action["evidence_audit"]["passed"])

    def test_mixed_outputs_and_false_claims_do_not_schedule_tools(self):
        history = records()
        action = {"tool": "inspect_trial", "trial_id": "t2", "evidence_claims": [{"fact_id": "t2:score", "value": -999}]}
        replies = [{"research_actions": [action]}, {"research_actions": [action], "candidates": [{}]},
                   {"research_actions": [action, action]}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = self.planner(directory)
            for reply in replies:
                with patch.object(planner, "_chat", return_value=reply):
                    self.assertEqual(planner.propose({}, history, history[-2:], 30), [])
                    self.assertEqual(planner.pending_research_actions, [])

    def test_unknown_failed_and_same_recipe_references_are_rejected(self):
        history = records()
        history[0]["status"] = "timeout"
        invalid = [
            {"tool": "execute_python", "trial_id": "t2"},
            {"tool": "inspect_trial", "trial_id": "fabricated"},
            {"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t2"},
            {"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t0"},
        ]
        for action in invalid:
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate_research_action(action, history)
        self.assertEqual(validate_research_action({"tool": "inspect_trial", "trial_id": "t0"}, history)["tool"],
                         "inspect_trial")

    def test_old_negative_result_survives_recent_history_turnover(self):
        history = records()
        history[1].update(score=4., utility=-4.)
        for i in range(3, 20):
            row = copy.deepcopy(history[-1])
            row.update(trial_id=f"t{i}", score=2.9 - i / 100, utility=-2.9 + i / 100)
            row["candidate"]["parent_id"] = None
            history.append(row)
        ledger = experiment_ledger(history)
        self.assertEqual(ledger["adverse_parent_comparisons"][0]["trial_id"], "t1")
        self.assertEqual(ledger["total_trials"], 20)

    def test_retrieved_large_recipe_cannot_exceed_context_cap(self):
        columns = [f"feature_name_number_{i}" + "_" * 20 for i in range(100)]
        history = records()
        for record in history:
            record["candidate"]["features"] = {"selected_columns": columns}
            record["effective_config"] = copy.deepcopy(record["candidate"])
        result = {"trial_id": "research_001", "tool": "inspect_trial", "status": "ok",
                  "experiment": compact_experiment(history[-1]), "parent": compact_experiment(history[-2])}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,
                {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}, clear=True):
            payload = self.planner(directory)._compact_payload({"columns": columns}, history, history[-2:], 30,
                                                               {"research_results": [result]})
        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False, default=str)), 8000)
        self.assertTrue(payload["research_results"])


class EngineResearchTests(unittest.TestCase):
    def engine(self, directory):
        engine = Engine.__new__(Engine)
        engine.directory = Path(directory)
        engine.package_root = Path(__file__).resolve().parents[1] / "src"
        engine.config = SimpleNamespace(seconds=300, trial_seconds=30, seed=4, threads=1, memory_mb=2048,
                                        max_trials=12, llm_loop="adaptive", llm_features=False, policy="portfolio")
        frame = pd.DataFrame({"row": np.arange(40), "x": np.arange(40) / 10})
        engine.task = SimpleNamespace(X=frame, X_test=pd.DataFrame({"row": [100, 101], "x": [10., 11.]}),
                                      y=np.arange(40, dtype=float), task_type="regression", metric="rmse",
                                      groups=None, classes=[], task_metadata={}, profile={})
        engine.train_idx, engine.valid_idx = np.arange(32), np.arange(32, 40)
        engine.y_valid = engine.task.y[engine.valid_idx]
        engine.split_hash, engine.split_info = "primary", {"kind": "random"}
        engine.confirmation_idx = np.empty(0, dtype=np.int64)
        engine.confirmation_predictions = {}
        engine.feature_cache = {}
        engine.records = records()
        engine.successes = [(r, np.zeros(8), np.zeros(2)) for r in engine.records]
        engine.research_results, engine.research_cache = [], {}
        engine.peak_worker_mb = 0.
        engine.remaining = MagicMock(return_value=200.)
        engine.reserve = MagicMock(return_value=20.)
        engine.journal = MagicMock()
        engine.graph = SimpleNamespace(
            pending_count=0, external_streak=0, has_unseen_drafts=True,
            last_enqueue_rejections=[], ranked=lambda: engine.records,
            remaining_builtin_recipes=lambda: [], enqueue=MagicMock(return_value=0),
            effective_config=lambda c: copy.deepcopy(c), semantic_fingerprint=lambda c: "test-recipe-hash")
        engine._coding_phase_attempted = True
        engine._last_plan_record_count = 0
        engine._planning_rounds = engine._proposals_enqueued = engine._planning_skipped_pending = 0
        engine._llm_allowance = MagicMock(return_value=30.)
        engine.planner = SimpleNamespace(available=True, calls=0, max_calls=8, pending_research_actions=[],
                                         propose=MagicMock(return_value=[]))
        return engine

    def action(self):
        return {"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t1"}

    def test_paired_fits_are_secondary_only_and_cache_never_changes_ensemble(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            original_records = copy.deepcopy(engine.records)
            original_success_ids = [r["trial_id"] for r, _, _ in engine.successes]
            def fit(candidate, trial_id, allowance, full=False, evaluation=None):
                self.assertFalse(full)
                self.assertIsNotNone(evaluation)
                self.assertTrue(set(evaluation["train_idx"]) <= set(engine.train_idx))
                self.assertTrue(set(evaluation["valid_idx"]) <= set(engine.train_idx))
                self.assertFalse(set(evaluation["valid_idx"]) & set(engine.valid_idx))
                self.assertGreater(allowance, 0)
                return {"status": "ok", "score": 1. if trial_id.endswith("candidate") else 2.}, None, None
            with patch.object(engine, "run_trial", side_effect=fit) as worker:
                self.assertTrue(engine._research_action(self.action()))
                self.assertEqual(worker.call_count, 4)
                engine._research_action(self.action())
                self.assertEqual(worker.call_count, 4)
            self.assertEqual(engine.records, original_records)
            self.assertEqual([r["trial_id"] for r, _, _ in engine.successes], original_success_ids)
            summary = engine.research_results[0]["diagnostics"]["validation_audit"]
            self.assertEqual(summary["paired_folds"], 2)
            self.assertEqual(summary["mean_utility_gain"], 1.)
            engine.graph.enqueue.assert_not_called()

    def test_empty_budget_produces_explicit_unavailable_without_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            engine.remaining.return_value = 25.
            with patch.object(engine, "run_trial") as worker:
                self.assertTrue(engine._research_action(self.action()))
            worker.assert_not_called()
            result = engine.research_results[-1]
            self.assertEqual(result["status"], "unavailable")
            self.assertIn("Insufficient budget", result["reason"])

    def test_old_cached_inspection_is_returned_again_without_retraining(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            with patch.object(engine, "run_trial") as worker:
                for trial_id in ("t0", "t1", "t2"):
                    self.assertTrue(engine._research_action({"tool": "inspect_trial", "trial_id": trial_id}))
                original_id = engine.research_results[0]["trial_id"]
                self.assertTrue(engine._research_action({"tool": "inspect_trial", "trial_id": "t0"}))
                replay = engine.research_results[-1]
                self.assertEqual(replay["cached_from"], original_id)
                self.assertEqual(replay["experiment"]["trial_id"], "t0")
                self.assertIs(replay["new_training_performed"], False)
                self.assertEqual(replay["elapsed_seconds"], 0.)
                self.assertFalse(engine._research_action({"tool": "inspect_trial", "trial_id": "t0"}))
            worker.assert_not_called()
            self.assertEqual(len(engine.records), 3)

    def test_both_recipes_receive_the_same_locked_time_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            allowances = []
            def fit(candidate, trial_id, allowance, **kwargs):
                allowances.append(allowance)
                return {"status": "ok", "score": 1.}, None, None
            with patch.object(engine, "run_trial", side_effect=fit):
                engine._research_action(self.action())
            self.assertEqual(len(allowances), 4)
            self.assertEqual(len(set(allowances)), 1)
            self.assertEqual(allowances[0], engine.research_results[-1]["per_fit_time_cap_seconds"])
            self.assertLessEqual(sum(allowances), engine.config.seconds * .20)

    def test_inspection_and_validation_have_distinct_action_cache_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            self.assertTrue(engine._research_action({"tool": "inspect_trial", "trial_id": "t2"}))
            with patch.object(engine, "run_trial", return_value=({"status": "ok", "score": 1.}, None, None)) as worker:
                self.assertTrue(engine._research_action(self.action()))
            self.assertEqual(worker.call_count, 4)
            self.assertEqual([r["tool"] for r in engine.research_results], ["inspect_trial", "validate_recipe_pair"])

    def test_failed_side_of_a_pair_is_not_a_fake_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            def fit(candidate, trial_id, allowance, **kwargs):
                return ({"status": "timeout", "score": None} if trial_id.endswith("candidate") else
                        {"status": "ok", "score": 1.}), None, None
            with patch.object(engine, "run_trial", side_effect=fit):
                engine._research_action(self.action())
            result = engine.research_results[-1]
            summary = result["diagnostics"]["validation_audit"]
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(summary["paired_folds"], 0)
            self.assertEqual(summary["missing_or_failed_folds"], 2)
            self.assertIsNone(summary["mean_utility_gain"])

    def test_tool_result_is_fed_back_without_new_model_and_not_reasked_forever(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            engine._last_plan_record_count = len(engine.records) - 2
            contexts = []
            def propose(*args, **kwargs):
                contexts.append(copy.deepcopy(kwargs["context"]))
                engine.planner.pending_research_actions = ([{"tool": "inspect_trial", "trial_id": "t0"}]
                                                           if len(contexts) == 1 else [])
                return []
            engine.planner.propose.side_effect = propose
            self.assertTrue(engine._ask())
            self.assertFalse(engine._ask())
            self.assertEqual(len(contexts), 2)
            self.assertEqual(contexts[1]["research_results"][-1]["action"]["trial_id"], "t0")
            self.assertFalse(engine._ask())
            self.assertEqual(len(contexts), 2)

    def test_feature_cache_is_scoped_to_each_secondary_split(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            candidate = {"feature_code": "def transform(X):\n return X.assign(square=X['x']**2)\n"}
            folds = [{"split_hash": f"fold_{i}", "train_idx": np.arange(i, i + 12),
                      "valid_idx": np.arange(i + 12, i + 16)} for i in (0, 2)]
            def transform(**kwargs):
                return {"status": "ok", "frames": [frame.assign(square=frame.x ** 2) for frame in kwargs["frames"]]}
            with patch("frankenml_sandbox.transform_features_isolated", side_effect=transform) as sandbox:
                primary = engine._frames(candidate)
                one = engine._frames(candidate, evaluation=folds[0])
                two = engine._frames(candidate, evaluation=folds[1])
                again = engine._frames(candidate, evaluation=folds[0])
            self.assertEqual(sandbox.call_count, 3)
            self.assertEqual(primary[-1]["row"].tolist(), [100, 101])
            self.assertEqual(one[-1]["row"].tolist(), list(folds[0]["valid_idx"]))
            self.assertEqual(two[0]["row"].tolist(), list(folds[1]["train_idx"]))
            self.assertIs(again, one)

    def fake_worker(self, request_path, directory, package_root, **kwargs):
        with (directory / "input.pkl").open("rb") as handle:
            inputs = pickle.load(handle)
        self.assertEqual(inputs["X_train"]["row"].tolist(), list(range(12)))
        self.assertEqual(inputs["y_train"].tolist(), list(range(12)))
        self.assertEqual(inputs["X_valid"]["row"].tolist(), list(range(12, 16)))
        self.assertEqual(inputs["X_test"]["row"].tolist(), list(range(12, 16)))
        np.savez(directory / "predictions.npz", test_pred=np.zeros(4), valid_pred=np.zeros(4))
        (directory / "result.json").write_text(json.dumps({"best_iteration": 1, "metadata": {},
            "feature_importance": {}, "actual_training_rows": 12, "actual_training_target_rows": 12,
            "actual_validation_rows": 4, "actual_test_rows": 4}))
        return {"status": "ok", "returncode": 0, "peak_rss_mb": 1.}

    def test_worker_transport_contains_only_the_secondary_fold(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            fold = {"split_hash": "secondary", "train_idx": np.arange(12), "valid_idx": np.arange(12, 16)}
            with patch("frankenml_engine.run_worker", side_effect=self.fake_worker):
                record, valid, test = engine.run_trial(engine.records[0]["candidate"], "audit", 20, evaluation=fold)
            self.assertEqual(record["status"], "ok", record.get("error"))
            self.assertEqual(record["purpose"], "secondary_validation")
            self.assertEqual(record["split_hash"], "secondary")
            self.assertIn("research_fits", record["path"])
            self.assertEqual(len(valid), 4)
            self.assertEqual(len(test), 4)
            np.testing.assert_array_equal(engine.train_idx, np.arange(32))
            np.testing.assert_array_equal(engine.valid_idx, np.arange(32, 40))
            self.assertEqual(len(engine.records), 3)
            self.assertFalse((Path(record["path"]) / "input.pkl").exists())

    def test_generated_feature_sandbox_respects_secondary_fit_allowance(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            engine.config.llm_features = True
            candidate = copy.deepcopy(engine.records[0]["candidate"])
            candidate["feature_code"] = "def transform(X):\n return X.copy()\n"
            fold = {"split_hash": "secondary", "train_idx": np.arange(12), "valid_idx": np.arange(12, 16)}
            def transform(**kwargs):
                self.assertLessEqual(kwargs["timeout_seconds"], 5.)
                return {"status": "ok", "frames": [frame.copy() for frame in kwargs["frames"]]}
            with patch("frankenml_sandbox.transform_features_isolated", side_effect=transform), \
                    patch("frankenml_engine.run_worker", side_effect=self.fake_worker):
                record, _, _ = engine.run_trial(candidate, "audit", 5., evaluation=fold)
            self.assertEqual(record["status"], "ok", record.get("error"))


if __name__ == "__main__":
    unittest.main()
