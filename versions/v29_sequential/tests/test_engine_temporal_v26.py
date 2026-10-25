"""Real prospective temporal orchestration with synthetic, mocked fit evidence.

No estimator, API or external evaluation data is used. The constructor,
secondary split reconstruction, decision receipts and final guard are real.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import test_confirmation_engine_v20 as fixture
from frankenml_confirmation import supervised_confirmation_decision
from frankenml_data import _build_profile, _metadata
from frankenml_evidence_memory import sha256
from frankenml_llm import compact_profile
from frankenml_validation import secondary_splits

CODE = "def transform(X):\n    return X.copy()\n"


def task_with_periods(directory):
    task = fixture.synthetic_task(Path(directory))
    task.X["period"] = np.repeat(np.arange(1, 5), 250)
    task.X_test["period"] = 5
    task.train["period"] = task.X["period"]
    task.test["period"] = 5
    task.dictionary = pd.concat([task.dictionary, pd.DataFrame([
        {"feature": "period", "role": "time", "dtype": "numeric"}])], ignore_index=True)
    task.profile = _build_profile(task, _metadata(task.dictionary))
    return task


def populate(engine, *, code=False):
    engine.config = replace(engine.config, ensemble=False)
    records = []
    for name, origin, leaves, error in (("base", "builtin", 31, 2.), ("child", "llm", 15, .2)):
        candidate = {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {}}
        if origin == "llm":
            candidate.update(origin="llm", parent_id="base")
            if code:
                candidate["feature_code"] = CODE
        records.append({"trial_id": name, "status": "ok", "origin": origin,
            "candidate": candidate, "score": error, "utility": -error,
            "elapsed_seconds": 1., "best_iteration": 3, "split_hash": engine.split_hash,
            "actual_training_rows": len(engine.train_idx)})
    engine.records = records
    engine.successes = [(r, engine.y_valid + r["score"], np.full(2, r["score"])) for r in records]
    engine.confirmation_predictions = {
        r["trial_id"]: engine.task.y[engine.confirmation_idx] + r["score"] for r in records}
    # Fake fit evidence exercises selection, not successful artifact publication.
    engine._write = Mock()


def measure(engine, *, code=False, negative=False, folds=None):
    action = {"tool": "ablate_feature_code" if code else "validate_recipe_pair", "trial_id": "child"}
    if not code:
        action["baseline_trial_id"] = "base"
    if folds is not None:
        action["folds"] = folds
    calls = []

    def fit(candidate, identifier, allowance, *, evaluation):
        calls.append(copy.deepcopy(evaluation))
        challenger = bool(candidate.get("feature_code")) if code else bool(candidate.get("parent_id"))
        score = (3. if negative else 1.) if challenger else 2.
        return {"trial_id": identifier, "status": "ok", "candidate": candidate,
                "score": score}, None, None

    with patch.object(engine, "run_trial", side_effect=fit):
        assert engine._research_action(action, automatic=True)
    return calls


def replace_fold_hashes(result):
    """Keep a self-consistent positive receipt from a different development split."""
    for rows in result["evaluations"].values():
        for row in rows:
            row["split_hash"] = "different-development-split"
            row["execution_identity"]["split_hash"] = row["split_hash"]
            row["execution_identity_sha256"] = sha256(row["execution_identity"])
    for row in result["diagnostics"]["validation_audit"]["folds"]:
        row["split_hash"] = "different-development-split"


class TemporalEngineTests(unittest.TestCase):
    def make(self, directory, *, code=False):
        engine = fixture.construct(task_with_periods(directory))
        self.assertTrue(engine._incremental_selection_enabled)
        self.assertEqual(engine.split_info["confirmation"]["unit_kind"], "future_periods")
        populate(engine, code=code)
        return engine

    def test_four_period_constructor_reserves_future_before_adaptive_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            task = task_with_periods(directory)
            first = fixture.construct(copy.deepcopy(task))
            changed = copy.deepcopy(task)
            changed.y[first.confirmation_idx] = 10_000_000.
            changed.train["target"] = changed.y
            changed.profile = _build_profile(changed, _metadata(changed.dictionary))
            second = fixture.construct(changed)
            for field in ("train_idx", "valid_idx", "confirmation_idx"):
                np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
            self.assertEqual(set(first.task.X.period.iloc[first.train_idx]), {1, 2})
            self.assertEqual(set(first.task.X.period.iloc[first.valid_idx]), {3})
            self.assertEqual(set(first.task.X.period.iloc[first.confirmation_idx]), {4})
            self.assertEqual(first.split_info, second.split_info)
            self.assertEqual(compact_profile(first.task.profile), compact_profile(second.task.profile))
            self.assertEqual(first.planner.task, second.planner.task)
            np.testing.assert_array_equal(first.test_initial_writes[0][0], second.test_initial_writes[0][0])

    def test_actual_one_earlier_pair_supports_exactly_one_conditional_final_check(self):
        for code in (False, True):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                engine = self.make(directory, code=code)
                calls = measure(engine, code=code)
                self.assertEqual(len(calls), 2, "One earlier period yields one matched pair, not invented folds")
                for fold in calls:
                    self.assertEqual(set(engine.task.X.period.iloc[fold["train_idx"]]), {1})
                    self.assertEqual(set(engine.task.X.period.iloc[fold["valid_idx"]]), {2})
                    self.assertFalse(np.intersect1d(fold["valid_idx"], engine.confirmation_idx).size)
                with patch("frankenml_engine.supervised_confirmation_decision",
                           wraps=supervised_confirmation_decision) as guard:
                    first = engine.select(final=True)
                    second = engine.select(final=True)
                self.assertEqual(guard.call_count, 1)
                self.assertIs(guard.call_args.kwargs["temporal_evidence_confirmed"], True)
                decision = first["selection_guard"]["decision"]
                self.assertTrue(decision["accepted"], decision)
                self.assertEqual(decision["method"], "conditional_future_period_check_no_bootstrap_certainty")
                self.assertIsNone(decision["utility_delta_interval"])
                self.assertEqual([m["trial_id"] for m in first["members"]], ["child"])
                self.assertEqual(first["members"], second["members"])
                with self.assertRaises(RuntimeError):
                    engine._research_action({"tool": "inspect_trial", "trial_id": "child"})

    def test_positive_comparison_on_other_fold_hash_cannot_authorize_temporal_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            measure(engine)
            result = engine.research_results[0]
            replace_fold_hashes(result)
            state = engine._decision_state()
            option = {"weights": np.array([0., 1.])}
            self.assertFalse(engine._temporal_proposal_evidence(option, state))
            final = engine.select(final=True)
            self.assertEqual(final["selection_guard"]["decision"]["reason"],
                             "earlier_rolling_development_evidence_required")
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])

    def test_explicit_two_fold_request_still_requires_both_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            measure(engine, folds=2)
            result = engine.research_results[0]
            self.assertEqual(result["action"]["folds"], 2)
            self.assertEqual(result["validation_plan"]["folds_created"], 1)
            with patch("frankenml_engine.supervised_confirmation_decision") as guard:
                final = engine.select(final=True)
            self.assertFalse(guard.called)
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])

    def test_code_needs_rolling_ablation_not_unrelated_positive_rolling_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory, code=True)
            measure(engine, code=True)
            measure(engine, code=False)
            replace_fold_hashes(engine.research_results[0])
            state = engine._decision_state()
            # Exact code ablation passed somewhere, but the earlier forward
            # comparison here only tested another recipe as the baseline.
            self.assertEqual(engine._selection_pools()[1], {0, 1})
            self.assertFalse(engine._temporal_proposal_evidence({"weights": np.array([0., 1.])}, state))
            final = engine.select(final=True)
            self.assertEqual(final["selection_guard"]["decision"]["reason"],
                             "earlier_rolling_development_evidence_required")

    def test_missing_or_negative_earlier_evidence_never_opens_future_comparison(self):
        for negative in (False, True):
            with self.subTest(negative=negative), tempfile.TemporaryDirectory() as directory:
                engine = self.make(directory, code=True)
                if negative:
                    measure(engine, code=True, negative=True)
                with patch("frankenml_engine.supervised_confirmation_decision") as guard:
                    final = engine.select(final=True)
                self.assertFalse(guard.called)
                self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])
                self.assertIn("child", [row["trial_id"] for row in final["selection_guard"]["excluded_llm_candidates"]])

    def test_cached_eligible_champion_is_rebuilt_after_sticky_negative_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory, code=True)
            engine.config = replace(engine.config, ensemble=True)
            measure(engine, code=True)
            pure, eligible = engine._selection_pools()
            self.assertEqual(eligible, {0, 1})
            champion = engine._champion_selection(eligible, "eligible")
            self.assertGreater(champion["weights"][1], 0.)
            negative = copy.deepcopy(engine.research_results[0])
            negative["trial_id"] = "research_negative"
            for row in negative["evaluations"]["candidate"]:
                row["score"] = 3.
            for row in negative["diagnostics"]["validation_audit"]["folds"]:
                row["utility_gain"] = -1.
            engine.research_results.append(negative)
            pure, eligible = engine._selection_pools()
            self.assertEqual(eligible, {0})
            champion = engine._champion_selection(eligible, "eligible")
            self.assertEqual(champion["weights"][1], 0.)
            self.assertEqual(engine._ensemble_champions["eligible"]["ids"], ("base",))

    def test_unaffordable_refit_retains_better_materialized_builtin_champion(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make(directory)
            engine.config = replace(engine.config, ensemble=True, refit=True, max_models=2)
            engine.remaining = lambda: 25.
            for record in engine.records:
                record["origin"] = "builtin"
                record["candidate"].pop("origin", None)
                record["candidate"].pop("parent_id", None)
                record["score"], record["utility"] = 2., -2.
            engine.successes = [(r, engine.y_valid + error, np.full(2, error))
                                for r, error in zip(engine.records, (2., -2.))]
            engine.reserve()
            champion = engine._champion_selection({0, 1}, "builtin")
            self.assertAlmostEqual(champion["score"], 0.)
            self.assertFalse(engine._selection_affordable(champion))
            provisional = engine.select()
            writes = engine._write.call_count
            with patch("frankenml_engine.supervised_confirmation_decision") as guard:
                final = engine.select(final=True)
            self.assertFalse(guard.called)
            self.assertEqual(len(final["members"]), 2)
            self.assertAlmostEqual(final["score"], provisional["score"])
            np.testing.assert_array_equal(final["weights"], provisional["weights"])
            self.assertEqual(final["selection_guard"]["baseline_members"],
                             final["selection_guard"]["proposal_members"])
            with patch.object(engine, "run_trial", side_effect=AssertionError("No affordable full refit")):
                engine.finalize()
            plan = json.loads((engine.directory / "refit_plan.json").read_text())
            self.assertEqual(plan["budget_selection"], "retain_locked_validation_models")
            self.assertFalse(plan["planned_trial_ids"])
            self.assertFalse(plan["published_trial_ids"])
            self.assertEqual(engine.best_state["members"], final["members"])
            self.assertEqual(engine._write.call_count, writes + 1, "Final lock publishes once; no weaker refit follows")


if __name__ == "__main__":
    unittest.main()
