"""Deadline failures must not masquerade as a complete full-data ensemble."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_models import fit_predict


class RefitBudgetTests(unittest.TestCase):
    def engine(self, directory, *, families=("catboost", "extra_trees"), costs=(10., 10.),
               seconds=120., ranking=False, actual_rows=80):
        engine = Engine.__new__(Engine)
        engine.config = Config(seconds=int(seconds), max_models=3)
        engine.directory = Path(directory)
        engine.task = SimpleNamespace(X=pd.DataFrame({"x": np.arange(100)}),
            task_type="ranking" if ranking else "regression", metric="ndcg@10" if ranking else "rmse",
            groups=np.repeat(np.arange(50), 2))
        engine.train_idx = np.arange(80)
        engine.valid_idx = np.arange(80, 84)
        engine.y_valid = np.array([0., 1., 0., 1.])
        engine.successes = []
        members = []
        for i, (family, cost) in enumerate(zip(families, costs)):
            trial = f"t{i}"
            candidate = {"family": family, "params": {}, "features": {}, "target_transform": "none",
                         "class_weight_power": 0., "parent_id": None}
            record = {"trial_id": trial, "candidate": candidate, "elapsed_seconds": cost,
                      "actual_training_rows": actual_rows, "utility": -float(i + 1),
                      "best_iteration": 20, "origin": "builtin", "status": "ok"}
            valid = engine.y_valid + i + 1.
            engine.successes.append((record, valid, np.full(3, 100. + i)))
            members.append({"trial_id": trial, "candidate": candidate, "weight": 1 / len(families),
                            "best_iteration": 20, "trial_seconds": cost})
        engine.best_state = {"members": members, "score": 1. if ranking else 9., "weights": np.full(len(members), 1 / len(members)),
                             "postprocess": {"kind": "identity"},
                             "selection_guard": {"baseline_trial_id": "t0"} if ranking else {}}
        initial = copy.deepcopy(engine.best_state)
        engine.select = lambda **kwargs: copy.deepcopy(initial)
        engine.refit_records, engine.refitted_models = [], {}
        engine.available = seconds
        engine.remaining = lambda: engine.available
        engine.writes, engine.calls = [], []
        def write(prediction, source, score=None, members=None):
            self.assertEqual(source, "full_data_refit")
            self.assertTrue(all(m["trial_id"] in engine.refitted_models for m in members))
            engine.writes.append((np.asarray(prediction).copy(), copy.deepcopy(members), score))
            np.savetxt(engine.directory / "submission.csv", prediction, delimiter=",")
        engine._write = write
        def worker(candidate, trial_id, allowance, full):
            engine.calls.append((trial_id, allowance, copy.deepcopy(candidate)))
            engine.available -= 10.
            parent = trial_id.removeprefix("refit_")
            i = int(parent[1:])
            row = {"trial_id": trial_id, "status": "ok", "best_iteration": 20,
                   "actual_training_rows": 100, "actual_training_target_rows": 100,
                   "actual_validation_rows": 0, "metadata": {"cooperative_deadline_reached": False},
                   "training_completed": True}
            return row, None, np.full(3, 10. + i)
        engine.run_trial = worker
        return engine

    def test_reserve_covers_diverse_family_outside_top_eight(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("lightgbm",) * 8 + ("extra_trees",),
                                 costs=(1.,) * 8 + (100.,), seconds=300)
            engine.best_state["members"] = engine.best_state["members"][:1]
            value = engine.reserve()
            self.assertIn("t8", engine._refit_reservation_pool)
            self.assertGreaterEqual(value, 180.)

    def test_reserve_includes_displaced_builtin_and_incumbent(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("lightgbm",) * 12, costs=(2.,) * 10 + (90., 80.))
            for r, _, _ in engine.successes[:10]:
                r["origin"] = "llm"
            engine.best_state["members"] = engine.best_state["members"][-1:]
            engine.reserve()
            self.assertTrue({"t10", "t11"}.issubset(engine._refit_reservation_pool))

    def test_reserve_scales_actual_training_rows_without_fraction_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("catboost",), costs=(40.,), seconds=120, actual_rows=20)
            self.assertEqual(engine.reserve(), 265.)
            self.assertEqual(engine._refit_cost_estimates["t0"], 250.)

    def test_unaffordable_member_is_not_given_a_too_small_time_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, costs=(100., 10.), seconds=60)
            engine.finalize()
            self.assertEqual([r[0] for r in engine.calls], ["refit_t1"])
            self.assertGreaterEqual(engine.calls[0][1], 18.)
            self.assertEqual(engine.best_state["members"][0]["trial_id"], "t1")
            self.assertEqual(engine.best_state["members"][0]["weight"], 1.)
            np.testing.assert_allclose(engine.writes[-1][0], 11.)

    def test_timeout_drops_old_prediction_and_updates_every_selection_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            normal = engine.run_trial
            def worker(candidate, trial, allowance, full):
                if trial == "refit_t1":
                    return {"trial_id": trial, "status": "timeout"}, None, None
                return normal(candidate, trial, allowance, full)
            engine.run_trial = worker
            engine.finalize()
            state = json.loads((engine.directory / "selection.json").read_text())
            self.assertEqual([m["trial_id"] for m in state["members"]], ["t0"])
            self.assertEqual(state["weights"], [1., 0.])
            self.assertTrue(state["refit_selection"]["complete"])
            self.assertEqual(state["score"], 1.)
            np.testing.assert_allclose(np.loadtxt(engine.directory / "submission.csv"), 10.)
            with np.load(engine.directory / "selected_predictions.npz") as arrays:
                np.testing.assert_allclose(arrays["test_pred"], 10.)
                np.testing.assert_allclose(arrays["valid_pred"], engine.y_valid + 1.)
            plan = json.loads((engine.directory / "refit_plan.json").read_text())
            self.assertEqual(plan["incomplete_trial_ids"], ["t1"])

    def test_budget_reduction_uses_inner_quality_not_largest_ensemble_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, costs=(20., 15.), seconds=60)
            state = copy.deepcopy(engine.best_state)
            state["members"][0]["weight"] = .1
            state["members"][1]["weight"] = .9
            engine.select = lambda **kwargs: copy.deepcopy(state)
            engine.finalize()
            # Both singles fit, the full blend does not; t0 is the stronger
            # measured single despite its lower original ensemble weight.
            self.assertEqual([r[0] for r in engine.calls], ["refit_t0"])

    def test_deadline_truncated_catboost_is_not_a_complete_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            normal = engine.run_trial
            def worker(candidate, trial, allowance, full):
                row, valid, pred = normal(candidate, trial, allowance, full)
                if trial == "refit_t0":
                    row["best_iteration"] = 7
                    row["metadata"]["cooperative_deadline_reached"] = True
                return row, valid, pred
            engine.run_trial = worker
            engine.finalize()
            self.assertNotIn("t0", engine.refitted_models)
            self.assertEqual(engine.refit_records[0]["status"], "incomplete_refit")
            self.assertTrue(engine.refit_records[0]["refit_completion"]["full_training_rows"])
            self.assertFalse(engine.refit_records[0]["refit_completion"]["iterations_complete"])
            self.assertEqual([m["trial_id"] for m in engine.best_state["members"]], ["t1"])

    def test_real_lightgbm_natural_convergence_is_full_fit_not_timeout(self):
        X = pd.DataFrame({"x": np.tile(np.arange(40, dtype=float), 2)})
        y = np.r_[np.arange(40, dtype=float), -np.arange(40, dtype=float)]
        candidate = {"family": "lightgbm", "params": {"n_estimators": 20, "min_child_samples": 2,
            "subsample": 1., "subsample_freq": 0, "colsample_bytree": 1.}, "features": {},
            "target_transform": "none", "class_weight_power": 0.}
        result = fit_predict(X, y, None, X.iloc[:3], task_type="regression", metric="rmse",
                             n_classes=0, candidate=candidate, seed=1, threads=1, max_seconds=10)
        self.assertLess(result["best_iteration"], 20)
        self.assertFalse(result["metadata"]["cooperative_deadline_reached"])
        self.assertTrue(result["metadata"]["full_fit_natural_convergence"])
        for hit_deadline in (False, True):
            with self.subTest(hit_deadline=hit_deadline), tempfile.TemporaryDirectory() as directory:
                engine = self.engine(directory, families=("lightgbm",), costs=(2.,))
                def worker(c, trial, allowance, full):
                    metadata = {**result["metadata"], "cooperative_deadline_reached": hit_deadline}
                    return {"trial_id": trial, "status": "ok", "best_iteration": result["best_iteration"],
                            "metadata": metadata, "actual_training_rows": 100,
                            "actual_training_target_rows": 100, "actual_validation_rows": 0}, None, result["test_pred"]
                engine.run_trial = worker
                engine.finalize()
                self.assertEqual(bool(engine.writes), not hit_deadline)
                self.assertFalse(engine.refit_records[0]["refit_completion"]["iterations_complete"])
                self.assertEqual(engine.refit_records[0]["refit_completion"]["fit_capacity_complete"], not hit_deadline)

    def test_lightgbm_constant_fallback_never_claims_solver_convergence(self):
        for task_type in ("classification", "regression"):
            with self.subTest(task_type=task_type):
                X = pd.DataFrame({"x": np.arange(20) if task_type == "classification" else np.zeros(20)})
                result = fit_predict(X, np.zeros(20), None, X.iloc[:3], task_type=task_type,
                    metric="accuracy" if task_type == "classification" else "rmse", n_classes=1,
                    candidate={"family": "lightgbm", "params": {}, "features": {}, "target_transform": "none"},
                    seed=1, threads=1, max_seconds=10)
                self.assertFalse(result["metadata"]["full_fit_natural_convergence"])
                self.assertEqual(len(result["test_pred"]), 3)

    def test_all_failed_refits_keep_truthful_validation_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory)
            engine.run_trial = lambda c, t, a, full: ({"trial_id": t, "status": "timeout"}, None, None)
            engine.finalize()
            self.assertFalse(engine.writes)
            self.assertFalse(engine.best_state["refit_selection"]["complete"])
            self.assertEqual(len(engine.best_state["members"]), 2)
            self.assertFalse(engine.refitted_models)

    def test_wrong_fit_row_count_is_rejected_even_with_all_iterations(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("lightgbm",), costs=(10.,))
            normal = engine.run_trial
            def worker(*args, **kwargs):
                row, valid, pred = normal(*args, **kwargs)
                row["actual_training_rows"] = 80
                return row, valid, pred
            engine.run_trial = worker
            engine.finalize()
            self.assertFalse(engine.writes)
            self.assertFalse(engine.refit_records[0]["refit_completion"]["full_training_rows"])

    def test_ranking_does_not_publish_an_unconfirmed_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("lightgbm_ranker", "catboost_ranker"), ranking=True)
            normal = engine.run_trial
            def worker(candidate, trial, allowance, full):
                if trial == "refit_t1":
                    return {"trial_id": trial, "status": "timeout"}, None, None
                return normal(candidate, trial, allowance, full)
            engine.run_trial = worker
            engine.finalize()
            self.assertFalse(engine.writes)
            self.assertFalse(engine.best_state["refit_selection"]["complete"])
            self.assertEqual(len(engine.best_state["members"]), 2)

    def test_ranking_budget_fallback_is_only_predeclared_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.engine(directory, families=("lightgbm_ranker", "catboost_ranker"),
                                 costs=(10., 100.), seconds=60, ranking=True)
            engine.finalize()
            self.assertEqual([r[0] for r in engine.calls], ["refit_t0"])
            self.assertEqual(engine.best_state["refit_selection"]["ranking_fallback"], "predeclared_clean_baseline")


if __name__ == "__main__":
    unittest.main()
