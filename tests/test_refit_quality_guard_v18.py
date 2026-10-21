"""A complete refit must not replace a stronger saved selection with a worse subset.

All outputs and worker statuses are synthetic. No estimator is fitted and no
provider, official targets or external evaluation data are used.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_metrics import score_predictions


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RefitQualityGuardTests(unittest.TestCase):
    def engine(self, directory, valid_predictions, weights, *, task_type="classification",
               costs=None, seconds=120., failures=(), full_predictions=None,
               families=None, inner_scores=None):
        e = Engine.__new__(Engine)
        e.config = Config(seconds=int(seconds), max_models=3, llm=False)
        e.directory = Path(directory)
        e.journal = Mock()
        supervised = task_type in {"classification", "regression"}
        e.task = SimpleNamespace(X=pd.DataFrame({"x": np.arange(100)}), task_type=task_type,
            metric={"classification": "macro_f1", "regression": "rmse",
                    "clustering": "silhouette", "anomaly_detection": "anomaly"}[task_type],
            classes=list(range(10)) if task_type == "classification" else [],
            y=(np.arange(100) % 10 if task_type == "classification" else np.arange(100, dtype=float))
              if supervised else None, groups=None)
        e.train_idx, e.valid_idx = np.arange(80), np.arange(80, 100)
        e.y_valid = (np.arange(20) % 10 if task_type == "classification" else np.arange(20, dtype=float)) \
                    if supervised else None
        e.successes, members = [], []
        costs = costs or [10.] * len(valid_predictions)
        families = families or ["catboost", "lightgbm", "histgb"]
        for i, (valid, weight, cost) in enumerate(zip(valid_predictions, weights, costs)):
            candidate = {"family": families[i], "params": {}, "features": {},
                         "class_weight_power": 0., "target_transform": "none", "parent_id": None}
            score = float(score_predictions(e.y_valid, valid, e.task.metric)) if supervised else inner_scores[i]
            record = {"trial_id": f"t{i}", "candidate": candidate, "elapsed_seconds": cost,
                      "actual_training_rows": 80, "best_iteration": 20, "origin": "builtin", "status": "ok",
                      "score": score, "utility": -score if task_type == "regression" else (score or 0.)}
            e.successes.append((record, np.asarray(valid), np.asarray(valid).copy()))
            if weight > 0:
                members.append({"trial_id": f"t{i}", "candidate": candidate, "weight": weight,
                                "best_iteration": 20, "trial_seconds": cost})
        e.records = [r for r, _, _ in e.successes]
        blended = sum(w * np.asarray(p) for w, p in zip(weights, valid_predictions))
        initial_score = float(score_predictions(e.y_valid, blended, e.task.metric)) if supervised else inner_scores[0]
        initial = {"members": members, "weights": np.asarray(weights), "score": initial_score,
                   "postprocess": {"kind": "identity"}}
        e.best_state = copy.deepcopy(initial)
        e.select = lambda **kwargs: copy.deepcopy(initial)
        e.refit_records, e.refitted_models = [], {}
        e.remaining = lambda: seconds
        e.writes, e.calls = [], []

        def write(prediction, source, score=None, members=None):
            labels = np.argmax(prediction, axis=1) if task_type == "classification" else prediction
            pd.DataFrame({"id": np.arange(len(labels)), "prediction": labels}).to_csv(e.directory / "submission.csv", index=False)
            # Stand-in for the real writer's separate CSV provenance. A rejected
            # proposal must not call the writer or alter either artifact.
            provenance = {"source": source, "score": score, "members": [m["trial_id"] for m in members],
                          "csv_sha256": sha(e.directory / "submission.csv")}
            (e.directory / "submission_state.json").write_text(json.dumps(provenance, sort_keys=True))
            e.writes.append({"source": source, "score": score, "members": copy.deepcopy(members),
                             "prediction": np.asarray(prediction).copy()})

        e._write = write
        e._write(blended, "selected_validation_models", initial_score, members)
        np.savez_compressed(e.directory / "selected_predictions.npz", valid_pred=blended, test_pred=blended)
        e.initial_hashes = {name: sha(e.directory / name) for name in
                           ("submission.csv", "submission_state.json", "selected_predictions.npz")}
        e.writes.clear()

        def worker(candidate, identifier, allowance, full):
            self.assertTrue(full)
            index = int(identifier.removeprefix("refit_t"))
            e.calls.append(identifier)
            if index in failures:
                return {"trial_id": identifier, "status": "timeout"}, None, None
            prediction = valid_predictions[index] if full_predictions is None else full_predictions[index]
            record = {"trial_id": identifier, "status": "ok", "training_completed": True, "best_iteration": 20,
                      "actual_training_rows": 100, "actual_training_target_rows": 100 if supervised else 0,
                      "actual_validation_rows": 0, "metadata": {"cooperative_deadline_reached": False}}
            return record, None, np.asarray(prediction).copy()
        e.run_trial = worker
        return e

    def assert_checkpoint_unchanged(self, engine):
        self.assertFalse(engine.writes)
        for name, digest in engine.initial_hashes.items():
            self.assertEqual(sha(engine.directory / name), digest, name)
        self.assertFalse(engine.best_state["refit_selection"]["complete"])
        plan = json.loads((engine.directory / "refit_plan.json").read_text())
        self.assertTrue(plan["rejected_publications"])
        self.assertFalse(plan["published_trial_ids"])
        self.assertTrue(engine.journal.emit.called)
        return plan

    def test_classification_zero_f1_affordable_subset_keeps_original_csv_and_provenance(self):
        good = np.eye(10)[np.arange(20) % 10]
        bad = np.roll(good, 1, axis=1)
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, [good, bad], [.7, .3], costs=[100., 5.], seconds=60.)
            self.assertEqual(e.best_state["score"], 1.)
            e.finalize()
            self.assertEqual(e.calls, ["refit_t1"])
            plan = self.assert_checkpoint_unchanged(e)
            self.assertEqual(plan["rejected_publications"][0]["candidate_inner_score"], 0.)
            self.assertEqual(e.best_state["score"], 1.)
            self.assertIn("t1", e.refitted_models)  # Completed work is retained as evidence.

    def test_regression_worse_affordable_subset_keeps_lower_rmse_checkpoint(self):
        truth = np.arange(20, dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, [truth + .2, truth + 10.], [.9, .1], task_type="regression",
                            costs=[100., 5.], seconds=60.)
            initial = e.best_state["score"]
            e.finalize()
            plan = self.assert_checkpoint_unchanged(e)
            self.assertGreater(plan["rejected_publications"][0]["candidate_inner_score"], initial)
            self.assertAlmostEqual(e.best_state["score"], initial)

    @staticmethod
    def complementary_predictions():
        good = np.eye(10)[np.arange(20) % 10]
        wrong = np.roll(good, 1, axis=1)
        # Each member is wrong on half the rows; the other member is strongly
        # correct there, so their equal-weight blend is correct on every row.
        uncertain_wrong = .4 * good + .6 * wrong
        first, second = good.copy(), good.copy()
        first[:10], second[10:] = uncertain_wrong[:10], uncertain_wrong[10:]
        return first, second

    def test_partial_refit_then_timeout_cannot_downgrade_stronger_prior_blend(self):
        predictions = self.complementary_predictions()
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, predictions, [.5, .5], failures=(1,))
            self.assertEqual(e.best_state["score"], 1.)
            e.finalize()
            self.assert_checkpoint_unchanged(e)
            self.assertEqual(e.calls, ["refit_t0", "refit_t1"])
            self.assertIn("t0", e.refitted_models)
            self.assertNotIn("t1", e.refitted_models)

    def test_complete_original_members_publish_after_inferior_partial_was_rejected(self):
        predictions = self.complementary_predictions()
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, predictions, [.5, .5])
            e.finalize()
            self.assertEqual(len(e.writes), 1)
            self.assertEqual([m["trial_id"] for m in e.writes[0]["members"]], ["t0", "t1"])
            self.assertTrue(e.best_state["refit_selection"]["complete"])
            self.assertEqual(e.best_state["score"], 1.)
            plan = json.loads((e.directory / "refit_plan.json").read_text())
            self.assertEqual(len(plan["rejected_publications"]), 1)
            self.assertEqual(plan["published_trial_ids"], ["t0", "t1"])
            self.assertNotEqual(sha(e.directory / "submission_state.json"), e.initial_hashes["submission_state.json"])

    def test_same_full_members_use_saved_inner_predictions_without_scoring_test_outputs(self):
        good = np.eye(10)[np.arange(20) % 10]
        arbitrary_full_test_output = np.roll(good, 1, axis=1)
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, [good], [1.], full_predictions=[arbitrary_full_test_output])
            e.finalize()
            self.assertEqual(len(e.writes), 1)
            self.assertEqual(e.best_state["score"], 1.)
            self.assertTrue(e.best_state["refit_selection"]["complete"])
            np.testing.assert_array_equal(e.writes[0]["prediction"], arbitrary_full_test_output)
            self.assertNotEqual(sha(e.directory / "submission.csv"), e.initial_hashes["submission.csv"])

    def test_anomaly_anchor_timeout_cannot_publish_llm_only_or_expand_its_weight(self):
        anchor = np.linspace(0., 1., 20)
        llm_scores = anchor[::-1].copy()
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, [anchor, llm_scores], [.75, .25],
                            task_type="anomaly_detection", failures=(0,),
                            families=["anomaly_ensemble", "isolation_forest"], inner_scores=[None, None])
            e.records[1]["origin"] = "llm"
            e.records[1]["candidate"]["origin"] = "llm"
            e.finalize()
            self.assertEqual(e.calls, ["refit_t0", "refit_t1"])
            plan = self.assert_checkpoint_unchanged(e)
            self.assertEqual(plan["incomplete_trial_ids"], ["t0"])
            self.assertEqual(plan["completed_trial_ids"], ["t1"])
            self.assertEqual([(m["trial_id"], m["weight"]) for m in e.best_state["members"]],
                             [("t0", .75), ("t1", .25)])
            self.assertIsNone(e.best_state["score"])
            rejection = plan["rejected_publications"][0]
            self.assertEqual(rejection["trial_ids"], ["t1"])
            self.assertEqual(rejection["reason"], "unsupervised_selection_changed_without_quality_confirmation")
            self.assertNotIn("candidate_inner_score", rejection)
            self.assertIn("t1", e.refitted_models)

    def test_clustering_cheap_alternative_cannot_inherit_selected_models_geometry_score(self):
        original_labels = np.arange(20) % 2
        alternative_labels = np.arange(20) % 3
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory, [original_labels, alternative_labels], [1., 0.],
                            task_type="clustering", costs=[100., 5.], seconds=60.,
                            families=["kmeans", "minibatch_kmeans"], inner_scores=[.7, .2])
            e.finalize()
            self.assertEqual(e.calls, ["refit_t1"])
            plan = self.assert_checkpoint_unchanged(e)
            self.assertTrue(plan["affordable_alternative"])
            self.assertEqual(plan["budget_excluded"], ["t0"])
            self.assertEqual(e.best_state["score"], .7)
            self.assertEqual([m["trial_id"] for m in e.best_state["members"]], ["t0"])
            rejection = plan["rejected_publications"][0]
            self.assertEqual(rejection["trial_ids"], ["t1"])
            self.assertEqual(rejection["reason"], "unsupervised_selection_changed_without_quality_confirmation")
            self.assertNotIn("candidate_inner_score", rejection)
            self.assertIn("t1", e.refitted_models)


if __name__ == "__main__":
    unittest.main()
