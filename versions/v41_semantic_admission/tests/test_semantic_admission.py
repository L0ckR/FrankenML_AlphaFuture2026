"""No-fit/API contracts for cross-field execution admission."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SRC = Path(os.environ.get("V41_SOURCE_DIR", Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(SRC))
from frankenml_candidates import effective_config, validate_candidate_semantics
from frankenml_context import resolve_recipe_override
from frankenml_llm import Planner, sanitize_candidate
from frankenml_search import ExperimentGraph, sanitize


def recipe(family="lightgbm", baseline="last_mean", loss=None, transform="none"):
    value = {"family": family, "params": {"n_estimators": 100}, "features": {
        "temporal_history": {"time_column": "period", "keys": [["entity", "attribute"]],
            "statistics": ["last", "mean"], "smoothing": 2.}},
        "target_transform": transform, "class_weight_power": 0.}
    if baseline is not None:
        value["features"]["temporal_history"]["residual_baseline"] = baseline
    if loss is not None:
        value["params"]["residual_loss"] = loss
    return value


def ensemble(first, second):
    return {"family": "llm_ensemble", "params": {}, "features": {},
        "ensemble": {"method": "blend", "weights": [.5, .5], "members": [
            {"trial_id": "parent_a", "recipe": copy.deepcopy(first)},
            {"trial_id": "parent_b", "recipe": copy.deepcopy(second)}]}}


class SemanticAdmissionTests(unittest.TestCase):
    def test_captured_failure_shape_is_rejected_without_mutation(self):
        c = recipe("xgboost", transform="log1p")
        before = copy.deepcopy(c)
        for action in (lambda: validate_candidate_semantics(c), lambda: sanitize(c),
                       lambda: effective_config(c, task_type="regression", metric="rmse")):
            with self.assertRaisesRegex(ValueError, "inherited residual_baseline"):
                action()
        self.assertIsNone(sanitize_candidate(c))
        self.assertEqual(c, before)

    def test_history_target_metric_matrix(self):
        for baseline in ("mean", "last_mean"):
            for metric in ("rmse", "mae"):
                effective_config(recipe(baseline=baseline), task_type="regression", metric=metric)
            for task, metric, transform in (("classification", "f1_macro", "none"),
                    ("ranking", "ndcg", "none"), ("regression", "r2", "none"),
                    ("regression", "rmse", "log1p"), ("regression", "mae", "signed_log1p")):
                with self.subTest(baseline=baseline, task=task, metric=metric, transform=transform):
                    with self.assertRaises(ValueError):
                        effective_config(recipe(baseline=baseline, transform=transform), task_type=task, metric=metric)

    def test_nonresidual_history_log_target_remains_legal(self):
        for baseline in (None, ""):
            c = recipe(baseline=baseline, transform="log1p")
            result = effective_config(c, task_type="regression", metric="rmse")
            self.assertEqual(result["target_transform"], "log1p")
            self.assertEqual(c["target_transform"], "log1p")
        with self.assertRaisesRegex(ValueError, "requires regression"):
            effective_config(recipe(baseline=None), task_type="classification", metric="f1_macro")

    def test_fair_prerequisite_matrix(self):
        effective_config(recipe(loss="fair"), task_type="regression", metric="rmse")
        for family, baseline, transform, task, metric in (
            ("xgboost", "last_mean", "none", "regression", "rmse"),
            ("lightgbm", None, "none", "regression", "rmse"),
            ("lightgbm", "", "none", "regression", "rmse"),
            ("lightgbm", "last_mean", "log1p", "regression", "rmse"),
            ("lightgbm", "last_mean", "none", "regression", "mae"),
            ("lightgbm", "last_mean", "none", "classification", "f1_macro")):
            with self.subTest(family=family, baseline=baseline, transform=transform, task=task, metric=metric):
                with self.assertRaises(ValueError):
                    effective_config(recipe(family, baseline, "fair", transform), task_type=task, metric=metric)

    def test_invalid_controls_cannot_disappear_in_normalization(self):
        for value in (None, False, 0, {}, [], "median", "none"):
            c = recipe(baseline=value)
            # None here means omitted in the builder; explicitly insert the invalid null.
            c["features"]["temporal_history"]["residual_baseline"] = value
            with self.subTest(baseline=value):
                with self.assertRaises(ValueError): sanitize(c)
                self.assertIsNone(sanitize_candidate(c))
        for family, value in (("xgboost", "fair"), ("catboost", "squared"), ("lightgbm", [])):
            c = recipe(family, loss=value)
            with self.assertRaises(ValueError): sanitize(c)
            self.assertIsNone(sanitize_candidate(c))

    def test_child_inherits_then_rejects_not_silently_disables_baseline(self):
        parent = {"trial_id": "p1", "candidate": recipe("xgboost"), "status": "ok"}
        child = resolve_recipe_override({"parent_id": "p1", "overrides": {"target_transform": "log1p"},
            "hypothesis": "Change target space", "evidence_claims": []}, [parent])
        with self.assertRaises(ValueError): sanitize(child)
        self.assertEqual(child["features"]["temporal_history"]["residual_baseline"], "last_mean")

    def test_explicit_child_decision_is_accepted_and_preserves_other_controls(self):
        parent = {"trial_id": "p1", "candidate": recipe(loss="fair"), "status": "ok"}
        child = resolve_recipe_override({"parent_id": "p1", "overrides": {
            "target_transform": "log1p", "features": {"temporal_history": {"residual_baseline": {"$delete": True}}},
            "params": {"residual_loss": "squared"}}, "hypothesis": "Explicit target-space decision", "evidence_claims": []}, [parent])
        effective_config(sanitize(child), task_type="regression", metric="rmse")
        self.assertNotIn("residual_baseline", child["features"]["temporal_history"])
        self.assertEqual(child["features"]["temporal_history"]["keys"], parent["candidate"]["features"]["temporal_history"]["keys"])
        self.assertEqual(parent["candidate"]["params"]["residual_loss"], "fair")

    def test_ensemble_members_use_same_semantic_contract(self):
        other = recipe("xgboost", baseline=None)
        good = ensemble(recipe(loss="fair"), other)
        effective_config(sanitize(good), task_type="regression", metric="rmse")
        for broken in (ensemble(recipe("lightgbm", transform="log1p"), other),
                       ensemble(recipe("xgboost", loss="fair"), other)):
            with self.assertRaises(ValueError): sanitize(broken)
        with self.assertRaises(ValueError): effective_config(good, task_type="regression", metric="mae")

    def test_graph_queue_rejects_contextual_violation_before_worker(self):
        graph = ExperimentGraph("regression", "mae", "portfolio", 20261028, "adaptive")
        self.assertEqual(graph.enqueue([recipe(loss="fair")]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "invalid_candidate")
        self.assertEqual(graph.external, [])

    def test_transfer_preserves_valid_history_and_rejects_incompatible_source(self):
        from frankenml_transfer_tools import _preserved_representation, _destination_params
        good = recipe()
        representation = _preserved_representation(good, "xgboost", "regression")
        self.assertEqual(representation["features"], good["features"])
        self.assertEqual(_destination_params("xgboost", {"n_estimators": 100}, good, "regression"), {"n_estimators": 100})
        with self.assertRaises(ValueError):
            _preserved_representation(recipe(transform="log1p"), "xgboost", "regression")
        with self.assertRaises(ValueError):
            _destination_params("lightgbm", {"n_estimators": 100, "residual_loss": "fair"}, recipe(baseline=None), "regression")

    def test_engine_full_refit_and_secondary_stop_before_worker(self):
        from frankenml_engine import Engine
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            engine = Engine.__new__(Engine)
            engine.directory = Path(directory)
            engine.train_idx, engine.valid_idx, engine.confirmation_idx = [0, 1], [2], []
            engine.split_hash, engine.y_valid = "synthetic", [1.]
            engine.task = SimpleNamespace(X_test=[{}], y=np.array([0., 0., 1.]))
            engine.graph = ExperimentGraph("regression", "rmse", "portfolio", 1, "adaptive")
            evaluation = {"train_idx": [0], "valid_idx": [1], "split_hash": "secondary"}
            # Only this tiny synthetic array is supplied; no input task files.
            with patch("frankenml_engine.run_worker", side_effect=AssertionError("Worker must not start")) as worker:
                for full in (False, True):
                    with self.assertRaises(ValueError):
                        engine.run_trial(recipe(transform="log1p"), "invalid", 1., full=full)
                with self.assertRaises(ValueError):
                    engine.run_trial(recipe(transform="log1p"), "invalid_secondary", 1., evaluation=evaluation)
                worker.assert_not_called()

    def test_planner_returns_actionable_rejection_before_coder_or_worker(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "0"}, clear=True):
            planner = Planner({"task_type": "regression", "metric": "rmse"}, Path(directory), time.monotonic()+60, enabled=False, loop="adaptive")
            parent = {"trial_id": "p1", "candidate": recipe("xgboost"), "status": "ok", "score": 30., "utility": -30.}
            response = {"candidates": [{"parent_id": "p1", "overrides": {"target_transform": "log1p"},
                "hypothesis": "Target transform", "evidence_claims": []}]}
            with patch.object(planner, "_reject_proposal", wraps=planner._reject_proposal) as reject:
                turn = planner._propose_steps({}, [parent], [parent], 300.)
                next(turn)  # Offline delivery only; transport is never dispatched.
                with self.assertRaises(StopIteration) as done: turn.send(response)
                self.assertEqual(done.exception.value, [])
                self.assertEqual(reject.call_args.args[0], "incompatible_recipe_semantics")
                self.assertIn("inherited residual_baseline", reject.call_args.args[1])
                self.assertEqual(planner.calls, 0)
                feedback = planner._compact_payload({}, [parent], [parent], 300., {})
                row = feedback["recent_proposal_rejections"][-1]
                self.assertEqual(row["reason"], "incompatible_recipe_semantics")
                self.assertIn("inherited residual_baseline", row["error"])
                self.assertFalse(row["error_truncated"])

    def test_valid_ordinary_portfolios_still_have_execution_identities(self):
        for task, metric in (("regression", "rmse"), ("regression", "mae"), ("classification", "f1_macro")):
            graph = ExperimentGraph(task, metric, "portfolio", 20261028, "adaptive")
            self.assertGreater(len(graph.drafts), 3)
            for candidate in graph.drafts: graph.semantic_fingerprint(candidate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
