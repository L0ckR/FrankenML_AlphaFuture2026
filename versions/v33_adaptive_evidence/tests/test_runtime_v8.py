"""Regression checks for settings lost at the search/worker boundary and budgets."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_ensemble import convex_ensemble
from frankenml_models import _clean_parameters
from frankenml_search import ExperimentGraph, sanitize


class SearchParameterTests(unittest.TestCase):
    def test_unlimited_depth_survives_search_and_worker(self):
        for family, value, expected in (("lightgbm", -1, -1),
                                        ("extra_trees", 24, 24),
                                        ("extra_trees", None, None)):
            with self.subTest(family=family, depth=value):
                candidate = sanitize({"family": family, "params": {"max_depth": value}})
                fitted, ignored = _clean_parameters(family, candidate["params"])
                self.assertEqual(fitted["max_depth"], expected)
                self.assertFalse(ignored)

    def test_supported_categorical_and_solver_controls_reach_worker(self):
        cases = {
            "lightgbm": {"cat_smooth": 20., "cat_l2": 12., "max_cat_to_onehot": 8,
                         "min_data_in_bin": 1, "early_stopping_rounds": 120},
            "catboost": {"one_hot_max_size": 12, "leaf_estimation_iterations": 5},
            "linear": {"solver": "lsqr", "tol": 1e-5, "max_iter": 2500},
        }
        for family, params in cases.items():
            with self.subTest(family=family):
                candidate = sanitize({"family": family, "params": params})
                fitted, ignored = _clean_parameters(family, candidate["params"])
                self.assertEqual(fitted, params)
                self.assertFalse(ignored)

    def test_signed_log_is_preserved_and_nonfinite_settings_rejected(self):
        candidate = sanitize({"family": "lightgbm", "target_transform": "signed_log1p"})
        self.assertEqual(candidate["target_transform"], "signed_log1p")
        for malformed in ({"params": {"learning_rate": float("nan")}},
                          {"class_weight_power": float("inf")}):
            with self.assertRaises(ValueError):
                sanitize({"family": "lightgbm", **malformed})

    def test_log_mutation_preserves_history_without_incompatible_residual_scale(self):
        candidate = sanitize({"family": "lightgbm", "features": {"temporal_history": {
            "time_column": "period", "keys": [["entity"]], "residual_baseline": "last_mean"}}})
        parent = {"trial_id": "parent", "candidate": candidate, "utility": -1.}
        graph = ExperimentGraph("regression", "rmse", "portfolio", 1)
        changed = [c for c in graph._mutations(parent, [parent]) if c["changed_component"] == "target"]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0]["target_transform"], "log1p")
        self.assertEqual(changed[0]["features"]["temporal_history"]["keys"], [["entity"]])
        self.assertNotIn("residual_baseline", changed[0]["features"]["temporal_history"])
        self.assertEqual(candidate["features"]["temporal_history"]["residual_baseline"], "last_mean")


class RuntimeBudgetTests(unittest.TestCase):
    def test_complementary_family_can_enter_even_after_eight_stronger_models(self):
        engine = Engine.__new__(Engine)
        truth = np.arange(20, dtype=float)
        errors = np.tile([-1., 1.], 10)
        predictions = [truth + (1. + i * .05) * errors for i in range(8)] + [truth - 2. * errors]
        engine.successes = [({"utility": -float(np.sqrt(np.mean((p - truth) ** 2))),
                             "candidate": {"family": "lightgbm" if i < 8 else "extra_trees"}},
                            p, p) for i, p in enumerate(predictions)]
        ordinary = list(range(8))
        diverse = engine._diverse_finalists(ordinary)
        base = convex_ensemble(truth, [predictions[i] for i in ordinary], "rmse", 3)
        improved = convex_ensemble(truth, [predictions[i] for i in diverse], "rmse", 3)
        self.assertLess(improved["score"], base["score"] * .1)
        self.assertGreater(improved["weights"][-1], 0)

    def test_refit_budget_includes_possible_ensemble_members(self):
        engine = Engine.__new__(Engine)
        engine.config = Config(seconds=1000, max_models=3)
        engine.task = SimpleNamespace(X=pd.DataFrame({"x": np.arange(100)}))
        engine.train_idx = np.arange(80)
        engine.best_state = {"members": [{"trial_seconds": 30.}]}
        engine.successes = [({"utility": 1. - i * .1, "elapsed_seconds": cost}, None, None)
                            for i, cost in enumerate((30., 80., 90.))]
        self.assertAlmostEqual(engine.reserve(), 375.)
        engine.config = Config(seconds=1000, max_models=3, ensemble=False)
        self.assertAlmostEqual(engine.reserve(), 220.)

    def test_cached_features_do_not_copy_source_frames(self):
        engine = Engine.__new__(Engine)
        engine.split_hash = "test_split"
        code = "def transform(train, valid, test): return train, valid, test"
        key = hashlib.sha256(code.encode()).hexdigest() + engine.split_hash
        frames = [pd.DataFrame({"x": [1]})]
        engine.feature_cache = {key: frames}
        # Deliberately no engine.task: a cache hit must not access or copy it.
        self.assertIs(engine._frames({"feature_code": code}), frames)

    def test_generated_feature_cache_evicts_old_frames_at_memory_budget(self):
        engine = Engine.__new__(Engine)
        engine.config = Config(memory_mb=512)
        engine.task = SimpleNamespace(X=pd.DataFrame({"x": [1., 2., 3., 4.]}),
                                      X_test=pd.DataFrame({"x": [5., 6.]}))
        engine.train_idx, engine.valid_idx = np.array([0, 1]), np.array([2, 3])
        engine.split_hash = "test_split"
        engine.feature_cache = {"old": [pd.DataFrame({"x": [0.]})] * 3}
        engine.directory = Path(".")
        engine.remaining = lambda: 100.
        engine.journal = SimpleNamespace(emit=lambda *args, **kwargs: None)
        code = "def transform(train, valid, test): return train, valid, test"

        def transform(**kwargs):
            return {"status": "ok", "frames": [frame.copy() for frame in kwargs["frames"]]}

        # Simulate three 16-MiB frames without allocating a large test fixture.
        with patch("frankenml_sandbox.transform_features_isolated", side_effect=transform), \
             patch.object(pd.DataFrame, "memory_usage", return_value=pd.Series([16 * 1024 ** 2])):
            result = engine._frames({"feature_code": code})
        self.assertEqual(len(result), 3)
        self.assertNotIn("old", engine.feature_cache)
        self.assertEqual(len(engine.feature_cache), 1)


if __name__ == "__main__":
    unittest.main()
