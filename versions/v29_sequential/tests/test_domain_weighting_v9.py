"""Leakage, runtime, and refit contracts of optional domain adaptation."""
from __future__ import annotations
import copy
import pickle
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_domain import _domain_folds, conditional_domain_weights
from frankenml_journal import fingerprint
from frankenml_models import fit_predict, predict_bundle
from frankenml_search import initial_portfolio, sanitize


class DomainWeightingTests(unittest.TestCase):
    def test_small_or_unfunded_trial_has_explicit_uniform_fallback(self):
        X = pd.DataFrame({"x": np.arange(1000)})
        for train, seconds, reason in [(X.iloc[:100], 10., "insufficient_rows"),
                                       (X, 2., "insufficient_time_budget")]:
            weights, info = conditional_domain_weights(train, np.arange(len(train)) % 2, X,
                                                        max_seconds=seconds)
            np.testing.assert_equal(weights, np.ones(len(train)))
            self.assertFalse(info["applied"])
            self.assertEqual(info["reason"], reason)

    def test_dtype_promotion_preserves_exact_group_folds(self):
        frames = [pd.DataFrame({"x": np.arange(100)}),
                  pd.DataFrame({"x": pd.Categorical(np.arange(100))}),
                  pd.DataFrame({"x": pd.Series(np.arange(100), dtype="Int64")})]
        for source in frames:
            combined = pd.concat([source, pd.DataFrame({"x": [np.nan, 101.]})], ignore_index=True)
            numeric = set(combined.select_dtypes(include="number").columns)
            np.testing.assert_equal(_domain_folds(source, numeric, 71),
                                    _domain_folds(combined, numeric, 71)[:len(source)])

    def test_identical_source_target_has_no_adaptation(self):
        rng = np.random.default_rng(421)
        X = pd.DataFrame({"x": rng.normal(size=1000), "c": np.where(np.arange(1000) % 2, "a", "b")})
        weights, info = conditional_domain_weights(X, np.arange(len(X)) % 2, X.copy(),
                                                    threads=2, max_seconds=15.)
        self.assertFalse(info["applied"], info)
        self.assertEqual(info["reason"], "weak_domain_signal")
        np.testing.assert_equal(weights, np.ones(len(X)))

    def test_covariate_shift_is_bounded_and_preserves_training_class_mass(self):
        rng = np.random.default_rng(231)
        X = pd.DataFrame({"x": rng.normal(size=1600), "c": np.where(np.arange(1600) % 2, "a", "b")})
        T = pd.DataFrame({"x": rng.normal(1.5, 1., size=900), "c": np.where(np.arange(900) % 2, "a", "b")})
        y = (X.x.to_numpy() + rng.normal(size=len(X)) > .7).astype(int)
        weights, info = conditional_domain_weights(X, y, T, seed=17, threads=2, max_seconds=15.,
                                                    max_source_rows=1000, max_target_rows=500)
        self.assertTrue(info["applied"], info)
        self.assertLessEqual(info["sampled_source_rows"], 1000)
        self.assertLessEqual(info["sampled_target_rows"], 500)
        self.assertGreater(info["domain_oof_auc"], .7)
        self.assertGreater(np.std(weights), .1)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights > 0).all())
        for cls in np.unique(y):
            self.assertAlmostEqual(weights[y == cls].mean(), 1.)
        self.assertFalse(info["validation_labels_used"])
        self.assertFalse(info["target_labels_used"])

    def test_worker_passes_training_labels_only_and_recomputes_refit(self):
        import lightgbm as lgb
        rng = np.random.default_rng(23)
        X = pd.DataFrame({"x": rng.normal(size=180)})
        y = (X.x.to_numpy() > .6).astype(int)
        V, yv, T = X.iloc[:35].copy(), y[:35].copy(), X.iloc[35:55].copy()
        candidate = {"family": "lightgbm", "params": {"n_estimators": 20, "num_leaves": 7},
                     "features": {"domain_weighting": "conditional"}, "class_weight_power": .5}
        calls, captured_weights = [], []
        def domain(train, labels, test, **kwargs):
            calls.append((train.copy(), labels.copy(), test.copy(), kwargs))
            weights = np.linspace(.5, 1.5, len(labels))
            for cls in np.unique(labels): weights[labels == cls] /= weights[labels == cls].mean()
            return weights, {"applied": True, "requested": True}
        original = lgb.LGBMClassifier.fit
        def capture(estimator, features, labels, **kwargs):
            captured_weights.append(kwargs["sample_weight"].copy())
            self.assertNotIn("eval_sample_weight", kwargs)
            return original(estimator, features, labels, **kwargs)
        kwargs = dict(task_type="classification", metric="macro_f1", n_classes=2,
                      candidate=candidate, seed=23, threads=2, max_seconds=20.)
        with patch("frankenml_domain.conditional_domain_weights", side_effect=domain), patch.object(lgb.LGBMClassifier, "fit", capture):
            result = fit_predict(X, y, V, T, y_valid=yv, **kwargs)
            altered = fit_predict(X, y, V, T, y_valid=1 - yv, **kwargs)
            full_X, full_y = pd.concat([X, V], ignore_index=True), np.r_[y, yv]
            full = fit_predict(full_X, full_y, None, T, **kwargs)
        np.testing.assert_array_equal(calls[0][1], y)
        pd.testing.assert_frame_equal(calls[0][3]["source_extra"], V)
        self.assertEqual(len(calls[2][1]), len(full_y))
        self.assertIsNone(calls[2][3]["source_extra"])
        np.testing.assert_allclose(captured_weights[0], captured_weights[1])
        counts = np.bincount(y)
        ratio = captured_weights[0][y == 1].mean() / captured_weights[0][y == 0].mean()
        self.assertAlmostEqual(ratio, (counts[0] / counts[1]) ** .5)
        restored = pickle.loads(pickle.dumps(full["model"]))
        np.testing.assert_allclose(predict_bundle(restored, T), full["test_pred"])

    def test_domain_is_distinct_optional_classification_hypothesis(self):
        drafts = initial_portfolio("classification", "macro_f1")
        adapted = [c for c in drafts if c["features"].get("domain_weighting") == "conditional"]
        self.assertEqual(len(adapted), 1)
        self.assertNotEqual(fingerprint(drafts[2]), fingerprint(adapted[0]))
        self.assertFalse(any(c["features"].get("domain_weighting") for c in initial_portfolio("regression", "rmse")))
        for invalid in ("external_labels", [], {}):
            candidate = copy.deepcopy(adapted[0]); candidate["features"]["domain_weighting"] = invalid
            with self.assertRaises(ValueError): sanitize(candidate)
        with self.assertRaisesRegex(ValueError, "classification only"):
            fit_predict(pd.DataFrame({"x": [1, 2, 3]}), np.array([1., 2., 3.]), None,
                        pd.DataFrame({"x": [4]}), task_type="regression", metric="rmse", n_classes=0,
                        candidate=adapted[0], seed=1, threads=1, max_seconds=5.)


if __name__ == "__main__": unittest.main()
