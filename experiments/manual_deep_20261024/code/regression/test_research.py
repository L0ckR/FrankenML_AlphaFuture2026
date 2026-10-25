"""Small functional contracts; never read benchmark rows or call a provider."""
import copy
import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
from wids_adaptation import PastTargetMeans, TargetScale, WidsFeatures, fixed_blend_specs


class LeakageContracts(unittest.TestCase):
    def test_target_encoding_is_strictly_past(self):
        x = pd.DataFrame({"time": [1, 1, 2, 2, 3], "group": ["a", "a", "a", "b", "a"]})
        y = np.array([2., 6., 10., 20., 30.])
        enc = PastTargetMeans("time", ["group"], smoothing=0).fit(x, y)
        out = enc.transform(x)
        np.testing.assert_array_equal(out["__past_mean_0"], [0., 0., 4., 4., 6.])
        changed = y.copy(); changed[2:] = 999999
        alt = PastTargetMeans("time", ["group"], smoothing=0).fit(x, changed).transform(x)
        np.testing.assert_array_equal(out.iloc[:4].to_numpy(), alt.iloc[:4].to_numpy())

    def test_unknown_group_uses_only_available_past(self):
        x = pd.DataFrame({"time": [1, 2], "group": ["a", "a"]})
        enc = PastTargetMeans("time", ["group"]).fit(x, [2., 40.])
        out = enc.transform(pd.DataFrame({"time": [2, 3], "group": ["unknown", "unknown"]}))
        np.testing.assert_allclose(out["__past_mean_0"], [2., 21.])

    def test_no_implicit_random_target_encoding(self):
        x = pd.DataFrame({"a": range(12), "kind": ["x", "y"] * 6})
        f = WidsFeatures({"target_encoding": True}, {"categorical_columns": ["kind"]}, 1, 1)
        out = f.fit_transform(x, np.arange(12))
        self.assertFalse(any(c.startswith("__past_") for c in out))
        self.assertIn("target_encoding_skipped", f.evidence_)

    def test_pca_statistics_train_only_and_raw_features_retained(self):
        rng = np.random.default_rng(8)
        a = np.arange(30, dtype=float)
        x = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(0, .001, 30),
                          "c": a * 3 + rng.normal(0, .001, 30)})
        f = WidsFeatures({"pca": True}, {}, 1, 1)
        out = f.fit_transform(x, a)
        self.assertEqual(len(f.pca_groups_), 1)
        mean = f.pca_groups_[0][2].mean_.copy()
        f.transform(x * 10000)
        np.testing.assert_array_equal(mean, f.pca_groups_[0][2].mean_)
        pd.testing.assert_frame_equal(x, out[x.columns])

    def test_target_transforms_are_train_fitted_reversible(self):
        y = np.array([-2., 0., 9., 80.])
        for method in ["identity", "signed_log1p"]:
            t = TargetScale(method, True).fit(y)
            np.testing.assert_allclose(t.inverse(t.transform(y)), y, atol=1e-12)

    def test_learned_imputation_preserves_missingness_and_uses_raw_x(self):
        x = pd.DataFrame({"a": np.arange(24, dtype=float), "b": np.arange(24, dtype=float) * 2})
        x.loc[[2, 7, 10], "b"] = np.nan
        f = WidsFeatures({"learned_imputation": True}, {}, 1, 1)
        out = f.fit_transform(x, np.arange(24) * 1000, time.monotonic() + 20.)
        self.assertEqual(f.evidence_["imputation"]["training_target"], "raw_input_features_only")
        self.assertEqual(f.evidence_["imputation"]["predictors"], ["a", "b"])
        self.assertEqual(int(out["__input_missing_1"].sum()), 3)
        self.assertTrue(np.isfinite(out["__input_fill_1"]).all())
        self.assertTrue(out.loc[2, "b"] != out.loc[2, "b"])

    def test_all_four_families_have_paired_seeds(self):
        recipes = research.initial_candidates()
        self.assertEqual(len(recipes), 8)
        for family in ["catboost", "lightgbm", "xgboost", "mlp"]:
            r = [s for s in recipes if s["family"] == family]
            self.assertEqual({s["method_tag"] for s in r}, {"wids_adapted", "strong_simple_history"})

    def test_blends_are_predeclared_and_normalized(self):
        for r in fixed_blend_specs(["catboost", "lightgbm", "xgboost", "mlp"]):
            self.assertAlmostEqual(sum(r["weights"]), 1.)
            self.assertEqual(len(r["weights"]), len(r["families"]))

    def test_no_time_role_is_inferred_from_arbitrary_column_name(self):
        x = pd.DataFrame({"year": [1, 2, 3], "x": [3, 2, 1]})
        schema = research.schema_from_training(x, {})
        self.assertNotIn("time_column", schema)

    def test_schema_mismatch_rejected(self):
        x = pd.DataFrame({"a": np.arange(12)})
        f = WidsFeatures({}, {}, 1, 1); f.fit_transform(x, np.arange(12))
        with self.assertRaises(ValueError): f.transform(x.rename(columns={"a": "other"}))


class TinyFitContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.x = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100),
                               "c": np.array(["x", "y"] * 50, dtype=object)})
        self.x.loc[5, "a"] = np.nan
        self.y = np.nan_to_num(self.x.a.to_numpy()) * 2 + self.x.b.to_numpy()

    def test_cpu_fit_and_refit_for_every_family(self):
        # Very small fits exercise the actual integration path under one CPU.
        # These are correctness tests, not performance/quality measurements.
        for family, params in [("catboost", {"iterations": 4, "depth": 2}),
                               ("lightgbm", {"n_estimators": 4, "num_leaves": 3}),
                               ("xgboost", {"n_estimators": 4, "max_depth": 2}),
                               ("mlp", {"max_epochs": 2, "hidden_layer_sizes": [8], "batch_size": 16})]:
            with self.subTest(family=family):
                recipe = dict(family=family, features={}, params=params, target_transform="identity")
                out = research.fit_predict(self.x.iloc[:70], self.y[:70], self.x.iloc[70:85], self.y[70:85],
                        self.x.iloc[85:], recipe=recipe, threads=1, max_seconds=25.)
                self.assertEqual(out["test_pred"].shape, (15,))
                self.assertTrue(np.isfinite(out["valid_pred"]).all())
                json.dumps(out["metadata"], allow_nan=False)
                refit_recipe = copy.deepcopy(recipe)
                refit_recipe["params"]["best_iteration"] = out["best_iteration"]
                final = research.fit_predict(self.x.iloc[:85], self.y[:85], None, None, self.x.iloc[85:],
                        recipe=refit_recipe, threads=1, max_seconds=25., refit=True)
                self.assertEqual(final["test_pred"].shape, (15,))
                self.assertEqual(final["valid_pred"].size, 0)
                self.assertTrue(final["metadata"]["refit"])

    def test_refit_rejects_validation_labels(self):
        recipe = dict(family="catboost", features={}, params={"best_iteration": 2})
        with self.assertRaises(ValueError):
            research.fit_predict(self.x[:70], self.y[:70], self.x[70:], self.y[70:], self.x[70:],
                                 recipe=recipe, threads=1, max_seconds=20., refit=True)


if __name__ == "__main__":
    unittest.main()
