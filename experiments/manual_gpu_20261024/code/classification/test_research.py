import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

import research as module


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.fit = pd.DataFrame({"x": [0., 1., 2., np.nan], "category": ["a", "a", "b", None]})

    def test_unknown_category_has_no_training_frequency(self):
        tr = module.Preprocessor("lightgbm", {"frequency_features": True}).fit(self.fit)
        first = tr.transform(pd.DataFrame({"x": [np.nan], "category": ["never_seen"]}))
        self.assertEqual(first.iloc[0, 0], 1.)
        self.assertTrue(pd.isna(first.iloc[0, 1]))
        self.assertEqual(first.iloc[0, 2], 0.)
        self.assertNotIn("v:never_seen", tr.categories["category"])

    def test_missing_sentinel_does_not_collide_with_real_string(self):
        series = pd.Series([None, "__MISSING__", "m:"])
        self.assertEqual(module.Preprocessor.strings(series).nunique(), 3)

    def test_quantile_fitted_only_on_training(self):
        tr = module.Preprocessor("gaussian_nb", {"numeric_mode": "quantile"}).fit(self.fit)
        before = tr.quantile.quantiles_.copy()
        tr.transform(pd.DataFrame({"x": [1e10, -1e10], "category": ["new", "b"]}))
        np.testing.assert_array_equal(tr.quantile.quantiles_, before)

    def test_probability_validation(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            module.probability(np.ones((3, 2)), 3, 3)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            module.probability([[np.nan, 1]], 1, 2)
        with self.assertRaisesRegex(ValueError, "Zero"):
            module.probability([[0, 0]], 1, 2)

    def test_duplicate_weight_keeps_per_class_totals(self):
        X = pd.DataFrame({"x": [1, 1, 1, 2, 3, 3, 4, 5]})
        y = np.array([0, 0, 1, 0, 1, 1, 1, 0])
        base = module.training_weights(X, y, 2, .5, 0.)
        balanced = module.training_weights(X, y, 2, .5, .5)
        np.testing.assert_allclose(np.bincount(y, weights=base), np.bincount(y, weights=balanced))
        self.assertTrue((balanced > 0).all())

    def test_bias_low_support_class_remains_unmoved(self):
        y = np.array([0, 0, 0, 1])
        p = np.array([[.5, .5], [.7, .3], [.4, .6], [.7, .3]])
        fitted = module.class_bias_fit(y, p, min_support=2)
        self.assertEqual(fitted["log_bias"][1], 0.)
        out = module.class_bias_apply(p, fitted["log_bias"])
        np.testing.assert_allclose(out.sum(1), 1.)

    def test_candidate_ids_are_stable_and_sensitive(self):
        recipe = module.initial_candidates()[0]
        self.assertEqual(module.recipe_id(recipe), module.recipe_id(copy.deepcopy(recipe)))
        changed = copy.deepcopy(recipe)
        changed["class_weight_power"] = .25
        self.assertNotEqual(module.recipe_id(recipe), module.recipe_id(changed))

    def test_gpu_policy_is_explicit_and_ordered_remains_cpu(self):
        desired = {"execution_device": "cuda"}
        self.assertEqual(module.execution_policy("xgboost", {}, desired)["effective_device"], "cuda:0")
        self.assertEqual(module.execution_policy("catboost", {"boosting_type": "Plain"}, desired)["effective_device"], "cuda:0")
        ordered = module.execution_policy("catboost", {"boosting_type": "Ordered"}, desired)
        self.assertEqual(ordered["effective_device"], "cpu")
        self.assertIn("explicit CPU hypothesis", ordered["explicit_cpu_reason"])
        self.assertFalse(ordered["automatic_device_fallback"])
        self.assertEqual(module.execution_policy("tabm", {}, desired)["effective_device"], "cuda:0")
        self.assertEqual(module.execution_policy("tabm", {}, {"execution_device": "cpu"})["effective_device"], "cpu")
        with self.assertRaisesRegex(ValueError, "execution device"):
            module.execution_policy("xgboost", {}, {"execution_device": "cuda:9"})

    def test_gpu_hpo_keeps_ordered_as_anchor_only(self):
        class Trial:
            number = 0
            choices = {}
            def suggest_float(self, name, low, high, **kwargs): return low
            def suggest_int(self, name, low, high, **kwargs): return low
            def suggest_categorical(self, name, values):
                self.choices[name] = values
                return values[0]
        trial = Trial()
        recipe = module.suggest_candidate(trial, "catboost", seed=17)
        self.assertEqual(trial.choices["boosting_type"], ["Plain"])
        self.assertEqual(recipe["params"]["boosting_type"], "Plain")
        self.assertTrue(any(r.get("params", {}).get("boosting_type") == "Ordered"
                            for r in module.initial_candidates()))
        neural = module.suggest_candidate(trial, "tabm", seed=17)
        self.assertEqual(neural["family"], "tabm")
        self.assertEqual(neural["features"], {})
        self.assertEqual(neural["params"]["max_epochs"], 1000)
        self.assertIn("learning_rate", neural["params"])


class AdapterSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(617)
        cls.X = pd.DataFrame({"amount": rng.normal(size=160), "other": rng.normal(size=160),
                              "kind": np.tile(["a", "b", "c", "d"], 40)})
        cls.y = np.arange(160) % 3

    def run_recipe(self, family, **overrides):
        recipe = copy.deepcopy(next(r for r in module.initial_candidates() if r["family"] == family))
        recipe["params"].update(overrides)
        recipe["patience"] = 2
        return recipe, module.fit_predict(self.X.iloc[:100], self.y[:100], self.X.iloc[100:130],
            self.y[100:130], self.X.iloc[130:], recipe=recipe, n_classes=3, seed=13, threads=1,
            max_seconds=15.)

    def test_all_families_train_and_produce_aligned_probabilities(self):
        overrides = {"lightgbm": {"n_estimators": 5}, "catboost": {"iterations": 5},
                     "xgboost": {"n_estimators": 5}, "extra_trees": {"n_estimators": 16},
                     "gaussian_nb": {}, "sgd": {"epochs": 3}}
        for family, params in overrides.items():
            with self.subTest(family=family):
                recipe, result = self.run_recipe(family, **params)
                self.assertEqual(result["test_pred"].shape, (30, 3))
                self.assertEqual(result["valid_pred"].shape, (30, 3))
                self.assertGreater(result["best_iteration"], 0)
                self.assertEqual(result["metadata"]["ignored_params"], [])
                np.testing.assert_allclose(result["test_pred"].sum(1), 1.)
                recipe["params"]["best_iteration"] = result["best_iteration"]
                refit = module.fit_predict(self.X.iloc[:130], self.y[:130], None, None, self.X.iloc[130:],
                    recipe=recipe, n_classes=3, seed=13, threads=1, max_seconds=15., refit=True)
                self.assertIsNone(refit["valid_pred"])
                self.assertEqual(refit["best_iteration"], result["best_iteration"])
                np.testing.assert_allclose(refit["test_pred"].sum(1), 1.)

    def test_ordered_boosting_is_really_used(self):
        _, result = self.run_recipe("catboost", iterations=5, boosting_type="Ordered", depth=3)
        self.assertEqual(result["metadata"]["effective_params"]["boosting_type"], "Ordered")

    def test_ova_really_used(self):
        _, result = self.run_recipe("lightgbm", n_estimators=5, objective="multiclassova")
        self.assertEqual(result["metadata"]["multiclass_strategy"], "multiclassova")

    def test_unknown_parameter_fails_instead_of_silent_drop(self):
        with self.assertRaisesRegex(ValueError, "Unknown model parameter"):
            self.run_recipe("lightgbm", accidental_unknown_parameter=1)

    def test_refit_is_locked_and_does_not_receive_stop_labels(self):
        recipe, result = self.run_recipe("lightgbm", n_estimators=5)
        recipe["params"]["best_iteration"] = result["best_iteration"]
        final = module.fit_predict(self.X.iloc[:130], self.y[:130], None, None, self.X.iloc[130:],
            recipe=recipe, n_classes=3, seed=13, threads=1, max_seconds=15., refit=True)
        self.assertIsNone(final["valid_pred"])
        self.assertEqual(final["best_iteration"], result["best_iteration"])
        self.assertTrue(final["metadata"]["refit"])
        with self.assertRaisesRegex(ValueError, "Refit cannot"):
            module.fit_predict(self.X.iloc[:100], self.y[:100], self.X.iloc[100:130], self.y[100:130],
                self.X.iloc[130:], recipe=recipe, n_classes=3, seed=13, threads=1, max_seconds=15., refit=True)

    def test_tabm_anchor_and_fixed_epoch_refit_use_frozen_adapter(self):
        source = Path(__file__).resolve().parents[4] / "versions/v30_rev1_sequential/src"
        sys.path.insert(0, str(source))
        recipe, result = self.run_recipe("tabm", k=2, d_block=8, n_blocks=1, max_epochs=2,
                                         batch_size=64, patience=2)
        self.assertIn("shared_frozen_v30_rev1", result["metadata"]["adapter_origin"])
        self.assertEqual(result["test_pred"].shape, (30, 3))
        recipe["params"]["best_iteration"] = result["best_iteration"]
        refitted = module.fit_predict(self.X.iloc[:130], self.y[:130], None, None, self.X.iloc[130:],
            recipe=recipe, n_classes=3, seed=13, threads=1, max_seconds=15., refit=True)
        self.assertEqual(refitted["best_iteration"], result["best_iteration"])
        self.assertIsNone(refitted["valid_pred"])


if __name__ == "__main__":
    unittest.main()
