"""Runtime types and identity must agree with sklearn count/fraction semantics."""
from pathlib import Path
import copy
import json
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.ensemble._forest import _get_n_samples_bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config, effective_diff, semantic_fingerprint
from frankenml_models import _bounded_number, _clean_parameters, fit_predict
from frankenml_search import ExperimentGraph, sanitize


def recipe(family, params):
    return sanitize({"family": family, "params": params, "features": {}})


def typed_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class RuntimeNumericTypeTests(unittest.TestCase):
    def test_clamp_endpoints_respect_declared_return_type(self):
        for value in (-5, 0, 0., .5, 1, 1., 5):
            with self.subTest(value=value):
                self.assertIs(type(_bounded_number(value, 0, 1)), float)
                self.assertIs(type(_bounded_number(value, 0, 1, integer=True)), int)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                _bounded_number(value, 0, 1)

    def test_histgb_endpoint_validates_for_both_task_types(self):
        for cls in (HistGradientBoostingClassifier, HistGradientBoostingRegressor):
            for value in (1, 1., np.float64(1.)):
                with self.subTest(cls=cls.__name__, value=value):
                    params, _ = _clean_parameters("histgb", {"max_features": value, "l2_regularization": 0.})
                    self.assertIs(type(params["max_features"]), float)
                    self.assertIs(type(params["l2_regularization"]), float)
                    cls(**params)._validate_params()
        for value in (None, True, "1.0", "sqrt", 2, float("nan")):
            with self.subTest(invalid=value), self.assertRaises(ValueError):
                _clean_parameters("histgb", {"max_features": value})

    def test_extra_trees_count_and_fraction_constructor_contracts(self):
        for cls in (ExtraTreesClassifier, ExtraTreesRegressor):
            for key, count in (("max_features", 1), ("max_samples", 1), ("min_samples_split", 2)):
                for value in (count, 1.):
                    with self.subTest(cls=cls.__name__, key=key, value=value):
                        raw = {key: value, "bootstrap": True}
                        params, _ = _clean_parameters("extra_trees", json.loads(json.dumps(raw)))
                        self.assertIs(type(params[key]), type(value))
                        self.assertEqual(params[key], value)
                        cls(**params)._validate_params()

    def test_bootstrap_fraction_does_not_become_one_sample(self):
        counts = []
        for value in (1, 1.):
            params, _ = _clean_parameters("extra_trees", {"max_samples": value, "bootstrap": True})
            counts.append(_get_n_samples_bootstrap(100, params["max_samples"]))
        self.assertEqual(counts, [1, 100])

    def test_family_specific_leaf_and_split_types(self):
        for key in ("min_samples_leaf", "min_samples_split"):
            params, _ = _clean_parameters("extra_trees", {key: .25})
            self.assertIs(type(params[key]), float)
            ExtraTreesClassifier(**params)._validate_params()
        self.assertEqual(_clean_parameters("extra_trees", {"min_samples_leaf": .75})[0]["min_samples_leaf"], .5)
        with self.assertRaises(ValueError):
            _clean_parameters("extra_trees", {"min_samples_leaf": 1.})
        with self.assertRaises(ValueError):
            _clean_parameters("histgb", {"min_samples_leaf": .25})
        params, _ = _clean_parameters("histgb", {"min_samples_leaf": 2.})
        self.assertIs(type(params["min_samples_leaf"]), int)
        HistGradientBoostingClassifier(**params)._validate_params()

    def test_union_types_reject_ambiguous_or_invalid_values(self):
        for key in ("max_features", "max_samples", "min_samples_leaf", "min_samples_split"):
            for value in (True, np.bool_(True), "1", float("nan"), float("inf"), -.1, 0., 2.):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    _clean_parameters("extra_trees", {key: value})

    def test_existing_count_and_fraction_caps_remain_bounded(self):
        for key, value, expected in (("max_features", 20000, 10000),
                                     ("max_samples", 100000000, 10000000),
                                     ("min_samples_leaf", 20000, 10000),
                                     ("min_samples_split", 0, 2)):
            with self.subTest(key=key):
                actual = _clean_parameters("extra_trees", {key: value})[0][key]
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), int)
        self.assertEqual(_clean_parameters("extra_trees", {"max_features": .001})[0]["max_features"], .05)

    def test_fixed_float_parameters_stay_float_in_all_supervised_families(self):
        for family, params in (("catboost", {"rsm": 1., "l2_leaf_reg": 0.}),
                               ("lightgbm", {"subsample": 1., "reg_lambda": 1000.}),
                               ("xgboost", {"colsample_bytree": 1., "gamma": 0.}),
                               ("histgb", {"l2_regularization": 1000.}),
                               ("linear", {"l1_ratio": 1.}),
                               ("text_linear", {"C": 1.})):
            with self.subTest(family=family):
                actual, _ = _clean_parameters(family, params)
                self.assertTrue(all(type(v) is float for v in actual.values()))

    def test_normalization_is_typed_idempotent_and_matches_visible_recipe(self):
        for family, params in (("extra_trees", {"max_features": 1., "max_samples": 1,
                                                "min_samples_split": 1., "bootstrap": True}),
                               ("histgb", {"max_features": 1, "min_samples_leaf": 2., "l2_regularization": 0}),
                               ("lightgbm", {"reg_alpha": 0, "reg_lambda": 1000})):
            original = copy.deepcopy(params)
            worker, _ = _clean_parameters(family, params)
            again, _ = _clean_parameters(family, worker)
            visible = effective_config(recipe(family, params), task_type="classification")["params"]
            self.assertEqual(typed_json(worker), typed_json(again))
            self.assertEqual(typed_json(worker), typed_json({key: visible[key] for key in worker}))
            self.assertEqual(typed_json(params), typed_json(original))

    def test_union_semantic_identity_and_diff_include_type(self):
        for key in ("max_features", "max_samples", "min_samples_split"):
            count = 2 if key == "min_samples_split" else 1
            a = recipe("extra_trees", {key: count, "bootstrap": True})
            b = recipe("extra_trees", {key: 1., "bootstrap": True})
            self.assertNotEqual(semantic_fingerprint(a), semantic_fingerprint(b))
            diff = effective_diff(b, a)
            self.assertTrue(diff["semantic_change"])
            row = next(x for x in diff["changes"] if x["path"] == "params." + key)
            self.assertEqual((row["before_kind"], row["after_kind"]), ("count", "fraction"))
        # An inactive sampling control is still irrelevant to the fitted model.
        a = recipe("extra_trees", {"bootstrap": False, "max_samples": 1})
        b = recipe("extra_trees", {"bootstrap": False, "max_samples": 1.})
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))

    def test_fixed_type_numeric_aliases_are_still_deduplicated(self):
        for family, key, value in (("histgb", "max_features", 1),
                                    ("histgb", "min_samples_leaf", 2),
                                    ("extra_trees", "n_estimators", 20),
                                    ("linear", "C", 2)):
            a, b = recipe(family, {key: value}), recipe(family, {key: float(value)})
            self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
            self.assertFalse(effective_diff(a, b)["semantic_change"])

    def test_search_does_not_discard_distinct_fraction_after_count(self):
        graph = ExperimentGraph("classification", "macro_f1", "graph", 17, llm_loop="adaptive")
        count = recipe("extra_trees", {"max_features": 1, "n_estimators": 20})
        fraction = recipe("extra_trees", {"max_features": 1., "n_estimators": 20})
        graph.observe({"trial_id": "count", "candidate": count, "status": "ok", "utility": .5})
        self.assertEqual(graph.enqueue([fraction]), 1)
        self.assertEqual(graph.enqueue([copy.deepcopy(fraction)]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "queued_duplicate")

    def test_real_histgb_worker_path_accepts_full_feature_fraction(self):
        rng = np.random.default_rng(8)
        X = pd.DataFrame(rng.normal(size=(32, 4)), columns=list("abcd"))
        for task_type in ("classification", "regression"):
            y = (X.a.to_numpy() > 0).astype(int) if task_type == "classification" else X.a.to_numpy() * 2
            result = fit_predict(X, y, None, X.iloc[:4], task_type=task_type,
                metric="macro_f1" if task_type == "classification" else "rmse",
                n_classes=2 if task_type == "classification" else 0,
                candidate={"family": "histgb", "params": {"max_iter": 2, "min_samples_leaf": 2,
                                                            "max_features": 1.}, "features": {}},
                seed=8, threads=1, max_seconds=10)
            self.assertIs(type(result["model"].estimator.max_features), float)
            self.assertTrue(np.isfinite(result["test_pred"]).all())

    def test_real_extra_trees_uses_distinct_feature_counts(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(24, 6))
        for cls in (ExtraTreesClassifier, ExtraTreesRegressor):
            y = (X[:, 0] > 0).astype(int) if cls is ExtraTreesClassifier else X[:, 0]
            fitted_counts = []
            for value in (1, 1.):
                params, _ = _clean_parameters("extra_trees", {"max_features": value, "n_estimators": 1,
                                                               "min_samples_leaf": 1})
                model = cls(**params, n_jobs=1, random_state=5).fit(X, y)
                fitted_counts.append(model.estimators_[0].max_features_)
            self.assertEqual(fitted_counts, [1, 6])


if __name__ == "__main__":
    unittest.main()
