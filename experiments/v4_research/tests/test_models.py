"""Small synthetic checks for model contracts and target-leakage boundaries.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -p 'test_models.py' -v

The CatBoost fits below use at most eight iterations on sixty rows.  They do
not read competition data or run an experiment search.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frankenml.features import FeatureBuilder
from frankenml.models import (
    _CatBoostRawRegressionMetric,
    _LGBMetric,
    _XGBMetric,
    _inverse_target,
    _transform_target,
    fit_predict,
    predict_bundle,
)
from frankenml.supervised_features import TemporalHistoryEncoder


class FeatureBuilderTests(unittest.TestCase):
    def test_fit_only_categories_frequencies_and_no_input_mutation(self):
        train = pd.DataFrame({"number": [1., np.inf, 3., np.nan],
                              "category": ["red", "red", "blue", None]})
        validation = pd.DataFrame({"number": [1.e9, np.nan],
                                   "category": ["unseen", "red"]})
        original_train, original_validation = train.copy(deep=True), validation.copy(deep=True)
        builder = FeatureBuilder({"frequency_encoding": True,
                                  "missing_count": True,
                                  "missing_indicators": True,
                                  "row_aggregates": True}, family="catboost")
        before = builder.fit_transform(train)
        fitted_state = pickle.dumps(builder)
        transformed = builder.transform(validation)
        self.assertEqual(pickle.dumps(builder), fitted_state)
        pd.testing.assert_frame_equal(builder.transform(train), before)
        pd.testing.assert_frame_equal(train, original_train)
        pd.testing.assert_frame_equal(validation, original_validation)
        safe_names = {display: safe for safe, display in builder.feature_name_map_.items()}
        np.testing.assert_allclose(transformed[safe_names["frequency::category"]], [0., .5])
        self.assertEqual(transformed[safe_names["category"]].iloc[0], "U:")
        self.assertEqual(builder.medians_["number"], 2.)
        self.assertNotIn("V:unseen", builder.category_states_["category"].observed)


class TemporalHistoryTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"period": [1., 1., 2., 2., 3., 3., np.nan],
                               "entity": ["a", "a", "a", "a", "a", None, "a"],
                               "kind": [2, 2, 2, 2, 2, 9, 2]})
        self.y = np.array([10., 20., 40., 60., 100., 70., -999.])
        self.config = {"time_column": "period", "keys": [["entity", "kind"]], "smoothing": 0.}

    def test_training_rows_exclude_same_and_future_period_labels(self):
        encoder = TemporalHistoryEncoder(self.config).fit(self.X, self.y)
        output = encoder.transform(self.X)
        names = encoder.groups_[0].feature_names
        np.testing.assert_allclose(output.loc[:1, [names[c] for c in ["mean", "std", "count", "last_mean"]]], 0.)
        self.assertEqual(output.loc[2, names["mean"]], 15.)
        self.assertEqual(output.loc[2, names["std"]], 5.)
        self.assertEqual(output.loc[2, names["count"]], 2.)
        self.assertEqual(output.loc[4, names["mean"]], 32.5)
        self.assertEqual(output.loc[4, names["last_mean"]], 50.)

        changed = self.y.copy()
        changed[2:] = [900., -200., 1.e6, -8.e4, 99999.]
        mutated_encoder = TemporalHistoryEncoder(self.config).fit(self.X, changed)
        mutated_output = mutated_encoder.transform(self.X)
        # Labels at time 2 change, but every time-2 row must still use time 1 only.
        pd.testing.assert_frame_equal(output.loc[:3, list(names.values())],
                                      mutated_output.loc[:3, list(names.values())])

    def test_historical_queries_and_smoothing_prior_exclude_future_labels(self):
        query = pd.DataFrame({"period": [2., 1., 4., 4., np.nan],
                               "entity": ["a", "a", np.nan, "new", "a"],
                               "kind": [2., 2., 9., 2., 2.]})
        changed = self.y.copy()
        changed[2:] *= -1000
        for smoothing in [0., 20.]:
            with self.subTest(smoothing=smoothing):
                encoder = TemporalHistoryEncoder({**self.config, "smoothing": smoothing}).fit(self.X, self.y)
                other = TemporalHistoryEncoder({**self.config, "smoothing": smoothing}).fit(self.X, changed)
                result, changed_result = encoder.transform(query), other.transform(query)
                names = encoder.groups_[0].feature_names
                pd.testing.assert_frame_equal(result.loc[:1, list(names.values())],
                                              changed_result.loc[:1, list(names.values())])
                # None in the training key and NaN in the query describe the same missing component.
                self.assertEqual(result.loc[2, names["count"]], 1.)
                self.assertEqual(result.loc[2, names["last_mean"]], 70.)
                for row in [3, 4]:
                    self.assertEqual(result.loc[row, names["cold_start"]], 1.)
                    np.testing.assert_allclose(result.loc[row, [names[c] for c in ["mean", "std", "count", "last_mean"]]].to_numpy(dtype=float), 0.)
                restored = pickle.loads(pickle.dumps(encoder))
                pd.testing.assert_frame_equal(restored.transform(query), result)


class TargetMetricTests(unittest.TestCase):
    def test_log_target_early_stopping_uses_original_scale(self):
        truth = np.array([0., 99.])
        better_raw = np.array([10., 99.])
        better_log = np.array([0., 79.])
        expected = float(np.sqrt(np.mean((truth - better_raw) ** 2)))
        # This example deliberately reverses the ranking between raw and log RMSE.
        self.assertLess(np.mean((truth - better_raw) ** 2), np.mean((truth - better_log) ** 2))
        self.assertGreater(np.mean((np.log1p(truth) - np.log1p(better_raw)) ** 2),
                           np.mean((np.log1p(truth) - np.log1p(better_log)) ** 2))
        metric = _CatBoostRawRegressionMetric("rmse", "log1p")
        error, count = metric.evaluate([np.log1p(better_raw)], np.log1p(truth), None)
        self.assertAlmostEqual(metric.get_final_error(error, count), expected)
        name, score, higher = _LGBMetric("regression", "rmse", "log1p")(np.log1p(truth), np.log1p(better_raw))
        self.assertEqual(name, "unweighted_rmse")
        self.assertFalse(higher)
        self.assertAlmostEqual(score, expected)
        self.assertAlmostEqual(_XGBMetric("regression", "rmse", "log1p")(np.log1p(truth), np.log1p(better_raw)), expected)

    def test_signed_target_roundtrip_and_finite_inverse(self):
        target = np.array([-100., -2., 0., 1., 9.])
        np.testing.assert_allclose(_inverse_target(_transform_target(target, "signed_log1p"), "signed_log1p"), target)
        for transform in ["none", "log1p", "signed_log1p"]:
            with self.subTest(transform=transform):
                inverse = _inverse_target(np.array([np.inf, -np.inf, np.nan, 1.e9]), transform)
                self.assertTrue(np.isfinite(inverse).all())
        with self.assertRaises(ValueError):
            _transform_target(np.array([-1., 2.]), "log1p")

    def test_log_target_refit_returns_original_units(self):
        # The constant-input path is deliberately model-free and deterministic.
        train = pd.DataFrame({"constant": [1., 1.]})
        test = pd.DataFrame({"constant": [1., 1., 1.]})
        result = fit_predict(train, np.array([0., 99.]), None, test,
                             task_type="regression", metric="rmse", n_classes=0,
                             candidate={"family": "catboost", "target_transform": "log1p"},
                             seed=1, threads=1, max_seconds=10.)
        np.testing.assert_allclose(result["test_pred"], 49.5)
        self.assertIsNone(result["valid_pred"])
        np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(result["model"])), test), 49.5)


@unittest.skipUnless(importlib.util.find_spec("catboost") is not None, "CatBoost is not installed")
class ModelFitTests(unittest.TestCase):
    def test_catboost_macro_f1_weight_modes(self):
        from sklearn.metrics import f1_score

        X = pd.DataFrame({"number": np.linspace(-2., 2., 60),
                          "category": np.where(np.arange(60) % 2, "a", "b")})
        validation_rows = [2, 12, 25, 35, 42, 49, 56, 58]
        scenarios = [(0., np.repeat([0, 1, 2], [40, 15, 5]), False),
                     (.5, np.repeat([0, 1, 2], [40, 15, 5]), True),
                     (.5, np.repeat([0, 1, 2], [20, 20, 20]), False)]
        for power, target, expects_weight_option in scenarios:
            with self.subTest(power=power, balanced=not expects_weight_option):
                result = fit_predict(X, target, X.iloc[validation_rows], X.iloc[:3],
                                     task_type="classification", metric="macro_f1", n_classes=3,
                                     candidate={"family": "catboost", "class_weight_power": power,
                                                "params": {"iterations": 8, "depth": 3}},
                                     seed=12, threads=1, max_seconds=20., y_valid=target[validation_rows])
                specification = result["metadata"]["early_stopping_metric"]
                self.assertEqual("use_weights=false" in specification, expects_weight_option)
                np.testing.assert_allclose(result["valid_pred"].sum(axis=1), 1.)
                self.assertTrue(np.isfinite(result["test_pred"]).all())
                validation_scores = result["model"].estimator.get_best_score()["validation"]
                selection_keys = [key for key in validation_scores if key.startswith("TotalF1")]
                self.assertEqual(len(selection_keys), 1)
                expected = f1_score(target[validation_rows], result["valid_pred"].argmax(axis=1),
                                    labels=[0, 1, 2], average="macro", zero_division=0)
                self.assertAlmostEqual(validation_scores[selection_keys[0]], expected, places=8)

    def test_multiclass_probability_alignment_with_missing_training_class(self):
        X = pd.DataFrame({"number": np.linspace(-1., 1., 24),
                          "category": np.where(np.arange(24) % 2, "a", "b")})
        target = np.where(np.arange(24) < 16, 0, 2)
        validation = pd.DataFrame({"number": [-.8, 0., .8], "category": ["a", "unseen", "b"]})
        result = fit_predict(X, target, validation, validation,
                             task_type="classification", metric="macro_f1", n_classes=3,
                             candidate={"family": "catboost", "class_weight_power": 0.,
                                        "params": {"iterations": 8, "depth": 3}},
                             seed=4, threads=1, max_seconds=20., y_valid=np.array([0, 1, 2]))
        self.assertEqual(result["test_pred"].shape, (3, 3))
        self.assertEqual(result["metadata"]["classes_seen"], [0, 2])
        self.assertEqual(result["metadata"]["validation_rows_with_unseen_training_class"], 1)
        self.assertTrue((result["test_pred"][:, 1] < 1.e-10).all())
        np.testing.assert_allclose(result["test_pred"].sum(axis=1), 1.)
        restored = pickle.loads(pickle.dumps(result["model"]))
        np.testing.assert_allclose(predict_bundle(restored, validation), result["test_pred"])


if __name__ == "__main__":
    unittest.main()
