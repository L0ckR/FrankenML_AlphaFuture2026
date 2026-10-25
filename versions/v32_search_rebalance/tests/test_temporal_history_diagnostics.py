"""Validation-only temporal coverage diagnostics do not change fitted models."""
from __future__ import annotations

import json
import pickle
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_supervised_features import TemporalHistoryEncoder


class TemporalHistoryDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"time": [1, 1, 2, 3, 2, 4],
            "entity": ["a", "a", "a", "a", "b", "b"], "kind": ["k"] * 6})
        self.y = np.array([1., 3., 8., 9., 50., 80.])
        self.config = {"time_column": "time", "keys": [["entity", "kind"]]}
        self.encoder = TemporalHistoryEncoder(self.config).fit(self.frame, self.y)

    def test_unsorted_queries_count_rows_and_distinct_period_depth(self):
        query = pd.DataFrame({"time": [3, 1, 5, 2, 0, np.nan, 4],
            "entity": ["a", "a", "b", "unseen", "a", "a", "b"], "kind": ["k"] * 7})
        result = self.encoder.validation_diagnostics(query)
        group = result["keys"][0]
        self.assertEqual((group["cold_rows"], group["warm_rows"], result["invalid_time_rows"]), (4, 3, 1))
        self.assertEqual(group["period_depth_rows"], {"0": 4, "1": 1, "2": 2, "3_plus": 0})
        self.assertEqual(group["prior_training_rows"]["max"], 3)
        self.assertAlmostEqual(group["prior_training_rows"]["mean"], 6 / 7)
        self.assertAlmostEqual(group["history_available_fraction"], 3 / 7)

    def test_cold_warm_errors_partition_original_scale_error(self):
        query = pd.DataFrame({"time": [3, 1, 5, 2, 0, np.nan, 4],
            "entity": ["a", "a", "b", "unseen", "a", "a", "b"], "kind": ["k"] * 7})
        result = self.encoder.validation_diagnostics(query, y_true=np.zeros(7), predictions=np.arange(1., 8.))
        cold, warm = (result["keys"][0]["errors"][k] for k in ("cold", "warm"))
        self.assertAlmostEqual(cold["rmse"], 4.5)
        self.assertAlmostEqual(cold["mae"], 17 / 4)
        self.assertAlmostEqual(cold["bias"], 17 / 4)
        self.assertAlmostEqual(warm["rmse"], np.sqrt(59 / 3))
        self.assertAlmostEqual(warm["bias"], 11 / 3)
        self.assertAlmostEqual(cold["squared_error_fraction"], 81 / 140)
        self.assertAlmostEqual(cold["squared_error_fraction"] + warm["squared_error_fraction"], 1.)
        self.assertAlmostEqual(cold["mse_contribution"] + warm["mse_contribution"], 20.)
        self.assertAlmostEqual(result["errors"]["overall"]["rmse"], np.sqrt(20.))

    def test_same_and_future_times_never_contribute(self):
        for when, expected_rows, expected_depth in [(0, 0, 0), (1, 0, 0), (2, 2, 1), (3, 3, 2), (4, 4, 3)]:
            with self.subTest(time=when):
                q = pd.DataFrame({"time": [when], "entity": ["a"], "kind": ["k"]})
                d = self.encoder.validation_diagnostics(q)["keys"][0]
                self.assertEqual(d["prior_training_rows"]["max"], expected_rows)
                self.assertEqual(d["prior_period_depth"]["max"], expected_depth)
        q = pd.DataFrame({"time": [2], "entity": ["a"], "kind": ["k"]})
        changed_y = self.y.copy()
        changed_y[self.frame.time >= 2] += 100000
        changed = TemporalHistoryEncoder(self.config).fit(self.frame, changed_y)
        self.assertEqual(self.encoder.validation_diagnostics(q), changed.validation_diagnostics(q))
        future = pd.concat([self.frame, pd.DataFrame({"time": [100], "entity": ["a"], "kind": ["k"]})], ignore_index=True)
        more = TemporalHistoryEncoder(self.config).fit(future, np.r_[self.y, 1e6])
        self.assertEqual(self.encoder.validation_diagnostics(q), more.validation_diagnostics(q))

    def test_datetime_missing_and_unknown_entities(self):
        frame = self.frame.copy()
        frame["time"] = pd.to_datetime(frame.time, unit="D", origin="2020-01-01")
        encoder = TemporalHistoryEncoder(self.config).fit(frame, self.y)
        q = pd.DataFrame({"time": [pd.Timestamp("2020-01-03"), pd.NaT, pd.Timestamp("2020-02-01")],
                          "entity": ["a", "a", "unknown"], "kind": ["k"] * 3})
        d = encoder.validation_diagnostics(q)
        self.assertEqual(d["invalid_time_rows"], 1)
        self.assertEqual(d["keys"][0]["cold_rows"], 2)
        self.assertEqual(d["keys"][0]["prior_training_rows"]["max"], 2)

    def test_no_input_or_fitted_state_mutation_and_encoded_inputs_supported(self):
        q = self.frame.iloc[[3, 2]].copy()
        encoded = self.encoder.transform(q)
        before = pickle.dumps(self.encoder)
        original_q, original_y = q.copy(deep=True), self.y.copy()
        truth, pred = np.array([7., 10.]), np.array([8., 8.])
        original_pred = pred.copy()
        first = self.encoder.validation_diagnostics(q, y_true=truth, predictions=pred)
        second = self.encoder.validation_diagnostics(encoded, y_true=truth, predictions=pred)
        self.assertEqual(first, second)
        self.assertEqual(pickle.dumps(self.encoder), before)
        pd.testing.assert_frame_equal(q, original_q)
        pd.testing.assert_frame_equal(self.encoder.transform(q), encoded)
        np.testing.assert_array_equal(self.y, original_y)
        np.testing.assert_array_equal(pred, original_pred)
        np.testing.assert_array_equal(truth, [7., 10.])

    def test_empty_zero_error_and_large_finite_inputs_are_json_safe(self):
        q = self.frame.iloc[:0]
        empty = self.encoder.validation_diagnostics(q, y_true=[], predictions=[])
        self.assertEqual(empty["keys"][0]["warm_rows"], 0)
        self.assertIsNone(empty["errors"]["overall"]["rmse"])
        q = self.frame.iloc[[0, 3]]
        zero = self.encoder.validation_diagnostics(q, y_true=[0, 0], predictions=[0, 0])
        self.assertEqual(zero["errors"]["overall"]["rmse"], 0.)
        huge = self.encoder.validation_diagnostics(q, y_true=[0, 0], predictions=[1e200, -1e200])
        self.assertEqual(huge["errors"]["overall"]["rmse"], 1e200)
        self.assertIsNone(huge["errors"]["overall"]["mse_contribution"])
        for result in (empty, zero, huge):
            json.dumps(result, allow_nan=False)

    def test_classification_reports_only_coverage_and_invalid_regression_is_explicit(self):
        q = self.frame.iloc[[0, 3]]
        result = self.encoder.validation_diagnostics(q, y_true=[0, 1], predictions=[[.2, .8], [.4, .6]], task_type="classification")
        self.assertEqual(result["errors"]["reason"], "regression_only")
        self.assertNotIn("errors", result["keys"][0])
        invalid = self.encoder.validation_diagnostics(q, y_true=[0, 1], predictions=[np.nan, 1])
        self.assertEqual(invalid["errors"]["reason"], "nonfinite_validation_errors")
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.encoder.validation_diagnostics(q, y_true=[0], predictions=[0])

    def test_three_key_report_is_bounded_and_contains_no_row_values(self):
        frame = self.frame.assign(other=["secret_entity_marker"] * 6)
        encoder = TemporalHistoryEncoder({**self.config, "keys": [["entity", "kind"], ["entity", "other"], ["kind", "other"]]}).fit(frame, self.y)
        result = encoder.validation_diagnostics(frame, y_true=self.y, predictions=self.y + 1)
        text = json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["keys"]), 3)
        self.assertNotIn("secret_entity_marker", text)
        self.assertLess(len(text), 6500)

    def test_model_metadata_uses_raw_validation_predictions_and_refit_omits_diagnostic(self):
        from frankenml_models import fit_predict
        X = pd.DataFrame({"time": np.repeat([1, 2, 3], 8), "entity": list(range(8)) * 3,
                          "kind": ["a", "b"] * 12, "value": np.arange(24) % 5})
        y = X.entity.to_numpy() * 7. + X.time.to_numpy() * 2.
        train, valid = X.iloc[:16].copy(), X.iloc[16:].copy()
        query = valid.assign(time=4)
        recipe = {"family": "lightgbm", "params": {"n_estimators": 4, "num_leaves": 3, "min_child_samples": 2},
                  "features": {"temporal_history": {**self.config, "residual_baseline": "last_mean"}}}
        kwargs = dict(task_type="regression", metric="rmse", n_classes=0, candidate=recipe,
                      seed=13, threads=1, max_seconds=20.)
        result = fit_predict(train, y[:16], valid, query, y_valid=y[16:], **kwargs)
        d = result["metadata"]["temporal_history"]["validation_diagnostics"]
        self.assertEqual(d["status"], "ok")
        self.assertAlmostEqual(d["errors"]["overall"]["rmse"], np.sqrt(np.mean((result["valid_pred"] - y[16:]) ** 2)))
        self.assertEqual(d["keys"][0]["warm_rows"], len(valid))
        with patch.object(TemporalHistoryEncoder, "validation_diagnostics", side_effect=RuntimeError("injected diagnostic failure")):
            failed_diagnostic = fit_predict(train, y[:16], valid, query, y_valid=y[16:], **kwargs)
        np.testing.assert_array_equal(failed_diagnostic["valid_pred"], result["valid_pred"])
        np.testing.assert_array_equal(failed_diagnostic["test_pred"], result["test_pred"])
        self.assertEqual(failed_diagnostic["metadata"]["temporal_history"]["validation_diagnostics"]["status"], "unavailable")
        refit = fit_predict(X, y, None, query, **kwargs)
        self.assertNotIn("validation_diagnostics", refit["metadata"]["temporal_history"])


if __name__ == "__main__":
    unittest.main()
