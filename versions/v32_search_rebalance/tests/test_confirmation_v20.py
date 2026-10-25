"""Synthetic splitter/metric checks only; no estimators, API, or benchmark rows."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "requirements.txt").is_file() and (_parent / "src").is_dir():
        sys.path.insert(0, str(_parent / "src"))
        break
sys.path.insert(0, str(_here.parents[1] / "src"))

from frankenml_confirmation import reserve_supervised_confirmation, supervised_confirmation_decision
from frankenml_metrics import score_predictions
from frankenml_validation import _components


class ConfirmationSplitTests(unittest.TestCase):
    def test_x_only_iid_deterministic_and_row_order_invariant(self):
        X = pd.DataFrame({"v": np.arange(1000), "w": np.arange(1000) % 7})
        first = reserve_supervised_confirmation(X, {"kind": "stratified_random"}, seed=19)
        second = reserve_supervised_confirmation(X, {"kind": "stratified_random"}, seed=19)
        dev, held, units, info = first
        self.assertTrue(info["enabled"])
        self.assertEqual(len(held), 200)
        self.assertEqual(info["unit_kind"], "iid_rows")
        self.assertEqual(len(np.unique(units)), len(held))
        for a, b in zip(first[:3], second[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(first[3], second[3])
        self.assertEqual(sorted(np.r_[dev, held].tolist()), list(range(len(X))))
        permutation = np.random.default_rng(18).permutation(len(X))
        reordered = reserve_supervised_confirmation(X.iloc[permutation], {"kind": "stratified_random"}, seed=19)
        self.assertEqual(set(X.iloc[held].v), set(X.iloc[permutation].iloc[reordered[1]].v))
        self.assertNotIn("y", inspect.signature(reserve_supervised_confirmation).parameters)

    def test_label_derived_initial_metadata_is_ignored(self):
        X = pd.DataFrame({"v": np.arange(1000)})
        one = reserve_supervised_confirmation(X, {"kind": "stratified_random", "class_distributions": "SECRET_A"})
        two = reserve_supervised_confirmation(X, {"kind": "stratified_random", "class_distributions": object()})
        np.testing.assert_array_equal(one[1], two[1])
        self.assertEqual(one[3], two[3])
        self.assertNotIn("SECRET", json.dumps(one[3]))

    def test_declared_group_and_duplicate_transitive_components_never_cross(self):
        X = pd.DataFrame({"v": [0, 0, 1] + list(range(2, 61))})
        groups = np.array(["a", "b", "b"] + [f"g{i}" for i in range(2, 61)], dtype=object)
        dev, held, units, info = reserve_supervised_confirmation(
            X, {"kind": "declared_group_holdout"}, groups=groups,
            min_rows=2, min_units=2)
        self.assertTrue(info["enabled"])
        components, _ = _components(X, groups)
        self.assertFalse(set(components[dev]) & set(components[held]))
        self.assertEqual(len({int(i in held) for i in [0, 1, 2]}), 1)
        self.assertEqual(info["unit_kind"], "group_components")
        self.assertEqual(len(units), len(held))

    def test_unavailable_components_return_unchanged_rows_without_retry(self):
        X = pd.DataFrame({"v": np.arange(1000)})
        dev, held, units, info = reserve_supervised_confirmation(
            X, {"kind": "declared_group_holdout"}, groups=np.full(1000, None))
        self.assertFalse(info["enabled"])
        self.assertFalse(len(held))
        self.assertFalse(len(units))
        np.testing.assert_array_equal(dev, np.arange(1000))

    def test_minimum_units_does_not_silently_inflate_reserve_fraction(self):
        X = pd.DataFrame({"v": np.arange(210)})
        groups = np.repeat(np.arange(42), 5)
        dev, held, _, info = reserve_supervised_confirmation(
            X, {"kind": "declared_group_holdout"}, groups=groups, min_rows=2)
        self.assertFalse(info["enabled"])
        self.assertEqual(info["reason"], "insufficient_confirmation_components_at_requested_fraction")
        self.assertFalse(len(held))
        np.testing.assert_array_equal(dev, np.arange(210))

    def test_temporal_future_suffix_preserves_equal_times_and_rebuild_contract(self):
        X = pd.DataFrame({"when": np.repeat(np.arange(2500), 2), "feature": np.arange(5000)})
        info = {"kind": "temporal_holdout", "details": {"column": "when", "cutoff": 2000.}}
        dev, held, units, out = reserve_supervised_confirmation(X, info)
        self.assertTrue(out["enabled"])
        self.assertLess(X.iloc[dev].when.max(), X.iloc[held].when.min())
        self.assertEqual(len(held), 1000)
        for timestamp in pd.unique(X.iloc[held].when):
            self.assertEqual(len(np.unique(units[X.iloc[held].when.to_numpy() == timestamp])), 1)
        self.assertEqual(out["temporal_scope"], "future_of_all_development_rows")
        self.assertTrue(out["primary_split_must_be_rebuilt_on_development_only"])
        self.assertEqual(out["unit_kind"], "time_blocks")

    def test_temporal_purges_development_entities_and_unions_time_blocks(self):
        X = pd.DataFrame({"time": np.arange(10000), "v": np.arange(10000) % 19})
        groups = np.arange(10000).astype(str)
        groups[0] = groups[8000]
        groups[8001] = groups[9999]
        dev, held, units, info = reserve_supervised_confirmation(
            X, {"kind": "temporal_holdout", "details": {"column": "time", "cutoff": 8000}},
            groups=groups)
        self.assertTrue(info["enabled"])
        self.assertNotIn(0, dev)
        self.assertEqual(info["development_rows_purged_for_confirmation_components"], 1)
        self.assertFalse(set(groups[dev]) & set(groups[held]))
        self.assertEqual(units[np.flatnonzero(held == 8001)[0]], units[np.flatnonzero(held == 9999)[0]])
        self.assertEqual(info["unit_kind"], "group_time_blocks")

    def test_coarse_single_future_period_is_not_mislabeled_many_iid_samples(self):
        X = pd.DataFrame({"period": np.repeat(np.arange(5), 1000), "v": np.arange(5000)})
        dev, held, _, info = reserve_supervised_confirmation(
            X, {"kind": "temporal_last_period", "details": {"column": "period", "cutoff": 4}})
        self.assertFalse(info["enabled"])
        self.assertEqual(info["reason"], "insufficient_development_or_confirmation_units")
        np.testing.assert_array_equal(dev, np.arange(5000))
        self.assertFalse(len(held))

    def test_datetime_and_missing_time_have_explicit_behavior(self):
        X = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=5000, freq="h")})
        parts = reserve_supervised_confirmation(X, {"kind": "temporal_holdout", "details": {"column": "time"}})
        self.assertTrue(parts[3]["enabled"])
        self.assertEqual(parts[3]["time_kind"], "datetime_nanoseconds")
        X.loc[0, "time"] = pd.NaT
        parts = reserve_supervised_confirmation(X, {"kind": "temporal_holdout", "details": {"column": "time"}})
        self.assertFalse(parts[3]["enabled"])
        self.assertEqual(parts[3]["reason"], "temporal_values_unavailable")

    def test_strict_config_and_shape_no_boolean_integers(self):
        X = pd.DataFrame({"v": np.arange(1000)})
        for kwargs in ({"seed": True}, {"min_units": False}, {"fraction": True},
                       {"fraction": .5}, {"groups": np.arange(10)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reserve_supervised_confirmation(X, {"kind": "random"}, **kwargs)


class ConfirmationDecisionTests(unittest.TestCase):
    def decision(self, y, candidate, baseline, metric="rmse", **kwargs):
        defaults = dict(task_type="regression", units=np.arange(len(y)), unit_kind="iid_rows",
                        n_bootstrap=40, seed=21)
        defaults.update(kwargs)
        return supervised_confirmation_decision(y, candidate, baseline, metric, **defaults)

    def test_regression_directions_raw_scale_and_determinism(self):
        y = np.linspace(1, 20, 120)
        for metric in ("rmse", "mae", "r2", "rmsle"):
            with self.subTest(metric=metric):
                out = self.decision(y, y + .1, y + 2., metric)
                self.assertTrue(out["accepted"])
                self.assertEqual(out["challenger_score"], score_predictions(y, y + .1, metric))
                self.assertEqual(out["baseline_score"], score_predictions(y, y + 2., metric))
                self.assertEqual(out, self.decision(y, y + .1, y + 2., metric))
                self.assertGreater(out["utility_delta_interval"][0], 0)
                json.dumps(out, allow_nan=False)

    def test_ties_losses_and_missing_units_keep_baseline(self):
        y = np.arange(120, dtype=float)
        self.assertFalse(self.decision(y, y + 2, y + 1)["accepted"])
        tied = self.decision(y, y + 1, y + 1)
        self.assertFalse(tied["accepted"])
        self.assertEqual(tied["valid_bootstrap_draws"], 0)
        few = self.decision(y, y, y + 1, units=np.zeros(len(y)), unit_kind="group_components")
        self.assertFalse(few["accepted"])
        self.assertEqual(few["reason"], "insufficient_confirmation_units")

    def test_nonadditive_classification_metrics_are_rescored_in_original_form(self):
        y = np.tile(np.arange(3), 50)
        candidate = np.full((len(y), 3), .05)
        candidate[np.arange(len(y)), y] = .9
        baseline = np.tile([.4, .3, .3], (len(y), 1))
        for metric in ("macro_f1", "weighted_f1", "balanced_accuracy", "accuracy", "log_loss", "roc_auc", "pr_auc"):
            with self.subTest(metric=metric):
                out = self.decision(y, candidate, baseline, metric, task_type="classification", n_classes=3)
                self.assertTrue(out["accepted"])
                self.assertEqual(out["challenger_score"], score_predictions(y, candidate, metric, 3))
                self.assertEqual(out["baseline_score"], score_predictions(y, baseline, metric, 3))

    def test_class_coverage_does_not_retry_or_sample_until_valid(self):
        y = np.r_[np.zeros(99, dtype=int), 1]
        p = np.eye(2)[y] * .9 + .05
        one = self.decision(y, p, 1 - p, "roc_auc", task_type="classification", n_classes=2)
        self.assertEqual(one["reason"], "insufficient_confirmation_class_support")
        # With explicitly reduced support threshold, missing-class bootstrap
        # draws are retained as failures; their draws are never replaced.
        two = self.decision(y, p, 1 - p, "roc_auc", task_type="classification", n_classes=2,
                            min_class_units=1, n_bootstrap=100)
        self.assertFalse(two["accepted"])
        self.assertEqual(two["reason"], "undefined_metric_in_fixed_bootstrap_draws")
        self.assertGreater(two["invalid_bootstrap_draws"], 0)
        self.assertEqual(two["valid_bootstrap_draws"] + two["invalid_bootstrap_draws"], 100)

    def test_whole_group_bootstrap_retains_every_row_of_sampled_groups(self):
        groups = np.repeat(np.arange(20), 5)
        y = np.arange(100, dtype=float)
        calls = []

        def recording_score(truth, pred, metric, n_classes=None):
            calls.append(np.asarray(truth).copy())
            return score_predictions(truth, pred, metric, n_classes)

        with patch("frankenml_confirmation.score_predictions", side_effect=recording_score):
            out = self.decision(y, y, y + 1., units=groups, unit_kind="group_components")
        self.assertTrue(out["accepted"])
        self.assertEqual(len(calls), 2 + 2 * 40)
        for sample in calls[2:]:
            counts = np.bincount(sample.astype(int), minlength=100)
            for group in range(20):
                self.assertEqual(len(np.unique(counts[group * 5:(group + 1) * 5])), 1)

    def test_time_block_bootstrap_is_not_row_iid(self):
        units = np.repeat(np.arange(20), 100)
        y = np.zeros(len(units))
        candidate = np.where(units < 11, .1, 2.)
        baseline = np.where(units < 11, 2., .1)
        grouped = self.decision(y, candidate, baseline, "mae", units=units, unit_kind="time_blocks", n_bootstrap=200)
        iid = self.decision(y, candidate, baseline, "mae", n_bootstrap=200)
        self.assertGreater(grouped["utility_delta"], 0)
        self.assertFalse(grouped["accepted"])
        self.assertTrue(iid["accepted"])

    def test_work_cap_invalid_predictions_and_configuration_are_explicit(self):
        y = np.arange(120, dtype=float)
        out = self.decision(y, y, y + 1, max_bootstrap_row_evaluations=100)
        self.assertEqual(out["reason"], "confirmation_metric_compute_budget")
        out = self.decision(y, y, y + 1, max_bootstrap_prediction_cells=100)
        self.assertEqual(out["reason"], "confirmation_metric_compute_budget")
        out = self.decision(y, np.full(len(y), np.nan), y + 1)
        self.assertEqual(out["reason"], "invalid_locked_predictions_or_metric")
        with self.assertRaises(ValueError):
            self.decision(y, y, y + 1, units=np.repeat(np.arange(60), 2))
        with self.assertRaises(ValueError):
            self.decision(y, y, y + 1, n_bootstrap=True)
        with self.assertRaises(ValueError):
            self.decision(y, y, y + 1, metric="macro_f1")

    def test_constant_r2_and_absent_class_draws_cannot_manufacture_certainty(self):
        out = self.decision(np.ones(120), np.ones(120), np.zeros(120), "r2")
        self.assertEqual(out["reason"], "constant_target_r2_confirmation")
        y = np.r_[np.zeros(99, dtype=int), 1]
        probabilities = np.eye(2)[y] * .9 + .05
        out = self.decision(y, probabilities, 1. - probabilities, "balanced_accuracy",
                            task_type="classification", n_classes=2,
                            min_class_units=1, n_bootstrap=100)
        self.assertEqual(out["reason"], "undefined_metric_in_fixed_bootstrap_draws")
        self.assertGreater(out["invalid_bootstrap_draws"], 0)

    def test_inputs_are_not_mutated_and_private_raw_scores_only_return_after_call(self):
        y = np.arange(120, dtype=float)
        candidate, baseline = y + .1, y + 1.
        copies = [a.copy() for a in (y, candidate, baseline)]
        out = self.decision(y, candidate, baseline)
        for actual, expected in zip((y, candidate, baseline), copies):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(out["comparison_count"], 1)
        self.assertIn("not guaranteed", out["limitations"][0])


if __name__ == "__main__":
    unittest.main()
