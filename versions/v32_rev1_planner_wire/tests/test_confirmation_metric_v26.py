"""Exact count-based confirmation checks; synthetic arrays, no fitting or API."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_confirmation import supervised_confirmation_decision
from frankenml_metrics import score_predictions, validate_predictions


def expanded_reference(y, candidate, baseline, metric, groups, classes, seed=81, draws=40):
    """Original paired whole-unit draw sequence, independently scored."""
    candidate = validate_predictions(candidate, len(y), "classification", classes)
    baseline = validate_predictions(baseline, len(y), "classification", classes)
    codes, unique = pd.factorize(groups, sort=False)
    parts = [np.flatnonzero(codes == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    deltas, invalid = [], 0
    sign = -1. if metric == "log_loss" else 1.
    for _ in range(draws):
        selected = rng.integers(0, len(parts), size=len(parts))
        rows = np.concatenate([parts[i] for i in selected])
        if len(np.unique(y[rows])) != classes:
            invalid += 1
            continue
        deltas.append(sign * (score_predictions(y[rows], candidate[rows], metric, classes)
                             - score_predictions(y[rows], baseline[rows], metric, classes)))
    return deltas, invalid


class MetricAwareConfirmationTests(unittest.TestCase):
    def fixture(self, classes=3):
        rng = np.random.default_rng(910)
        # Unequal components and non-sorted first occurrence; no per-group F1 averaging.
        groups = np.repeat(np.arange(27), np.arange(2, 29) * classes)
        y = np.concatenate([np.tile(np.arange(classes), n) for n in range(2, 29)])
        a = y.copy(); b = y.copy()
        mask = rng.random(len(y)) < .12
        a[mask] = (a[mask] + 1) % classes
        mask = rng.random(len(y)) < .42
        b[mask] = (b[mask] + 1) % classes
        permutation = rng.permutation(len(y))
        return y[permutation], np.eye(classes)[a[permutation]], np.eye(classes)[b[permutation]], groups[permutation]

    def decision(self, y, a, b, metric, groups, classes, **kwargs):
        options = dict(task_type="classification", n_classes=classes, units=groups,
                       unit_kind="group_components", seed=81, n_bootstrap=40)
        options.update(kwargs)
        return supervised_confirmation_decision(y, a, b, metric, **options)

    def test_all_hard_label_metrics_match_unequal_group_expansion(self):
        for classes, metrics in [(3, ("macro_f1", "weighted_f1", "accuracy", "balanced_accuracy")),
                                 (2, ("f1", "macro_f1", "weighted_f1", "accuracy", "balanced_accuracy"))]:
            y, a, b, groups = self.fixture(classes)
            for metric in metrics:
                with self.subTest(classes=classes, metric=metric):
                    result = self.decision(y, a, b, metric, groups, classes)
                    values, invalid = expanded_reference(y, a, b, metric, groups, classes)
                    self.assertEqual(invalid, 0)
                    self.assertEqual(result["valid_bootstrap_draws"], 40)
                    np.testing.assert_allclose(result["utility_delta_interval"],
                                               np.quantile(values, [.05, .95]), atol=2e-15, rtol=0)
                    self.assertEqual(result["challenger_score"], score_predictions(y, a, metric, classes))
                    self.assertEqual(result["baseline_score"], score_predictions(y, b, metric, classes))
                    self.assertEqual(result["accepted"], bool(np.quantile(values, .05) > 0))
                    self.assertEqual(result["bootstrap_row_evaluations"], 0)
                    self.assertEqual(result["bootstrap_prediction_cells"], 0)
                    json.dumps(result, allow_nan=False)

    def test_binary_vector_probabilities_and_argmax_ties_preserved(self):
        y, a, b, groups = self.fixture(2)
        probabilities = np.where(y == 1, .8, .2)
        probabilities[::7] = .5
        result = self.decision(y, probabilities, b, "f1", groups, 2)
        values, _ = expanded_reference(y, probabilities, b, "f1", groups, 2)
        np.testing.assert_allclose(result["utility_delta_interval"], np.quantile(values, [.05, .95]), atol=2e-15)
        equal = self.decision(y, a, a.copy(), "macro_f1", groups, 2)
        self.assertFalse(equal["accepted"])
        self.assertEqual(equal["valid_bootstrap_draws"], 0)

    def test_large_multiclass_probability_volume_does_not_repeat_per_bootstrap(self):
        y = np.tile(np.arange(10), 1500)
        groups = np.repeat(np.arange(50), 300)
        candidate = np.eye(10)[y]
        baseline = np.eye(10)[(y + (np.arange(len(y)) % 4 == 0)) % 10]
        with patch("frankenml_confirmation.score_predictions", wraps=score_predictions) as scorer:
            result = self.decision(y, candidate, baseline, "macro_f1", groups, 10, n_bootstrap=200)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["valid_bootstrap_draws"], 200)
        self.assertEqual(scorer.call_count, 2)
        self.assertGreater(2 * len(y) * 10 * 200, 50_000_000)
        self.assertEqual(result["initial_prediction_cells"], 300000)
        self.assertEqual(result["statistic_storage_cells"], 2500)
        self.assertEqual(result["bootstrap_statistic_cells"], 500000)

    def test_probability_metrics_keep_original_scoring_and_caps(self):
        y, a, b, groups = self.fixture(3)
        a = a * .9 + .1 / 3; b = b * .9 + .1 / 3
        for metric in ("log_loss", "roc_auc", "pr_auc"):
            with self.subTest(metric=metric):
                result = self.decision(y, a, b, metric, groups, 3)
                values, _ = expanded_reference(y, a, b, metric, groups, 3)
                np.testing.assert_allclose(result["utility_delta_interval"], np.quantile(values, [.05, .95]))
                self.assertNotIn("compute_accounting", result)
                self.assertGreater(result["bootstrap_prediction_cells"], 0)
                limited = self.decision(y, a, b, metric, groups, 3, max_bootstrap_prediction_cells=10)
                self.assertEqual(limited["reason"], "confirmation_metric_compute_budget")

    def test_missing_class_draws_are_counted_not_replaced(self):
        y = np.r_[np.zeros(99, dtype=int), 1]
        groups = np.arange(len(y)); a = np.eye(2)[y]; b = np.eye(2)[1-y]
        result = self.decision(y, a, b, "macro_f1", groups, 2, min_class_units=1, n_bootstrap=100)
        values, invalid = expanded_reference(y, a, b, "macro_f1", groups, 2, draws=100)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["invalid_bootstrap_draws"], invalid)
        self.assertEqual(result["valid_bootstrap_draws"], len(values))
        self.assertEqual(result["reason"], "undefined_metric_in_fixed_bootstrap_draws")

    def test_statistic_storage_work_and_initial_prediction_caps_fail_closed(self):
        y, a, b, groups = self.fixture(3)
        for kwargs in ({"max_statistic_storage_cells": 10}, {"max_bootstrap_statistic_cells": 10},
                       {"max_bootstrap_prediction_cells": 10}, {"max_bootstrap_row_evaluations": 10}):
            with self.subTest(kwargs=kwargs):
                result = self.decision(y, a, b, "macro_f1", groups, 3, **kwargs)
                self.assertEqual(result["reason"], "confirmation_metric_compute_budget")
                self.assertEqual(result["valid_bootstrap_draws"], 0)
        for name in ("max_statistic_storage_cells", "max_bootstrap_statistic_cells"):
            with self.assertRaises(ValueError):
                self.decision(y, a, b, "macro_f1", groups, 3, **{name: True})

    def test_input_arrays_and_seeds_are_stable(self):
        y, a, b, groups = self.fixture(3)
        originals = [v.copy() for v in (y, a, b, groups)]
        first = self.decision(y, a, b, "weighted_f1", groups, 3)
        second = self.decision(y, a, b, "weighted_f1", groups, 3)
        self.assertEqual(first, second)
        for actual, original in zip((y, a, b, groups), originals):
            np.testing.assert_array_equal(actual, original)


if __name__ == "__main__":
    unittest.main()
