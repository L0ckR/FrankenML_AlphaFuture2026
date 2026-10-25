"""Prediction-independent screening admission and fake-worker cost guards."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_screening_runtime_v25 as fixture
from frankenml_screening import screening_evidence_preflight, paired_screening_evidence


class EvidencePreflightTests(unittest.TestCase):
    def test_same_compute_rejection_as_actual_evidence_without_predictions(self):
        y = np.arange(6000) % 20
        with patch("frankenml_screening.score_predictions", side_effect=AssertionError("no scoring")):
            pre = screening_evidence_preflight(y, metric="macro_f1", n_classes=20)
        self.assertEqual(pre["reason"], "bootstrap_compute_budget")
        self.assertEqual(pre["planned_metric_prediction_cells"], 11520000)
        pred = np.full((len(y), 20), .05)
        actual = paired_screening_evidence(y, pred, pred, metric="macro_f1", n_classes=20)
        self.assertEqual(actual["reason"], pre["reason"])
        self.assertTrue(actual["available"], "Existing raw-score evidence remains visible")
        self.assertFalse(pre["predictions_examined"])

    def test_units_and_class_coverage_fail_closed(self):
        y = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
        for units, reason in ((np.zeros(20), "insufficient_validation_units"),
                (np.r_[np.arange(10), np.repeat(10, 10)], "insufficient_class_units_for_resampling"),
                (np.arange(19), "invalid_validation_units")):
            with self.subTest(reason=reason):
                result = screening_evidence_preflight(y, metric="macro_f1", n_classes=2,
                                                      valid_units=units)
                self.assertFalse(result["available"])
                self.assertEqual(result["reason"], reason)
        self.assertTrue(screening_evidence_preflight(y, metric="macro_f1", n_classes=2)["available"])

    def test_exact_cell_boundary_and_invalid_controls(self):
        y = np.linspace(0, 1, 20)
        self.assertTrue(screening_evidence_preflight(y, metric="rmse", max_metric_cells=1920)["available"])
        self.assertFalse(screening_evidence_preflight(y, metric="rmse", max_metric_cells=1919)["available"])
        for value in (True, 0, 2.5, float("inf")):
            self.assertFalse(screening_evidence_preflight(y, metric="rmse", bootstrap_draws=value)["available"])


class ScreeningEfficiencyTests(unittest.TestCase):
    setUp = fixture.ScreeningRuntimeTests.setUp
    tearDown = fixture.ScreeningRuntimeTests.tearDown
    fit = fixture.ScreeningRuntimeTests.fit
    candidate = fixture.ScreeningRuntimeTests.candidate
    evaluate = fixture.ScreeningRuntimeTests.evaluate

    def test_impossible_metric_budget_skips_all_workers_and_promotes(self):
        self.e.task.X = pd.DataFrame({"x": np.arange(10000)})
        self.e.task.y = np.arange(10000) % 20
        self.e.task.task_type, self.e.task.metric = "classification", "macro_f1"
        self.e.task.classes = list(range(20))
        self.e.train_idx, self.e.valid_idx = np.arange(4000), np.arange(4000, 10000)[::-1]
        self.e.y_valid = self.e.task.y[self.e.valid_idx]
        before = copy.deepcopy(self.e.records)
        result = self.evaluate()
        self.assertEqual(result["action"], "promote_full")
        self.assertEqual(result["reason"], "evidence_preflight_bootstrap_compute_budget")
        self.assertEqual(result["physical_fit_attempts"], 0)
        self.assertFalse(self.calls)
        self.assertEqual(self.e.records, before)
        self.assertFalse(self.screen.seen)
        self.assertEqual(self.screen.summary()["preflight_skips"], 1)

    def test_failed_baseline_never_launches_unusable_challenger(self):
        def timeout(recipe, identifier, cap, *, evaluation):
            self.calls.append(identifier)
            self.clock += cap
            return {"trial_id": identifier, "status": "timeout"}, None, None
        self.e.run_trial = timeout
        result = self.evaluate()
        self.assertEqual(result["action"], "promote_full")
        self.assertEqual(result["physical_fit_attempts"], 1)
        self.assertEqual(result["failed_pair_role"], "baseline")
        self.assertEqual(result["failed_fit_status"], "timeout")
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(result["observations"])
        self.assertFalse(self.screen.cache)
        self.assertEqual(self.evaluate()["physical_fit_attempts"], 0)

    def test_tiny_cap_skips_before_spending_and_keeps_full_path(self):
        self.e.records[0]["elapsed_seconds"] = 20.
        result = self.evaluate()
        self.assertEqual(result["reason"], "insufficient_measured_subset_fit_budget")
        self.assertEqual(result["physical_fit_attempts"], 0)
        self.assertEqual(result["action"], "promote_full")
        self.assertGreater(result["cost_preflight"][0]["estimated_fit_seconds"], result["per_fit_seconds"])
        self.assertFalse(self.screen.seen)

    def test_slow_first_pair_prevents_tiny_second_cap_without_negative_full_claim(self):
        original = self.e.run_trial
        def slow(recipe, identifier, cap, *, evaluation):
            before = self.clock
            out = original(recipe, identifier, cap, evaluation=evaluation)
            self.clock = before + .8 * cap
            return out
        self.e.run_trial = slow
        result = self.evaluate()
        self.assertEqual(result["physical_fit_attempts"], 2)
        self.assertEqual(len(result["observations"]), 1)
        self.assertEqual(result["reason"], "insufficient_measured_subset_fit_budget")
        self.assertEqual(result["action"], "promote_full")
        self.assertFalse(result["secondary_confirmed"])
        self.assertFalse(result["full_data_quality_measured"])
        self.assertGreaterEqual(self.e.remaining(), 500.)

    def test_fast_observed_pair_preserves_four_fit_plan_and_exact_cache(self):
        first = self.evaluate()
        second = self.evaluate(self.candidate(3.))
        self.assertEqual(first["physical_fit_attempts"], 4)
        self.assertEqual(second["physical_fit_attempts"], 2)
        self.assertEqual(self.screen.summary()["baseline_cache_hits"], 2)
        self.assertEqual(first["observations"][0]["baseline_identity"],
                         second["observations"][0]["baseline_identity"])
        self.assertEqual(first["cost_preflight"][1]["basis"], "observed_subset_pair_elapsed_row_scaled")


if __name__ == "__main__":
    unittest.main()
