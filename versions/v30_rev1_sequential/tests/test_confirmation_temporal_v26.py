"""Scarce-time conditional reserve policy, using synthetic rows only."""
import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_confirmation import reserve_supervised_confirmation, supervised_confirmation_decision


class ScarceTemporalReserveTests(unittest.TestCase):
    def frame(self, periods=4):
        return pd.DataFrame({"period": np.repeat(np.arange(1, periods + 1), 200),
                             "feature": np.arange(periods * 200)})

    def reserve(self, X, cutoff=4, **kwargs):
        return reserve_supervised_confirmation(X,
            {"kind": "temporal_last_period", "details": {"column": "period", "cutoff": cutoff}},
            temporal_policy="conditional_future_period", **kwargs)

    def test_four_periods_reserve_exact_future_suffix_without_iid_claim(self):
        X = self.frame()
        dev, held, units, info = self.reserve(X)
        np.testing.assert_array_equal(dev, np.arange(600))
        np.testing.assert_array_equal(held, np.arange(600, 800))
        self.assertTrue(info["enabled"])
        self.assertEqual(info["unit_kind"], "future_periods")
        self.assertEqual(len(np.unique(units)), 1)
        self.assertFalse(info["periods_assumed_independent"])
        self.assertTrue(info["requires_earlier_rolling_evidence"])
        self.assertEqual(info["development_distinct_periods"], 3)
        self.assertEqual(info["decision_policy"], "conditional_future_period_check_no_bootstrap_certainty")
        # Existing opt-out still refuses a pseudo-bootstrap from a single period.
        old = reserve_supervised_confirmation(X,
            {"kind": "temporal_last_period", "details": {"column": "period", "cutoff": 4}})
        self.assertFalse(old[3]["enabled"])

    def test_requires_three_development_periods_for_earlier_rolling_evidence(self):
        X = self.frame(3)
        dev, held, units, info = self.reserve(X, cutoff=3)
        self.assertFalse(info["enabled"])
        self.assertEqual(info["reason"], "insufficient_periods_for_earlier_rolling_evidence")
        np.testing.assert_array_equal(dev, np.arange(len(X)))
        self.assertEqual(len(held), 0)
        self.assertEqual(len(units), 0)

    def test_x_only_assignment_ignores_target_metadata_and_keeps_row_order(self):
        X = self.frame(5).sample(frac=1, random_state=16)
        base = {"kind": "temporal_last_period", "details": {"column": "period", "cutoff": 4}}
        one = reserve_supervised_confirmation(X, {**base, "target_distribution": object()},
                                             temporal_policy="conditional_future_period")
        two = reserve_supervised_confirmation(X, {**base, "class_distributions": "changed labels"},
                                             temporal_policy="conditional_future_period")
        self.assertNotIn("y", inspect.signature(reserve_supervised_confirmation).parameters)
        for a, b in zip(one[:3], two[:3]):
            np.testing.assert_array_equal(a, b)
        dev, held, units, info = one
        self.assertTrue(info["enabled"])
        self.assertTrue(np.all(np.diff(dev) > 0))
        self.assertTrue(np.all(np.diff(held) > 0))
        self.assertLess(X.iloc[dev].period.max(), X.iloc[held].period.min())
        for period in (4, 5):
            self.assertEqual(len(np.unique(units[X.iloc[held].period.to_numpy() == period])), 1)
        self.assertEqual(len(np.unique(units)), 2)
        self.assertEqual(one[3], two[3])

    def test_group_purge_kept_even_when_future_periods_are_dependent(self):
        X = self.frame(5); groups = np.arange(len(X))
        groups[0] = groups[650]
        groups[610] = groups[850]
        dev, held, units, info = self.reserve(X, groups=groups)
        self.assertTrue(info["enabled"])
        self.assertNotIn(0, dev)
        self.assertFalse(set(groups[dev]) & set(groups[held]))
        self.assertEqual(info["development_rows_purged_for_confirmation_components"], 1)
        self.assertEqual(len(np.unique(units)), 2)
        self.assertFalse(info["periods_assumed_independent"])

    def test_non_temporal_and_dense_temporal_behavior_unchanged(self):
        X = self.frame()
        old = reserve_supervised_confirmation(X, {"kind": "grouped"})
        new = reserve_supervised_confirmation(X, {"kind": "grouped"}, temporal_policy="conditional_future_period")
        for a, b in zip(old[:3], new[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(old[3], new[3])
        X = pd.DataFrame({"period": np.arange(5000)})
        dense = self.reserve(X, cutoff=4000)
        self.assertEqual(dense[3]["unit_kind"], "time_blocks")
        self.assertNotIn("requires_earlier_rolling_evidence", dense[3])

    def test_bad_policy_or_missing_times_never_fall_back_randomly(self):
        for policy in (True, {}, "row_bootstrap"):
            with self.assertRaises(ValueError):
                reserve_supervised_confirmation(self.frame(), {}, temporal_policy=policy)
        X = self.frame(); X.loc[0, "period"] = np.nan
        out = self.reserve(X)
        self.assertEqual(out[3]["reason"], "temporal_values_unavailable")


class ConditionalFuturePeriodDecisionTests(unittest.TestCase):
    def decision(self, y, a, b, **kwargs):
        options = dict(task_type="regression", units=np.zeros(len(y), dtype=int),
                       unit_kind="future_periods", temporal_evidence_confirmed=True)
        options.update(kwargs)
        return supervised_confirmation_decision(y, a, b, options.pop("metric", "rmse"), **options)

    def test_trusted_earlier_evidence_required_and_no_bootstrap_claim(self):
        y = np.arange(200, dtype=float)
        for evidence in (False,):
            out = self.decision(y, y, y + 1, temporal_evidence_confirmed=evidence)
            self.assertFalse(out["accepted"])
            self.assertEqual(out["reason"], "earlier_rolling_development_evidence_required")
            self.assertNotIn("challenger_score", out)
        with patch("frankenml_confirmation.np.random.default_rng", side_effect=AssertionError("No resampling")):
            out = self.decision(y, y + .1, y + 1)
        self.assertTrue(out["accepted"])
        self.assertIsNone(out["utility_delta_interval"])
        self.assertIsNone(out["confidence"])
        self.assertEqual(out["requested_bootstrap_draws"], 0)
        self.assertEqual(out["valid_bootstrap_draws"], 0)
        self.assertFalse(out["periods_assumed_independent"])
        self.assertEqual(len(out["period_checks"]), 1)
        json.dumps(out, allow_nan=False)

    def test_every_actual_period_must_improve_even_when_aggregate_does(self):
        y = np.arange(300, dtype=float); units = np.repeat([7, 8, 9], 100)
        for last_error in (1., 1.5):
            errors = np.r_[np.full(200, .1), np.full(100, last_error)]
            out = self.decision(y, y + errors, y + 1, units=units)
            self.assertGreater(out["utility_delta"], 0)
            self.assertFalse(out["accepted"])
            self.assertEqual(out["reason"], "reserved_future_period_did_not_improve")
        tied = self.decision(y, y + 1, y + 1, units=units)
        self.assertFalse(tied["accepted"])

    def test_missing_class_per_period_nonfinite_and_constant_r2_fail(self):
        y = np.r_[np.tile([0, 1], 50), np.zeros(100, dtype=int)]
        units = np.repeat([1, 2], 100)
        out = self.decision(y, np.eye(2)[y], np.eye(2)[1-y], metric="macro_f1",
                            task_type="classification", n_classes=2, units=units)
        self.assertFalse(out["accepted"])
        self.assertEqual(out["reason"], "undefined_metric_in_reserved_future_period")
        out = self.decision(np.arange(200.), np.full(200, np.nan), np.arange(200.) + 1)
        self.assertEqual(out["reason"], "invalid_locked_predictions_or_metric")
        y = np.r_[np.arange(100.), np.ones(100)]
        out = self.decision(y, y, y + 1, units=units, metric="r2")
        self.assertEqual(out["reason"], "undefined_metric_in_reserved_future_period")

    def test_budget_and_configuration_cannot_bypass_conditional_policy(self):
        y = np.arange(200.)
        out = self.decision(y, y, y + 1, max_bootstrap_prediction_cells=10)
        self.assertEqual(out["reason"], "confirmation_metric_compute_budget")
        with self.assertRaises(ValueError):
            self.decision(y, y, y + 1, temporal_evidence_confirmed="true")
        out = self.decision(y, y, y + 1, units=np.arange(200), max_future_periods=50)
        self.assertEqual(out["reason"], "conditional_future_period_count_or_rows")


if __name__ == "__main__":
    unittest.main()
