"""Time policy configuration and resource estimates; no API or model fits."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_config import Config
from frankenml_engine import Engine


class ConfigurationTests(unittest.TestCase):
    def test_time_is_default_and_counts_are_emergency_guards(self):
        with patch.dict(os.environ, {}, clear=True):
            c = Config.from_env()
        self.assertEqual(c.budget_mode, "time")
        self.assertEqual((c.max_trials, c.max_secondary_fits), (10000, 40000))
        self.assertEqual((c.primary_limit_source, c.secondary_limit_source), ("emergency", "emergency"))
        self.assertEqual((c.seconds, c.threads), (10620, 8))

    def test_legacy_counts_are_available_for_reproduction(self):
        with patch.dict(os.environ, {"FRANKEN_BUDGET_MODE": "count"}, clear=True):
            c = Config.from_env()
        self.assertEqual((c.max_trials, c.max_secondary_fits), (72, 8))
        self.assertEqual(c.primary_limit_source, "legacy")
        self.assertEqual(Config(budget_mode="count").max_trials, 72)

    def test_explicit_caps_remain_authoritative_in_both_modes(self):
        for mode in ("count", "time"):
            with self.subTest(mode=mode), patch.dict(os.environ, {
                "FRANKEN_BUDGET_MODE": mode, "FRANKEN_MAX_TRIALS": "8",
                "FRANKEN_MAX_SECONDARY_FITS": "12"}, clear=True):
                c = Config.from_env()
                self.assertEqual((c.max_trials, c.max_secondary_fits), (8, 12))
                self.assertEqual((c.primary_limit_source, c.secondary_limit_source), ("explicit", "explicit"))

    def test_zero_secondary_and_primary_caps_are_not_silently_increased(self):
        with patch.dict(os.environ, {"FRANKEN_MAX_TRIALS": "0", "FRANKEN_MAX_SECONDARY_FITS": "0"}, clear=True):
            c = Config.from_env()
        self.assertEqual((c.max_trials, c.max_secondary_fits), (0, 0))

    def test_invalid_overrides_use_mode_defaults(self):
        for value in ("garbage", "-1", "1.5"):
            with self.subTest(value=value), patch.dict(os.environ, {
                "FRANKEN_BUDGET_MODE": "count", "FRANKEN_MAX_TRIALS": value,
                "FRANKEN_MAX_SECONDARY_FITS": value}, clear=True):
                c = Config.from_env()
                self.assertEqual((c.max_trials, c.max_secondary_fits), (72, 8))
                self.assertEqual(c.primary_limit_source, "legacy")

    def test_unknown_budget_mode_fails_explicitly(self):
        with patch.dict(os.environ, {"FRANKEN_BUDGET_MODE": "unlimited"}, clear=True):
            with self.assertRaises(ValueError):
                Config.from_env()


class EngineTimingTests(unittest.TestCase):
    def engine(self):
        e = Engine.__new__(Engine)
        e.config = Config(seconds=10620, trial_seconds=720)
        e.records = []
        e.planner = SimpleNamespace(calls=0, wall_seconds=0.)
        e.graph = SimpleNamespace(ranked=lambda: e.records[-3:], expected_cost=lambda _: 20.)
        return e

    def test_warmup_does_not_wait_for_fraction_of_emergency_count(self):
        e = self.engine()
        e.initial_recipe_keys = set(range(30))
        e.records = [{}, {}, {}]
        e.graph.has_unseen_drafts = True
        e.remaining = lambda: 10000.
        e.reserve = lambda: 300.
        self.assertTrue(e._baseline_ready())
        e.config = Config(budget_mode="count")
        self.assertFalse(e._baseline_ready())

    def test_time_estimates_expand_after_measured_slow_fit(self):
        e = self.engine()
        initial = e._cycle_timing()
        e.records.append({"status": "ok", "candidate": {"family": "lightgbm"}, "elapsed_seconds": 180.})
        measured = e._cycle_timing()
        self.assertGreater(measured["primary_seconds"], initial["primary_seconds"])
        self.assertEqual(measured["primary_seconds"], measured["secondary_fit_seconds"])
        self.assertLessEqual(measured["primary_seconds"], e.config.trial_seconds)

    def test_candidate_family_and_failures_do_not_pollute_fit_estimate(self):
        e = self.engine()
        e.records = [
            {"status": "ok", "candidate": {"family": "lightgbm"}, "elapsed_seconds": 20.},
            {"status": "ok", "candidate": {"family": "catboost"}, "elapsed_seconds": 600.},
            {"status": "error", "candidate": {"family": "lightgbm"}, "elapsed_seconds": 700.},
        ]
        self.assertLess(e._cycle_timing({"family": "lightgbm"})["primary_seconds"], 60.)

    def test_measured_api_cost_is_bounded_and_not_count_driven(self):
        e = self.engine()
        e.planner.calls, e.planner.wall_seconds = 20, 1400.
        self.assertEqual(e._cycle_timing()["api_seconds"], 120.)
        e.planner.wall_seconds = 2000.
        self.assertEqual(e._cycle_timing()["api_seconds"], 150.)
        e.planner.wall_seconds = 20000.
        self.assertEqual(e._cycle_timing()["api_seconds"], 180.)
        e.config = Config(seconds=120)
        self.assertEqual(e._cycle_timing()["api_seconds"], 30.)

    def test_prediction_storage_stops_search_before_retained_arrays_grow_unbounded(self):
        e = self.engine()
        e.config = Config(memory_mb=1)
        e.successes = [({}, np.zeros(10000), np.zeros(10000))]
        self.assertFalse(e._search_storage_available())
        e.config = Config(memory_mb=512)
        self.assertTrue(e._search_storage_available())
        self.assertEqual(e._search_storage_budget["retained_prediction_bytes"], 160000)

    def test_no_unused_secondary_percentage_is_held_outside_a_cycle(self):
        e = self.engine()
        e.successes = []
        e.reserve = lambda: 300.
        e._review_wall_reserve = lambda: 180.
        e._supervised_guard_enabled = True
        self.assertEqual(e._search_reserve(), 480.)
        e.config = Config(budget_mode="count")
        self.assertEqual(e._search_reserve(), 1080.)


if __name__ == "__main__":
    unittest.main()
