"""Synthetic-only fidelity planning and conditional evidence; no estimators."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frankenml_screening as screening
from frankenml_validation import _components


def frame(rows=1000):
    return pd.DataFrame({"number": np.arange(rows), "category": np.arange(rows) % 7})


def plan(X=None, **kwargs):
    X = frame() if X is None else X
    arguments = dict(task_type="regression", seed=2026)
    arguments.update(kwargs)
    return screening.make_screening_plan(X, np.arange(800), np.arange(800, 1000),
                                        {"kind": "random"}, **arguments)


def evidence(gain=-.1):
    return {"available": True, "uncertain": False, "metric": "rmse",
            "utility_gain": gain, "lower_gain": gain-.01, "upper_gain": gain+.01}


def observation(i=0, gain=-.1):
    identity = {"recipe_sha256": "a"*64, "train_indices_sha256": str(i+1)*64,
                "valid_indices_sha256": "c"*64, "seed": 2026,
                "time_cap_seconds": 30., "metric": "rmse"}
    return {"plan_sha256": "d"*64, "rung_id": f"screen_{i}",
            "train_rows": 200*(i+1), "full_fidelity": False,
            "baseline_identity": identity,
            "candidate_identity": {**identity, "recipe_sha256": "b"*64},
            "evidence": evidence(gain)}


class ScreeningPlanTests(unittest.TestCase):
    def test_nested_deterministic_train_only_and_fixed_validation(self):
        X = frame(1100)
        X.attrs["source"] = "synthetic"
        before = X.copy(deep=True)
        rungs, metadata = plan(X)
        again, other = plan(X)
        self.assertEqual(metadata, other)
        self.assertTrue(metadata["available"])
        self.assertEqual([r["train_rows"] for r in rungs], [200, 400, 800])
        for index, rung in enumerate(rungs):
            np.testing.assert_array_equal(rung["valid_idx"], np.arange(800, 1000))
            np.testing.assert_array_equal(rung["train_idx"], again[index]["train_idx"])
            self.assertTrue(set(rung["train_idx"]) <= set(range(800)))
            if index:
                self.assertTrue(set(rungs[index-1]["train_idx"]) <= set(rung["train_idx"]))
        self.assertEqual(len({r["split_hash"] for r in rungs}), 3)
        self.assertFalse(metadata["publication_authorized"])
        self.assertFalse(metadata["screen_scores_eligible_for_selection"])
        self.assertTrue(metadata["full_promotion_required"])
        self.assertTrue(rungs[-1]["full_fidelity"])
        pd.testing.assert_frame_equal(X, before)
        self.assertEqual(X.attrs, before.attrs)
        json.dumps(metadata, allow_nan=False)

    def test_rare_class_is_kept_at_every_rung_and_labels_are_not_remapped(self):
        y = np.r_[np.zeros(600, int), np.ones(195, int), np.full(5, 2, int)]
        rungs, metadata = plan(task_type="classification", y_train=y, n_classes=3)
        self.assertTrue(metadata["available"])
        for rung in rungs:
            self.assertEqual(rung["class_counts"], np.bincount(y[rung["train_idx"]], minlength=3).tolist())
            self.assertGreaterEqual(min(rung["class_counts"]), 5)
        self.assertEqual(metadata["primary_train_class_counts"], [600, 195, 5])

    def test_unsorted_primary_and_validation_orders_are_preserved_exactly(self):
        X, train, valid = frame(), np.arange(800), np.arange(800, 1000)
        labels = train % 3
        shuffled = np.random.default_rng(3).permutation(800)
        a, ma = screening.make_screening_plan(X, train, valid, {"kind": "stratified_random"},
                    task_type="classification", y_train=labels, n_classes=3)
        b, mb = screening.make_screening_plan(X, shuffled, valid[::-1], {"kind": "stratified_random"},
                    task_type="classification", y_train=labels[shuffled], n_classes=3)
        self.assertNotEqual(ma["plan_sha256"], mb["plan_sha256"])
        for left, right in zip(a, b):
            self.assertEqual(set(left["train_idx"]), set(right["train_idx"]))
            np.testing.assert_array_equal(right["valid_idx"], valid[::-1])
            self.assertEqual(right["class_counts"], np.bincount(labels[right["train_idx"]], minlength=3).tolist())
            positions = np.flatnonzero(np.isin(shuffled, right["train_idx"]))
            np.testing.assert_array_equal(right["train_idx"], shuffled[positions])
        np.testing.assert_array_equal(b[-1]["train_idx"], shuffled)
        self.assertNotEqual(a[-1]["valid_indices_sha256"], b[-1]["valid_indices_sha256"])

    def test_full_target_vector_or_missing_declared_class_is_unavailable(self):
        for labels, classes in [(np.zeros(1000, int), 2), (np.arange(800) % 2, 3),
                                (np.r_[np.zeros(796, int), np.ones(4, int)], 2)]:
            with self.subTest(classes=classes, rows=len(labels)):
                rungs, metadata = plan(task_type="classification", y_train=labels, n_classes=classes)
                self.assertEqual(rungs, [])
                self.assertFalse(metadata["available"])

    def test_whole_transitive_duplicate_and_declared_group_components(self):
        X = frame()
        groups = np.arange(1000)//2
        # This duplicate connects two distinct declared groups transitively.
        X.iloc[4] = X.iloc[1]
        rungs, metadata = plan(X, groups=groups, task_type="classification",
                               y_train=np.arange(800) % 3, n_classes=3)
        self.assertTrue(metadata["available"])
        self.assertEqual(metadata["unit_kind"], "group_duplicate_components")
        components, _ = _components(X, groups)
        for rung in rungs:
            for component in np.unique(components[rung["train_idx"]]):
                self.assertTrue(set(np.flatnonzero(components[:800] == component)) <= set(rung["train_idx"]))
            self.assertGreaterEqual(min(rung["class_counts"]), 5)

    def test_duplicate_only_stratified_group_split_is_supported(self):
        X = frame()
        X.iloc[1] = X.iloc[0]
        rungs, metadata = screening.make_screening_plan(X, np.arange(800), np.arange(800, 1000),
            {"kind": "stratified_group"}, task_type="classification", y_train=np.arange(800) % 2)
        self.assertTrue(metadata["available"])
        for rung in rungs:
            self.assertEqual(0 in rung["train_idx"], 1 in rung["train_idx"])

    def test_boundary_overlap_is_never_repaired_by_sampling(self):
        X = frame()
        X.iloc[850] = X.iloc[0]
        rungs, metadata = plan(X)
        self.assertEqual(rungs, [])
        self.assertEqual(metadata["reason"], "primary_component_boundary_overlap")
        groups = np.arange(1000)
        groups[850] = groups[0]
        self.assertEqual(plan(groups=groups)[1]["reason"], "primary_component_boundary_overlap")

    def test_temporal_and_special_tasks_skip_without_random_fallback(self):
        for kind, task_type in [("temporal_last_period", "regression"),
                                ("temporal_holdout", "classification"),
                                ("random", "ranking"), ("random", "anomaly"),
                                ("random", "clustering"), ("unknown", "regression")]:
            rungs, metadata = screening.make_screening_plan(frame(), np.arange(800), np.arange(800, 1000),
                {"kind": kind}, task_type=task_type)
            self.assertEqual(rungs, [])
            self.assertFalse(metadata["available"])

    def test_too_few_rows_units_or_giant_class_component_skip(self):
        rungs, metadata = screening.make_screening_plan(frame(250), np.arange(200), np.arange(200, 250),
            {"kind": "random"}, task_type="regression")
        self.assertEqual(rungs, [])
        self.assertEqual(metadata["reason"], "insufficient_rows_for_useful_screening")
        groups = np.r_[np.arange(800)//100, np.arange(200)+1000]
        self.assertEqual(plan(groups=groups)[1]["reason"], "insufficient_independent_training_units")
        # Coverage requires both the 780-row class unit and every rare-class row.
        groups = np.r_[np.zeros(780, int), np.arange(20)+1, np.arange(200)+1000]
        y = np.r_[np.zeros(780, int), np.repeat(np.arange(1, 5), 5)]
        rungs, metadata = plan(groups=groups, task_type="classification", y_train=y)
        self.assertEqual(rungs, [])
        self.assertEqual(metadata["reason"], "whole_component_or_coverage_floor_prevents_reduced_rung")

    def test_validation_target_metadata_does_not_control_sampling(self):
        args = (frame(), np.arange(800), np.arange(800, 1000))
        base = {"kind": "random", "target_distribution": {"validation": {"mean": 1}}}
        altered = copy.deepcopy(base)
        altered["target_distribution"]["validation"]["mean"] = 1e30
        a, ma = screening.make_screening_plan(*args, base, task_type="regression")
        b, mb = screening.make_screening_plan(*args, altered, task_type="regression")
        self.assertEqual(ma, mb)
        np.testing.assert_array_equal(a[0]["train_idx"], b[0]["train_idx"])

    def test_known_malformed_contracts_are_explicit_and_metadata_json_native(self):
        for override in [dict(seed=True), dict(fractions=(.5, .25)), dict(fractions=(.5, .5)),
                         dict(min_rows=False), dict(groups=[1]), dict(task_type=[]),
                         dict(task_type="classification", y_train=np.ones(800, bool))]:
            rungs, metadata = plan(**override)
            self.assertEqual(rungs, [])
            json.dumps(metadata, allow_nan=False)
        _, metadata = plan(seed=np.int64(20), min_rows=np.int64(128))
        json.dumps(metadata, allow_nan=False)

    def test_validation_component_assignment_is_part_of_plan_identity(self):
        groups = np.arange(1000)
        _, before = plan(groups=groups)
        groups[801] = groups[800]
        _, after = plan(groups=groups)
        self.assertNotEqual(before["plan_sha256"], after["plan_sha256"])


class ScreeningEvidenceTests(unittest.TestCase):
    def test_rmse_direction_and_negative_evidence_are_preserved(self):
        y = np.arange(80, dtype=float)
        negative = screening.paired_screening_evidence(y, y+2, y+1, metric="RMSE")
        positive = screening.compare_screening_predictions(y, y+2, y+1, metric="rmse")
        self.assertAlmostEqual(negative["utility_gain"], -1)
        self.assertEqual(negative["upper_gain"], -1)
        self.assertAlmostEqual(positive["utility_gain"], 1)
        self.assertFalse(negative["uncertain"])
        self.assertFalse(negative["publication_authorized"])
        self.assertEqual(negative["valid_draws"], 48)

    def test_macro_f1_and_log_loss_have_correct_opposite_directions(self):
        y = np.arange(120) % 3
        good = np.eye(3)[y]*.8+.2/3
        bad = np.roll(good, 1, axis=1)
        for metric in ("macro_f1", "log_loss"):
            result = screening.paired_screening_evidence(y, good, bad, metric=metric, seed=3)
            self.assertTrue(result["available"])
            self.assertFalse(result["uncertain"])
            self.assertGreater(result["lower_gain"], 0)
            self.assertGreater(result["utility_gain"], 0)

    def test_whole_validation_units_are_resampled_as_indivisible_blocks(self):
        y = np.arange(24, dtype=float)
        units = np.arange(24)//2
        seen = []
        real_score = screening.score_predictions

        def capture(truth, prediction, metric, classes):
            seen.append(np.asarray(truth).copy())
            return real_score(truth, prediction, metric, classes)

        with patch.object(screening, "score_predictions", side_effect=capture):
            result = screening.paired_screening_evidence(y, y+2, y+1, metric="rmse",
                                                        valid_units=units, bootstrap_draws=16)
        self.assertEqual(result["validation_units"], 12)
        for sampled in seen[2:]:
            counts = np.bincount(sampled.astype(int), minlength=24)
            np.testing.assert_array_equal(counts[::2], counts[1::2])

    def test_missing_class_and_single_class_unit_are_uncertain(self):
        y = np.zeros(40, int)
        predictions = np.tile([.9, .1], (40, 1))
        result = screening.paired_screening_evidence(y, predictions, predictions, metric="macro_f1")
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["reason"], "insufficient_class_units_for_resampling")
        y[-1] = 1
        result = screening.paired_screening_evidence(y, predictions, predictions, metric="macro_f1")
        self.assertEqual(result["reason"], "insufficient_class_units_for_resampling")

    def test_class_incomplete_draws_are_not_retried_or_silently_removed(self):
        y = np.r_[np.ones(2, int), np.zeros(78, int)]
        correct = np.eye(2)[y]*.8+.1
        result = screening.paired_screening_evidence(y, correct, correct[:, ::-1],
                                                    metric="macro_f1", seed=2026)
        self.assertTrue(result["uncertain"])
        self.assertGreater(result["invalid_draws"], 0)
        self.assertEqual(result["valid_draws"]+result["invalid_draws"], 48)
        self.assertIsNone(result["upper_gain"])

    def test_budget_and_bad_units_fail_conservatively_after_raw_scores(self):
        y = np.arange(40, dtype=float)
        for kwargs, reason in [({"valid_units": np.zeros(40)}, "insufficient_validation_units"),
                               ({"valid_units": [1]}, "invalid_validation_units"),
                               ({"valid_units": np.full(40, np.nan)}, "invalid_validation_units"),
                               ({"max_metric_cells": 40}, "bootstrap_compute_budget")]:
            result = screening.paired_screening_evidence(y, y+2, y+1, metric="rmse", **kwargs)
            self.assertTrue(result["uncertain"])
            self.assertTrue(result["available"])
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["utility_gain"], -1)

    def test_known_bad_predictions_metrics_and_controls_are_unavailable(self):
        y = np.arange(40, dtype=float)
        for kwargs in [dict(metric="not_a_metric"), dict(metric="rmse", seed=True),
                       dict(metric="rmse", bootstrap_draws=True),
                       dict(metric="rmse", task_type="ranking"),
                       dict(metric="rmse", confidence=float("nan"))]:
            result = screening.paired_screening_evidence(y, y, y+1, **kwargs)
            self.assertFalse(result["available"])
            json.dumps(result, allow_nan=False)
        result = screening.paired_screening_evidence(y, np.full(40, np.nan), y, metric="rmse")
        self.assertFalse(result["available"])

    def test_reproducible_bootstrap_and_json_native_numpy_control_metadata(self):
        y = np.arange(80, dtype=float)
        args = (y, y+np.linspace(0, 2, 80), y+1)
        first = screening.paired_screening_evidence(*args, metric="mae", seed=np.int64(3),
                                                   bootstrap_draws=np.int64(16))
        second = screening.paired_screening_evidence(*args, metric="mae", seed=3, bootstrap_draws=16)
        self.assertEqual(first, second)
        json.dumps(first, allow_nan=False)

    def test_expired_deadline_does_not_start_even_the_raw_metric(self):
        y = np.arange(80, dtype=float)
        with patch.object(screening.time, 'monotonic', return_value=10.), \
                patch.object(screening, 'score_predictions') as score:
            result = screening.paired_screening_evidence(y, y+2, y+1, metric='rmse', deadline=10.)
        self.assertFalse(score.called)
        self.assertFalse(result['available'])
        self.assertTrue(result['uncertain'])
        self.assertEqual(result['reason'], 'screening_evidence_deadline')

    def test_deadline_after_first_raw_metric_prevents_second_metric(self):
        y, clock = np.arange(80, dtype=float), [0.]
        real_score = screening.score_predictions

        def slow_score(*args):
            value = real_score(*args)
            clock[0] = 10.
            return value

        with patch.object(screening.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(screening, 'score_predictions', side_effect=slow_score) as score:
            result = screening.paired_screening_evidence(y, y+2, y+1, metric='rmse', deadline=10.)
        self.assertEqual(score.call_count, 1)
        self.assertTrue(result['uncertain'])
        self.assertEqual(result['reason'], 'screening_evidence_deadline')

    def test_bootstrap_deadline_returns_partial_counts_without_retry_or_prune(self):
        y, clock, calls = np.arange(80, dtype=float), [0.], [0]
        real_score = screening.score_predictions

        def slow_score(*args):
            calls[0] += 1
            value = real_score(*args)
            # Two raw scores, one whole draw, then interrupt the second pair.
            if calls[0] == 5:
                clock[0] = 10.
            return value

        with patch.object(screening.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(screening, 'score_predictions', side_effect=slow_score):
            result = screening.paired_screening_evidence(y, y+2, y+1, metric='rmse', deadline=10.)
        self.assertEqual(calls[0], 5)
        self.assertTrue(result['available'])
        self.assertTrue(result['uncertain'])
        self.assertEqual(result['valid_draws'], 1)
        self.assertIsNone(result['upper_gain'])
        self.assertEqual(result['reason'], 'screening_evidence_deadline')
        row = observation()
        row['evidence'] = result
        self.assertEqual(screening.decide_screening_curve([row])['action'], 'promote_full')

    def test_expiry_during_last_draw_never_returns_a_pruning_bound(self):
        y, clock, calls = np.arange(80, dtype=float), [0.], [0]
        real_score = screening.score_predictions

        def slow_score(*args):
            calls[0] += 1
            value = real_score(*args)
            if calls[0] == 34:  # Two raw scores plus sixteen complete pairs.
                clock[0] = 10.
            return value

        with patch.object(screening.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(screening, 'score_predictions', side_effect=slow_score):
            result = screening.paired_screening_evidence(y, y+2, y+1, metric='rmse',
                                                        deadline=10., bootstrap_draws=16)
        self.assertEqual(result['valid_draws'], 16)
        self.assertTrue(result['uncertain'])
        self.assertIsNone(result['upper_gain'])
        self.assertEqual(result['reason'], 'screening_evidence_deadline')


class ScreeningCurveTests(unittest.TestCase):
    def test_two_stably_negative_matched_rungs_stop_only_this_screen(self):
        decision = screening.decide_screening_curve([observation(), observation(1, -.12)])
        self.assertEqual(decision["action"], "stop_screening")
        self.assertEqual(decision["matched_rungs"], 2)
        self.assertFalse(decision["permanent_recipe_or_family_rejection"])
        self.assertFalse(decision["publication_authorized"])

    def test_one_rung_requires_another_or_full_when_no_reduced_rungs_remain(self):
        self.assertEqual(screening.decide_screening_curve([observation()])["action"], "continue")
        self.assertEqual(screening.decide_screening_curve([observation()], last_low_rung=True)["action"], "promote_full")

    def test_rising_curve_rank_reversal_positive_and_exploration_promote(self):
        for gains in [(-.1, -.05), (-.1, .1), (.2, .1)]:
            result = screening.decide_screening_curve([observation(0, gains[0]), observation(1, gains[1])])
            self.assertEqual(result["action"], "promote_full")
        result = screening.decide_screening_curve([observation(), observation(1, -.2)], exploration=True)
        self.assertEqual(result["reason"], "protected_diversity_exploration")

    def test_unknown_uncertain_or_incomparable_evidence_never_prunes(self):
        changes = [lambda row: row["evidence"].update(uncertain=True),
                   lambda row: row["evidence"].update(available=False),
                   lambda row: row["evidence"].update(upper_gain=float("nan")),
                   lambda row: row["evidence"].update(utility_gain=-10),
                   lambda row: row.update(full_fidelity=True),
                   lambda row: row.update(train_rows=200),
                   lambda row: row.update(plan_sha256="f"*64),
                   lambda row: row["candidate_identity"].update(seed=8),
                   lambda row: row["candidate_identity"].update(time_cap_seconds=31),
                   lambda row: row["candidate_identity"].update(recipe_sha256="e"*64),
                   lambda row: row["baseline_identity"].update(recipe_sha256="b"*64),
                   lambda row: row["candidate_identity"].update(extra="unknown")]
        for change in changes:
            second = observation(1, -.2)
            change(second)
            result = screening.decide_screening_curve([observation(), second])
            self.assertEqual(result["action"], "promote_full")
        for malformed in (None, [], [None], [True], ["bad"]):
            self.assertEqual(screening.decide_screening_curve(malformed)["action"], "promote_full")

    def test_changed_validation_or_seed_between_rungs_cannot_be_compared(self):
        for key, value in [("valid_indices_sha256", "e"*64), ("seed", 2027),
                           ("metric", "mae"), ("train_indices_sha256", "1"*64)]:
            second = observation(1, -.2)
            for name in ("baseline_identity", "candidate_identity"):
                second[name][key] = value
            result = screening.decide_screening_curve([observation(), second])
            self.assertEqual(result["action"], "promote_full")


if __name__ == "__main__":
    unittest.main()
