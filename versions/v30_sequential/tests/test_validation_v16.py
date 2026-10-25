"""Meaningful split-boundary and paired-evidence checks on synthetic tables."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_validation import secondary_splits, summarize_paired_folds


class SecondarySplitTests(unittest.TestCase):
    def iid(self, **kwargs):
        frame = pd.DataFrame({"value": np.repeat(np.arange(30), 2), "type": np.tile(["a", "a"], 30)})
        y = np.repeat(np.arange(30) % 3, 2)
        return secondary_splits(frame, y, "classification", np.arange(48), np.arange(48, 60),
                                {"kind": "stratified_group"}, 45, **kwargs), frame, y

    def test_iid_is_deterministic_grouped_and_never_uses_primary_validation(self):
        (folds, meta), frame, y = self.iid()
        (again, same), _, _ = self.iid()
        self.assertTrue(meta["available"])
        self.assertEqual(len(folds), 2)
        self.assertEqual(meta, same)
        hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        for a, b in zip(folds, again):
            self.assertEqual(a["split_hash"], b["split_hash"])
            np.testing.assert_array_equal(a["train_idx"], b["train_idx"])
            np.testing.assert_array_equal(a["valid_idx"], b["valid_idx"])
            self.assertTrue(set(a["train_idx"]) | set(a["valid_idx"]) <= set(range(48)))
            self.assertFalse(set(hashes[a["train_idx"]]) & set(hashes[a["valid_idx"]]))
            self.assertEqual(set(y[a["train_idx"]]), {0, 1, 2})
            self.assertEqual(set(y[a["valid_idx"]]), {0, 1, 2})
        self.assertFalse(meta["primary_validation_labels_used"])

    def test_validation_targets_and_feature_content_cannot_affect_folds(self):
        frame = pd.DataFrame({"x": np.arange(60), "z": np.arange(60) % 4})
        y = np.arange(60, dtype=float) % 3
        first, a = secondary_splits(frame, y, "classification", np.arange(48), np.arange(48, 60), {}, 4)
        frame.loc[48:, "x"] = -90000
        y[48:] = np.nan
        second, b = secondary_splits(frame, y, "classification", np.arange(48), np.arange(48, 60), {}, 4)
        self.assertEqual(a, b)
        self.assertEqual([r["split_hash"] for r in first], [r["split_hash"] for r in second])

    def test_explicit_groups_and_duplicate_groups_are_both_disjoint(self):
        # 0/1 duplicate; group connects 1/2; duplicate 2/3: all four must stay together.
        frame = pd.DataFrame({"x": [1, 1, 2, 2] + list(range(3, 39))})
        groups = np.array(["a", "b", "b", "c"] + [f"g{i}" for i in range(36)])
        folds, meta = secondary_splits(frame, None, "regression", np.arange(36), np.arange(36, 40), {}, 8,
                                      groups=groups)
        self.assertTrue(meta["available"])
        hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        for fold in folds:
            left, right = fold["train_idx"], fold["valid_idx"]
            self.assertFalse(set(groups[left]) & set(groups[right]))
            self.assertFalse(set(hashes[left]) & set(hashes[right]))
            self.assertTrue(set(range(4)) <= set(left) or set(range(4)) <= set(right))

    def test_one_class_group_is_unavailable_instead_of_leaking(self):
        frame = pd.DataFrame({"x": [0, 0] + list(range(1, 21))})
        y = np.array([1, 1] + [0] * 20)
        folds, meta = secondary_splits(frame, y, "classification", np.arange(20), np.arange(20, 22), {}, 1)
        self.assertEqual(folds, [])
        self.assertEqual(meta["reason"], "class_present_in_fewer_than_two_independent_components")

    def test_singleton_class_is_unavailable(self):
        frame = pd.DataFrame({"x": np.arange(22)})
        y = np.array([1] + [0] * 21)
        folds, meta = secondary_splits(frame, y, "classification", np.arange(20), np.arange(20, 22), {}, 1)
        self.assertFalse(meta["available"])
        self.assertEqual(folds, [])

    def test_temporal_folds_are_expanding_and_exclude_future_and_primary_valid(self):
        frame = pd.DataFrame({"period": np.repeat(np.arange(1, 6), 6), "entity": np.tile(np.arange(6), 5)})
        folds, meta = secondary_splits(frame, np.arange(30), "regression", np.arange(24), np.arange(24, 30),
                                      {"kind": "temporal_last_period", "details": {"column": "period"}}, 9)
        self.assertEqual(len(folds), 2)
        self.assertEqual(meta["kind"], "temporal_expanding")
        self.assertTrue(set(folds[0]["train_idx"]) < set(folds[1]["train_idx"]))
        for fold in folds:
            left, right = fold["train_idx"], fold["valid_idx"]
            self.assertLess(frame.period.iloc[left].max(), frame.period.iloc[right].min())
            self.assertLess(max(np.r_[left, right]), 24)
            self.assertFalse(set(left) & set(right))

    def test_temporal_datetime_and_missing_values(self):
        dates = np.repeat(pd.date_range("2020-01-01", periods=6).strftime("%Y-%m-%d"), 3).tolist()
        dates[0] = None
        frame = pd.DataFrame({"when": dates, "x": np.arange(18)})
        folds, meta = secondary_splits(frame, None, "regression", np.arange(15), np.arange(15, 18),
                                      {"kind": "temporal_holdout", "details": {"column": "when"}}, 1)
        self.assertTrue(meta["available"])
        self.assertEqual(meta["excluded_missing_time_rows"], 1)
        for fold in folds:
            self.assertNotIn(0, fold["train_idx"])
            self.assertNotIn(0, fold["valid_idx"])
            self.assertLess(fold["details"]["train_time_max"], fold["details"]["valid_time_min"])

    def test_temporal_explicit_entity_groups_cannot_leak(self):
        frame = pd.DataFrame({"period": np.repeat(np.arange(4), 4), "x": np.arange(16)})
        groups = np.tile(np.arange(4), 4)
        folds, meta = secondary_splits(frame, None, "regression", np.arange(12), np.arange(12, 16),
                                      {"kind": "temporal_last_period", "details": {"column": "period"}}, 1,
                                      groups=groups)
        self.assertEqual(folds, [])
        self.assertEqual(meta["reason"], "no_feasible_secondary_fold")
        self.assertTrue(meta["rejected_folds"])

    def test_temporal_class_coverage_never_falls_back_to_random(self):
        frame = pd.DataFrame({"period": np.repeat(np.arange(4), 5), "x": np.arange(20)})
        y = np.array([0] * 10 + [1] * 5 + [2] * 5)
        folds, meta = secondary_splits(frame, y, "classification", np.arange(15), np.arange(15, 20),
                                      {"kind": "temporal_last_period", "details": {"column": "period"}}, 1)
        self.assertEqual(folds, [])
        self.assertTrue(any(r["reason"] == "incomplete_class_coverage" for r in meta["rejected_folds"]))

    def test_bounded_fold_count_and_noncontiguous_global_indices(self):
        frame = pd.DataFrame({"x": np.arange(100)})
        primary = np.arange(0, 100, 2)
        folds, meta = secondary_splits(frame, None, "regression", primary, np.arange(1, 100, 2), {}, 3,
                                      max_folds=100)
        self.assertLessEqual(len(folds), 5)
        self.assertEqual(meta["bounded_max_folds"], 5)
        for fold in folds:
            self.assertTrue(np.all(fold["train_idx"] % 2 == 0))
            self.assertTrue(np.all(fold["valid_idx"] % 2 == 0))

    def test_empty_primary_validation_list_and_empty_training_are_explicit(self):
        frame = pd.DataFrame({"x": np.arange(20)})
        folds, meta = secondary_splits(frame, None, "regression", np.arange(20), [], {}, 3)
        self.assertTrue(meta["available"])
        self.assertTrue(folds)
        folds, meta = secondary_splits(frame, None, "regression", [], np.arange(20), {}, 3)
        self.assertEqual(folds, [])
        self.assertEqual(meta["reason"], "fewer_than_four_primary_training_rows")

    def test_malformed_inputs_raise(self):
        frame = pd.DataFrame({"x": np.arange(10)})
        args = [frame, np.arange(10) % 2, "classification", np.arange(8), np.arange(8, 10), {}, 1]
        changes = [(3, np.array([0, 0, 1])), (3, np.array([0., 1.])), (3, np.array([-1, 2])),
                   (3, np.array([1, 10])), (4, np.array([7, 8])), (1, np.array([1, 2])),
                   (2, "ranking"), (6, True), (6, -1)]
        for index, value in changes:
            modified = list(args)
            modified[index] = value
            with self.subTest(index=index, value=str(value)), self.assertRaises(ValueError):
                secondary_splits(*modified)
        with self.assertRaises(ValueError):
            secondary_splits(*args, max_folds=0)
        with self.assertRaises(ValueError):
            secondary_splits(*args, groups=[1, 2])


class PairedEvidenceTests(unittest.TestCase):
    def rows(self, values, metric="rmse"):
        return [{"fold_id": f"f{i}", "split_hash": f"h{i}", "score": score, "metric": metric}
                for i, score in enumerate(values)]

    def test_regression_gains_are_direction_correct_and_descriptive(self):
        summary = summarize_paired_folds(self.rows([4., 2.]), {"evaluations": self.rows([5., 4.])})
        self.assertEqual(summary["mean_utility_gain"], 1.5)
        self.assertEqual(summary["min_utility_gain"], 1.)
        self.assertEqual(summary["stability"], "consistently_improved")
        self.assertFalse(summary["statistical_significance_established"])
        self.assertTrue(any("not unseen" in s for s in summary["limitations"]))

    def test_mixed_classification_and_identical_results(self):
        summary = summarize_paired_folds(self.rows([.7, .5], "macro_f1"), self.rows([.6, .6], "macro_f1"))
        self.assertEqual(summary["stability"], "mixed")
        self.assertAlmostEqual(summary["min_utility_gain"], -.1)
        same = summarize_paired_folds(self.rows([.7, .5], "macro_f1"), self.rows([.7, .5], "macro_f1"))
        self.assertEqual(same["stability"], "unchanged")

    def test_failures_stay_visible_and_make_stability_insufficient(self):
        candidate = self.rows([1., 2.])
        candidate[1] = {"fold_id": "f1", "split_hash": "h1", "status": "timeout"}
        summary = summarize_paired_folds(candidate, self.rows([3., 3.]))
        self.assertEqual(summary["paired_folds"], 1)
        self.assertEqual(summary["missing_or_failed_folds"], 1)
        self.assertEqual(summary["stability"], "insufficient_evidence")
        self.assertFalse(summary["folds"][1]["available"])

    def test_explicit_utility_and_empty_results(self):
        parent = [{"fold_id": "f", "split_hash": "h", "utility": -2.}]
        candidate = [{"fold_id": "f", "split_hash": "h", "utility": -1.}]
        summary = summarize_paired_folds(candidate, parent)
        self.assertEqual(summary["mean_utility_gain"], 1.)
        self.assertEqual(summary["stability"], "insufficient_evidence")
        self.assertFalse(summarize_paired_folds([], [])["available"])

    def test_mismatched_hash_metric_ids_and_nonfinite_scores_raise(self):
        parent = self.rows([2., 3.])
        mutations = []
        for key, value in [("split_hash", "wrong"), ("metric", "macro_f1"), ("score", float("nan")),
                           ("utility", 2.), ("score", True), ("fold_id", "other")]:
            child = copy.deepcopy(parent)
            child[0][key] = value
            mutations.append(child)
        mutations.extend([parent[:1], [parent[0], parent[0]]])
        for child in mutations:
            with self.subTest(child=child), self.assertRaises(ValueError):
                summarize_paired_folds(child, parent)
        a = self.rows([2., 3.])
        b = copy.deepcopy(a)
        a[1]["metric"] = b[1]["metric"] = "mae"
        with self.assertRaises(ValueError):
            summarize_paired_folds(a, b)

    def test_overflowing_gain_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize_paired_folds(self.rows([-1e308, 0.]), self.rows([1e308, 0.]))


if __name__ == "__main__":
    unittest.main()
