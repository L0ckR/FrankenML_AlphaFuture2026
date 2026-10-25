"""Trusted OOF plans: local indices, complete IID coverage and temporal limits."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_oof import make_oof_plan, validate_oof_plan
from frankenml_validation import _components


class OOFPlanTests(unittest.TestCase):
    def iid(self):
        # Identical rows are grouped even without explicit IDs. Each component
        # contains both classes, so the classification partition is feasible.
        X = pd.DataFrame({"x": np.repeat(np.arange(24), 2), "category": np.repeat(["a", "b"] * 12, 2)})
        y = np.tile([0, 1], 24)
        return X, y

    def assert_safe(self, X, y, plan, meta, groups=None, time_column=None):
        self.assertTrue(meta["available"], meta)
        self.assertTrue(validate_oof_plan(plan, meta))
        components, _ = _components(X, groups)
        counts = np.zeros(len(X), dtype=int)
        for index, fold in enumerate(plan):
            left, right = fold["train_idx"], fold["valid_idx"]
            self.assertEqual(fold["fold_index"], index)
            self.assertEqual(left.dtype, np.int64)
            self.assertFalse(left.flags.writeable)
            self.assertFalse(right.flags.writeable)
            self.assertFalse(set(left) & set(right))
            self.assertFalse(set(components[left]) & set(components[right]))
            self.assertTrue(set(left) | set(right) <= set(range(len(X))))
            counts[right] += 1
            if meta["task_type"] == "classification":
                self.assertEqual(set(y[left]), set(y))
                self.assertEqual(set(y[right]), set(y))
            if time_column is not None:
                self.assertLess(X[time_column].iloc[left].max(), X[time_column].iloc[right].min())
                for value in X[time_column].iloc[right].unique():
                    self.assertEqual(set(np.flatnonzero(X[time_column].to_numpy() == value)),
                                     set(right[X[time_column].iloc[right].to_numpy() == value]))
        self.assertLessEqual(counts.max(), 1)
        self.assertEqual(np.flatnonzero(counts).tolist(), meta["covered_indices"])
        self.assertEqual(np.flatnonzero(counts == 0).tolist(), meta["uncovered_indices"])
        self.assertEqual(meta["covered_rows"], int(counts.sum()))
        self.assertEqual(meta["covered_rows"] + meta["uncovered_rows"], len(X))
        self.assertFalse(meta["claims_iid"])
        json.dumps(meta, allow_nan=False)

    def test_complete_classification_all_counts_deterministic(self):
        X, y = self.iid()
        for count in (2, 3, 4):
            with self.subTest(count=count):
                plan, meta = make_oof_plan(X, y, "classification", 19, folds=count)
                self.assert_safe(X, y, plan, meta)
                self.assertTrue(meta["complete_oof"])
                self.assertEqual(meta["created_folds"], count)
                self.assertEqual(meta["covered_rows"], len(X))
                self.assertTrue(meta["requested_folds_complete"])
                again, same = make_oof_plan(X, y, "classification", 19, folds=count)
                self.assertEqual(meta, same)
                for first, second in zip(plan, again):
                    np.testing.assert_array_equal(first["train_idx"], second["train_idx"])
                    np.testing.assert_array_equal(first["valid_idx"], second["valid_idx"])

    def test_regression_duplicate_and_explicit_component_transitivity(self):
        X = pd.DataFrame({"x": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        # 0==1 duplicate; 1 and2 explicit. Union must retain allthree together.
        groups = np.array([0, 1, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        y = np.arange(len(X), dtype=float)
        plan, meta = make_oof_plan(X, y, "regression", 1, groups=groups)
        self.assert_safe(X, y, plan, meta, groups)
        for fold in plan:
            in_valid = np.isin([0, 1, 2], fold["valid_idx"])
            self.assertTrue(in_valid.all() or not in_valid.any())
        self.assertTrue(meta["complete_oof"])

    def test_regression_partition_does_not_use_target_values(self):
        X, y = self.iid()
        first, _ = make_oof_plan(X, y.astype(float), "regression", 5)
        second, _ = make_oof_plan(X, np.cos(y) * -999, "regression", 5)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a["train_idx"], b["train_idx"])
            np.testing.assert_array_equal(a["valid_idx"], b["valid_idx"])

    def test_indices_are_local_not_dataframe_index_and_inputs_unchanged(self):
        X, y = self.iid()
        X.index = np.arange(len(X)) * 31 + 1000
        X.attrs["units"] = {"x": "metres"}
        original = X.copy(deep=True)
        original.attrs = copy.deepcopy(X.attrs)
        before_y = y.copy()
        plan, meta = make_oof_plan(X, y, "classification", 2)
        self.assert_safe(X, y, plan, meta)
        pd.testing.assert_frame_equal(X, original)
        self.assertEqual(X.attrs, original.attrs)
        np.testing.assert_array_equal(y, before_y)
        _, reset = make_oof_plan(X.reset_index(drop=True), y, "classification", 2)
        self.assertEqual(meta, reset)

    def test_missing_group_ids_are_one_component(self):
        X, y = self.iid()
        groups = np.arange(len(X)).astype(float)
        groups[:6] = np.nan
        plan, meta = make_oof_plan(X, y, "classification", 9, groups=groups)
        self.assert_safe(X, y, plan, meta, groups)
        for fold in plan:
            selected = np.isin(np.arange(6), fold["valid_idx"])
            self.assertTrue(selected.all() or not selected.any())

    def test_rare_class_and_insufficient_groups_are_unavailable_without_retries(self):
        X = pd.DataFrame({"x": np.arange(16)})
        y = np.array([1, 1] + [0] * 14)
        plan, meta = make_oof_plan(X, y, "classification", 8, folds=3)
        self.assertEqual(plan, [])
        self.assertEqual(meta["reason"], "class_present_in_fewer_components_than_requested_folds")
        self.assertFalse(meta["available"])
        self.assertTrue(validate_oof_plan(plan, meta))
        plan, meta = make_oof_plan(X, np.arange(16), "regression", 8, folds=3, groups=np.arange(16) % 2)
        self.assertEqual(plan, [])
        self.assertEqual(meta["reason"], "fewer_components_than_requested_folds")

    def test_failed_fixed_class_fold_does_not_return_partial_or_retry(self):
        X = pd.DataFrame({"x": np.arange(12)})
        y = np.tile([0, 1], 6)
        # Deliberately broken splitter: one feasible fold then classmissing fold.
        proposals = [(np.arange(4, 12), np.arange(4)),
                     (np.array([1, 3, 5, 7, 9, 11]), np.array([0, 2, 4, 6, 8, 10]))]
        with patch("sklearn.model_selection.StratifiedGroupKFold") as constructor:
            constructor.return_value.split.return_value = iter(proposals)
            plan, meta = make_oof_plan(X, y, "classification", 8, folds=2)
        self.assertEqual(constructor.call_count, 1)
        self.assertEqual(plan, [])
        self.assertEqual(meta["created_folds"], 0)
        self.assertEqual(meta["covered_rows"], 0)
        self.assertEqual(meta["rejected_folds"], [{"fold_index": 1, "reason": "incomplete_class_coverage"}])

    def test_repeated_validation_rows_or_omitted_fold_fail_closed(self):
        X = pd.DataFrame({"x": np.arange(12)})
        y = np.arange(12)
        left, right = np.arange(4, 12), np.arange(4)
        for proposals in ([(left, right), (left, right)], [(left, right)]):
            with self.subTest(count=len(proposals)), patch("sklearn.model_selection.GroupKFold") as ctor:
                ctor.return_value.split.return_value = iter(proposals)
                plan, meta = make_oof_plan(X, y, "regression", 8, folds=2)
            self.assertEqual(plan, [])
            self.assertEqual(meta["reason"], "incomplete_or_repeated_oof_coverage")

    def temporal(self, periods=4):
        # Nonchronological input order is intentional: indices stay local.
        time = np.repeat(np.arange(periods), 8)
        X = pd.DataFrame({"time": time, "x": np.arange(len(time))})
        y = np.arange(len(time)) % 2
        order = np.random.default_rng(26).permutation(len(X))
        return X.iloc[order].reset_index(drop=True), y[order]

    def test_temporal_expanding_strict_order_whole_time_and_partial_coverage(self):
        X, y = self.temporal(4)
        plan, meta = make_oof_plan(X, y, "classification", 26, folds=3, time_column="time")
        self.assert_safe(X, y, plan, meta, time_column="time")
        self.assertEqual(meta["strategy"], "temporal_expanding")
        self.assertTrue(meta["temporal_conditional"])
        self.assertFalse(meta["complete_oof"])
        self.assertEqual(meta["warmup_indices"], np.flatnonzero(X.time.to_numpy() == 0).tolist())
        self.assertEqual(meta["uncovered_indices"], meta["warmup_indices"])
        self.assertEqual(meta["created_folds"], 3)
        self.assertEqual(meta["coverage_fraction"], .75)

    def test_temporal_fewer_periods_reports_actual_folds(self):
        X, y = self.temporal(2)
        plan, meta = make_oof_plan(X, y, "classification", 26, folds=4, time_column="time")
        self.assert_safe(X, y, plan, meta, time_column="time")
        self.assertEqual(meta["requested_folds"], 4)
        self.assertEqual(meta["created_folds"], 1)
        self.assertFalse(meta["requested_folds_complete"])
        self.assertEqual(meta["covered_rows"], 8)

    def test_temporal_component_purge_preserves_earlier_only_training(self):
        X = pd.DataFrame({"time": np.repeat(np.arange(4), 8), "x": np.arange(32)})
        y = np.arange(32) % 2
        groups = np.arange(32)
        groups[[0, 8]] = 100
        groups[[1, 9]] = 101
        plan, meta = make_oof_plan(X, y, "classification", 26, time_column="time", groups=groups)
        self.assert_safe(X, y, plan, meta, groups, time_column="time")
        self.assertEqual(meta["fold_summaries"][0]["details"]["purged_training_rows"], 2)
        self.assertNotIn(0, plan[0]["train_idx"])
        self.assertNotIn(1, plan[0]["train_idx"])

    def test_temporal_infeasibility_never_falls_back_or_selects_good_windows(self):
        X = pd.DataFrame({"time": np.repeat(np.arange(3), 8), "x": np.arange(24)})
        y = np.r_[np.zeros(8, dtype=int), np.tile([0, 1], 8)]
        with patch("sklearn.model_selection.StratifiedGroupKFold") as splitter:
            plan, meta = make_oof_plan(X, y, "classification", 26, time_column="time")
        splitter.assert_not_called()
        self.assertEqual(plan, [])
        self.assertEqual(meta["rejected_folds"][0]["reason"], "incomplete_class_coverage")
        y = np.arange(24) % 2
        plan, meta = make_oof_plan(X, y, "classification", 26, time_column="time", groups=np.arange(24) % 8)
        self.assertEqual(plan, [])
        self.assertEqual(meta["rejected_folds"][0]["reason"], "fewer_than_two_rows_on_a_side")

    def test_temporal_assignment_is_fixed_before_label_coverage(self):
        X, y = self.temporal(5)
        first, _ = make_oof_plan(X, y, "classification", 26, time_column="time")
        # Relabeling preserves both classes within every time period.
        second, _ = make_oof_plan(X, 1-y, "classification", 26, time_column="time")
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a["train_idx"], b["train_idx"])
            np.testing.assert_array_equal(a["valid_idx"], b["valid_idx"])

    def test_datetime_and_numeric_string_time_supported(self):
        for convert in (lambda x: pd.to_datetime("2020-01-01") + pd.to_timedelta(x, unit="D"),
                        lambda x: x.astype(str)):
            X, y = self.temporal(4)
            X["time"] = convert(X["time"])
            plan, meta = make_oof_plan(X, y, "classification", 26, time_column="time")
            self.assert_safe(X, y, plan, meta, time_column="time")

    def test_bad_temporal_values_never_fall_back(self):
        for values in ([0] * 8, [0, 0, 0, 0, 1, 1, 1, np.nan], ["bad"] * 8):
            X = pd.DataFrame({"time": values, "x": np.arange(8)})
            plan, meta = make_oof_plan(X, np.arange(8) % 2, "classification", 26, time_column="time")
            self.assertEqual(plan, [])
            self.assertFalse(meta["available"])
            self.assertTrue(meta["temporal_conditional"])

    def test_no_time_inference_without_explicit_column(self):
        X, y = self.temporal(4)
        plan, meta = make_oof_plan(X, y, "classification", 26)
        self.assert_safe(X, y, plan, meta)
        self.assertFalse(meta["temporal_conditional"])
        self.assertTrue(meta["complete_oof"])

    def test_mutations_detected_and_indices_default_read_only(self):
        X, y = self.iid()
        plan, meta = make_oof_plan(X, y, "classification", 26)
        with self.assertRaises(ValueError):
            plan[0]["valid_idx"][0] = 7
        changed = copy.deepcopy(meta)
        changed["covered_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "metadata hash"):
            validate_oof_plan(plan, changed)
        changed_plan = copy.deepcopy(plan)
        changed_plan[0]["valid_idx"] = changed_plan[0]["valid_idx"][::-1].copy()
        with self.assertRaisesRegex(ValueError, "split hash"):
            validate_oof_plan(changed_plan, meta)
        changed_plan = copy.deepcopy(plan)
        changed_plan[0]["train_idx"] = np.array([-1, len(X)])
        with self.assertRaisesRegex(ValueError, "supplied primary"):
            validate_oof_plan(changed_plan, meta)

    def test_plan_identity_binds_values_order_schema_targets_config_and_groups(self):
        X, y = self.iid()
        _, base = make_oof_plan(X, y, "classification", 26)
        variants = [(X.assign(x=X.x + 1), y, 26, {}),
                    (X.iloc[::-1].reset_index(drop=True), y[::-1], 26, {}),
                    (X.rename(columns={"x": "different"}), y, 26, {}),
                    (X, 1-y, 26, {}), (X, y, 27, {}),
                    (X, y, 26, {"folds": 2}),
                    (X, y, 26, {"groups": np.arange(len(X)) // 4})]
        for frame, labels, seed, kwargs in variants:
            with self.subTest(kwargs=kwargs, seed=seed):
                _, meta = make_oof_plan(frame, labels, "classification", seed, **kwargs)
                self.assertNotEqual(meta["source_hash"], base["source_hash"])
                self.assertNotEqual(meta["plan_hash"], base["plan_hash"])

    def test_strict_arguments_and_one_class_empty_inputs(self):
        X, y = self.iid()
        for value in (True, False, 1, 5, 2.0, "3", None):
            with self.subTest(folds=value), self.assertRaises(ValueError):
                make_oof_plan(X, y, "classification", 26, folds=value)
        for value in (True, -1, 2**32, 2.0, "2"):
            with self.subTest(seed=value), self.assertRaises(ValueError):
                make_oof_plan(X, y, "classification", value)
        for kwargs in ({"groups": [0]}, {"time_column": "absent"}, {"time_column": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_oof_plan(X, y, "classification", 26, **kwargs)
        for target in (None, y[:-1], y[:, None], np.full(len(y), np.nan), np.full(len(y), np.inf),
                       np.full(len(y), np.inf, dtype=object)):
            with self.subTest(shape=np.shape(target)), self.assertRaises(ValueError):
                make_oof_plan(X, target, "classification", 26)
        for task in ("ranking", "anomaly", "clustering"):
            with self.subTest(task=task), self.assertRaises(ValueError):
                make_oof_plan(X, y, task, 26)
        with self.assertRaises(ValueError):
            make_oof_plan(pd.DataFrame(np.zeros((4, 2)), columns=["x", "x"]), np.arange(4), "regression", 26)
        plan, meta = make_oof_plan(X, np.zeros(len(y)), "classification", 26)
        self.assertEqual(plan, [])
        self.assertEqual(meta["reason"], "fewer_than_two_classes")
        plan, meta = make_oof_plan(X.iloc[:0], y[:0], "classification", 26)
        self.assertEqual(plan, [])
        self.assertEqual(meta["reason"], "fewer_than_four_primary_training_rows")


if __name__ == "__main__":
    unittest.main()
