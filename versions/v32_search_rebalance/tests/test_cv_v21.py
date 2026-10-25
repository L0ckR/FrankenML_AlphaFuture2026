"""Bounded selectable CV: complete requests, exact identity and train-only evidence."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_skills import research_skills, validate_research_action
from frankenml_validation import secondary_splits, summarize_paired_folds


class CVActionTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.history = [
            {"trial_id": "parent", "status": "ok", "candidate": {"family": "linear"}},
            {"trial_id": "child", "status": "ok", "candidate": {
                "family": "linear", "feature_code": "def transform(X):\n    return X.copy()"}},
        ]

    def test_optional_folds_preserved_for_both_paired_tools(self):
        original = copy.deepcopy(self.history)
        for tool in ("validate_recipe_pair", "ablate_feature_code"):
            base = {"tool": tool, "trial_id": "child"}
            if tool == "validate_recipe_pair":
                base["baseline_trial_id"] = "parent"
            self.assertNotIn("folds", validate_research_action(base, self.history))
            for folds in (2, 3, 4):
                raw = dict(base, folds=folds)
                self.assertEqual(validate_research_action(raw, self.history)["folds"], folds)
                self.assertEqual(raw, dict(base, folds=folds))
        self.assertEqual(self.history, original)

    def test_fold_count_rejects_coercion_out_of_range_and_other_tools(self):
        for value in (None, True, False, 0, 1, 5, 100, 2.0, "3", [], {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_research_action({"tool": "validate_recipe_pair", "trial_id": "child",
                    "baseline_trial_id": "parent", "folds": value}, self.history)
        for tool in ("inspect_trial", "inspect_data", "inspect_errors"):
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                validate_research_action({"tool": tool, "trial_id": "child", "folds": 2,
                    "columns": ["x"]}, self.history)

    def test_cache_identity_distinguishes_legacy_and_each_explicit_request(self):
        identities = []
        for folds in (None, 2, 3, 4):
            raw = {"tool": "validate_recipe_pair", "trial_id": "child", "baseline_trial_id": "parent"}
            if folds is not None:
                raw["folds"] = folds
            action = validate_research_action(raw, self.history)
            identity = {k: v for k, v in action.items() if k not in {"reason", "evidence_claims"}}
            identities.append(hashlib.sha256(json.dumps(identity, sort_keys=True,
                                                       separators=(",", ":")).encode()).hexdigest())
        self.assertEqual(len(set(identities)), 4)

    def test_skills_explain_bounded_cost_and_do_not_offer_unsupervised_cv(self):
        cards = research_skills({"task_type": "classification"}, {})
        text = json.dumps(cards)
        self.assertIn("folds=2..4", text)
        self.assertIn("eight allowed secondary fits", text)
        self.assertIn("missing folds invalidate", text)
        text = json.dumps(research_skills({"task_type": "clustering"}, {}))
        self.assertNotIn("folds=2..4", text)


class CVSplitTests(unittest.TestCase):
    def sample(self):
        X = pd.DataFrame({"x": np.repeat(np.arange(40), 2), "z": np.repeat(np.arange(40) % 3, 2)})
        y = np.repeat(np.arange(40) % 2, 2)
        groups = np.repeat(np.arange(40), 2)
        return X, y, groups, np.arange(64), np.arange(64, 80)

    def assert_partition(self, X, y, groups, train, folds):
        all_valid = np.concatenate([f["valid_idx"] for f in folds])
        np.testing.assert_array_equal(np.sort(all_valid), train)
        feature_hashes = pd.util.hash_pandas_object(X, index=False).to_numpy()
        for fold in folds:
            left, right = fold["train_idx"], fold["valid_idx"]
            self.assertEqual(set(left) | set(right), set(train))
            self.assertFalse(set(left) & set(right))
            self.assertFalse(set(groups[left]) & set(groups[right]))
            self.assertFalse(set(feature_hashes[left]) & set(feature_hashes[right]))
            if y is not None:
                self.assertEqual(set(y[left]), set(y[train]))
                self.assertEqual(set(y[right]), set(y[train]))

    def test_explicit_classification_cv_is_one_complete_grouped_partition(self):
        X, y, groups, train, valid = self.sample()
        for count in (2, 3, 4):
            folds, meta = secondary_splits(X, y, "classification", train, valid, {}, 13,
                                           max_folds=count, groups=groups, cv=True)
            self.assertEqual(len(folds), count)
            self.assert_partition(X, y, groups, train, folds)
            self.assertTrue(meta["full_cv_coverage"])
            self.assertTrue(meta["requested_folds_complete"])
            self.assertEqual(meta["validation_scheme"], "stratified_component_kfold")
            self.assertFalse(meta["primary_validation_labels_used"])
            again, same = secondary_splits(X, y, "classification", train, valid, {}, 13,
                                           max_folds=count, groups=groups, cv=True)
            self.assertEqual(meta, same)
            self.assertEqual([f["split_hash"] for f in folds], [f["split_hash"] for f in again])

    def test_regression_cv_covers_noncontiguous_primary_rows_once(self):
        X = pd.DataFrame({"x": np.arange(96), "z": np.arange(96) % 7})
        groups = np.arange(96) // 4
        train, valid = np.arange(0, 96, 2), np.arange(1, 96, 2)
        folds, meta = secondary_splits(X, None, "regression", train, valid, {}, 9,
                                       max_folds=4, groups=groups, cv=True)
        self.assert_partition(X, None, groups, train, folds)
        self.assertTrue(meta["full_cv_coverage"])
        self.assertEqual(meta["validation_coverage"]["rows_validated_more_than_once"], 0)

    def test_primary_valid_labels_features_and_groups_cannot_change_cv(self):
        X, y, groups, train, valid = self.sample()
        folds, meta = secondary_splits(X, y, "classification", train, valid, {}, 13,
                                       max_folds=3, groups=groups, cv=True)
        X.loc[valid, "x"] = -999
        y = y.astype(float)
        y[valid] = np.nan
        groups[valid] = -1
        again, same = secondary_splits(X, y, "classification", train, valid, {}, 13,
                                       max_folds=3, groups=groups, cv=True)
        self.assertEqual(meta, same)
        self.assertEqual([f["split_hash"] for f in folds], [f["split_hash"] for f in again])

    def test_infeasible_class_or_group_request_returns_no_partial_partition(self):
        X = pd.DataFrame({"x": np.arange(20)})
        y = np.array([1, 1, 1] + [0] * 17)
        folds, meta = secondary_splits(X, y, "classification", np.arange(16), np.arange(16, 20), {}, 1,
                                       max_folds=4, cv=True)
        self.assertEqual(folds, [])
        self.assertFalse(meta["requested_folds_complete"])
        self.assertIn("fewer_components", meta["reason"])
        folds, meta = secondary_splits(X, None, "regression", np.arange(16), np.arange(16, 20), {}, 1,
                                       groups=np.arange(20) % 3, max_folds=4, cv=True)
        self.assertEqual(folds, [])
        self.assertEqual(meta["reason"], "fewer_components_than_requested_cv_folds")

    def test_stratification_retries_never_combine_folds_from_different_partitions(self):
        X = pd.DataFrame({"x": np.arange(20)})
        y = np.arange(20) % 2
        bad = [(np.arange(2, 16), np.array([0, 1])),
               (np.arange(0, 8), np.array([8, 10]))]
        good = [(np.arange(8, 16), np.arange(8)), (np.arange(8), np.arange(8, 16))]
        first, second = MagicMock(), MagicMock()
        first.split.return_value = iter(bad)
        second.split.return_value = iter(good)
        with patch("sklearn.model_selection.StratifiedGroupKFold", side_effect=[first, second]) as splitter:
            folds, meta = secondary_splits(X, y, "classification", np.arange(16), np.arange(16, 20), {}, 1,
                                           max_folds=2, cv=True)
        self.assertEqual(splitter.call_count, 2)
        self.assertEqual(meta["stratification_attempt"], 1)
        self.assertEqual(set(folds[0]["valid_idx"]), set(range(8)))
        self.assertTrue(meta["full_cv_coverage"])

    def test_count_alone_cannot_pass_as_full_partition(self):
        X = pd.DataFrame({"x": np.arange(20)})
        y = np.arange(20) % 2
        # Both pairs are individually valid, but validation sets overlap and
        # leave rows untested. Complete count is insufficient evidence of CV.
        partitions = [(np.arange(8, 16), np.arange(8)),
                      (np.r_[np.arange(4), np.arange(12, 16)], np.arange(4, 12))]
        splitter = MagicMock()
        splitter.split.return_value = iter(partitions)
        with patch("sklearn.model_selection.StratifiedGroupKFold", return_value=splitter):
            folds, meta = secondary_splits(X, y, "classification", np.arange(16), np.arange(16, 20), {}, 1,
                                           max_folds=2, cv=True)
        self.assertEqual(folds, [])
        self.assertEqual(meta["reason"], "incomplete_or_overlapping_cv_partition")
        self.assertFalse(meta["full_cv_coverage"])

    def test_temporal_cv_preserves_causality_and_reports_warmup(self):
        X = pd.DataFrame({"period": np.repeat(np.arange(7), 4), "x": np.arange(28)})
        folds, meta = secondary_splits(X, None, "regression", np.arange(24), np.arange(24, 28),
            {"kind": "temporal_last_period", "details": {"column": "period"}}, 4, max_folds=4, cv=True)
        self.assertEqual(len(folds), 4)
        self.assertTrue(meta["requested_folds_complete"])
        self.assertFalse(meta["full_cv_coverage"])
        self.assertEqual(meta["validation_scheme"], "temporal_expanding")
        self.assertGreater(meta["warmup_or_unvalidated_rows"], 0)
        for a, b in zip(folds, folds[1:]):
            self.assertTrue(set(a["train_idx"]) < set(b["train_idx"]))
        for fold in folds:
            self.assertLess(X.period.iloc[fold["train_idx"]].max(), X.period.iloc[fold["valid_idx"]].min())

    def test_temporal_insufficient_periods_remain_partial_not_full_cv(self):
        X = pd.DataFrame({"period": np.repeat(np.arange(4), 4), "x": np.arange(16)})
        folds, meta = secondary_splits(X, None, "regression", np.arange(12), np.arange(12, 16),
            {"kind": "temporal_last_period", "details": {"column": "period"}}, 4, max_folds=4, cv=True)
        self.assertEqual(len(folds), 2)
        self.assertEqual(meta["status"], "partial")
        self.assertFalse(meta["requested_folds_complete"])
        self.assertFalse(meta["full_cv_coverage"])

    def test_default_legacy_split_hashes_are_unchanged(self):
        # Captured before this patch; no hidden labels or models involved.
        X = pd.DataFrame({"a": np.arange(80), "b": np.arange(80) % 3})
        y = np.arange(80) % 2
        expected = {
            "classification": ["f9d57e7b8170615d4425f4b64ada27b343e1dfddf7f5c4c2de9348c6308fc01d",
                               "208dd0a54a79e625892fd868ca288ac7a29b1f3fdc497e72233bfb0f4c24660c"],
            "regression": ["a595375513a7665a61a316b43f2264e42d090dee9792e98bdcbd246b8c6a33df",
                           "ac7922eb5cb8203abb98c3356e065759ed028b95c17598eb323cc73106ac3bc5"],
        }
        for task in expected:
            folds, meta = secondary_splits(X, y, task, np.arange(64), np.arange(64, 80), {}, 13)
            self.assertEqual([f["split_hash"] for f in folds], expected[task])
            self.assertFalse(meta["cv_requested"])
            self.assertFalse(meta["full_cv_coverage"])

    def test_splitter_cv_flag_is_strict_and_bound_is_four(self):
        X, y, groups, train, valid = self.sample()
        for cv, folds in (("true", 2), (1, 2), (True, 1), (True, 5)):
            with self.subTest(cv=cv, folds=folds), self.assertRaises(ValueError):
                secondary_splits(X, y, "classification", train, valid, {}, 13, max_folds=folds, cv=cv)


class CVSummaryTests(unittest.TestCase):
    def rows(self, values, metric="rmse"):
        return [{"fold_id": f"f{i}", "split_hash": f"h{i}", "metric": metric,
                 "status": "ok", "score": value} for i, value in enumerate(values)]

    def test_paired_gain_dispersion_and_full_coverage_are_descriptive(self):
        plan = {"requested_folds": 4, "folds_created": 4, "requested_folds_complete": True,
                "validation_scheme": "component_kfold", "full_cv_coverage": True}
        result = summarize_paired_folds(self.rows([3., 3., 3., 3.]), self.rows([4., 5., 6., 7.]),
                                        validation_plan=plan)
        self.assertEqual(result["mean_utility_gain"], 2.5)
        self.assertAlmostEqual(result["std_utility_gain"], np.std([1, 2, 3, 4]))
        self.assertEqual(result["std_ddof"], 0)
        self.assertTrue(result["complete_requested_folds"])
        self.assertTrue(result["full_cv_coverage"])
        self.assertFalse(result["statistical_significance_established"])

    def test_uncreated_folds_are_missing_even_when_existing_pairs_all_improve(self):
        result = summarize_paired_folds(self.rows([1., 2.]), self.rows([2., 3.]), validation_plan={
            "requested_folds": 4, "folds_created": 2, "requested_folds_complete": False,
            "validation_scheme": "temporal_expanding"})
        self.assertEqual(result["paired_folds"], 2)
        self.assertEqual(result["missing_or_failed_folds"], 2)
        self.assertEqual(result["unobserved_requested_folds"], 2)
        self.assertFalse(result["complete_requested_folds"])
        self.assertEqual(result["stability"], "insufficient_evidence")

    def test_execution_failures_and_unattempted_pairs_are_not_double_counted(self):
        candidate, parent = self.rows([1., 2., 3.]), self.rows([2., 3., 4.])
        candidate[1].update(status="timeout", score=None)
        result = summarize_paired_folds(candidate, parent, validation_plan={"requested_folds": 4, "folds_created": 4})
        self.assertEqual(result["paired_folds"], 2)
        self.assertEqual(result["missing_or_failed_folds"], 2)
        self.assertEqual(result["unobserved_requested_folds"], 1)
        self.assertEqual(result["stability"], "insufficient_evidence")

    def test_malformed_plan_does_not_silently_relabel_completion(self):
        for value in (True, 1, -1, 2.0, "2", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize_paired_folds(self.rows([1., 2.]), self.rows([2., 3.]),
                                        validation_plan={"requested_folds": value})
        result = summarize_paired_folds(self.rows([]), self.rows([]), validation_plan={"requested_folds": 4})
        self.assertEqual(result["missing_or_failed_folds"], 4)
        self.assertIsNone(result["std_utility_gain"])
        self.assertFalse(result["complete_requested_folds"])

    def test_inconsistent_created_count_or_flags_are_rejected(self):
        for field, value in (("folds_created", True), ("folds_created", 1), ("folds_created", 3),
                             ("requested_folds_complete", "true"), ("full_cv_coverage", 1)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                summarize_paired_folds(self.rows([1., 2.]), self.rows([2., 3.]),
                                        validation_plan={"requested_folds": 2, field: value})

    def test_std_stays_finite_for_large_finite_evidence(self):
        rows = lambda values: [{"fold_id": str(i), "split_hash": str(i), "utility": value}
                               for i, value in enumerate(values)]
        result = summarize_paired_folds(rows([-1.7e308, 1.7e308]), rows([0., 0.]))
        self.assertTrue(np.isfinite(result["std_utility_gain"]))
        self.assertEqual(result["mean_utility_gain"], 0.)


if __name__ == "__main__":
    unittest.main()
