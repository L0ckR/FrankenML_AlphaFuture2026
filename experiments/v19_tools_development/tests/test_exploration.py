import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / "staged_source/frankenml_exploration.py"
if not MODULE.exists():
    MODULE = Path(__file__).resolve().parents[1] / "src/frankenml_exploration.py"
SPEC = importlib.util.spec_from_file_location("exploration_staged", MODULE)
exploration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exploration)


class DistributionInspectionTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"x": np.arange(100, dtype=float),
                                   "y": np.arange(100, dtype=float) * -2})

    def inspect(self, train=None, valid=None, test=None, columns=None, **kwargs):
        train = self.train if train is None else train
        return exploration.inspect_distributions(train, train if valid is None else valid,
            train if test is None else test, columns or ["x"], **kwargs)

    def test_identical_splits_have_zero_shift_and_aligned_bins(self):
        feature = self.inspect()["features"][0]
        self.assertEqual(feature["shift"]["test"]["ks_statistic"], 0.)
        self.assertEqual(feature["shift"]["test"]["histogram_total_variation"], 0.)
        self.assertEqual(sum(feature["splits"]["train"]["bin_counts"]), 100)
        self.assertEqual(feature["splits"]["train"], feature["splits"]["test"])

    def test_inference_shift_never_changes_training_reference(self):
        original = self.inspect()
        future = self.train + 10000
        shifted = self.inspect(valid=future, test=future)
        a, b = (row["features"][0] for row in (original, shifted))
        self.assertEqual(a["bin_edges"], b["bin_edges"])
        self.assertEqual(a["splits"]["train"], b["splits"]["train"])
        self.assertEqual(b["shift"]["test"]["ks_statistic"], 1.)
        self.assertEqual(b["shift"]["test"]["outside_sampled_train_range_fraction"], 1.)

    def test_sampling_is_reproducible_and_explicit(self):
        first = self.inspect(max_rows=32, seed=91)
        self.assertEqual(first, self.inspect(max_rows=32, seed=91))
        self.assertNotEqual(first["features"], self.inspect(max_rows=32, seed=92)["features"])
        self.assertEqual(first["rows"]["train"], {"total": 100, "sampled": 32})

    def test_missing_and_infinity_are_separate_from_histogram(self):
        frame = pd.DataFrame({"x": [0., 1., np.nan, np.inf, -np.inf]})
        report = self.inspect(train=frame)
        numeric = report["features"][0]["splits"]["train"]
        self.assertEqual((numeric["missing"], numeric["nonfinite_nonmissing"], numeric["finite"]), (1, 2, 2))
        self.assertEqual(sum(numeric["bin_counts"]), 2)
        json.dumps(report, allow_nan=False)

    def test_empty_and_all_missing_reference_are_unavailable(self):
        for frame in (pd.DataFrame({"x": pd.Series([], dtype=float)}), pd.DataFrame({"x": [np.nan] * 10})):
            report = self.inspect(train=frame, test=self.train)
            feature = report["features"][0]
            self.assertFalse(feature["shift"]["test"]["available"])
            self.assertIsNone(feature["splits"]["train"]["quantiles"])
            json.dumps(report, allow_nan=False)

    def test_constant_and_singleton_reference_remain_descriptive(self):
        for count in (1, 10):
            report = self.inspect(train=pd.DataFrame({"x": [2.] * count}), test=pd.DataFrame({"x": [3.] * count}))
            self.assertEqual(report["features"][0]["shift"]["test"]["ks_statistic"], 1.)
            json.dumps(report, allow_nan=False)

    def test_category_missing_is_distinct_and_novelty_names_sample(self):
        train = pd.DataFrame({"x": [None, "<missing>", "new", "new"]})
        test = pd.DataFrame({"x": [None, "<missing>", "new", "unseen"]})
        feature = self.inspect(train=train, test=test)["features"][0]
        self.assertEqual(feature["shift"]["test"]["unseen_in_sampled_train_fraction"], .25)
        self.assertIn({"missing": True}, feature["reference_levels"])
        self.assertIn({"value": "<missing>", "truncated": False}, feature["reference_levels"])
        self.assertEqual(sum(feature["splits"]["test"]["level_counts_then_other"]), 4)

    def test_text_is_summarized_without_returning_row_content(self):
        raw = "private complete example never to send"
        frame = pd.DataFrame({"x": [raw, "  ", None, "a " * 3000]})
        report = self.inspect(train=frame, text_columns=["x"])
        feature = report["features"][0]
        self.assertEqual(feature["kind"], "text")
        self.assertFalse(feature["raw_text_returned"])
        self.assertNotIn(raw, json.dumps(report))
        self.assertEqual(feature["token_work_truncated_rows"]["train"], 1)
        self.assertEqual(feature["empty_or_whitespace_fraction"]["train"], .5)
        self.assertEqual(feature["characters"]["splits"]["train"]["quantiles"][-1], 6000)

    def test_bool_is_categorical_and_attrs_declare_text(self):
        frame = pd.DataFrame({"x": [True, False, True]})
        self.assertEqual(self.inspect(train=frame)["features"][0]["kind"], "categorical")
        frame = pd.DataFrame({"x": ["one", "two words", "three more words"]})
        frame.attrs["text_columns"] = ["x"]
        self.assertEqual(self.inspect(train=frame)["features"][0]["kind"], "text")

    def test_correlations_use_training_rows_and_no_targets(self):
        report = self.inspect(columns=["x", "y"], test=self.train.sample(frac=1, random_state=9))
        self.assertEqual(report["training_correlations"], [{"left": "x", "right": "y", "paired_rows": 100,
                                                          "spearman": -1., "labels_used": False}])
        self.assertFalse(report["quality_estimated"])

    def test_inputs_and_global_random_state_are_not_mutated(self):
        before = self.train.copy(deep=True)
        np.random.seed(17)
        expected = np.random.random(3)
        np.random.seed(17)
        self.inspect(max_rows=32)
        np.testing.assert_array_equal(np.random.random(3), expected)
        pd.testing.assert_frame_equal(before, self.train)

    def test_invalid_requests_reject_before_inspection(self):
        for columns in ([], ["x", "x"], ["missing"], ["x", "y", "z", "w"], "x"):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                exploration.inspect_distributions(self.train, self.train, self.train, columns)
        for rows in (True, 1, 10001, 50.5):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.inspect(max_rows=rows)
        with self.assertRaises(ValueError):
            self.inspect(seed=True)

    def test_extreme_finite_numbers_do_not_overflow_quantiles(self):
        frame = pd.DataFrame({"x": [-1e308, 0., 1e308]})
        report = self.inspect(train=frame)
        feature = report["features"][0]
        self.assertTrue(all(value is not None for value in feature["bin_edges"]))
        self.assertEqual(feature["splits"]["train"]["mean"], 0.)
        json.dumps(report, allow_nan=False)

    def test_ks_distance_agrees_with_reference_on_tied_samples(self):
        from scipy.stats import ks_2samp
        train = pd.DataFrame({"x": [0., 0., 0., 1., 2., 4., 9.]})
        test = pd.DataFrame({"x": [0., 2., 2., 3.]})
        observed = self.inspect(train=train, test=test)["features"][0]["shift"]["test"]["ks_statistic"]
        self.assertAlmostEqual(observed, ks_2samp(train.x, test.x).statistic, places=6)

    def test_compaction_is_bounded_explicit_and_does_not_mutate_evidence(self):
        names = [str(i) + "x" * 230 for i in range(3)]
        frame = pd.DataFrame({name: ["some words " * 30, "other " * 40] * 100 for name in names})
        full = self.inspect(train=frame, columns=names, text_columns=names)
        original = json.dumps(full, sort_keys=True)
        for maximum in (1000, 1800, 3200, 4200, 10000):
            packed = exploration.compact_inspection(full, maximum=maximum)
            self.assertLessEqual(len(json.dumps(packed, ensure_ascii=False, separators=(",", ":"))), maximum)
            if len(json.dumps(full, ensure_ascii=False, separators=(",", ":"))) > maximum:
                self.assertTrue(packed["details_truncated"])
                self.assertIn("full_report_sha256", packed)
            else:
                self.assertEqual(packed, full)
        self.assertEqual(original, json.dumps(full, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
