"""Small, synthetic regression checks; no model fitting or public data access.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -p 'test_data_metrics.py' -v
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frankenml.data import load_task, make_split
from frankenml.metrics import write_submission


class DataMetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="frankenml_data_tests_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.task_number = 0
        overrides = patch.dict(os.environ, {"FRANKEN_METRIC": "", "FRANKEN_TARGET": ""})
        overrides.start()
        self.addCleanup(overrides.stop)

    def task_files(self, train, test, description, *, classification=False,
                   sample=None, metadata=None):
        """Write the real input contract, including stale participant paths."""
        directory = self.root / f"task_{self.task_number}"
        self.task_number += 1
        directory.mkdir()
        train.to_csv(directory / "train.csv", index=False)
        test.to_csv(directory / "test.csv", index=False)
        dictionary = []
        for name in train:
            row = {"feature": name, "role": "feature", "dtype": "float", "description": ""}
            if name == "record_id":
                row.update(role="id", dtype="string")
            elif name == "outcome":
                row.update(role="target", dtype="category" if classification else "float")
            elif not pd.api.types.is_numeric_dtype(train[name]):
                row["dtype"] = "category"
            row.update((metadata or {}).get(name, {}))
            dictionary.append(row)
        pd.DataFrame(dictionary).to_csv(directory / "data_dictionary.csv", index=False)
        if sample is None:
            sample = pd.DataFrame({"record_id": test["record_id"], "outcome": 0})
        sample.to_csv(directory / "sample_submission.csv", index=False)
        names = ("train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv")
        paths = "\n\nInputs: " + ", ".join(f"`old/participants/{name}`" for name in names)
        path = directory / "task.md"
        path.write_text(description + paths, encoding="utf-8")
        return path

    def simple_task(self, description="Primary metric: RMSE.", *, classification=False,
                    sample=None):
        labels = ["green", "blue", "red", "green", "red", "blue"]
        train = pd.DataFrame({"record_id": [f"T{i:03}" for i in range(6)],
                              "measurement": np.arange(6),
                              "outcome": labels if classification else np.arange(6) + .5})
        test = pd.DataFrame({"record_id": ["009", "NA", "001"],
                             "measurement": [8, 9, 10]})
        return load_task(self.task_files(train, test, description,
                                        classification=classification, sample=sample))

    def period_task(self, sizes=(12, 12, 12, 12, 12), *, column="batch_code", metadata=None):
        periods = np.repeat(np.arange(1, len(sizes) + 1), sizes)
        values = np.concatenate([np.arange(size) for size in sizes])
        train = pd.DataFrame({"record_id": [f"T{i:04}" for i in range(len(periods))],
                              column: periods, "measurement": values,
                              "outcome": periods * 2. + values / 10})
        test = pd.DataFrame({"record_id": ["0007", "0003"],
                             column: [len(sizes) + 1] * 2, "measurement": [0, 1]})
        metadata = metadata or {column: {"description": "Observation year of the measurement"}}
        return load_task(self.task_files(train, test, "Primary metric: RMSE.", metadata=metadata))

    def test_primary_metric_precedence_and_unknown_primary_rejection(self):
        for description, expected, classification in (
            ("Primary metric: balanced_accuracy. Secondary metric: accuracy.", "balanced_accuracy", True),
            ("Основная метрика: Macro F1. Дополнительно: Accuracy и Weighted F1.", "macro_f1", True),
            ("Основная метрика — **RMSE**. Дополнительная метрика: MAE.", "rmse", False),
        ):
            with self.subTest(description=description):
                self.assertEqual(self.simple_task(description, classification=classification).metric, expected)
        for description in (
            "Primary metric: MAPE. Auxiliary metric: RMSE.",
            "Основная метрика: MAPE. Дополнительная: RMSE.",
            "Primary metric: MSE.\nSecondary metric: RMSE.",
            "The evaluation uses MAPE.",
        ):
            with self.subTest(description=description), self.assertRaises(ValueError):
                self.simple_task(description)

    def test_lexical_ids_original_labels_and_test_order(self):
        sample = pd.DataFrame({"outcome": [0, 0, 0], "record_id": ["001", "009", "NA"]})
        task = self.simple_task("Primary metric: Macro F1.", classification=True, sample=sample)
        self.assertEqual(task.classes, ["blue", "green", "red"])
        self.assertEqual(task.output_kind, "labels")
        self.assertNotIn("record_id", task.X)
        self.assertNotIn("outcome", task.X)
        probabilities = np.array([[.1, .1, .8], [.8, .1, .1], [.1, .8, .1]])
        path = write_submission(task, probabilities)
        result = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.assertEqual(list(result.columns), ["outcome", "record_id"])
        self.assertEqual(result["record_id"].tolist(), ["009", "NA", "001"])
        self.assertEqual(result["outcome"].tolist(), ["red", "blue", "green"])
        json.dumps(task.profile, allow_nan=False)
        for row in task.profile["feature_sample_records"]:
            self.assertNotIn("outcome", row)
            self.assertNotIn("record_id", row)

    def test_probability_columns_follow_sample_schema_and_original_classes(self):
        sample = pd.DataFrame({"red": [0.] * 3, "record_id": ["001", "NA", "009"],
                               "blue": [0.] * 3, "green": [0.] * 3})
        task = self.simple_task("Primary metric: log loss. Submit class probabilities.",
                                classification=True, sample=sample)
        self.assertEqual(task.output_kind, "class_probabilities")
        probabilities = np.array([[.1, .2, .7], [.6, .3, .1], [.2, .5, .3]])
        result = pd.read_csv(write_submission(task, probabilities), keep_default_na=False,
                             dtype={"record_id": str})
        self.assertEqual(list(result.columns), list(sample.columns))
        self.assertEqual(result["record_id"].tolist(), ["009", "NA", "001"])
        for index, label in enumerate(task.classes):
            np.testing.assert_allclose(result[label], probabilities[:, index])

    def test_failed_submission_preserves_previous_file(self):
        task = self.simple_task()
        path = write_submission(task, [11.25, 12.75, 9.])
        original = path.read_bytes()
        for invalid in ([1., np.nan, 3.], [1., 2.], np.ones((3, 2))):
            with self.subTest(prediction=np.asarray(invalid).shape), self.assertRaises(ValueError):
                write_submission(task, invalid)
            self.assertEqual(path.read_bytes(), original)
        bad_sample = task.sample_submission.copy()
        bad_sample.loc[0, "record_id"] = "wrong-test-row"
        with self.assertRaises(ValueError):
            write_submission(replace(task, sample_submission=bad_sample), [1., 2., 3.])
        self.assertEqual(path.read_bytes(), original)
        # Fail after the complete temporary CSV has been written and flushed.
        with patch("frankenml.metrics.os.replace", side_effect=OSError("simulated replacement failure")):
            with self.assertRaises(OSError):
                write_submission(task, [1., 2., 3.])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.glob(".submission_*.csv")), [])

    def test_grouped_duplicates_keep_rare_classes_and_are_reproducible(self):
        group_labels = ["common"] * 90 + ["minority"] * 20 + ["rare"] * 5
        group = np.repeat(np.arange(len(group_labels)), 2)
        train = pd.DataFrame({"record_id": [f"T{i:04}" for i in range(len(group))],
                              "measurement": group * 1.25,
                              "outcome": np.repeat(group_labels, 2)})
        test = pd.DataFrame({"record_id": ["002", "001"], "measurement": [900., 901.]})
        task = load_task(self.task_files(train, test, "Primary metric: Macro F1.", classification=True))
        tr, va, info = make_split(task, seed=2026)
        self.assertEqual(info["kind"], "stratified_group")
        self.assertEqual(info["duplicate_overlap"], 0)
        self.assertFalse(set(group[tr]) & set(group[va]))
        np.testing.assert_array_equal(np.sort(np.r_[tr, va]), np.arange(len(train)))
        self.assertEqual(info["missing_train_classes"], [])
        self.assertEqual(info["missing_validation_classes"], [])
        rare = task.classes.index("rare")
        # Ten rare rows in five indivisible groups permit a useful holdout.
        rare_valid = info["class_distributions"]["validation"][rare]
        self.assertGreaterEqual(rare_valid, 2)
        self.assertLessEqual(rare_valid, 4)
        tr_again, va_again, repeated = make_split(task, seed=2026)
        np.testing.assert_array_equal(tr, tr_again)
        np.testing.assert_array_equal(va, va_again)
        self.assertEqual(info["split_hash"], repeated["split_hash"])
        json.dumps(info, allow_nan=False)

    def test_dictionary_time_semantics_and_nested_forward_validation(self):
        task = self.period_task()
        tr, va, info = make_split(task, seed=2026)
        self.assertEqual(info["kind"], "temporal_last_period")
        self.assertEqual(info["details"]["column"], "batch_code")
        self.assertEqual(set(task.X.iloc[tr]["batch_code"]), {1, 2, 3, 4})
        self.assertEqual(set(task.X.iloc[va]["batch_code"]), {5})
        development = replace(task, X=task.X.iloc[tr].reset_index(drop=True), y=task.y[tr],
                              X_test=task.X.iloc[va].reset_index(drop=True))
        inner_tr, inner_va, inner = make_split(development, seed=2026)
        self.assertEqual(set(development.X.iloc[inner_tr]["batch_code"]), {1, 2, 3})
        self.assertEqual(set(development.X.iloc[inner_va]["batch_code"]), {4})
        self.assertEqual(info["duplicate_overlap"], 0)
        self.assertEqual(inner["duplicate_overlap"], 0)

    def test_shifted_static_or_non_temporal_codes_do_not_trigger_time_split(self):
        for column, description in (("region_code", "Geographic region code"),
                                    ("year_built", "Year the building was constructed")):
            with self.subTest(column=column):
                task = self.period_task(column=column, metadata={column: {"description": description}})
                tr, va, info = make_split(task, seed=2026)
                self.assertFalse(info["kind"].startswith("temporal"))
                self.assertEqual(len(tr) + len(va), len(task.X))
                self.assertEqual(info["duplicate_overlap"], 0)

    def test_continuous_datetime_forecast_uses_latest_twenty_percent(self):
        dates = pd.date_range("2021-01-01", periods=105, freq="D").strftime("%Y-%m-%d")
        train = pd.DataFrame({"record_id": [f"T{i:03}" for i in range(100)],
                              "recorded_at": dates[:100], "outcome": np.arange(100, dtype=float)})
        test = pd.DataFrame({"record_id": [f"Q{i:03}" for i in range(5)], "recorded_at": dates[100:]})
        task = load_task(self.task_files(train, test, "Primary metric: RMSE. Forecast future observations.",
                                        metadata={"recorded_at": {"role": "timestamp", "dtype": "date"}}))
        tr, va, info = make_split(task, seed=2026)
        self.assertEqual(info["kind"], "temporal_holdout")
        self.assertEqual((len(tr), len(va)), (80, 20))
        self.assertLess(task.X.iloc[tr]["recorded_at"].max(), task.X.iloc[va]["recorded_at"].min())
        self.assertEqual(info["duplicate_overlap"], 0)

    def test_large_last_period_is_capped_without_training_on_future_rows(self):
        task = self.period_task(sizes=(10, 10, 10, 10, 60))
        tr, va, info = make_split(task, seed=2026)
        self.assertEqual((len(tr), len(va), info["excluded_rows"]), (40, 20, 40))
        self.assertEqual(set(task.X.iloc[tr]["batch_code"]), {1, 2, 3, 4})
        self.assertEqual(set(task.X.iloc[va]["batch_code"]), {5})
        self.assertTrue(info["details"]["validation_capped_within_future_period"])
        self.assertEqual(info["duplicate_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
