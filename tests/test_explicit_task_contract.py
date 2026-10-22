"""Parser and synthetic loader checks; no estimator, API or real arrays.

Copy into tests/ only when the accompanying deferred source patch is applied.
The verification harness runs this file in an isolated archive extraction.
"""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_data import _task_kind, load_task


class ExplicitTaskContractTests(unittest.TestCase):
    def test_explicit_supervised_route_ignores_incidental_other_tasks(self):
        cases = [
            ("classification", "roc_auc", "Do not perform anomaly detection."),
            ("classification", "roc_auc", "Background: outlier detection was used for earlier data cleaning."),
            ("regression", "rmse", "Do not perform anomaly detection."),
            ("classification", "macro_f1", "Это не задача кластеризации; нужны известные метки."),
        ]
        for kind, metric, prose in cases:
            with self.subTest(kind=kind, prose=prose):
                self.assertEqual(_task_kind(f"Task type: {kind}.\n\n{prose}", metric), kind)

    def test_supported_aliases_and_markdown_declarations(self):
        cases = [
            ("- **Task type:** `binary classification`.", "roc_auc", "classification"),
            ("## Task_type: supervised multi-class classification", "macro_f1", "classification"),
            ("Тип задачи: регрессия.", "mae", "regression"),
            ("Тип задачи: многоклассовая классификация.", "accuracy", "classification"),
            ("Task type: unsupervised clustering.", "silhouette", "clustering"),
            ("Task type: anomaly_detection.", "pr_auc", "anomaly_detection"),
            ("Task type: unsupervised outlier detection.", "roc_auc", "anomaly_detection"),
            ("Task type: learning to rank.", "ndcg_at_10", "ranking"),
            ("Тип задачи: ранжирование.", "ndcg_at_5", "ranking"),
        ]
        for text, metric, kind in cases:
            with self.subTest(text=text):
                self.assertEqual(_task_kind(text, metric), kind)

    def test_conflicting_explicit_declarations_fail(self):
        for separator in ("\n", ". ", "; "):
            with self.subTest(separator=separator):
                with self.assertRaisesRegex(ValueError, "Conflicting explicit"):
                    _task_kind("Task type: classification" + separator + "Task type: anomaly detection", "roc_auc")

    def test_matched_italic_wrappers_keep_label_and_value_contract(self):
        for declaration in ("*Task type:* classification", "*Task type*: classification",
                            "_Task type:_ classification", "_Task type_: classification",
                            "Task type: *classification*", "Task type: _classification_",
                            "_Task_type:_ classification", "*Task type: classification*"):
            with self.subTest(declaration=declaration):
                self.assertEqual(_task_kind(declaration + "\nDo not perform anomaly detection.", "roc_auc"), "classification")
        self.assertEqual(_task_kind("_Task_type:_ _anomaly_detection_", "roc_auc"), "anomaly_detection")

    def test_parenthetical_abbreviations_do_not_end_declaration(self):
        for annotation in ("e.g. two classes", "2 classes; known target", "e.g. 10 classes; supervised"):
            with self.subTest(annotation=annotation):
                text = "Task type: classification (" + annotation + "). Predict class labels.\nDo not perform anomaly detection."
                self.assertEqual(_task_kind(text, "macro_f1"), "classification")
        with self.assertRaisesRegex(ValueError, "Conflicting explicit task type annotation"):
            _task_kind("Task type: classification (e.g. anomaly detection)", "roc_auc")

    def test_separate_metadata_annotations_keep_exact_alias(self):
        for text, metric, expected in [
            ("Task type: multi-class classification (10 classes)", "macro_f1", "classification"),
            ("Task type: classification # supervised target label", "roc_auc", "classification"),
            ("Task type: binary classification (2 classes) # supervised target label", "roc_auc", "classification"),
            ("Task type: clustering (10 groups) # unsupervised inputs", "adjusted_rand", "clustering"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(_task_kind(text, metric), expected)

    def test_conflicting_annotation_rejects_instead_of_guessing(self):
        for text in ("Task type: classification (anomaly detection)",
                     "Task type: classification # unsupervised",
                     "Task type: clustering # supervised",
                     "Task type: classification # regression target",
                     "Task type: classification (not anomaly detection)"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Conflicting explicit task type annotation"):
                    _task_kind(text, "roc_auc")
        for text in ("Task type: classification extra description", "Task type: classificaton (10 classes)"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Unsupported explicit task type"):
                    _task_kind(text, "roc_auc")

    def test_consistent_explicit_declarations_are_allowed(self):
        self.assertEqual(_task_kind("Task type: classification.\nТип задачи: бинарная классификация.", "roc_auc"), "classification")

    def test_unknown_or_contradictory_explicit_type_fails(self):
        for value in ("classificaton", "", "classification or regression", "unsupervised classification", "supervised clustering"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Unsupported explicit task type"):
                    _task_kind("Task type: " + value, "roc_auc")

    def test_explicit_type_metric_mismatch_fails_instead_of_switching(self):
        for kind, metric in [("classification", "ndcg_at_10"), ("classification", "adjusted_rand"),
                             ("regression", "roc_auc"), ("ranking", "macro_f1"),
                             ("clustering", "rmse"), ("anomaly detection", "rmse")]:
            with self.subTest(kind=kind, metric=metric):
                with self.assertRaisesRegex(ValueError, "conflicts with primary metric"):
                    _task_kind("Task type: " + kind, metric)

    def test_legacy_affirmative_descriptions_keep_supported_routes(self):
        for text, metric, expected in [
            ("Predict known classes.", "macro_f1", "classification"),
            ("Predict continuous consumption.", "rmse", "regression"),
            ("Unsupervised anomaly detection. Labels unavailable.", "roc_auc", "anomaly_detection"),
            ("Outlier detection. Higher scores mean more anomalous.", "pr_auc", "anomaly_detection"),
            ("Assign each observation a cluster.", "adjusted_rand", "clustering"),
            ("Order documents within queries.", "ndcg_at_10", "ranking"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(_task_kind(text, metric), expected)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        environment = {k: v for k, v in os.environ.items() if not k.startswith("FRANKEN_")}
        self.environment = patch.dict(os.environ, environment, clear=True)
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.tmp.cleanup()

    def load(self, description, *, target=True, regression=False, outputs=None, query=False):
        train = pd.DataFrame({"id": [f"r{i:03d}" for i in range(40)],
                              "amount": np.arange(40, dtype=float) / 10,
                              "comment": [f"Ordinary synthetic description about product number {i}" for i in range(40)]})
        test = pd.DataFrame({"id": ["test_a", "test_b"], "amount": [1.2, 3.4],
                             "comment": ["A synthetic new product description", "Another synthetic new product description"]})
        dictionary = [("id", "id", "string"), ("amount", "feature", "numeric"), ("comment", "feature", "text")]
        if target:
            train["label"] = np.arange(40) / 3 if regression else np.arange(40) % 2
            dictionary.append(("label", "target", "numeric" if regression else "category"))
        if query:
            train["query"] = [f"q{i % 10:02d}" for i in range(40)]
            test["query"] = ["new_a", "new_b"]
            dictionary.append(("query", "group", "category"))
        train.to_csv(self.root / "train.csv", index=False)
        test.to_csv(self.root / "test.csv", index=False)
        sample = test[["id"]].copy()
        for output in outputs or ["label"]:
            sample[output] = 0.
        sample.to_csv(self.root / "sample_submission.csv", index=False)
        pd.DataFrame(dictionary, columns=["column", "role", "dtype"]).to_csv(self.root / "data_dictionary.csv", index=False)
        path = self.root / "task.md"
        path.write_text(description + "\n\nFiles: train.csv, test.csv, data_dictionary.csv, sample_submission.csv.\nWrite submission.csv.\n")
        return load_task(path)

    def test_supervised_auc_retains_target_labels_and_probability_contract(self):
        for prose in ("Do not perform anomaly detection.", "Background: outlier detection was an earlier cleaning step."):
            with self.subTest(prose=prose):
                task = self.load("Task type: classification.\nPrimary metric: ROC AUC.\nPredict probabilities. Positive class: 1\n" + prose)
                self.assertEqual((task.task_type, task.target, task.output_kind), ("classification", "label", "binary_probability"))
                self.assertEqual(list(map(str, task.classes)), ["0", "1"])
                np.testing.assert_array_equal(task.y, np.arange(40) % 2)
                self.assertNotIn("label", task.X)
                self.assertEqual(task.profile["text_columns"], ["comment"])

    def test_regression_retains_original_numeric_target(self):
        task = self.load("Task type: regression.\nPrimary metric: RMSE.\nDo not perform anomaly detection.", regression=True)
        self.assertEqual((task.task_type, task.target, task.output_kind), ("regression", "label", "regression"))
        np.testing.assert_allclose(task.y, np.arange(40) / 3)

    def test_explicit_supervised_route_without_target_fails(self):
        with self.assertRaisesRegex(ValueError, "Cannot infer a unique target"):
            self.load("Task type: classification.\nPrimary metric: ROC AUC.\nPredict probabilities.\nDo not perform anomaly detection.", target=False)

    def test_unsupervised_reference_targets_stay_excluded(self):
        for declaration, metric, expected, output in [
            ("Task type: unsupervised anomaly detection.", "ROC AUC", "anomaly_detection", "anomaly_scores"),
            ("Task type: unsupervised clustering.", "Silhouette", "clustering", "cluster_labels"),
        ]:
            with self.subTest(declaration=declaration):
                task = self.load(declaration + "\nPrimary metric: " + metric + ".", outputs=["score"])
                self.assertEqual((task.task_type, task.output_kind), (expected, output))
                self.assertIsNone(task.target)
                self.assertIsNone(task.y)
                self.assertNotIn("label", task.X)
                self.assertEqual(task.profile["target_summary"]["labels_available"], False)

    def test_genuine_label_free_auc_anomaly_remains_valid(self):
        for declaration in ("Task type: unsupervised anomaly detection.", "Unsupervised anomaly detection. Labels unavailable."):
            with self.subTest(declaration=declaration):
                task = self.load(declaration + "\nPrimary metric: ROC AUC. Higher score means more anomalous.", target=False, outputs=["score"])
                self.assertEqual((task.task_type, task.output_kind), ("anomaly_detection", "anomaly_scores"))
                self.assertIsNone(task.y)

    def test_ranking_keeps_labels_query_and_score_contract(self):
        task = self.load("Task type: learning to rank. Primary metric: NDCG@10. Keep complete queries together.", outputs=["score"], query=True)
        self.assertEqual((task.task_type, task.target, task.output_kind), ("ranking", "label", "ranking_scores"))
        np.testing.assert_array_equal(task.y, np.arange(40) % 2)
        self.assertIsNotNone(task.groups)
        self.assertNotIn("query", task.X)

    def test_class_probability_columns_remain_valid(self):
        task = self.load("Task type: classification.\nPrimary metric: Log loss. Predict class probabilities.\nDo not perform anomaly detection.", outputs=["0", "1"])
        self.assertEqual(task.output_kind, "class_probabilities")
        self.assertEqual(list(map(str, task.classes)), ["0", "1"])

    def test_ambiguous_probability_output_still_fails(self):
        with self.assertRaisesRegex(ValueError, "ambiguous output contract"):
            self.load("Task type: classification.\nPrimary metric: ROC AUC.\nDo not perform anomaly detection.")


if __name__ == "__main__":
    unittest.main()
