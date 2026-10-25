"""Sentence punctuation must not change an explicitly declared positive class."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_data import _output_contract, load_task


class PositiveClassPunctuationTests(unittest.TestCase):
    def contract(self, classes, prose, metadata=None):
        sample = pd.DataFrame({"id": ["row"], "target": [0.]})
        return _output_contract("classification", "roc_auc", classes, sample,
                                ["id"], "target", "Predict probabilities. " + prose,
                                metadata or {})

    def test_integer_and_decimal_prose_labels_accept_sentence_period(self):
        for classes, prose, expected in [([0, 1], "Positive class: 1.", 1),
                                         ([0., 1.5], "Positive label is 1.5. Use probabilities.", 1.5),
                                         ([0, 1], "Положительный класс: 1.", 1)]:
            with self.subTest(prose=prose):
                self.assertEqual(self.contract(classes, prose),
                                 ("binary_probability", expected, "task_prose"))

    def test_exact_dotted_label_has_priority_over_punctuation_fallback(self):
        for classes, prose, expected in [(["class", "class."], "Positive class: class.", "class."),
                                         (["1", "1."], "Positive label: 1.", "1."),
                                         (["other", "v1.5"], "Positive class: v1.5.", "v1.5")]:
            with self.subTest(prose=prose):
                self.assertEqual(self.contract(classes, prose)[1:], (expected, "task_prose"))

    def test_dictionary_declarations_remain_strict_and_override_prose(self):
        for field in ("positive_class", "positive_label"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "Declared positive class '1\\.' is absent"):
                    self.contract([0, 1], "Positive class: 1.", {"target": {field: "1."}})
                result = self.contract(["class", "class."], "Positive class: class",
                                       {"target": {field: "class."}})
                self.assertEqual(result[1:], ("class.", "dictionary"))

    def test_unknown_label_still_fails_instead_of_guessing(self):
        for prose in ("Positive class: unknown.", "Positive class: 2.", "Positive class: 1.."):
            with self.subTest(prose=prose):
                with self.assertRaisesRegex(ValueError, "absent from the training class vocabulary"):
                    self.contract([0, 1], prose)

    def test_loader_preserves_probability_class_order_after_sentence_period(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pd.DataFrame({"id": [1, 2, 3, 4], "x": [2., 3., 4., 5.],
                          "target": [0, 1, 0, 1]}).to_csv(root / "train.csv", index=False)
            pd.DataFrame({"id": [5, 6], "x": [6., 7.]}).to_csv(root / "test.csv", index=False)
            pd.DataFrame({"id": [5, 6], "target": [0., 0.]}).to_csv(root / "sample_submission.csv", index=False)
            pd.DataFrame({"feature": ["id", "x", "target"],
                          "role": ["id", "feature", "target"],
                          "dtype": ["numeric", "numeric", "numeric"]}).to_csv(root / "data_dictionary.csv", index=False)
            task_path = root / "task.md"
            task_path.write_text("Metric: ROC AUC. Predict probabilities. Positive class: 0.\n",
                                 encoding="utf-8")
            task = load_task(task_path)
            self.assertEqual(task.output_kind, "binary_probability")
            self.assertEqual(task.positive_class, 0)
            self.assertEqual(task.classes, [1, 0])
            np.testing.assert_array_equal(task.y, [1, 0, 1, 0])
            self.assertEqual(task.X.columns.tolist(), ["x"])


if __name__ == "__main__":
    unittest.main()
