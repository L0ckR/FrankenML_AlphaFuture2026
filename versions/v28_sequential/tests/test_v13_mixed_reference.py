"""Independent mixed-text reference preprocessing on synthetic inner data."""
from __future__ import annotations

import pickle
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_v13_supervised_reference import (MixedTextFeatures, TEXT, apply_text_ratio,
                                          fit_recipe, predict)


class MixedReferenceTests(unittest.TestCase):
    def frames(self):
        train = pd.DataFrame({"comment": ["clear bright message", "dark dull message"] * 12,
                              "channel": ["web", "phone", "web", "phone"] * 6,
                              "measurement": [1., 2., np.nan, -4.] * 6})
        valid = pd.DataFrame({"comment": ["OUTER_ONLY_TOKEN unseen", "clear bright"],
                              "channel": ["unseen_channel", "phone"],
                              "measurement": [1e9, np.nan]})
        dictionary = {"comment": {"dtype": "text"}, "channel": {"dtype": "category"},
                      "measurement": {"dtype": "numeric"}}
        return train, valid, dictionary

    def test_numeric_categories_and_vocabulary_fit_on_training_only(self):
        train, valid, dictionary = self.frames()
        transformer = MixedTextFeatures(["comment"], dictionary)
        matrix = transformer.fit_transform(train)
        held = transformer.transform(valid)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertTrue(sparse.isspmatrix_csr(held))
        self.assertEqual(matrix.shape[1], held.shape[1])
        vocabulary = transformer.text.transformer_list[0][1].vocabulary_
        self.assertNotIn("outer_only_token", vocabulary)
        self.assertNotIn("unseen_channel", transformer.category.categories_[0])
        self.assertEqual(transformer.numeric.named_steps["imputer"].statistics_[0], 1.)
        self.assertEqual(transformer.training_rows, len(train))
        self.assertEqual(transformer.nums, ["measurement"])
        self.assertEqual(transformer.cats, ["channel"])
        self.assertGreater(matrix.shape[1], transformer.text_width)
        np.testing.assert_allclose(transformer.transform(train).toarray(), matrix.toarray())

    def test_nb_ratio_leaves_negative_numeric_and_categories_unchanged(self):
        train, _, dictionary = self.frames()
        transformer = MixedTextFeatures(["comment"], dictionary, character=True)
        matrix = transformer.fit_transform(train)
        self.assertLess(matrix[:, transformer.text_width:].min(), 0.)
        ratio = np.full(transformer.text_width, -2.)
        transformed = apply_text_ratio(matrix, ratio, transformer.text_width)
        np.testing.assert_allclose(transformed[:, :transformer.text_width].toarray(),
                                   -2. * matrix[:, :transformer.text_width].toarray())
        np.testing.assert_allclose(transformed[:, transformer.text_width:].toarray(),
                                   matrix[:, transformer.text_width:].toarray())

    def test_each_preregistered_mixed_recipe_fits_and_survives_serialization(self):
        train, valid, dictionary = self.frames()
        meta = {"task_type": "classification", "metric": "roc_auc", "class_labels": ["0", "1"],
                "positive_class": 1}
        target = np.tile([1, 0], 12)
        for recipe in TEXT:
            with self.subTest(recipe=recipe["name"]):
                bundle, report = fit_recipe(train, target, None, None, meta, dictionary, ["comment"],
                                            recipe, threads=1, seconds=10.)
                values = predict(bundle, valid, meta)
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(((values >= 0) & (values <= 1)).all())
                self.assertEqual(values.shape, (2,))
                np.testing.assert_allclose(values, predict(pickle.loads(pickle.dumps(bundle)), valid, meta),
                                           rtol=0, atol=1e-12)
                self.assertTrue(report["full_refit_complete"])
                self.assertFalse(report["outer_labels_loaded"])

    def test_text_only_and_multiple_text_columns_share_the_same_generic_path(self):
        train = pd.DataFrame({"first": ["good idea", "bad idea"] * 8,
                              "second": ["positive review", "negative review"] * 8})
        transformer = MixedTextFeatures(["first", "second"], {})
        matrix = transformer.fit_transform(train)
        self.assertEqual(matrix.shape[1], transformer.text_width)
        self.assertIsNone(transformer.numeric)
        self.assertIsNone(transformer.category)
        self.assertTrue(np.isfinite(matrix.data).all())


if __name__ == "__main__":
    unittest.main()
