"""Mixed text models learn only on training data and preserve prediction contracts."""
from __future__ import annotations

from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_models import fit_predict, predict_bundle
from frankenml_text import SparseTextEncoder, TextFrameBuilder, detect_text_columns


class TextV12Tests(unittest.TestCase):
    def data(self):
        positive = [f"excellent bright enjoyable item variation {i}" for i in range(30)]
        negative = [f"terrible dark unpleasant item variation {i}" for i in range(30)]
        frame = pd.DataFrame({"body": positive + negative, "category": ["a", "b", "c"] * 20,
                              "amount": np.tile([1., np.nan, 3.], 20)})
        frame.attrs["text_columns"] = ["body"]
        return frame, np.array([2] * 30 + [0] * 30)

    def test_detection_is_feature_only_and_respects_declarations(self):
        frame, _ = self.data()
        frame.attrs = {}
        frame["identifier"] = [f"record-abcdef-{i:08d}" for i in range(len(frame))]
        frame["short_category"] = ["North American" if i % 2 else "European" for i in range(len(frame))]
        self.assertEqual(detect_text_columns(frame), ["body"])
        frame.attrs["text_columns"] = []
        self.assertEqual(detect_text_columns(frame), ["body"])
        self.assertEqual(detect_text_columns(frame, explicit=[]), [])
        self.assertEqual(detect_text_columns(frame, explicit=["short_category", "missing"]), ["short_category"])
        frame.attrs["text_columns"] = ["short_category"]
        self.assertEqual(detect_text_columns(frame), ["short_category"])

    def test_train_only_word_char_vocabulary_idf_numeric_and_categories(self):
        frame, _ = self.data()
        encoder = SparseTextEncoder({"text_char_ngrams": True, "text_min_df": 1})
        matrix = encoder.fit_transform(frame)
        vocabularies = [dict(v.vocabulary_) for _, v in encoder.vectorizers_]
        idfs = [v.idf_.copy() for _, v in encoder.vectorizers_]
        statistics = encoder.imputer_.statistics_.copy()
        unseen = pd.DataFrame({"body": ["quasarnewtoken never observed"], "category": ["unseen"], "amount": [1.e12]})
        transformed = encoder.transform(unseen)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(transformed.shape[1], matrix.shape[1])
        self.assertTrue(np.isfinite(transformed.data).all())
        for (_, v), vocabulary, idf in zip(encoder.vectorizers_, vocabularies, idfs):
            self.assertEqual(v.vocabulary_, vocabulary)
            np.testing.assert_array_equal(v.idf_, idf)
        self.assertNotIn("quasarnewtoken", encoder.vectorizers_[0][1].vocabulary_)
        np.testing.assert_array_equal(encoder.imputer_.statistics_, statistics)
        self.assertNotIn("V:unseen", encoder.onehot_.categories_[0])

    def test_multiclass_missing_training_class_and_pickle(self):
        frame, y = self.data()
        heldout = pd.DataFrame({"body": ["excellent enjoyable bright", "terrible dark unpleasant"],
                                "category": ["unseen", "a"], "amount": [np.nan, 2.]})
        candidate = {"family": "text_linear", "params": {"max_iter": 100, "C": 4.}, "features": {"text_char_ngrams": True}}
        fitted = fit_predict(frame, y, heldout, heldout, task_type="classification", metric="log_loss", n_classes=3,
                             candidate=candidate, seed=2026, threads=1, max_seconds=15, y_valid=np.array([2, 1]))
        prediction = fitted["test_pred"]
        self.assertEqual(prediction.shape, (2, 3))
        np.testing.assert_allclose(prediction.sum(axis=1), 1.)
        self.assertTrue((prediction[:, 1] < 1.e-9).all())
        np.testing.assert_array_equal(prediction.argmax(axis=1), [2, 0])
        self.assertEqual(fitted["metadata"]["validation_rows_with_unseen_training_class"], 1)
        restored = pickle.loads(pickle.dumps(fitted["model"]))
        np.testing.assert_allclose(predict_bundle(restored, heldout), prediction)
        self.assertEqual(predict_bundle(restored, heldout.iloc[:0]).shape, (0, 3))
        changed_validation = fit_predict(frame, y, heldout, heldout, task_type="classification", metric="log_loss", n_classes=3,
                             candidate=candidate, seed=2026, threads=1, max_seconds=15, y_valid=np.array([0, 2]))
        np.testing.assert_allclose(changed_validation["test_pred"], prediction)

    def test_text_regression_refit_and_inverse_transform(self):
        frame, y = self.data()
        target = np.where(y == 2, 20., 2.)
        candidate = {"family": "text_linear", "target_transform": "log1p", "params": {"alpha": .5, "max_iter": 80}}
        fitted = fit_predict(frame, target, frame.iloc[:2], frame.iloc[[0, -1]], task_type="regression", metric="rmsle", n_classes=0,
                             candidate=candidate, seed=2026, threads=1, max_seconds=15, y_valid=target[:2])
        self.assertGreater(fitted["test_pred"][0], fitted["test_pred"][1])
        self.assertTrue(np.isfinite(fitted["test_pred"]).all())
        self.assertTrue((fitted["test_pred"] >= 0).all())
        candidate["params"]["best_iteration"] = fitted["best_iteration"]
        full = fit_predict(frame, target, None, frame.iloc[[0, -1]], task_type="regression", metric="rmsle", n_classes=0,
                           candidate=candidate, seed=2026, threads=1, max_seconds=15)
        restored = pickle.loads(pickle.dumps(full["model"]))
        np.testing.assert_allclose(predict_bundle(restored, frame.iloc[[0, -1]]), full["test_pred"])

    def test_empty_text_small_vocabulary_and_sparse_memory_cap(self):
        frame = pd.DataFrame({"body": [None, "", "!", "?"]})
        frame.attrs["text_columns"] = ["body"]
        encoder = SparseTextEncoder()
        matrix = encoder.fit_transform(frame)
        self.assertEqual(matrix.shape, (4, 1))
        self.assertTrue(encoder.empty_input_)
        encoder.max_nnz_ = 1
        with self.assertRaisesRegex(MemoryError, "resource cap"):
            encoder.transform(frame)
        with self.assertRaises(TimeoutError):
            SparseTextEncoder(deadline=-1).fit(frame)

    def test_document_cap_excludes_trailing_tokens(self):
        frame = pd.DataFrame({"body": [("visible token " * 100) + "secrettrailing"] * 3})
        frame.attrs["text_columns"] = ["body"]
        encoder = SparseTextEncoder({"text_max_chars": 256, "text_min_df": 1})
        encoder.fit_transform(frame)
        self.assertNotIn("secrettrailing", encoder.vectorizers_[0][1].vocabulary_)
        self.assertEqual(encoder.metadata()["max_document_characters"], 256)

    def test_rmsle_contract_clips_raw_negative_predictions_only_for_rmsle(self):
        train = pd.DataFrame({"x": np.arange(20.)})
        target = 1. + 2. * train.x.to_numpy()
        test = pd.DataFrame({"x": [-100., 30.]})
        candidate = {"family": "linear", "params": {"alpha": .001}, "target_transform": "none"}
        fits = {metric: fit_predict(train, target, None, test, task_type="regression", metric=metric, n_classes=0,
                    candidate=candidate, seed=2026, threads=1, max_seconds=15) for metric in ("rmsle", "rmse")}
        self.assertLess(fits["rmse"]["test_pred"][0], 0)
        self.assertEqual(fits["rmsle"]["test_pred"][0], 0)
        np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(fits["rmsle"]["model"])), test), fits["rmsle"]["test_pred"])


if __name__ == "__main__":
    unittest.main()
