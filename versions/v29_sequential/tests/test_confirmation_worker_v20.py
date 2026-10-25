"""Prediction-only confirmation transport with mocked fitting, no real models."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_models import ModelBundle
from frankenml_worker import main as worker_main


class _Features:
    def transform(self, X):
        return X.copy()


class _Predictions:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        if len(X) != len(self.predictions):
            raise AssertionError("Wrong confirmation row count")
        return self.predictions.copy()


class _TextFeatures:
    def transform(self, X):
        if list(X.columns) != ["text"]:
            raise AssertionError("Text frame contract was bypassed")
        return X.assign(text=X.text.str.upper())


class _TextPreprocessor:
    def transform(self, X):
        if X.text.tolist() != ["ONE", "LONG WORDS"]:
            raise AssertionError("Text features were not transformed")
        return X.text.str.len().to_numpy()[:, None]


class _Probabilities:
    def predict_proba(self, X):
        np.testing.assert_array_equal(X, [[3], [10]])
        return np.array([[.8, .2], [.1, .9]])


class _History:
    def transform(self, X):
        return X.assign(history_ready=1)

    def prediction_baseline(self, X, kind):
        if kind != "mean" or "history_ready" not in X:
            raise AssertionError("History state/offset contract was bypassed")
        return np.array([10., 20.])


class _Ranking:
    task_type = "ranking"

    def predict(self, X):
        return np.arange(len(X), dtype=float)


class ConfirmationWorkerTests(unittest.TestCase):
    def execute(self, task_type, model, confirmation, *, n_classes=0, labels=False, toolkit=True):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        train = pd.DataFrame({"x": np.arange(6, dtype=float)})
        data = {"X_train": train, "y_train": np.arange(6), "X_valid": train.iloc[:2],
                "y_valid": np.array([0, 1]), "X_test": train.iloc[:1], "X_confirmation": confirmation}
        if labels:
            data["y_confirmation"] = np.array([100, 200])
        with (work / "input.pkl").open("wb") as handle:
            pickle.dump(data, handle)
        request = {"work_dir": str(work), "package_root": str(work), "toolkit_enabled": toolkit,
            "threads": 1, "task_type": task_type, "metric": "macro_f1" if n_classes else "rmse",
            "n_classes": n_classes, "candidate": {}, "seed": 4, "max_seconds": 1., "save_model": False}
        request_path = work / "request.json"
        request_path.write_text(json.dumps(request))
        result = {"test_pred": np.array([0.]), "valid_pred": np.array([0., 1.]),
                  "model": model, "metadata": {}}
        with patch.dict(os.environ, {}, clear=False), \
                patch("frankenml_sandbox.install_worker_isolation", return_value={"synthetic_test": True}), \
                patch("frankenml_models.fit_predict", return_value=result) as fit, patch("builtins.print"):
            if labels or task_type == "anomaly_detection":
                with self.assertRaises(ValueError):
                    worker_main(request_path)
                self.assertFalse(fit.called)
                return None, None
            worker_main(request_path)
            args, kwargs = fit.call_args
            self.assertNotIn("y_confirmation", kwargs)
            self.assertNotIn("X_confirmation", kwargs)
            self.assertEqual(len(args[0]), 6)
            np.testing.assert_array_equal(args[1], np.arange(6))
            np.testing.assert_array_equal(kwargs["y_valid"], [0, 1])
        with np.load(work / "predictions.npz") as output:
            prediction = output["confirmation_pred"].copy()
        self.assertFalse((work / "model.pkl").exists())
        return prediction, json.loads((work / "result.json").read_text())

    def test_regression_inverse_target_uses_saved_bundle_on_both_toolkit_flags(self):
        model = ModelBundle(_Features(), _Predictions(np.log1p([3., 4.])),
                            "regression", 0, np.array([]), "log1p")
        for enabled in (False, True):
            with self.subTest(toolkit=enabled):
                prediction, report = self.execute("regression", model,
                    pd.DataFrame({"x": [20., 30.]}), toolkit=enabled)
                np.testing.assert_allclose(prediction, [3., 4.])
                self.assertEqual(report["actual_confirmation_rows"], 2)
                self.assertEqual(report["actual_training_rows"], 6)
                self.assertIs(report["toolkit_enabled"], enabled)

    def test_history_residual_offset_and_nonnegative_output_are_restored(self):
        model = ModelBundle(_Features(), _Predictions([-2., -30.]),
            "regression", 0, np.array([]), "none", supervised_features=_History(),
            target_baseline="mean", nonnegative_output=True)
        prediction, _ = self.execute("regression", model, pd.DataFrame({"x": [20., 30.]}))
        np.testing.assert_allclose(prediction, [8., 0.])

    def test_text_classification_transforms_and_probability_class_order_are_restored(self):
        model = ModelBundle(_TextFeatures(), _Probabilities(), "classification", 3,
                            np.array([2, 0]), "none", preprocessor=_TextPreprocessor(), family="text_linear")
        prediction, _ = self.execute("classification", model,
            pd.DataFrame({"text": ["one", "long words"]}), n_classes=3)
        np.testing.assert_allclose(prediction[:, 0], [.2, .9], atol=1e-10)
        np.testing.assert_allclose(prediction[:, 2], [.8, .1], atol=1e-10)
        self.assertTrue((prediction[:, 1] > 0).all())
        np.testing.assert_allclose(prediction.sum(axis=1), 1.)

    def test_ranking_keeps_its_existing_prediction_contract(self):
        prediction, _ = self.execute("ranking", _Ranking(), pd.DataFrame({"x": [20., 30.]}))
        np.testing.assert_array_equal(prediction, [0., 1.])

    def test_confirmation_label_transport_and_unsupported_task_fail_before_fit(self):
        self.execute("regression", None, pd.DataFrame({"x": [20., 30.]}), labels=True)
        self.execute("anomaly_detection", None, pd.DataFrame({"x": [20., 30.]}))


if __name__ == "__main__":
    unittest.main()
