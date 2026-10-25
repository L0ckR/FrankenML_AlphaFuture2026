"""Tiny optional-runtime integration contracts; no benchmarks or external API."""
import builtins
import importlib.util
import json
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_tabm import (MixedPreprocessor, TabMAdapter, TabMConfig, TabMDependencyError,
                           mean_prediction, normalize_tabm_params, per_head_loss, require_torch)
from frankenml_models import fit_predict, predict_bundle
from frankenml_metrics import score_predictions


def config(**changes):
    return TabMConfig(**{"k": 2, "d_block": 8, "n_blocks": 1, "batch_size": 16,
        "prediction_batch_size": 7, "max_epochs": 3, "patience": 2,
        "numeric_transform": "standard", "prediction_reserve_seconds": .1, **changes})


def data():
    rng = np.random.default_rng(52)
    X = pd.DataFrame({"x": rng.normal(size=64), "z": rng.normal(size=64),
                      "category": ["a", "b", None, "c"] * 16})
    X.loc[2, "x"] = np.nan
    return X, np.where(X.z.to_numpy() > 0, 2, 0), np.exp(2 + .3 * X.z.to_numpy())


def pipeline(*, task="regression", metric="rmse", transform="none", full=False, candidate=None):
    X, labels, targets = data()
    y = labels if task == "classification" else targets
    recipe = candidate or {"family": "tabm", "params": {"k": 2, "d_block": 8, "n_blocks": 1,
        "batch_size": 16, "prediction_batch_size": 7, "max_epochs": 3,
        "patience": 2, "numeric_transform": "standard"}, "target_transform": transform,
        "features": {"frequency_encoding": True}}
    return fit_predict(X.iloc[:48], y[:48], None if full else X.iloc[48:], X.iloc[48:],
        y_valid=None if full else y[48:], task_type=task, metric=metric,
        n_classes=3 if task == "classification" else 0, candidate=recipe,
        seed=52, threads=1, max_seconds=20.)


class PreprocessingContracts(unittest.TestCase):
    def test_training_statistics_unknown_missing_and_schema(self):
        train = pd.DataFrame({"x": [1., 3., np.nan, 5.], "cat": ["a", "b", None, "a"]})
        before = train.copy(deep=True)
        prepared = MixedPreprocessor(config()).fit(train)
        numeric, categorical = prepared.transform(pd.DataFrame({"x": [999., np.nan], "cat": ["unseen", None]}))
        self.assertEqual(prepared.medians_.tolist(), [3.])
        self.assertEqual(categorical[:, 0].tolist(), [0, 1])
        self.assertTrue(np.isfinite(numeric).all())
        self.assertEqual(numeric[1, 1], 1.)
        self.assertNotIn("str:unseen", prepared.vocabularies_["cat"])
        pd.testing.assert_frame_equal(train, before)
        with self.assertRaises(ValueError):
            prepared.transform(train[["cat", "x"]])

    def test_category_budget_and_all_missing_numeric(self):
        frame = pd.DataFrame({"a": pd.Series([1, "1", None, "rare"], dtype=object),
                              "bad": [np.nan, np.inf, -np.inf, np.nan]})
        prepared = MixedPreprocessor(config(max_categories=3)).fit(frame)
        numeric, categorical = prepared.transform(frame)
        self.assertEqual(prepared.cardinalities_, [3])
        self.assertTrue(np.isfinite(numeric).all())
        self.assertEqual(categorical[2, 0], 1)
        with self.assertRaises(ValueError):
            MixedPreprocessor(config(max_onehot_features=2)).fit(pd.concat([frame[["a"]], frame[["a"]].rename(columns={"a": "b"})], axis=1))

    def test_normalization_is_typed_and_optional_import_is_explicit(self):
        actual, ignored = normalize_tabm_params({"k": 100, "numeric_transform": "standard", "unused": 1})
        self.assertEqual(actual, {"k": 64, "numeric_transform": "standard"})
        self.assertEqual(ignored, ["unused"])
        for params in ({"k": True}, {"k": 1.5}, {"dropout": float("nan")}, {"numeric_transform": "unknown"}):
            with self.assertRaises(ValueError):
                normalize_tabm_params(params)
        original_import = builtins.__import__
        def unavailable(name, *args, **kwargs):
            if name == "torch":
                raise ModuleNotFoundError("test unavailable torch")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=unavailable):
            with self.assertRaises(TabMDependencyError):
                require_torch()
            with self.assertRaises(TabMDependencyError):
                pipeline()

    def test_vendor_contains_pinned_provenance_and_full_license(self):
        text = (Path(__file__).resolve().parents[1] / "src/frankenml_tabm_vendor.py").read_text()
        self.assertIn("28e47ae301c92ec37787dde1ce923a0793f405b4", text)
        self.assertIn("Copyright 2024 Yandex LLC", text)
        self.assertIn("END OF TERMS AND CONDITIONS", text)
        self.assertIn("Local modification", text)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Optional torch runtime is unavailable")
class TabMContracts(unittest.TestCase):
    def test_per_head_objective_weights_and_probability_average(self):
        torch = require_torch()
        logits = torch.tensor([[[10., 0.], [0., 1.]], [[2., 0.], [0., 5.]]])
        y = torch.tensor([0, 1]); weights = torch.tensor([1., 3.])
        loss = per_head_loss(logits, y, "classification", weights)
        manual = torch.stack([torch.nn.functional.cross_entropy(logits[:, i], y, reduction="none") for i in range(2)], 1).mean(1)
        self.assertAlmostEqual(loss.item(), ((manual * weights).sum() / weights.sum()).item(), places=6)
        self.assertTrue(torch.allclose(mean_prediction(logits, "classification"), logits.softmax(-1).mean(1)))
        regression = logits[:, :, :1]
        expected = (regression[:, :, 0] - y[:, None]).abs().mean(1)
        self.assertAlmostEqual(per_head_loss(regression, y, "regression", weights,
            regression_loss="absolute").item(), ((expected * weights).sum() / weights.sum()).item(), places=6)

    def test_declared_class_axis_can_include_unobserved_training_class(self):
        X, y, _ = data(); torch = require_torch(); previous = torch.get_num_threads()
        weights = np.linspace(.2, 2., 48)
        model = TabMAdapter("classification", "log_loss", seconds=20, threads=1,
            config=config()).fit(X.iloc[:48], y[:48], X.iloc[48:], y[48:],
                                 classes=np.arange(3), sample_weight=weights)
        prediction = model.predict_proba(X.iloc[48:])
        self.assertEqual(prediction.shape, (16, 3))
        np.testing.assert_allclose(prediction.sum(1), 1., atol=1e-6)
        self.assertTrue(model.metadata_["sample_weighted"])
        self.assertEqual(torch.get_num_threads(), previous)

    def test_pipeline_original_target_metric_and_serialized_bundle(self):
        X, _, y = data()
        result = pipeline(transform="log1p")
        model = result["model"]
        np.testing.assert_allclose(predict_bundle(model, X.iloc[48:]), result["test_pred"])
        restored = pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
        np.testing.assert_allclose(predict_bundle(restored, X.iloc[48:]), result["test_pred"])
        self.assertAlmostEqual(score_predictions(y[48:], result["valid_pred"], "rmse"),
                               result["metadata"]["tabm"]["best_validation_metric"], places=6)
        self.assertEqual(result["metadata"]["tabm"]["preprocessing"]["fit_rows_source"], "training_only")
        self.assertEqual(result["metadata"]["training_effective_rows"], 48)

    def test_pipeline_global_probability_columns_and_unseen_categories(self):
        X, labels, _ = data(); result = pipeline(task="classification", metric="macro_f1")
        self.assertEqual(result["valid_pred"].shape, (16, 3))
        self.assertEqual(result["model"].classes_seen.tolist(), [0, 1, 2])
        self.assertEqual(result["metadata"]["classes_seen"], [0, 2])
        self.assertEqual(result["metadata"]["tabm"]["classes"], [0, 1, 2])
        self.assertAlmostEqual(score_predictions(labels[48:], result["valid_pred"], "macro_f1"),
                               result["metadata"]["tabm"]["best_validation_metric"], places=6)
        unknown = X.iloc[48:].copy(); unknown["category"] = "unseen"
        prediction = predict_bundle(result["model"], unknown)
        np.testing.assert_allclose(prediction.sum(1), 1., atol=1e-6)

    def test_validation_only_class_remains_in_early_stopping_metric(self):
        X, labels, _ = data(); validation = labels[48:].copy(); validation[0] = 1
        result = fit_predict(X.iloc[:48], labels[:48], X.iloc[48:], X.iloc[48:],
            y_valid=validation, task_type="classification", metric="log_loss", n_classes=3,
            candidate={"family": "tabm", "params": {"k": 2, "d_block": 8, "n_blocks": 1,
                "batch_size": 16, "max_epochs": 2, "numeric_transform": "standard"}},
            seed=52, threads=1, max_seconds=20.)
        self.assertEqual(result["metadata"]["validation_rows_with_unseen_training_class"], 0)
        self.assertEqual(result["metadata"]["tabm"]["valid_rows"], 16)
        self.assertAlmostEqual(score_predictions(validation, result["valid_pred"], "log_loss"),
                               result["metadata"]["tabm"]["best_validation_metric"], places=6)

    def test_best_completed_epoch_is_restored_and_deadline_checked(self):
        X, _, y = data()
        model = TabMAdapter("regression", seconds=20, threads=1, seed=52, config=config())
        with patch("frankenml_tabm.metric_value", side_effect=[.1, .2, .3]):
            model.fit(X.iloc[:48], y[:48], X.iloc[48:], y[48:])
        first = TabMAdapter("regression", seconds=20, threads=1, seed=52, config=config(max_epochs=1))
        first.fit(X.iloc[:48], y[:48], X.iloc[48:], y[48:])
        self.assertEqual(model.best_epoch_, 1)
        self.assertEqual(model.metadata_["stop_reason"], "patience")
        np.testing.assert_array_equal(model.predict(X.iloc[48:]), first.predict(X.iloc[48:]))
        with self.assertRaises(TimeoutError):
            model.predict(X, deadline=time.monotonic() - 1)

    def test_no_validation_uses_exact_epochs_and_never_evaluates_oof_labels(self):
        with patch("frankenml_models._metric_value", side_effect=AssertionError("No labels are available for refit scoring")):
            result = pipeline(full=True)
        metadata = result["metadata"]["tabm"]
        self.assertEqual(result["best_iteration"], 3)
        self.assertTrue(metadata["full_refit"])
        self.assertFalse(metadata["validation_labels_used"])
        self.assertEqual(metadata["fixed_epochs_requested"], 3)
        self.assertEqual(metadata["stop_reason"], "fixed_epochs_completed")
        self.assertIsNone(result["valid_pred"])

    def test_interrupted_fixed_refit_never_exposes_partial_model(self):
        X, _, y = data()
        model = TabMAdapter("regression", seconds=20, threads=1, config=config())
        calls = []
        def interrupted(*args, **kwargs):
            calls.append(1)
            if len(calls) > 4:
                raise TimeoutError("Synthetic interruption in second epoch")
            return per_head_loss(*args, **kwargs)
        with patch("frankenml_tabm.per_head_loss", side_effect=interrupted):
            with self.assertRaisesRegex(TimeoutError, "refit incomplete"):
                model.fit_fixed(X, y, epochs=2)
        with self.assertRaises(RuntimeError):
            model.predict(X)

    def test_worker_transports_aligned_predictions_and_serialized_model(self):
        X, labels, _ = data()
        source = Path(__file__).resolve().parents[1] / "src"
        with tempfile.TemporaryDirectory(prefix="tabm_worker_contract_") as directory:
            directory = Path(directory)
            request = {"work_dir": str(directory), "package_root": str(source),
                "task_type": "classification", "metric": "log_loss", "n_classes": 3,
                "seed": 52, "threads": 1, "max_seconds": 10., "save_model": True,
                "candidate": {"family": "tabm", "params": {"k": 2, "d_block": 8,
                    "n_blocks": 1, "batch_size": 16, "max_epochs": 2,
                    "numeric_transform": "standard"}, "features": {}}}
            payload = {"X_train": X.iloc[:48], "y_train": labels[:48],
                "X_valid": X.iloc[48:56], "y_valid": labels[48:56],
                "X_test": X.iloc[56:], "X_confirmation": X.iloc[48:51]}
            (directory / "request.json").write_text(json.dumps(request))
            (directory / "input.pkl").write_bytes(pickle.dumps(payload))
            from frankenml_sandbox import _clean_env
            environment = _clean_env(directory, source, 1)
            outcome = subprocess.run([sys.executable, str(source / "frankenml_worker.py"),
                str(directory / "request.json")], env=environment, capture_output=True,
                text=True, timeout=25.)
            self.assertEqual(outcome.returncode, 0, outcome.stderr[-4000:])
            report = json.loads((directory / "result.json").read_text())
            self.assertEqual(report["metadata"]["family"], "tabm")
            self.assertEqual(report["actual_confirmation_rows"], 3)
            self.assertEqual(report["metadata"]["tabm"]["valid_rows"], 8)
            with np.load(directory / "predictions.npz") as saved:
                self.assertEqual(saved["valid_pred"].shape, (8, 3))
                self.assertEqual(saved["test_pred"].shape, (8, 3))
                self.assertEqual(saved["confirmation_pred"].shape, (3, 3))
                model = pickle.loads((directory / "model.pkl").read_bytes())
                np.testing.assert_allclose(predict_bundle(model, payload["X_test"]), saved["test_pred"])


if __name__ == "__main__":
    unittest.main()
