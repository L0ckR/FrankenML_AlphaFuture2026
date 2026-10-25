"""Explicitly admitted CUDA TabM tests; no data files or downloads."""
import copy
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "versions/v30_rev1_sequential/src"))
import gpu_neural
import research


@unittest.skipUnless(os.environ.get("FRANKENML_GPU_SMOKE") == "1", "Requires explicit idle-GPU admission")
class TabMCUDASmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(873)
        cls.X = pd.DataFrame({"numeric": rng.normal(size=150), "category": np.tile(["a", "b", None], 50)})
        cls.recipe = {"family": "tabm", "class_weight_power": .5, "params": {
            "k": 2, "d_block": 8, "n_blocks": 1, "dropout": .1,
            "batch_size": 32, "prediction_batch_size": 32,
            "max_epochs": 2, "patience": 2, "numeric_transform": "quantile"}}

    def verify_device(self, result):
        device = result["metadata"]["execution"]
        self.assertEqual(device["effective_device"], "cuda:0")
        self.assertEqual(device["model_parameter_devices"], ["cuda:0"])
        self.assertEqual(device["training_tensor_devices"], ["cuda:0"])
        self.assertEqual(device["target_device"], "cuda:0")
        self.assertEqual(device["sample_weight_device"], "cuda:0")
        self.assertFalse(device["automatic_device_fallback"])
        self.assertTrue(result["metadata"]["neural_model_trained"])
        self.assertLessEqual(result["metadata"]["gpu_memory_fraction"], .5)
        self.assertGreater(result["metadata"]["peak_gpu_allocated_bytes"], 0)

    def test_classification_fit_and_locked_refit(self):
        y = np.arange(150) % 3
        recipe = copy.deepcopy(self.recipe)
        result = research.fit_predict(self.X.iloc[:90], y[:90], self.X.iloc[90:120], y[90:120], self.X.iloc[120:],
            recipe=recipe, n_classes=3, seed=15, threads=1, max_seconds=30.,
            task_metadata={"execution_device": "cuda", "task_type": "classification"})
        self.verify_device(result)
        self.assertEqual(result["valid_pred"].shape, (30, 3))
        self.assertEqual(result["test_pred"].shape, (30, 3))
        np.testing.assert_allclose(result["test_pred"].sum(1), 1., atol=1e-6)
        recipe["params"]["best_iteration"] = result["best_iteration"]
        final = research.fit_predict(self.X.iloc[:120], y[:120], None, None, self.X.iloc[120:],
            recipe=recipe, n_classes=3, seed=15, threads=1, max_seconds=30., refit=True,
            task_metadata={"execution_device": "cuda", "task_type": "classification"})
        self.verify_device(final)
        self.assertIsNone(final["valid_pred"])
        self.assertEqual(final["best_iteration"], result["best_iteration"])
        self.assertFalse(final["metadata"]["validation_labels_used"])

    def test_regression_fit_and_locked_refit(self):
        y = self.X.numeric.to_numpy()*4. + 12.
        recipe = copy.deepcopy(self.recipe)
        recipe["class_weight_power"] = 0.
        result = gpu_neural.fit_predict(self.X.iloc[:90], y[:90], self.X.iloc[90:120], y[90:120], self.X.iloc[120:],
            recipe=recipe, n_classes=1, seed=15, threads=1, max_seconds=30.,
            task_metadata={"execution_device": "cuda", "task_type": "regression", "metric": "rmse"})
        self.verify_device(result)
        self.assertEqual(result["test_pred"].shape, (30,))
        self.assertTrue(np.isfinite(result["test_pred"]).all())
        self.assertAlmostEqual(result["metadata"]["target_mean"], float(y[:90].mean()))
        recipe["params"]["best_iteration"] = result["best_iteration"]
        final = gpu_neural.fit_predict(self.X.iloc[:120], y[:120], None, None, self.X.iloc[120:],
            recipe=recipe, n_classes=1, seed=15, threads=1, max_seconds=30., refit=True,
            task_metadata={"execution_device": "cuda", "task_type": "regression", "metric": "rmse"})
        self.verify_device(final)
        self.assertEqual(final["best_iteration"], result["best_iteration"])
        self.assertEqual(final["metadata"]["epochs_completed"], final["metadata"]["fixed_epochs_requested"])


if __name__ == "__main__":
    unittest.main()
