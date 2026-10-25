"""GPU routing contracts with mocked trainers; no device work at import/test."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"a": np.arange(60, dtype=float), "b": np.arange(60) % 7})
        self.y = np.arange(60, dtype=float) * .5

    def run_fake(self, family, params, refit=False):
        return research.fit_predict(self.x[:40], self.y[:40], None if refit else self.x[40:50],
            None if refit else self.y[40:50], self.x[50:],
            recipe={"family": family, "params": params, "features": {}},
            threads=1, max_seconds=20., refit=refit,
            task_metadata={"execution_device": "cuda", "imputation_limits": {"trees": 8}})

    def test_catboost_gpu_has_no_python_callback_and_records_pilot(self):
        fits = []
        class FakeCat:
            def __init__(self, **kwargs): self.params = kwargs
            def fit(self, x, y, **kwargs):
                fits.append((self.params, kwargs)); self.tree_count_ = self.params["iterations"]
            def predict(self, x): return np.ones(len(x))
            def get_all_params(self): return {"task_type": "GPU"}
        with patch("catboost.CatBoostRegressor", FakeCat):
            out = self.run_fake("catboost", {"iterations": 70, "depth": 2})
        self.assertEqual(len(fits), 2)
        self.assertTrue(all("callbacks" not in kw for _, kw in fits))
        self.assertEqual(fits[0][0]["iterations"], 64)
        self.assertEqual(fits[-1][0]["task_type"], "GPU")
        self.assertEqual(out["metadata"]["execution"]["native_task_type"], "GPU")
        json.dumps(out["metadata"], allow_nan=False)

    def test_catboost_fixed_gpu_refit_is_single_fit(self):
        fits = []
        class FakeCat:
            def __init__(self, **kwargs): self.params = kwargs
            def fit(self, x, y, **kwargs):
                fits.append(kwargs); self.tree_count_ = self.params["iterations"]
            def predict(self, x): return np.ones(len(x))
            def get_all_params(self): return {"task_type": "GPU"}
        with patch("catboost.CatBoostRegressor", FakeCat):
            out = self.run_fake("catboost", {"best_iteration": 5}, refit=True)
        self.assertEqual(len(fits), 1)
        self.assertNotIn("eval_set", fits[0])
        self.assertEqual(out["best_iteration"], 5)

    def test_xgboost_cpu_fallback_is_failure(self):
        class Booster:
            def save_config(self): return json.dumps({"learner": {"generic_param": {"device": "cpu"}}})
        class FakeXGB:
            def __init__(self, **kwargs): self.params = kwargs
            def fit(self, *args, **kwargs): pass
            def get_booster(self): return Booster()
        with patch("xgboost.XGBRegressor", FakeXGB), self.assertRaisesRegex(RuntimeError, "fell back"):
            self.run_fake("xgboost", {"n_estimators": 2})

    def test_execution_role_and_imputation_limits_preserved(self):
        schema = research.schema_from_training(self.x, {"execution_device": "cuda",
            "imputation_limits": {"trees": 8, "iterations": 2, "nearest_features": 6}})
        self.assertEqual(schema["execution_device"], "cuda")
        self.assertEqual(schema["imputation_limits"]["trees"], 8)

    def test_cuda_mlp_dispatch_preserves_refit_epoch_count(self):
        calls = []
        class Fitted:
            def predict(self, x): return np.zeros(len(x))
        def fake_fit(x, y, xv, yv, **kwargs):
            calls.append(kwargs)
            self.assertIsNone(xv)
            self.assertIsNone(yv)
            return Fitted(), kwargs["max_epochs"], {"native_device": "cuda:0"}
        with patch("gpu_mlp.fit_gpu_mlp", fake_fit):
            out = self.run_fake("mlp", {"best_iteration": 3, "hidden_layer_sizes": [8]}, refit=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["best_iteration"], 3)
        self.assertEqual(out["metadata"]["device"], "cuda:0")
        self.assertFalse(out["metadata"]["execution"]["cpu_reference_family"])


if __name__ == "__main__": unittest.main()
