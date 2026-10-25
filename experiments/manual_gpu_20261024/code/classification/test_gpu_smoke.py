"""Explicitly opt-in tiny GPU checks; never run during a competing GPU fit."""
import copy
import os
import unittest

import numpy as np
import pandas as pd

import research


@unittest.skipUnless(os.environ.get("FRANKENML_GPU_SMOKE") == "1", "GPU tests require explicit idle-GPU admission")
class GPUAdapterSmoke(unittest.TestCase):
    def test_gpu_fit_and_locked_refit(self):
        rng = np.random.default_rng(927)
        X = pd.DataFrame({"x": rng.normal(size=180), "z": rng.normal(size=180),
                          "category": np.tile(["a", "b", "c"], 60)})
        y = np.arange(180) % 3
        for family in ("xgboost", "catboost"):
            with self.subTest(family=family):
                recipe = copy.deepcopy(next(r for r in research.initial_candidates() if r["family"] == family))
                recipe["patience"] = 2
                if family == "xgboost":
                    recipe["params"].update(n_estimators=6, max_depth=3)
                else:
                    recipe["params"].update(iterations=6, depth=3, boosting_type="Plain")
                result = research.fit_predict(X.iloc[:120], y[:120], X.iloc[120:150], y[120:150], X.iloc[150:],
                    recipe=recipe, n_classes=3, seed=17, threads=1, max_seconds=30.,
                    task_metadata={"execution_device": "cuda"})
                self.assertEqual(result["metadata"]["execution"]["effective_device"], "cuda:0")
                self.assertEqual(result["test_pred"].shape, (30, 3))
                np.testing.assert_allclose(result["test_pred"].sum(1), 1.)
                recipe["params"]["best_iteration"] = result["best_iteration"]
                final = research.fit_predict(X.iloc[:150], y[:150], None, None, X.iloc[150:],
                    recipe=recipe, n_classes=3, seed=17, threads=1, max_seconds=30., refit=True,
                    task_metadata={"execution_device": "cuda"})
                self.assertIsNone(final["valid_pred"])
                self.assertEqual(final["best_iteration"], result["best_iteration"])
                self.assertEqual(final["metadata"]["execution"]["effective_device"], "cuda:0")
                self.assertFalse(final["metadata"]["execution"]["automatic_device_fallback"])
                np.testing.assert_allclose(final["test_pred"].sum(1), 1.)


if __name__ == "__main__":
    unittest.main()
