"""Worker output publication boundary with mocked fit; no training or API."""
import contextlib
import io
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
from frankenml_worker import main


class WorkerPublicationTests(unittest.TestCase):
    def invoke(self, *, test=(1., 2.), valid=(1., 2.), confirmation=(1., 2.), invalid=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame = pd.DataFrame({"x": [1., 2.]})
            data = {"X_train": frame, "y_train": np.array([1., 2.]), "X_valid": frame,
                    "y_valid": np.array([1., 2.]), "X_test": frame, "X_confirmation": frame}
            (root / "input.pkl").write_bytes(pickle.dumps(data))
            req = {"work_dir": str(root), "package_root": str(root), "threads": 1,
                   "task_type": "regression", "metric": "rmse", "n_classes": 0,
                   "candidate": {}, "seed": 1, "max_seconds": 1., "save_model": False}
            (root / "request.json").write_text(json.dumps(req))
            result = {"test_pred": np.asarray(test), "valid_pred": np.asarray(valid),
                      "model": object(), "fit_seconds": .1, "metadata": {}}
            with patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), \
                    patch("frankenml_sandbox.install_worker_isolation", return_value={"mock": True}), \
                    patch("frankenml_models.fit_predict", return_value=result) as fit, \
                    patch("frankenml_models.predict_bundle", return_value=np.asarray(confirmation)):
                if invalid:
                    with self.assertRaises(ValueError):
                        main(root / "request.json")
                    self.assertTrue(fit.called)
                    self.assertFalse((root / "predictions.npz").exists())
                    self.assertFalse((root / "result.json").exists())
                    return
                main(root / "request.json")
                self.assertNotIn("X_confirmation", fit.call_args.kwargs)
                self.assertNotIn("y_confirmation", fit.call_args.kwargs)
            report = json.loads((root / "result.json").read_text())
            with np.load(root / "predictions.npz") as values:
                for name in ("valid_pred", "test_pred", "confirmation_pred"):
                    np.testing.assert_array_equal(values[name], [1., 2.])
            stages = report["worker_stage_seconds"]
            self.assertTrue(all(np.isfinite(x) and x >= 0 for x in stages.values()))
            self.assertLessEqual(sum(stages.values()), report["worker_elapsed_seconds"] + 1e-9)
            self.assertIn("not pure training CPU time", report["worker_stage_seconds_scope"])
            self.assertEqual(report["actual_confirmation_rows"], 2)

    def test_valid_outputs_publish_with_measured_phase_timing(self):
        self.invoke()

    def test_bad_test_output_is_not_published(self):
        self.invoke(test=(np.nan, 1.), invalid=True)

    def test_bad_validation_output_is_not_published(self):
        self.invoke(valid=(1.,), invalid=True)

    def test_bad_confirmation_output_is_not_published(self):
        self.invoke(confirmation=((1., 2.), (3., 4.)), invalid=True)


if __name__ == "__main__":
    unittest.main()
