"""Real native-library training under the same isolation as release workers."""
from pathlib import Path
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frankenml_sandbox import _landlock_abi, run_worker


@unittest.skipUnless(sys.platform == "linux" and _landlock_abi()[0] >= 3,
                     "Requires Linux with Landlock ABI >=3")
class WorkerIsolationTests(unittest.TestCase):
    def test_catboost_regression_and_classification_really_train(self):
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(2026)
        frame = pd.DataFrame({"x": rng.normal(size=180), "category": ["a", "b", "c"] * 60})
        for task_type in ("regression", "classification"):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory() as temp:
                work = Path(temp)
                y = (frame.x.to_numpy() > 0).astype(int) if task_type == "classification" else frame.x.to_numpy() * 3
                payload = {"X_train": frame.iloc[:120].reset_index(drop=True), "y_train": y[:120],
                           "X_valid": frame.iloc[120:150].reset_index(drop=True), "y_valid": y[120:150],
                           "X_test": frame.iloc[150:].reset_index(drop=True)}
                (work / "input.pkl").write_bytes(pickle.dumps(payload))
                request = {"work_dir": str(work), "package_root": str(ROOT / "src"),
                           "threads": 2, "task_type": task_type,
                           "metric": "macro_f1" if task_type == "classification" else "rmse",
                           "n_classes": 2 if task_type == "classification" else 0,
                           "candidate": {"family": "catboost", "params": {"iterations": 20, "depth": 3}},
                           "seed": 2026, "max_seconds": 25, "save_model": False}
                path = work / "request.json"
                path.write_text(json.dumps(request))
                result = run_worker(path, work, ROOT / "src", 30, 2, 2000)
                self.assertEqual(result["status"], "ok", result.get("stderr_tail"))
                report = json.loads((work / "result.json").read_text())
                self.assertTrue(report["isolation"]["filesystem_isolated"])
                self.assertEqual(report["actual_training_rows"], 120)
                self.assertGreater(report["best_iteration"], 0)
                with np.load(work / "predictions.npz") as pred:
                    self.assertEqual(len(pred["test_pred"]), 30)
                    self.assertTrue(np.isfinite(pred["test_pred"]).all())

    def test_statm_exception_does_not_expose_environment_or_other_files(self):
        program = '''
from pathlib import Path
import sys
from frankenml_sandbox import install_worker_isolation
result = install_worker_isolation(Path(sys.argv[1]), Path(sys.argv[2]))
assert result["filesystem_isolated"], result
assert Path("/proc/self/statm").read_text().strip()
for name in ("/proc/self/environ", "/proc/self/status", sys.argv[3]):
    try:
        Path(name).read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("Unexpected access: " + name)
'''
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "work").mkdir()
            (directory / "private.txt").write_text("outside worker")
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            result = subprocess.run([sys.executable, "-c", program, str(directory / "work"),
                                     str(ROOT / "src"), str(directory / "private.txt")],
                                    env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
