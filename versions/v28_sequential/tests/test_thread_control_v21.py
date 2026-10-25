"""Native runtime setup failures must not turn valid fits into prior-only output."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import frankenml_threads as threads
from frankenml_config import Config, available_memory_limit_mb


class ThreadControlTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=False)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        threads._events.clear()
        threads._failure_count = 0

    def test_initializer_failure_continues_and_records_fallback(self):
        for error in (PermissionError("denied"), AttributeError("native config"), ImportError("missing")):
            with self.subTest(error=type(error).__name__), patch("threadpoolctl.threadpool_limits", side_effect=error):
                with threads.safe_threadpool_limits(2):
                    self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "2")
        report = threads.thread_control_diagnostics()
        self.assertEqual(report["native_control_failures"], 3)
        self.assertTrue(all(event["stage"] == "initialization" for event in report["events"]))

    def test_body_error_is_never_swallowed_or_reported_as_setup_failure(self):
        with patch("threadpoolctl.threadpool_limits") as factory:
            with self.assertRaisesRegex(ValueError, "bad training data"):
                with threads.safe_threadpool_limits(1):
                    raise ValueError("bad training data")
            factory.return_value.__exit__.assert_called_once_with(None, None, None)
        self.assertEqual(threads.thread_control_diagnostics()["native_control_failures"], 0)

    def test_restore_error_does_not_mask_original_fit_error(self):
        with patch("threadpoolctl.threadpool_limits") as factory:
            factory.return_value.__exit__.side_effect = RuntimeError("native cleanup failed")
            with self.assertRaisesRegex(ValueError, "fit failed"):
                with threads.safe_threadpool_limits(1):
                    raise ValueError("fit failed")
        self.assertEqual(threads._events[-1]["stage"], "restoration")

    def test_enter_failure_attempts_cleanup_then_runs_body_once(self):
        body = []
        with patch("threadpoolctl.threadpool_limits") as factory:
            factory.return_value.__enter__.side_effect = OSError("native runtime")
            with threads.safe_threadpool_limits(1):
                body.append("trained")
            factory.return_value.__exit__.assert_called_once()
        self.assertEqual(body, ["trained"])

    def test_memory_error_is_not_downgraded(self):
        with patch("threadpoolctl.threadpool_limits", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                with threads.safe_threadpool_limits(1):
                    self.fail("must not continue after OOM")

    def test_no_module_available_is_diagnostic(self):
        with patch.dict(sys.modules, {"threadpoolctl": None}):
            with threads.safe_threadpool_limits(1):
                pass
        self.assertEqual(threads._events[-1]["error_type"], "ModuleNotFoundError")

    def test_affinity_unavailable_or_denied_does_not_break_entrypoint(self):
        with patch.object(os, "sched_getaffinity", side_effect=PermissionError, create=True):
            self.assertIsNone(threads.available_affinity())
            self.assertFalse(threads.restrict_cpu_affinity(8)["applied"])
        with patch.object(os, "sched_getaffinity", return_value={4, 5, 6}, create=True), \
                patch.object(os, "sched_setaffinity", side_effect=PermissionError, create=True):
            self.assertEqual(threads.restrict_cpu_affinity(2)["error_type"], "PermissionError")

    def test_affinity_does_not_expand_an_existing_host_restriction(self):
        with patch.object(os, "sched_getaffinity", return_value={4, 7}, create=True), \
                patch.object(os, "sched_setaffinity", create=True) as setter:
            threads.restrict_cpu_affinity(8)
            setter.assert_called_once_with(0, {4, 7})

    def test_invalid_thread_values_fail_before_controller(self):
        for value in (0, 9, True, 1.5, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                with threads.safe_threadpool_limits(value):
                    self.fail("invalid limits accepted")

    def test_resource_defaults_and_cgroup_reserve(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(Path, "read_text", side_effect=OSError):
            cfg = Config.from_env()
            self.assertEqual((cfg.threads, cfg.memory_mb, cfg.seconds), (8, 32768, 10620))
        with patch.object(Path, "read_text", return_value=str(32 * 1024 ** 3)):
            self.assertEqual(available_memory_limit_mb(32768), 31744)
        with patch.object(Path, "read_text", return_value=str(2 * 1024 ** 3)):
            self.assertLess(available_memory_limit_mb(32768), 2048)


class NativeWorkerFallbackTests(unittest.TestCase):
    def test_real_regression_classification_and_confirmation_after_controller_failure(self):
        # Isolated process owns the real native imports/isolation. Only the
        # optional pool-control constructor fails; estimators really train.
        program = r'''
import json, pickle, sys
from pathlib import Path
from frankenml_threads import configure_thread_environment
configure_thread_environment(2)
import numpy as np
import pandas as pd
import threadpoolctl
def broken(*a, **k):
    raise AttributeError("simulated native thread-limit initialization failure")
threadpoolctl.threadpool_limits = broken
from frankenml_worker import main
directory = Path(sys.argv[1])
task_type = sys.argv[3]
x = pd.DataFrame({"x": np.linspace(-2., 2., 140), "cat": ["a", "b"] * 70})
y = (x.x.to_numpy() > 0).astype(int) if task_type == "classification" else x.x.to_numpy() * 3
order = np.random.default_rng(2026).permutation(len(x))
x, y = x.iloc[order].reset_index(drop=True), y[order]
payload = {"X_train": x.iloc[:90], "y_train": y[:90], "X_valid": x.iloc[90:110],
           "y_valid": y[90:110], "X_test": x.iloc[110:130], "X_confirmation": x.iloc[130:]}
(directory / "input.pkl").write_bytes(pickle.dumps(payload))
request = {"work_dir": str(directory), "package_root": sys.argv[2], "threads": 2,
           "task_type": task_type, "metric": "macro_f1" if task_type == "classification" else "rmse",
           "n_classes": 2 if task_type == "classification" else 0,
           "candidate": {"family": "catboost", "params": {"iterations": 12, "depth": 2}},
           "seed": 2026, "max_seconds": 15, "save_model": False}
path = directory / "request.json"
path.write_text(json.dumps(request))
main(path)
report = json.loads((directory / "result.json").read_text())
assert report["best_iteration"] > 0, report
assert report["thread_control"]["native_control_failures"] >= 3, report
with np.load(directory / "predictions.npz") as data:
    assert len(data["test_pred"]) == 20 and np.isfinite(data["test_pred"]).all()
    assert len(data["confirmation_pred"]) == 10 and np.isfinite(data["confirmation_pred"]).all()
'''
        for task_type in ("regression", "classification"):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory() as temp:
                env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TMPDIR=temp,
                           PYTHONDONTWRITEBYTECODE="1")
                result = subprocess.run([sys.executable, "-c", program, temp, str(ROOT / "src"), task_type],
                                        env=env, capture_output=True, text=True, timeout=35)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("FRANKEN_THREAD_CONTROL=", result.stderr)


if __name__ == "__main__":
    unittest.main()
