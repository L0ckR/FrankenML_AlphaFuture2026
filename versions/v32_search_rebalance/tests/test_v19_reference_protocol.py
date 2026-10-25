"""Only synthetic input contracts and mocked supervisors; never model fits."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v19_fixed_references", ROOT / "scripts/run_v19_references.py")
reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)


class ReferenceProtocolTests(unittest.TestCase):
    def synthetic_plan(self, root):
        cases = []
        for name, recipe in reference.RECIPES.items():
            case = root / name; (case / "data").mkdir(parents=True)
            (case / "task.md").write_text("Synthetic contract")
            for filename in ["train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv"]:
                (case / "data" / filename).write_text("synthetic bytes; only hash verification during freeze")
            meta = {k: recipe[k] for k in ["task_type", "metric", "target", "output_kind"]}
            meta.update(name=name, id_columns=["row_id"], output_column=recipe["target"],
                output_columns=["row_id", recipe["target"]], train_rows=10, test_rows=2,
                task_sha256=reference.sha(case / "task.md"),
                case_sha256={f"data/{p.name}": reference.sha(p) for p in (case / "data").iterdir()},
                evaluator_path="FORBIDDEN_EVALUATOR", raw_path="FORBIDDEN_RAW", class_labels=["a", "b"])
            cases.append({"case_directory": str(case), "metadata": meta})
        manifest = root / "manifest.json"; reference.write_json(manifest, {"cases": cases})
        args = type("Args", (), {"manifest": manifest, "output_root": root / "references",
                                "seconds": 10, "threads": 2, "memory_mb": 1024})()
        with redirect_stdout(io.StringIO()): reference.freeze(args)
        return args.output_root / "reference_plan.json"

    def test_freeze_strips_evaluator_and_raw_paths_without_loading_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pd, "read_csv", side_effect=AssertionError("freeze must not parse tables")):
                plan = self.synthetic_plan(Path(tmp))
            value = reference.read_plan(plan)
            self.assertFalse(value["evaluator_access"])
            self.assertNotIn("FORBIDDEN", plan.read_text())
            self.assertEqual(value["recipes"], reference.RECIPES)
            changed = Path(value["cases"]["appliances_energy"]["case_directory"]) / "data/train.csv"
            changed.write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                reference.verify_inputs(value["cases"]["appliances_energy"])

    def test_recipe_change_after_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.synthetic_plan(Path(tmp)); value = json.loads(plan.read_text())
            value["recipes"]["pricerunner_text"]["linear_svc"]["C"] = 20
            reference.write_json(plan, value)
            with self.assertRaisesRegex(ValueError, "changed"): reference.read_plan(plan)

    def test_temporal_split_has_past_only_day_gap_without_y(self):
        dates = pd.Series(pd.date_range("2020-01-01", periods=1500, freq="10min"))
        train, valid = reference._temporal_indices(dates)
        self.assertEqual(len(valid), 300)
        self.assertFalse(np.intersect1d(train, valid).size)
        self.assertLess(dates.iloc[train].max(), dates.iloc[valid].min() - pd.Timedelta(hours=24))

    def test_calendar_is_row_local_with_explicit_training_origin(self):
        X = pd.DataFrame({"date": ["2020-01-01 00:00:00", "2020-01-03 12:30:00"], "reading": [1., 2.]})
        before = X.copy(deep=True); origin = pd.Timestamp("2020-01-01", tz="UTC")
        a = reference._calendar(X, origin); b = reference._calendar(X.iloc[[1]], origin)
        pd.testing.assert_frame_equal(a.iloc[[1]], b)
        pd.testing.assert_frame_equal(X, before)
        self.assertEqual(a.calendar_hour.tolist(), [0., 12.])
        self.assertAlmostEqual(a.calendar_elapsed_days.iloc[1], 2 + 12.5 / 24)

    def test_zero_exit_without_prediction_is_retained_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.synthetic_plan(Path(tmp))
            args = type("Args", (), {"protocol": plan, "case": "appliances_energy"})()
            process = mock.Mock(); process.wait.return_value = 0
            with mock.patch.object(reference.subprocess, "Popen", return_value=process), redirect_stdout(io.StringIO()):
                self.assertEqual(reference.run(args), 1)
            receipt = json.loads((plan.parent / "runs/appliances_energy/harness_receipt.json").read_text())
            self.assertTrue(receipt["completed"]); self.assertFalse(receipt["passed"])
            self.assertFalse(receipt["prediction_usable"]); self.assertTrue(receipt["failure_retained"])
            self.assertFalse(receipt["outer_scored"])

    def test_timeout_does_not_accept_partial_artifacts_or_signal_other_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.synthetic_plan(Path(tmp)); args = type("Args", (), {"protocol": plan, "case": "pricerunner_text"})()
            process = mock.Mock(); process.pid = 123456
            process.wait.side_effect = [subprocess.TimeoutExpired("synthetic", 10), -15]
            with mock.patch.object(reference.subprocess, "Popen", return_value=process), \
                 mock.patch.object(reference.os, "killpg") as kill, redirect_stdout(io.StringIO()):
                self.assertEqual(reference.run(args), 1)
            kill.assert_called_once_with(123456, reference.signal.SIGTERM)
            receipt = json.loads((plan.parent / "runs/pricerunner_text/harness_receipt.json").read_text())
            self.assertEqual(receipt["status"], "timeout"); self.assertFalse(receipt["passed"])

    def test_launch_error_is_retained_as_completed_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.synthetic_plan(Path(tmp)); args = type("Args", (), {"protocol": plan, "case": "pricerunner_text"})()
            with mock.patch.object(reference.subprocess, "Popen", side_effect=OSError("synthetic launch error")), redirect_stdout(io.StringIO()):
                self.assertEqual(reference.run(args), 1)
            receipt = json.loads((plan.parent / "runs/pricerunner_text/harness_receipt.json").read_text())
            self.assertTrue(receipt["completed"]); self.assertFalse(receipt["passed"])
            self.assertIn("synthetic launch error", receipt["error"])

    def test_malformed_worker_result_is_retained_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.synthetic_plan(Path(tmp)); args = type("Args", (), {"protocol": plan, "case": "pricerunner_text"})()
            def fake_launch(*a, **kw):
                (plan.parent / "runs/pricerunner_text/worker_result.json").write_text("not valid JSON")
                p = mock.Mock(); p.wait.return_value = 0; return p
            with mock.patch.object(reference.subprocess, "Popen", side_effect=fake_launch), redirect_stdout(io.StringIO()):
                self.assertEqual(reference.run(args), 1)
            receipt = json.loads((plan.parent / "runs/pricerunner_text/harness_receipt.json").read_text())
            self.assertTrue(receipt["completed"]); self.assertFalse(receipt["passed"])
            self.assertIn("Invalid worker result", receipt["error"])


if __name__ == "__main__":
    unittest.main()
