"""Evidence classification checks; no models, data downloads, or source changes."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


PATH = Path(__file__).resolve().parents[1] / "scripts/summarize_external_errors.py"
SPEC = importlib.util.spec_from_file_location("external_error_summary", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EvidenceSummaryTests(unittest.TestCase):
    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_structured_timeout_not_misread_as_sandbox_error(self):
        category, basis, _ = MODULE.classify_failure(
            "timeout", 'FRANKEN_ISOLATION={"sandboxed": true, "reason": ""}',
            record={"worker_started": True})
        self.assertEqual(category, "timeout_memory")
        self.assertEqual(basis, "structured execution status")
        category, _, _ = MODULE.classify_failure("error", "Killed", record={"worker_started": True})
        self.assertEqual(category, "model_feature")  # SIGKILL is not proof of OOM.

    def test_successful_checkpoint_and_partial_refit_are_not_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = root / "runs/bike/task"
            self.write(task / "frankenml_runtime.json", {
                "status": "deadline_with_trained_checkpoint", "exit_code": 0,
                "submission_verified": True,
                "submission_provenance": {"verified": True, "full_refit_complete": False}})
            self.write(task / "frankenml_report.json", {
                "llm_enabled": False, "llm_usage": {"configured": False, "successful_calls": 0},
                "split": {"kind": "random", "duplicate_overlap": 0}})
            report = MODULE.Collector(root).collect()
            self.assertEqual(report["confirmed_failure_counts_by_category"], {})
            self.assertEqual(report["counts_by_kind"], {"observation": 2, "risk": 1, "limitation": 1})

    def test_result_pointer_discovers_ledger_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = root / "runs/otto/task"
            result = root / "results/otto/result.json"
            self.write(result, {"task_dir": {"path": str(task)}, "runtime": {"status": "completed", "exit_code": 0},
                                "checks": {"probabilities_in_unit_interval": False, "beats_train_prior": False}})
            ledger = task / "frankenml_runs/run123/trials.json"
            self.write(ledger, [{"status": "ok", "trial_id": "good"},
                                {"status": "timeout", "trial_id": "slow", "candidate": {"family": "catboost"},
                                 "execution": {"status": "timeout", "returncode": -9, "peak_rss_mb": 500},
                                 "error": "original exact message"}])
            report = MODULE.Collector(result).collect()
            failures = [f for f in report["findings"] if f["kind"] == "confirmed_failure"]
            self.assertEqual(len(failures), 2)
            trial = next(f for f in failures if f["category"] == "timeout_memory")
            self.assertEqual(trial["error"], "original exact message")
            self.assertEqual(trial["evidence"], [{"path": str(ledger), "json_pointer": "/1"}])
            self.assertEqual(trial["family"], "catboost")
            self.assertIn(str(ledger), report["json_evidence_files"])
            self.assertEqual(len(report["cases"]), 1)

    def test_loader_failure_and_malformed_evidence_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = root / "runs/adult/task"
            self.write(root / "results/adult/result.json", {
                "task_dir": {"path": str(task)}, "returncode": 1, "checks": {}})
            task.mkdir(parents=True)
            (task.parent / "launch.log").write_text(
                'Traceback (most recent call last):\n  File "frankenml_data.py", line 241, in _output_contract\n'
                "ValueError: Declared positive class is absent\n")
            (task / "frankenml_runtime.json").write_text('{"partial":')
            report = MODULE.Collector(root).collect()
            failures = [f for f in report["findings"] if f["kind"] == "confirmed_failure"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["category"], "parser_load")
            self.assertEqual(failures[0]["exception_names"], ["ValueError"])
            self.assertTrue(any(f["category"] == "collection" for f in report["findings"]))

    def test_missing_evidence_never_claims_model_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = MODULE.Collector(temp).collect()
            self.assertFalse(report["confirmed_failure_counts_by_category"])
            self.assertEqual(report["counts_by_kind"], {"unknown": 1})

    def test_external_runner_error_and_offline_scope_without_engine_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write(root / "results/wholesale/result.json", {
                "checks": {"requested_metric_matches": False, "ids_and_order": False},
                "metadata": {"split": {"kind": "feature_group_random_without_labels"}},
                "evaluation_error": "FileNotFoundError: submission.csv",
                "llm_mode": "disabled_no_organizer_credentials", "report": {}, "runtime": {}})
            report = MODULE.Collector(root).collect()
            self.assertTrue(any(f["category"] == "llm_scope" and f["kind"] == "limitation" for f in report["findings"]))
            self.assertTrue(any(f.get("error") == "FileNotFoundError: submission.csv" for f in report["findings"]))
            self.assertTrue(any(f["category"] == "validation_strategy" for f in report["findings"]))

    def test_unsupported_unsupervised_loader_is_primary_missing_csv_is_symptom(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = root / "runs/wholesale/task"
            self.write(root / "results/wholesale/result.json", {
                "task_dir": {"path": str(task)}, "returncode": 1,
                "metadata": {"task_type": "clustering", "target": None, "metric": "silhouette"},
                "evaluation_error": "FileNotFoundError: submission.csv", "checks": {"submission_verified": False}})
            task.mkdir(parents=True)
            (task.parent / "launch.log").write_text(
                'Traceback (most recent call last):\n  File "frankenml_data.py", line 197, in _infer_target\n'
                'ValueError: Cannot infer a unique target from dictionary or train/test difference: [].\n')
            report = MODULE.Collector(root).collect()
            primary = report["cases"][0]["primary_failure"]
            self.assertEqual(primary["reason_code"], "unsupervised_task_requires_target_in_loader")
            self.assertEqual(primary["source_location"]["line"], 197)
            missing = next(f for f in report["findings"] if f.get("error") == "FileNotFoundError: submission.csv")
            self.assertEqual(missing["failure_role"], "downstream_symptom")
            self.assertEqual(report["primary_case_failure_counts_by_reason"], {"unsupervised_task_requires_target_in_loader": 1})

    def test_snapshot_removes_raw_profile_rows_and_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = root / "runs/bike/task"
            self.write(root / "results/bike/result.json", {"task_dir": {"path": str(task)},
                       "runtime": {"status": "completed", "exit_code": 0}, "checks": {}})
            ledger = task / "frankenml_runs/run1/trials.json"
            self.write(ledger, [{"trial_id": "t1", "status": "failed", "error": "RMSLE requires nonnegative targets and predictions.",
                                "execution": {"status": "ok", "returncode": 0}, "training_completed": True}])
            profile = ledger.parent / "profile.json"
            self.write(profile, {"n_train": 500, "feature_sample_records": [{"private_feature": "raw row"}]})
            report = MODULE.Collector(root).collect()
            self.assertEqual(report["findings"][0]["status"], "failed")
            manifest = MODULE.snapshot_evidence(report, root / "evidence")
            saved_profile = Path(manifest["files"][str(profile)]["snapshot_path"])
            self.assertEqual(json.loads(saved_profile.read_text()), {"n_train": 500})
            self.assertEqual(json.loads(profile.read_text())["feature_sample_records"], [{"private_feature": "raw row"}])
            self.assertEqual(report["findings"][0]["evidence"][0]["original_path"], str(ledger))
            self.assertTrue(Path(report["findings"][0]["evidence"][0]["path"]).is_file())
            again = MODULE.Collector(root).collect()
            self.assertEqual(len(again["cases"]), 1)
            self.assertEqual(again["confirmed_failure_counts_by_category"], report["confirmed_failure_counts_by_category"])


if __name__ == "__main__":
    unittest.main()
