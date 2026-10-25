"""Continuation contracts with synthetic receipts and mocked children; no fits."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import resume_v18_full_budget as resume


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "comparison_plan.json"
        self.protocol = self.root / "protocol.json"
        self.protocol.write_text('{"synthetic_protocol":true}\n')
        self.execution = {"archive": str(self.root / "unused_archive.zip"), "archive_sha256": "sealed_archive"}
        self.plan = {"cases": [f"case_{i}" for i in range(6)], "settings": copy.deepcopy(resume.runner.SETTINGS),
            "executor_protocol": str(self.protocol), "executor_protocol_sha256": resume.runner.executor.digest(self.protocol),
            "archive_sha256": "sealed_archive", "dependency_sha256": {"frozen_runner": "sealed_source"},
            "provider": {"model": "synthetic_model", "provider_headers": "synthetic_provider"}}
        self.path.write_text(json.dumps(self.plan))
        (self.root / "suite_interrupted.json").write_text('{"cause":"synthetic_dispatcher_stop"}\n')
        (self.root / "evaluator.npz").write_bytes(b"forbidden evaluator sentinel")

    def complete(self, case, mode, code=0, harness=True):
        directory = self.root / "runs" / mode / case
        directory.mkdir(parents=True, exist_ok=True)
        common = {"completed": True, "protocol_sha256": self.plan["executor_protocol_sha256"],
            "case": case, "mode": mode, "archive_sha256": "sealed_archive", "outer_labels_opened": False}
        sha = None
        if code == 0:
            prediction = directory / "task" / "submission.csv"
            prediction.parent.mkdir()
            prediction.write_text("row_id,prediction\nsynthetic_id,0.5\n")
            sha = resume.runner.executor.digest(prediction)
        write = resume.runner.executor.write_json
        write(directory / "result.json", {**common, "returncode": code, "submission_sha256": sha,
                                           "passed_pre_outer": code == 0})
        write(directory / "prediction_freeze.json", {**common, "submission_sha256": sha})
        write(directory / "launch.json", {"case": case, "mode": mode, "settings": self.plan["settings"],
            "cpus": resume.runner.CPUS[mode], "protocol_sha256": self.plan["executor_protocol_sha256"],
            "archive_sha256": "sealed_archive"})
        if harness:
            row = resume.runner.origin_receipt(self.protocol, self.execution, case, mode)
            write(directory / "harness_receipt.json", resume.runner.harness_origin(self.path, self.plan, row, case, mode))
        return directory

    def first_pair(self, code=0):
        for mode in resume.runner.MODES:
            self.complete("case_0", mode, code=code)

    def invoke(self, popen):
        original = Path.read_bytes
        def guarded(path):
            if path.name == "evaluator.npz":
                raise AssertionError("Outer evaluator must not be opened by continuation")
            return original(path)
        with patch.object(resume.runner, "verify", return_value=(self.plan, self.execution)), \
             patch.object(resume.runner.executor, "provider_identity", return_value=self.plan["provider"]), \
             patch.object(resume.subprocess, "Popen", side_effect=popen), \
             patch.object(resume.runner, "evaluate", side_effect=AssertionError("No evaluation in continuation")), \
             patch.object(Path, "read_bytes", guarded), redirect_stdout(io.StringIO()):
            return resume.resume(self.path)

    def test_completed_prefix_verified_with_exact_hashes_and_launch(self):
        self.first_pair()
        done, pending = resume.completed_prefix(self.path, self.plan, self.execution)
        self.assertEqual([(r["case"], r["mode"]) for r in done], [("case_0", m) for m in resume.runner.MODES])
        self.assertEqual(pending, self.plan["cases"][1:])
        self.assertTrue(all(r["source"] == "verified_completed_prefix_not_repeated" for r in done))

    def test_partial_pair_is_never_retried(self):
        self.complete("case_0", "offline")
        with patch.object(resume.subprocess, "Popen") as process:
            with self.assertRaises((ValueError, FileNotFoundError)):
                resume.completed_prefix(self.path, self.plan, self.execution)
            process.assert_not_called()

    def test_log_without_receipts_is_a_partial_attempt(self):
        (self.root / "driver_case_0_offline.log").write_text("started without completion")
        with self.assertRaises((ValueError, FileNotFoundError)):
            resume.completed_prefix(self.path, self.plan, self.execution)

    def test_complete_pair_after_untouched_case_is_rejected(self):
        for mode in resume.runner.MODES:
            self.complete("case_1", mode)
        with self.assertRaisesRegex(ValueError, "manifest order"):
            resume.completed_prefix(self.path, self.plan, self.execution)

    def test_changed_prediction_rejected_before_launch(self):
        self.first_pair()
        prediction = self.root / "runs/offline/case_0/task/submission.csv"
        prediction.write_text("row_id,prediction\nsynthetic_id,0.9\n")
        with self.assertRaisesRegex(ValueError, "prediction changed"):
            resume.completed_prefix(self.path, self.plan, self.execution)

    def test_changed_source_settings_cpu_and_harness_rejected(self):
        self.first_pair()
        directory = self.root / "runs/offline/case_0"
        launch = directory / "launch.json"
        original = json.loads(launch.read_text())
        for key, value in (("archive_sha256", "changed"), ("settings", {"seconds": 1}),
                           ("cpus", "8-15"), ("protocol_sha256", "changed")):
            with self.subTest(key=key):
                launch.write_text(json.dumps({**original, key: value}))
                with self.assertRaisesRegex(ValueError, "launch differs"):
                    resume.completed_prefix(self.path, self.plan, self.execution)
        launch.write_text(json.dumps(original))
        (directory / "harness_receipt.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "completion receipt"):
            resume.completed_prefix(self.path, self.plan, self.execution)

    def test_failed_but_completed_prefix_is_preserved_without_retry(self):
        self.first_pair(code=2)
        done, pending = resume.completed_prefix(self.path, self.plan, self.execution)
        self.assertEqual([r["returncode"] for r in done], [2, 2])
        self.assertEqual(len(pending), 5)

    def test_provider_change_fails_before_process_launch(self):
        self.first_pair()
        with patch.object(resume.runner, "verify", return_value=(self.plan, self.execution)), \
             patch.object(resume.runner.executor, "provider_identity", return_value={"model": "different"}), \
             patch.object(resume.subprocess, "Popen") as process:
            with self.assertRaisesRegex(ValueError, "Provider differs"):
                resume.resume(self.path)
            process.assert_not_called()

    def test_frozen_dependency_rejection_is_not_bypassed(self):
        with patch.object(resume.runner, "verify", side_effect=ValueError("Frozen dependency changed")), \
             patch.object(resume.subprocess, "Popen") as process:
            with self.assertRaisesRegex(ValueError, "Frozen dependency"):
                resume.resume(self.path)
            process.assert_not_called()

    def test_missing_interruption_or_prior_evaluation_blocks_resume(self):
        self.first_pair()
        (self.root / "suite_interrupted.json").unlink()
        with self.assertRaisesRegex(ValueError, "Document the dispatcher"):
            self.invoke(lambda *args, **kwargs: self.fail("Child launched"))
        (self.root / "evaluation_started.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Finished or evaluated"):
            self.invoke(lambda *args, **kwargs: self.fail("Child launched"))

    def test_existing_resume_receipt_blocks_repeat(self):
        self.first_pair()
        (self.root / "suite_resumed.json").write_text('{"immutable":true}')
        with self.assertRaises(FileExistsError):
            self.invoke(lambda *args, **kwargs: self.fail("Child launched"))

    def fake_launcher(self, omit_last_receipt=False, failed_case=None):
        calls, waits, owner = [], [], self
        def popen(command, **kwargs):
            case = command[command.index("--case") + 1]
            mode = command[command.index("--mode") + 1]
            self.assertEqual(command[command.index("--cpus") + 1], resume.runner.CPUS[mode])
            self.assertEqual(Path(command[1]), Path(resume.runner.__file__).resolve())
            self.assertEqual(command[2], "run")
            self.assertEqual(Path(command[command.index("--protocol") + 1]), self.path)
            self.assertNotEqual(case, "case_0")
            if mode == "offline":
                self.assertEqual(len(calls), len(waits), "New pair started before both prior exits")
            calls.append((case, mode))
            class Child:
                def wait(self):
                    self_case = owner.plan["cases"].index(case)
                    owner.assertEqual(len(calls), self_case * 2, "Both modes must start before the first wait")
                    waits.append((case, mode))
                    code = 2 if case == failed_case else 0
                    owner.complete(case, mode, code=code,
                                   harness=not (omit_last_receipt and case == "case_5" and mode == "adaptive"))
                    return code
            return Child()
        return popen, calls, waits

    def test_only_suffix_pairs_launch_and_original_twelve_receipt_barrier_passes(self):
        self.first_pair()
        original_bytes = (self.root / "runs/offline/case_0/result.json").read_bytes()
        popen, calls, waits = self.fake_launcher()
        self.assertEqual(self.invoke(popen), 0)
        expected = [(case, mode) for case in self.plan["cases"][1:] for mode in resume.runner.MODES]
        self.assertEqual(calls, expected)
        self.assertEqual(waits, expected)
        self.assertEqual((self.root / "runs/offline/case_0/result.json").read_bytes(), original_bytes)
        result = json.loads((self.root / "continuation_finished.json").read_text())
        self.assertEqual(len(result["completed"]), 12)
        self.assertTrue(result["all_twelve_receipts_verified"])
        self.assertFalse(result["outer_labels_opened"])
        self.assertFalse((self.root / "evaluation_started.json").exists())

    def test_missing_twelfth_harness_never_writes_finished(self):
        self.first_pair()
        popen, calls, waits = self.fake_launcher(omit_last_receipt=True)
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.invoke(popen)
        self.assertEqual(len(waits), 10)
        self.assertFalse((self.root / "continuation_finished.json").exists())
        self.assertFalse((self.root / "evaluation_started.json").exists())

    def test_failed_completed_suffix_is_not_retried_or_excluded(self):
        self.first_pair()
        popen, calls, waits = self.fake_launcher(failed_case="case_2")
        self.assertEqual(self.invoke(popen), 1)
        self.assertEqual(len(calls), 10)
        result = json.loads((self.root / "continuation_finished.json").read_text())
        self.assertTrue(result["all_twelve_receipts_verified"])
        self.assertEqual(sum(r["returncode"] == 2 for r in result["completed"]), 2)


if __name__ == "__main__":
    unittest.main()
