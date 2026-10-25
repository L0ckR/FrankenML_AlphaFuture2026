"""Metadata-only queue admission. No actual child, provider, model or labels."""
import copy
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/queue_v26_comparison.py"
SPEC = importlib.util.spec_from_file_location("v26_queue_test_module", SCRIPT)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class IdentityTests(unittest.TestCase):
    def test_proc_stat_comm_parentheses_start_ticks_and_zombie(self):
        # /proc comm can itself contain ')' and spaces. Starttime is field22.
        tail = ["S"] + ["0"] * 18 + ["123456"] + ["0"] * 5
        stat = "73 (process ) with spaces) " + " ".join(tail)
        with patch.object(Path, "read_text", return_value=stat):
            self.assertEqual(m.identity(73), {"pid": 73, "start_ticks": "123456"})
        with patch.object(Path, "read_text", return_value=stat.replace(") S ", ") Z ")):
            self.assertIsNone(m.identity(73))
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.assertIsNone(m.identity(73))

    def test_pid_reuse_is_not_the_registered_process(self):
        recorded = {"pid": 73, "start_ticks": "100"}
        with patch.object(m, "identity", return_value={"pid": 73, "start_ticks": "101"}):
            self.assertFalse(m.alive(recorded))
        with patch.object(m, "identity", return_value=recorded):
            self.assertTrue(m.alive(recorded))
        self.assertFalse(m.alive(None))


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old = self.root / "old"
        self.new = self.root / "new"
        self.prior = self.old / "comparison_plan.json"
        self.protocol = self.new / "comparison_plan.json"
        self.runner = self.root / "frozen_runner.py"
        self.runner.write_text("# Synthetic runner identity only; never executed.\n")
        self.secret = "SYNTHETIC_PRIVATE_VALUE_DO_NOT_PERSIST"
        self.credentials = self.root / "private.env"
        self.credentials.write_text("TEST_KEY=" + self.secret + "\n")
        self.jobs = [{"arm": "old_a" if i < 4 else "old_b", "case": "case_" + str(i % 4),
                      "batch": i // 2} for i in range(8)]
        write(self.prior, {"schedule": self.jobs})
        write(self.protocol, {"schedule": [{"attempt": i} for i in range(16)]})
        self.old_process = {"pid": 987654321, "start_ticks": "1"}
        self.launch_record = self.old / "detached_launch_000.json"
        write(self.launch_record, {"plan_sha256": m.sha(self.prior), "process": self.old_process})
        self.job_record = self.old / "launch_records" / "old_a__case_0.json"
        write(self.job_record, {"plan_sha256": m.sha(self.prior), "job": self.jobs[0],
                                "process": {"pid": 987654320, "start_ticks": "2"}})
        write(self.old / "all_phase_completed.json", {
            "all_phase_attempts_completed": True, "attempt_count": 8})
        for job in self.jobs:
            write(self.receipt(job), {"completed": True, "job": job,
                "plan_sha256": m.sha(self.prior), "passed": False})
        self.args = SimpleNamespace(protocol=self.protocol, prior=self.prior,
                                    credentials_env_file=self.credentials)
        self.runner_patch = patch.object(m, "RUNNER", self.runner)
        self.runner_patch.start()
        self.addCleanup(self.runner_patch.stop)
        self.register()

    def tearDown(self):
        self.tmp.cleanup()

    def receipt(self, job):
        return self.old / "runs" / job["arm"] / job["case"] / "harness_receipt.json"

    def register(self):
        write(self.new / "queued_launch.json", {
            "process": m.identity(os.getpid()), "plan_sha256": m.sha(self.protocol),
            "prior_plan_sha256": m.sha(self.prior), "runner_sha256": m.sha(self.runner),
            "queue_source_sha256": m.sha(SCRIPT), "prior_protocol": str(self.prior)})

    def assert_no_private_output(self):
        for path in self.new.iterdir():
            if path.is_file():
                self.assertNotIn(self.secret, path.read_text(), path.name)

    def test_all_eight_terminal_failures_count_as_completed_without_quality_read(self):
        # Failure receipts are terminal evidence; they must not be silently retried.
        with patch.object(m, "alive", return_value=False):
            self.assertTrue(m.prior_ready(self.prior))

    def test_registered_supervisor_or_job_still_alive_blocks_even_with_all_receipts(self):
        for active_pid in (self.old_process["pid"], 987654320):
            with self.subTest(active_pid=active_pid), patch.object(m, "alive",
                    side_effect=lambda row: row is not None and row["pid"] == active_pid):
                self.assertFalse(m.prior_ready(self.prior))

    def test_dead_predecessor_requires_completion_marker_and_every_receipt(self):
        marker = self.old / "all_phase_completed.json"
        marker.unlink()
        with patch.object(m, "alive", return_value=False), self.assertRaises(ValueError):
            m.prior_ready(self.prior)
        write(marker, {"all_phase_attempts_completed": True, "attempt_count": 8})
        self.receipt(self.jobs[-1]).unlink()
        with patch.object(m, "alive", return_value=False), self.assertRaises(FileNotFoundError):
            m.prior_ready(self.prior)

    def test_each_terminal_receipt_identity_and_completion_is_required(self):
        path = self.receipt(self.jobs[-1])
        original = m.read(path)
        for change in ({"completed": False}, {"plan_sha256": "different"},
                       {"job": self.jobs[0]}):
            with self.subTest(change=change):
                write(path, {**original, **change})
                with patch.object(m, "alive", return_value=False), self.assertRaises(ValueError):
                    m.prior_ready(self.prior)
        write(path, original)

    def test_marker_supervisor_and_job_plan_mismatches_fail_closed(self):
        for path, change in ((self.old / "all_phase_completed.json", {"attempt_count": 7}),
                (self.launch_record, {"plan_sha256": "wrong"}),
                (self.job_record, {"plan_sha256": "wrong"}),
                (self.job_record, {"job": {"arm": "unregistered", "case": "unknown"}})):
            original = m.read(path)
            with self.subTest(path=path.name):
                write(path, {**original, **change})
                with patch.object(m, "alive", return_value=False), self.assertRaises(ValueError):
                    m.prior_ready(self.prior)
                write(path, original)

    def test_no_registered_predecessor_cannot_be_assumed_finished(self):
        self.launch_record.unlink()
        with self.assertRaises(ValueError):
            m.prior_ready(self.prior)

    def test_worker_is_bound_to_actual_pid_starttime_and_all_source_hashes(self):
        path = self.new / "queued_launch.json"
        original = m.read(path)
        changes = [{key: "wrong"} for key in ("plan_sha256", "prior_plan_sha256",
                                              "runner_sha256", "queue_source_sha256")]
        changes.append({"process": {**original["process"], "start_ticks": "reused"}})
        for change in changes:
            with self.subTest(change=change):
                write(path, {**original, **change})
                with patch.object(m.subprocess, "run") as child, self.assertRaises(ValueError):
                    m.queue(self.args)
                child.assert_not_called()
        write(path, original)

    def test_waits_bounded_intervals_then_launches_once_after_exclusive_attempt(self):
        def child(command, **kwargs):
            self.assertTrue((self.new / "queue_attempt_started.json").is_file())
            self.assertEqual(command[2], "launch")
            self.assertEqual(command[command.index("--protocol") + 1], str(self.protocol))
            self.assertNotIn(self.secret, " ".join(command))
            return SimpleNamespace(returncode=0, stdout=self.secret, stderr=self.secret)
        with patch.object(m, "prior_ready", side_effect=[False, False, True]) as barrier, \
                patch.object(m.time, "sleep") as sleep, \
                patch.object(m.subprocess, "run", side_effect=child) as launch:
            m.queue(self.args)
        self.assertEqual(barrier.call_count, 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(30,), (30,)])
        self.assertEqual(launch.call_count, 1)
        self.assertTrue(m.read(self.new / "queue_completed.json")["comparison_launched"])
        self.assert_no_private_output()
        with patch.object(m.subprocess, "run") as again, self.assertRaises(ValueError):
            m.queue(self.args)
        again.assert_not_called()

    def test_every_attempt_or_terminal_marker_forbids_reinvocation(self):
        for name in ("queue_attempt_started.json", "queue_completed.json", "queue_failed.json"):
            with self.subTest(name=name):
                path = self.new / name
                write(path, {})
                with patch.object(m.subprocess, "run") as child, self.assertRaises(ValueError):
                    m.queue(self.args)
                child.assert_not_called()
                path.unlink()

    def test_failed_launcher_retained_and_never_retried_or_raw_logged(self):
        result = SimpleNamespace(returncode=1, stdout=self.secret, stderr=self.secret)
        with patch.object(m, "prior_ready", return_value=True), \
                patch.object(m.subprocess, "run", return_value=result) as child, self.assertRaises(RuntimeError):
            m.queue(self.args)
        self.assertEqual(child.call_count, 1)
        self.assertFalse(m.read(self.new / "queue_failed.json")["automatic_retry"])
        self.assertIsNone(m.read(self.new / "queue_failed.json")["comparison_launched"])
        self.assert_no_private_output()
        with patch.object(m.subprocess, "run") as child, self.assertRaises(ValueError):
            m.queue(self.args)
        child.assert_not_called()

    def test_exception_message_does_not_escape_into_inherited_queue_log(self):
        with patch.object(m, "prior_ready", side_effect=RuntimeError(self.secret)), \
                patch.object(m.subprocess, "run") as child, self.assertRaises(RuntimeError) as caught:
            m.queue(self.args)
        self.assertNotIn(self.secret, str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)
        self.assert_no_private_output()
        child.assert_not_called()

    def test_registration_persists_identity_before_releasing_worker_lock(self):
        (self.new / "queued_launch.json").unlink()
        real_flock = m.fcntl.flock
        locks = []
        def lock(fd, flags):
            locks.append((fd, flags))
            return real_flock(fd, flags)
        def spawn(command, **kwargs):
            self.assertEqual(command[2], "worker")
            self.assertTrue(kwargs["start_new_session"])
            self.assertGreaterEqual(len(locks), 2)
            self.assertFalse((self.new / "queued_launch.json").exists())
            return SimpleNamespace(pid=os.getpid())
        with patch.object(m.fcntl, "flock", side_effect=lock), \
                patch.object(m.subprocess, "Popen", side_effect=spawn) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            m.launch(self.args)
        self.assertEqual(child.call_count, 1)
        record = m.read(self.new / "queued_launch.json")
        self.assertEqual(record["process"], m.identity(os.getpid()))
        self.assertFalse(record["credentials_saved"])
        self.assertEqual(record["queue_source_sha256"], m.sha(SCRIPT))
        self.assert_no_private_output()
        with patch.object(m.subprocess, "Popen") as again, self.assertRaises(ValueError):
            m.launch(self.args)
        again.assert_not_called()


if __name__ == "__main__":
    unittest.main()
