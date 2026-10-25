"""Tiny process-only supervision contracts: no ML models, API or task data."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import frankenml_sandbox as sandbox


@unittest.skipUnless(os.name == "posix", "Process-group supervision requires POSIX")
class ProcessHandleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.handles = []

    def tearDown(self):
        for handle in self.handles:
            handle.cancel()
            self.assertTrue(handle.wait(3), "Test subprocess was not drained")
        self.temp.cleanup()

    def start(self, code, seconds=3, **kwargs):
        handle = sandbox.start_process(
            [sys.executable, "-B", "-c", code], self.directory, ROOT / "src",
            deadline=time.monotonic() + seconds, threads=1,
            memory_mb=kwargs.pop("memory_mb", 256), **kwargs)
        self.handles.append(handle)
        return handle

    def result(self, handle):
        self.assertTrue(handle.wait(4), handle.poll())
        return handle.collect()

    def test_nonblocking_poll_and_exactly_once_collection(self):
        handle = self.start("import time; print('ready', flush=True); time.sleep(.35)")
        self.assertFalse(handle.poll()["done"])
        self.assertIsNone(handle.collect())
        before = time.monotonic()
        for _ in range(20):
            json.dumps(handle.poll(), allow_nan=False)
        self.assertLess(time.monotonic() - before, .15)
        result = self.result(handle)
        self.assertEqual(result["status"], "ok")
        self.assertIn("ready", result["stdout_tail"])
        self.assertTrue(handle.poll()["collected"])
        with self.assertRaisesRegex(RuntimeError, "already collected"):
            handle.collect()
        self.assertFalse(handle.cancel())

    def test_absolute_deadline_enforced_without_owner_polling(self):
        handle = self.start("import time; time.sleep(20)", seconds=.2)
        self.assertTrue(handle.wait(2))
        result = handle.collect()
        self.assertEqual(result["status"], "timeout")
        self.assertIsNotNone(result["returncode"])
        self.assertLess(result["elapsed_seconds"], 1.5)

    def test_expired_deadline_never_starts_a_process(self):
        with patch.object(sandbox.subprocess, "Popen") as launch:
            result = self.result(self.start("raise AssertionError", seconds=-1))
        launch.assert_not_called()
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["returncode"])

    def test_invalid_deadline_rejected_before_launch(self):
        for deadline in (True, float("nan"), float("inf"), "soon"):
            with self.subTest(deadline=deadline), patch.object(sandbox.subprocess, "Popen") as launch:
                with self.assertRaises(ValueError):
                    sandbox.start_process([], self.directory, ROOT / "src", deadline=deadline,
                                          threads=1, memory_mb=256)
                launch.assert_not_called()

    def test_launch_failure_has_collectable_legacy_result(self):
        handle = sandbox.start_process([str(self.directory / "not-executable")],
                                       self.directory, ROOT / "src", deadline=time.monotonic()+1,
                                       threads=1, memory_mb=256)
        self.handles.append(handle)
        result = self.result(handle)
        self.assertEqual(result["status"], "error")
        self.assertIn("not-executable", result["stderr_tail"])

    def test_stdout_stderr_are_drained_and_bounded(self):
        result = self.result(self.start(
            "import os; os.write(1,b'x'*250000+b'OUT-END'); os.write(2,b'y'*250000+b'ERR-END')"))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["stdout_tail"]), 16384)
        self.assertEqual(len(result["stderr_tail"]), 16384)
        self.assertTrue(result["stdout_tail"].endswith("OUT-END"))
        self.assertTrue(result["stderr_tail"].endswith("ERR-END"))

    def test_output_file_limit_is_separate_from_pipe_tail(self):
        output = self.directory / "bounded.bin"
        result = self.result(self.start(
            "from pathlib import Path; import time; Path('bounded.bin').write_bytes(b'x'*10000); time.sleep(20)",
            output_path=output, max_output_bytes=1024))
        self.assertEqual(result["status"], "output_limit")

    def test_short_child_cannot_bypass_final_output_file_check(self):
        output = self.directory / "bounded.bin"
        result = self.result(self.start(
            "from pathlib import Path; Path('bounded.bin').write_bytes(b'x'*10000)",
            output_path=output, max_output_bytes=1024))
        self.assertEqual(result["status"], "output_limit")

    def test_supervisor_setup_failure_still_reaps_child_and_reports_error(self):
        with patch.object(sandbox.selectors, "DefaultSelector", side_effect=OSError("synthetic selector error")):
            handle = self.start("import time; time.sleep(20)")
            result = self.result(handle)
        self.assertEqual(result["status"], "error")
        self.assertIn("synthetic selector error", result["stderr_tail"])
        with self.assertRaises(ProcessLookupError):
            os.kill(handle.pid, 0)

    def test_normal_leader_exit_does_not_leave_its_pipe_free_child_running(self):
        code = ("import subprocess,sys; p=subprocess.Popen([sys.executable,'-c',"
                "'import time; time.sleep(20)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
                "print(p.pid,flush=True)")
        result = self.result(self.start(code))
        self.assertEqual(result["status"], "ok")
        child_pid = int(result["stdout_tail"].strip())
        # A reparented dead child may briefly remain a zombie until init reaps
        # it. It must not remain an executing process after collection.
        until = time.monotonic() + 1
        while time.monotonic() < until:
            try:
                state = Path(f"/proc/{child_pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == "Z":
                break
            time.sleep(.01)
        else:
            self.fail("Owned child survived normal leader exit")

    def test_cancel_drains_only_owned_process_group(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"],
                                     start_new_session=True)
        try:
            handle = self.start("import time; print('started', flush=True); time.sleep(20)")
            self.assertTrue(handle.cancel())
            self.assertFalse(handle.cancel())
            result = self.result(handle)
            self.assertEqual(result["status"], "cancelled")
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=2)

    def test_aggregate_child_rss_triggers_memory_limit(self):
        code = ("import subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c',"
                "'import time; x=bytearray(45*1024*1024); time.sleep(20)']); "
                "time.sleep(20)")
        result = self.result(self.start(code, memory_mb=35))
        self.assertEqual(result["status"], "memory_limit")
        self.assertGreater(result["peak_rss_mb"], 35)

    def test_proc_fallback_still_measures_rss(self):
        with patch.object(sandbox, "_psutil", None):
            result = self.result(self.start("import time; time.sleep(.15)"))
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["peak_rss_mb"], 0)

    def test_namespace_monitor_id_is_not_used_as_public_kill_id(self):
        monitored = []
        def tree(pid):
            monitored.append(pid)
            return 0, {987654321}
        real_kill = os.kill
        with patch.object(sandbox, "_proc_self_pid", return_value=os.getpid()+100000), \
             patch.object(sandbox, "_direct_proc_children", side_effect=[{11}, {11, 987654321}]), \
             patch.object(sandbox, "_process_tree", side_effect=tree), \
             patch.object(sandbox.os, "kill", wraps=real_kill) as kill:
            handle = self.start("import time; time.sleep(20)", seconds=.15)
            self.assertEqual(self.result(handle)["status"], "timeout")
        self.assertIn(987654321, monitored)
        self.assertNotIn(987654321, [call.args[0] for call in kill.call_args_list])

    def test_owner_callback_and_legacy_result_format(self):
        owner = threading.get_ident()
        calls = []
        def callback(value):
            self.assertEqual(threading.get_ident(), owner)
            calls.append(value)
        result = sandbox._run_process(
            [sys.executable, "-c", "import time,sys; print('FRANKEN_ISOLATION={\"sandboxed\": true}',file=sys.stderr); time.sleep(.3)"],
            self.directory, ROOT / "src", 2, 1, 256, on_poll=callback)
        self.assertTrue(calls)
        self.assertEqual(set(result), {"status", "returncode", "elapsed_seconds", "peak_rss_mb",
                                       "stdout_tail", "stderr_tail", "sandboxed"})
        self.assertTrue(result["sandboxed"])

    def test_slow_owner_callback_does_not_delay_deadline_supervision(self):
        snapshots = []
        def callback(value):
            snapshots.append(value)
            time.sleep(.45)
        result = sandbox._run_process([sys.executable, "-c", "import time; time.sleep(20)"],
            self.directory, ROOT / "src", .2, 1, 256, on_poll=callback)
        self.assertTrue(snapshots)
        self.assertEqual(result["status"], "timeout")
        self.assertLess(result["elapsed_seconds"], .5)

    def test_callback_exception_cancels_and_reaps_before_reraise(self):
        pids = []
        def callback(value):
            pids.append(value["pid"])
            raise LookupError("synthetic callback")
        with self.assertRaisesRegex(LookupError, "synthetic callback"):
            sandbox._run_process([sys.executable, "-c", "import time; time.sleep(20)"],
                self.directory, ROOT / "src", 3, 1, 256, on_poll=callback)
        self.assertTrue(pids)
        with self.assertRaises(ProcessLookupError):
            os.kill(pids[0], 0)

    def test_worker_preflight_fails_closed_before_launch(self):
        with patch.object(sandbox, "_landlock_abi", return_value=(0, "synthetic unavailable")), \
             patch.object(sandbox.subprocess, "Popen") as launch:
            handle = sandbox.start_worker(self.directory / "request.json", self.directory,
                ROOT / "src", 2, 1, 256, generated_code=True)
            self.handles.append(handle)
            result = self.result(handle)
        launch.assert_not_called()
        self.assertEqual(result["status"], "sandbox_unavailable")

    def test_worker_wrapper_uses_saved_request_and_owner_callback(self):
        package = self.directory / "package"
        package.mkdir()
        (package / "frankenml_worker.py").write_text(
            "import json,os,sys,time\n"
            "with open(sys.argv[1]) as stream: value=json.load(stream)\n"
            "print(value['message'], flush=True)\n"
            "print(os.environ['FRANKEN_REQUIRE_SANDBOX'], flush=True)\n"
            "time.sleep(.2)\n")
        request = self.directory / "request.json"
        request.write_text('{"message":"fake worker only"}')
        calls = []
        result = sandbox.run_worker(request, self.directory, package, 2, 1, 256,
                                    on_poll=calls.append)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["stdout_tail"].splitlines(), ["fake worker only", "0"])
        self.assertTrue(calls)

    def test_worker_absolute_deadline_may_only_shorten_allowance(self):
        request = self.directory / "request.json"
        with patch.object(sandbox, "start_process") as start:
            now = time.monotonic()
            sandbox.start_worker(request, self.directory, ROOT / "src", 1, deadline=now + 20)
            self.assertLess(start.call_args.kwargs["deadline"], now + 2)
            sandbox.start_worker(request, self.directory, ROOT / "src", 20, deadline=now + .1)
            self.assertEqual(start.call_args.kwargs["deadline"], now + .1)


if __name__ == "__main__":
    unittest.main()
