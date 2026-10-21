"""Focused safety/runtime tests; HTTP fixtures never contact a real LLM.

Run from the project root:
    python -B -m unittest discover -s tests -p test_sandbox_llm.py -v

Planner tests replace both the environment and HTTP transport. Linux feature
tests execute the actual seccomp sandbox. Run this suite before or after timed
benchmarks, since the process-cleanup test briefly allocates 140 MiB.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error

from frankenml.llm import Planner, validate_feature_code
from frankenml.sandbox import _run_process, run_worker, transform_features_isolated


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FAKE_SECRET = "unit-test-secret-never-transmitted"
FAKE_ENV = {
    "OPENAI_API_KEY": FAKE_SECRET,
    "OPENAI_MODEL": "organizer-unit-test-alias",
    "OPENAI_BASE_URL": "https://unit.invalid/v1",
    "FRANKEN_LLM_MAX_CALLS": "3",
    "FRANKEN_LLM_MAX_TOKENS": "8000",
    "FRANKEN_LLM_REQUEST_TOKENS": "512",
}
CANDIDATE = {"family": "linear", "params": {"C": 2.0}, "features": {},
             "hypothesis": "Unit fixture, not an empirical model result"}
FEATURE_CODE = """import numpy as np
def transform(X):
    Y = X.copy()
    Y['log_abs_x'] = np.log1p(np.abs(Y['x']))
    Y['text_length'] = Y['text'].fillna('').str.len()
    return Y
"""


def _save_resource_evidence(record):
    """Optional measured evidence, separate from ordinary temporary fixtures."""
    destination = os.environ.get("FRANKEN_TEST_EVIDENCE")
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"recorded_unix_time": time.time(), **record}) + "\n")


class _FakeResponse:
    """A fragmented in-memory HTTP body; no server or socket is created."""

    def __init__(self, content, usage=True):
        if not isinstance(content, str):
            content = json.dumps(content)
        payload = {"choices": [{"message": {"content": content}}]}
        if usage:
            payload["usage"] = {"prompt_tokens": 37, "completion_tokens": 17}
        self.body = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.body.close()

    def read1(self, size):
        return self.body.read(min(size, 23))


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="franken-planner-unit-")
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_configuration_has_no_remote_fallback(self):
        with patch.dict(os.environ, {}, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener") as transport:
            planner = Planner({}, self.directory, time.monotonic() + 10)
            self.assertFalse(planner.available)
            self.assertEqual(planner.propose({}, [], [], 5), [])
            self.assertEqual(planner.code_features(CANDIDATE, {}), CANDIDATE)
            self.assertIsNone(planner.repair(CANDIDATE, "fixture", {}))
            self.assertEqual(planner.summary()["calls_attempted"], 0)
            self.assertFalse(planner.summary()["configured"])
            transport.assert_not_called()

    def test_exact_usage_and_distinct_planner_coder_repair_events(self):
        candidate = {**CANDIDATE, "params": {"C": 2.0, "n_jobs": 999}}
        opener = Mock()
        opener.open.side_effect = [
            _FakeResponse("```json\n" + json.dumps({"candidates": [candidate]}) + "\n```"),
            _FakeResponse({"feature_code": FEATURE_CODE}),
            _FakeResponse({"candidate": CANDIDATE}),
        ]
        with patch.dict(os.environ, FAKE_ENV, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener):
            planner = Planner({}, self.directory, time.monotonic() + 10)
            proposed = planner.propose({}, [], [], 5)
            self.assertEqual(len(proposed), 1)
            self.assertNotIn("n_jobs", proposed[0]["params"])
            self.assertEqual(planner.code_features(proposed[0], {})["feature_code"], FEATURE_CODE)
            self.assertIsNotNone(planner.repair(proposed[0], "fixture", {}))
            self.assertEqual(planner.propose({}, [], [], 5), [])
            report = planner.summary()
        self.assertEqual(report["calls_attempted"], 3)
        self.assertEqual(report["http_successful_calls"], 3)
        self.assertEqual(report["successful_calls"], 3)
        self.assertEqual(report["prompt_tokens_observed"], 111)
        self.assertEqual(report["completion_tokens_observed"], 51)
        self.assertEqual(report["output_budget_charged"], 51)
        self.assertEqual(report["calls_without_complete_usage"], 0)
        for purpose in ("planner", "feature_coder", "repair"):
            self.assertEqual(report["calls_by_purpose"][purpose],
                             {"attempted": 1, "http_successful": 1, "parsed": 1})
        for name in ("proposals_accepted", "feature_codes_accepted", "repairs_accepted"):
            self.assertEqual(report[name], 1)
        for call in opener.open.call_args_list:
            request = call.args[0]
            self.assertEqual(request.full_url, "https://unit.invalid/v1/chat/completions")
            self.assertEqual(json.loads(request.data)["model"], FAKE_ENV["OPENAI_MODEL"])
            self.assertLessEqual(call.kwargs["timeout"], 10)
        self.assertEqual(opener.open.call_count, 3)

    def test_provider_rejection_is_recorded_and_secrets_are_redacted(self):
        opener = Mock()
        opener.open.side_effect = urllib.error.HTTPError(
            "https://unit.invalid/v1/chat/completions", 401,
            "Unauthorized Bearer " + FAKE_SECRET, {}, None)
        with patch.dict(os.environ, FAKE_ENV, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener):
            planner = Planner({}, self.directory, time.monotonic() + 10)
            self.assertEqual(planner.propose({}, [], [], 5), [])
            self.assertEqual(planner.propose({}, [], [], 5), [])
            report = planner.summary()
        self.assertTrue(report["configured"])
        self.assertTrue(report["enabled"])
        self.assertTrue(report["provider_rejected_configuration"])
        self.assertFalse(report["available"])
        self.assertEqual(report["calls_attempted"], 1)
        self.assertEqual(report["http_successful_calls"], 0)
        self.assertEqual(report["successful_calls"], 0)
        self.assertEqual(report["calls_without_complete_usage"], 1)
        self.assertEqual(opener.open.call_count, 1)
        log = (self.directory / "llm_events.jsonl").read_text()
        self.assertNotIn(FAKE_SECRET, log)
        self.assertIn("[REDACTED]", log)

    def test_missing_usage_reserves_budget_without_inventing_observed_tokens(self):
        opener = Mock()
        opener.open.return_value = _FakeResponse({"candidates": [CANDIDATE]}, usage=False)
        env = {**FAKE_ENV, "FRANKEN_LLM_MAX_TOKENS": "500", "FRANKEN_LLM_REQUEST_TOKENS": "400"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener):
            planner = Planner({}, self.directory, time.monotonic() + 10)
            self.assertTrue(planner.propose({}, [], [], 5))
            self.assertEqual(planner.propose({}, [], [], 5), [])
            report = planner.summary()
        self.assertEqual(report["successful_calls"], 1)
        self.assertEqual(report["output_budget_charged"], 400)
        self.assertEqual(report["prompt_tokens_observed"], 0)
        self.assertEqual(report["completion_tokens_observed"], 0)
        self.assertEqual(report["calls_without_complete_usage"], 1)
        self.assertFalse(report["available"])
        self.assertFalse(any("cost" in key for key in report))
        self.assertEqual(opener.open.call_count, 1)

    def test_http_success_with_invalid_content_is_not_parsed_success(self):
        opener = Mock()
        opener.open.return_value = _FakeResponse("No structured proposal in this fixture")
        env = {**FAKE_ENV, "FRANKEN_LLM_MAX_CALLS": "1"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener):
            planner = Planner({}, self.directory, time.monotonic() + 10)
            self.assertEqual(planner.propose({}, [], [], 5), [])
            report = planner.summary()
        self.assertEqual(report["http_successful_calls"], 1)
        self.assertEqual(report["successful_calls"], 0)
        self.assertEqual(report["completion_tokens_observed"], 17)
        self.assertEqual(report["proposals_accepted"], 0)

    def test_retry_attempts_count_against_the_same_provider_and_budget(self):
        opener = Mock()
        opener.open.side_effect = [
            urllib.error.HTTPError("https://unit.invalid/v1/chat/completions", 429, "fixture", {}, None),
            _FakeResponse({"candidates": [CANDIDATE]}),
        ]
        env = {**FAKE_ENV, "FRANKEN_LLM_MAX_CALLS": "2", "FRANKEN_LLM_REQUEST_TOKENS": "256"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener), patch(
                "frankenml.llm.time.sleep"):
            planner = Planner({}, self.directory, time.monotonic() + 10)
            self.assertTrue(planner.propose({}, [], [], 5))
            report = planner.summary()
        self.assertEqual(report["calls_attempted"], 2)
        self.assertEqual(report["successful_calls"], 1)
        self.assertEqual(report["calls_without_complete_usage"], 1)
        self.assertEqual(report["output_budget_charged"], 256 + 17)
        self.assertEqual(report["calls_by_purpose"]["planner"]["attempted"], 2)
        self.assertEqual({call.args[0].full_url for call in opener.open.call_args_list},
                         {"https://unit.invalid/v1/chat/completions"})


@unittest.skipUnless(sys.platform == "linux", "OS sandbox tests require Linux")
class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="franken-sandbox-unit-")
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_real_feature_sandbox_denies_files_and_network_and_preserves_rows(self):
        import pandas as pd
        frame = pd.DataFrame({"x": [-1., 0., 7.], "text": ["001", None, "003"]},
                             index=["01", "02", "03"])
        result = transform_features_isolated(FEATURE_CODE, [frame, frame.iloc[:0].copy()],
                                             timeout_seconds=10, work_dir=self.directory)
        if result["status"] == "sandbox_unavailable":
            self.skipTest(result["error"])
        self.assertEqual(result["status"], "ok", result)
        self.assertTrue(result["sandboxed"])
        isolation = result["isolation"]
        self.assertEqual(isolation["mode"], "seccomp_allowlist")
        self.assertTrue(isolation["filesystem_denied"])
        self.assertTrue(isolation["network_denied"])
        self.assertTrue(isolation["fresh_interpreter"])
        self.assertGreaterEqual(isolation["rowwise_probe_checks"], 2)
        self.assertGreater(result["peak_rss_mb"], 10)
        changed = result["frames"][0]
        self.assertEqual(changed.index.tolist(), ["01", "02", "03"])
        self.assertEqual(changed["text"].iloc[0], "001")
        self.assertAlmostEqual(changed["log_abs_x"].iloc[2], math.log1p(7))
        self.assertEqual(changed["text_length"].tolist(), [3, 0, 3])
        self.assertEqual(len(result["frames"][1]), 0)
        _save_resource_evidence({"test": "features_real_seccomp", "status": result["status"],
                                 "elapsed_seconds": result["elapsed_seconds"],
                                 "peak_rss_mb": result["peak_rss_mb"], "isolation": isolation})

    def test_subset_probe_rejects_batch_aggregation_missed_by_syntax_guard(self):
        import pandas as pd
        code = """from numpy import mean as average
def transform(X):
    Y = X.copy()
    Y['centered'] = Y['x'] - average(Y['x'])
    return Y
"""
        self.assertTrue(validate_feature_code(code)[0])
        result = transform_features_isolated(code, [pd.DataFrame({"x": [1., 2., 7.]})],
                                             timeout_seconds=10, work_dir=self.directory)
        if result["status"] == "sandbox_unavailable":
            self.skipTest(result["error"])
        self.assertEqual(result["status"], "error", result)
        self.assertIsNone(result["frames"])
        self.assertIn("Row-wise consistency", result["error"])

    def test_unavailable_whole_worker_isolation_fails_before_execution(self):
        with patch("frankenml.sandbox._landlock_abi", return_value=(0, "fixture unavailable")), patch(
                "frankenml.sandbox._run_process") as execute:
            result = run_worker(self.directory / "unused.json", self.directory, PACKAGE_ROOT,
                                timeout_seconds=1, generated_code=True)
        self.assertEqual(result["status"], "sandbox_unavailable")
        self.assertFalse(result["sandboxed"])
        execute.assert_not_called()

    def test_worker_environment_removes_fake_credentials_and_proxies(self):
        code = "import json,os;print(json.dumps({'key':'OPENAI_API_KEY' in os.environ,'model':'OPENAI_MODEL' in os.environ,'proxy':'HTTPS_PROXY' in os.environ,'threads':os.environ.get('OMP_NUM_THREADS')}))"
        with patch.dict(os.environ, {**FAKE_ENV, "HTTPS_PROXY": "https://unit.invalid"}, clear=True):
            result = _run_process([sys.executable, "-B", "-c", code], self.directory,
                                  PACKAGE_ROOT, 3, 2, 256)
        self.assertEqual(result["status"], "ok", result)
        observed = json.loads(result["stdout_tail"])
        self.assertEqual(observed, {"key": False, "model": False, "proxy": False, "threads": "2"})

    def test_timeout_tracks_memory_and_cleans_separate_child_sessions(self):
        marker = self.directory / "grandchild.json"
        stop_file = self.directory / "stop"
        grandchild = "\n".join([
            "import json,os,time", "from pathlib import Path",
            "memory = bytearray(140 * 1024 * 1024)",
            f"Path({str(marker)!r}).write_text(json.dumps({{'proc_pid':int(os.readlink('/proc/self'))}}))",
            "deadline = time.monotonic() + 8",
            f"while time.monotonic() < deadline and not Path({str(stop_file)!r}).exists(): time.sleep(.05)",
        ])
        child = "\n".join([
            "import signal,sys", "from pathlib import Path",
            "from frankenml.sandbox import _run_process,_deny_network_and_process_inspection",
            "def terminate(signum, frame): raise SystemExit(128 + signum)",
            "signal.signal(signal.SIGTERM, terminate)",
            "_deny_network_and_process_inspection()",
            f"_run_process([sys.executable,'-B','-c',{grandchild!r}],Path({str(self.directory)!r}),Path({str(PACKAGE_ROOT)!r}),15,1,1024)",
        ])
        try:
            result = _run_process([sys.executable, "-B", "-c", child], self.directory,
                                  PACKAGE_ROOT, 1.3, 1, 1024)
            self.assertEqual(result["status"], "timeout", result)
            self.assertLess(result["elapsed_seconds"], 5)
            self.assertGreater(result["peak_rss_mb"], 140)
            self.assertTrue(marker.exists(), result)
            identity = json.loads(marker.read_text())
            try:
                raw = Path(f"/proc/{identity['proc_pid']}/stat").read_text()
                running = raw[raw.rfind(")") + 2:].split()[0] not in {"Z", "X"}
            except FileNotFoundError:
                running = False
            self.assertFalse(running, "Nested worker remained live after timeout cleanup")
        finally:
            # A failed cleanup implementation must not leave a long-lived test
            # process. The child also has its own eight-second expiry.
            stop_file.touch()
        _save_resource_evidence({"test": "nested_sessions_timeout", "status": result["status"],
                                 "timeout_seconds": 1.3, "elapsed_seconds": result["elapsed_seconds"],
                                 "peak_rss_mb": result["peak_rss_mb"], "returncode": result["returncode"],
                                 "nested_child_still_running": running})

    def test_top_level_supervisor_records_deadline_and_cleans_nested_sessions(self):
        import solution
        marker = self.directory / "supervised-grandchild.json"
        stop_file = self.directory / "supervised-stop"
        task = self.directory / "task.md"
        task.write_text("# Supervisor unit fixture\n")
        grandchild = "\n".join([
            "import json,os,time", "from pathlib import Path",
            "memory = bytearray(140 * 1024 * 1024)",
            f"Path({str(marker)!r}).write_text(json.dumps({{'proc_pid':int(os.readlink('/proc/self'))}}))",
            "deadline = time.monotonic() + 8",
            f"while time.monotonic() < deadline and not Path({str(stop_file)!r}).exists(): time.sleep(.05)",
        ])
        # Execute the real supervisor against a small test engine. Only the
        # process it launches and its configured duration are replaced; clocks,
        # RSS monitoring, signals, sessions and runtime.json are real.
        engine = "\n".join([
            "import signal,sys", "from pathlib import Path",
            "from frankenml.sandbox import _run_process",
            "def terminate(signum, frame): raise SystemExit(128 + signum)",
            "signal.signal(signal.SIGTERM, terminate)",
            f"Path({str(self.directory / 'submission.csv')!r}).write_text('prediction\\n0\\n')",
            f"_run_process([sys.executable,'-B','-c',{grandchild!r}],Path({str(self.directory)!r}),Path({str(PACKAGE_ROOT)!r}),15,1,1024)",
        ])
        real_popen = subprocess.Popen
        old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        old_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None

        def launch_test_engine(command, *args, **kwargs):
            self.assertIn("frankenml.engine", command)
            return real_popen([sys.executable, "-B", "-c", engine], *args, **kwargs)

        try:
            with patch.dict(os.environ, FAKE_ENV, clear=True), patch.object(
                    sys, "argv", ["solution.py", str(task)]), patch(
                    "frankenml.config.Config.from_env", return_value=SimpleNamespace(
                        seconds=2, threads=1, memory_mb=1024)), patch.object(
                    solution, "START", time.monotonic()), patch.object(
                    solution, "START_WALL", time.time()), patch(
                    "solution.subprocess.Popen", side_effect=launch_test_engine), contextlib.redirect_stdout(io.StringIO()):
                exitcode = solution.main()
            runtime = json.loads((self.directory / "frankenml_runtime.json").read_text())
            self.assertEqual(runtime["status"], "deadline", runtime)
            self.assertEqual(runtime["budget_seconds"], 2)
            self.assertGreater(runtime["peak_process_tree_rss_mb"], 140)
            self.assertTrue(runtime["memory_monitor_available"])
            self.assertTrue(runtime["submission_exists"])
            self.assertEqual(exitcode, 0)
            self.assertLess(runtime["wall_seconds"], 4)
            self.assertTrue(marker.exists())
            identity = json.loads(marker.read_text())
            try:
                raw = Path(f"/proc/{identity['proc_pid']}/stat").read_text()
                running = raw[raw.rfind(")") + 2:].split()[0] not in {"Z", "X"}
            except FileNotFoundError:
                running = False
            self.assertFalse(running, "Supervisor left a nested session running")
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            if old_affinity is not None:
                os.sched_setaffinity(0, old_affinity)
            stop_file.touch()
        _save_resource_evidence({"test": "supervisor_deadline", "runtime": runtime,
                                 "entry_exitcode": exitcode, "nested_child_still_running": running})


if __name__ == "__main__":
    unittest.main()
