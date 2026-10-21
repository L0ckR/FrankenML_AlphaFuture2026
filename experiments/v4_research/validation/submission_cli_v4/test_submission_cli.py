"""Baseline-compatible entry fixtures; actual supervisor, synthetic child only.

Run in a clean environment. No API request, model fit, or official data access
is performed. The tests import the v4 entry overlay against frozen v3 modules.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "benchmarks/release_source_v3"
ENTRY = HERE / "overlay/solution.py"
BASE_SHA = "6fad28ccf4dcb46553fe753c0d159071fad2f60c9cb1d4c866de9aac5836a379"
sys.path.insert(0, str(BASE))
from frankenml.config import Config
from frankenml.paths import resolve_output_path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha(root, entry=None):
    digest = hashlib.sha256()
    for file in sorted([root / "solution.py"] + list((root / "frankenml").glob("*.py"))):
        digest.update(file.name.encode())
        digest.update((entry if entry is not None and file.name == "solution.py" else file).read_bytes())
    return digest.hexdigest()


class EntryFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="frankenml-cli-v4-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.task = self.directory / "task.md"
        self.task.write_text("Primary metric: RMSE.\nOutput file: results/answer.csv\n")
        self.environment = {
            "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1",
            "FRANKEN_SECONDS": "60", "FRANKEN_MAX_TRIALS": "2", "FRANKEN_THREADS": "1",
            "FRANKEN_MEMORY_MB": "1024", "FRANKEN_LLM": "1", "FRANKEN_POLICY": "portfolio",
            "FRANKEN_REFIT": "1", "FRANKEN_ENSEMBLE": "1",
            "OPENAI_API_KEY": "nonsecret-fixture-key-never-used", "OPENAI_MODEL": "fixture-alias",
            "OPENAI_BASE_URL": "https://fixture.invalid/v1",
        }

    def invoke(self, argv, task=None, cwd=None, stale=False):
        task = task or self.task
        cwd = cwd or self.directory
        spec = importlib.util.spec_from_file_location("submission_cli_v4_fixture", ENTRY)
        solution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solution)
        destination = resolve_output_path(task)
        captured = {}
        config_seen = []
        original_from_env = Config.from_env
        fake_child = SimpleNamespace(returncode=0, poll=lambda: 0)
        def config():
            value = original_from_env()
            config_seen.append(value)
            return value
        def launch(command, **kwargs):
            captured.update({"command": command, "kwargs": kwargs})
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("id,target\n001,1\n002,2\n")
            if stale:
                os.utime(destination, (1, 1))
            return fake_child
        old_cwd = Path.cwd()
        old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        old_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        try:
            os.chdir(cwd)
            with patch.dict(os.environ, self.environment, clear=True), patch.object(
                    sys, "argv", ["solution.py", *argv]), patch.object(
                    Config, "from_env", side_effect=config), patch.object(
                    solution.subprocess, "Popen", side_effect=launch), contextlib.redirect_stdout(io.StringIO()):
                expected = original_from_env()
                result = solution.main()
                self.assertEqual(dict(os.environ), self.environment)
            self.assertEqual(config_seen, [expected])
            self.assertEqual(captured["command"], [sys.executable, "-u", "-m", "frankenml.engine", str(task.resolve()), str(solution.START)])
            self.assertEqual(captured["kwargs"]["cwd"], ENTRY.parent)
            self.assertTrue(captured["kwargs"]["start_new_session"])
            for name, value in self.environment.items():
                self.assertEqual(captured["kwargs"]["env"][name], value)
            runtime = json.loads((task.parent / "frankenml_runtime.json").read_text())
            self.assertEqual(runtime["status"], "completed")
            self.assertEqual(runtime["returncode"], 0)
            self.assertEqual(runtime["budget_seconds"], 60)
            self.assertEqual(runtime["threads"], 1)
            self.assertEqual(runtime["submission_exists"], not stale)
            self.assertEqual(result, 1 if stale else 0)
            self.assertFalse((task.parent / "submission.csv").exists())
            return captured, runtime
        finally:
            os.chdir(old_cwd)
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            if old_affinity is not None:
                os.sched_setaffinity(0, old_affinity)

    def test_zero_arguments_default_to_cwd_task_md(self):
        self.invoke([])

    def test_one_absolute_task_path(self):
        self.invoke([str(self.task)])

    def test_one_relative_task_path_from_another_working_directory(self):
        caller = self.directory / "caller"
        caller.mkdir()
        self.invoke(["../task.md"], cwd=caller)

    def test_task_path_with_spaces(self):
        directory = self.directory / "task with spaces"
        directory.mkdir()
        task = directory / "description file.md"
        task.write_text(self.task.read_text())
        self.invoke(["task with spaces/description file.md"], task=task)

    def test_unknown_flag_after_path_is_ignored(self):
        self.invoke([str(self.task), "--unknown-platform-flag", "opaque-value"])

    def test_additional_positional_argument_is_ignored(self):
        self.invoke([str(self.task), "another-task.md", "unused"])

    def test_previous_offline_flag_is_ignored_and_llm_environment_is_unchanged(self):
        self.invoke([str(self.task), "--offline"])

    def test_previous_time_budget_flag_is_ignored_even_with_invalid_value(self):
        self.invoke([str(self.task), "--time-budget", "not-an-integer"])

    def test_previous_policy_and_refit_flags_are_ignored(self):
        self.invoke([str(self.task), "--policy", "not-a-policy", "--no-refit", "--no-ensemble"])

    def test_help_and_separator_after_path_are_ignored(self):
        self.invoke([str(self.task), "--help", "--", "unused"])

    def test_first_argument_is_always_a_path_even_if_it_begins_with_dash(self):
        task = self.directory / "--offline"
        task.write_text(self.task.read_text())
        self.invoke(["--offline", "ignored"], task=task)

    def test_existing_stale_output_is_not_reported_as_fresh(self):
        self.invoke([str(self.task), "--unknown"], stale=True)

    def test_only_cli_prefix_and_path_expression_differ_from_v3(self):
        before = ast.parse((BASE / "solution.py").read_text())
        after = ast.parse(ENTRY.read_text())
        before.body = [node for node in before.body if not (isinstance(node, ast.Import) and
                       any(alias.name == "argparse" for alias in node.names))]
        old_main = next(node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        prefix = next(index for index, node in enumerate(old_main.body) if isinstance(node, ast.ImportFrom)
                      and node.module == "frankenml.config")
        old_main.body = old_main.body[prefix:]
        assignment = next(node for node in old_main.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "task" for target in node.targets))
        assignment.value = ast.parse('Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve()', mode="eval").body
        self.assertEqual(ast.dump(before, include_attributes=False), ast.dump(after, include_attributes=False))
        old_text, new_text = (BASE / "solution.py").read_text(), ENTRY.read_text()
        suffix = '    if not task.is_file():\n'
        self.assertEqual(old_text[old_text.index(suffix):], new_text[new_text.index(suffix):])
        self.assertIn('START = time.monotonic()\nSTART_WALL = time.time()\n', new_text)
        self.assertEqual(source_sha(BASE), BASE_SHA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EntryFixtures))
    text = stream.getvalue()
    print(text, end="")
    report = {"schema_version": 1, "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "passed": result.wasSuccessful(), "elapsed_seconds": round(time.monotonic() - started, 6),
        "python_version": sys.version, "api_calls": 0, "model_training_runs": 0, "official_data_access": False,
        "child_process": "Popen replaced with immediate synthetic CSV writer; supervisor and Config.from_env are real",
        "base_source_sha256": source_sha(BASE), "base_entry_sha256": sha(BASE / "solution.py"),
        "patched_entry_sha256": sha(ENTRY), "combined_v4_source_sha256": source_sha(BASE, ENTRY),
        "test_source_sha256": sha(Path(__file__)), "fixture_api_values": "hardcoded nonsecret placeholders; never contacted",
        "limitations": ["No model, API, real process lifetime, resource limit, or official platform execution is tested here.",
                        "Only argv compatibility changes; baseline-specific internal --mcp-server mode is intentionally absent."]}
    if args.write_report:
        (HERE / "fixture_tests.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        (HERE / "fixture_tests.log").write_text(text)
    print(json.dumps({key: report[key] for key in ("passed", "tests_run", "failures", "errors", "elapsed_seconds")}))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
