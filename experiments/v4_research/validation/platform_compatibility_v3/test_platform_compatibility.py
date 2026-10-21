"""Targeted v3 path fixtures: no API, model fitting, or held-out labels.

Run from the project root with its Python 3.12 environment. This loads the
overlay under a temporary package name; production and frozen files are read
only. Public CSV files are opened only for their headers.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OVERLAY = HERE / "overlay"
BASE = ROOT / "benchmarks/frozen_llm_source_v2"
BASE_SHA = "1ea86c65244d141a32a20fd32e948fad655ba3d302722e2c973f7de01214d781"
sys.path.insert(0, str(ROOT))
package = types.ModuleType("compat_fixture")
package.__path__ = [str(OVERLAY / "frankenml"), str(BASE / "frankenml")]
sys.modules[package.__name__] = package
paths = importlib.import_module("compat_fixture.paths")
PUBLIC_CHECKS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_sha(root):
    digest = hashlib.sha256()
    for path in sorted([root / "solution.py"] + list((root / "frankenml").glob("*.py"))):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def tiny_files(directory, classification=False):
    directory.mkdir(parents=True, exist_ok=True)
    labels = ["A", "B", "A", "B", "A", "B"] if classification else [10, 20, 12, 19, 15, 21]
    (directory / "train.csv").write_text("id,x,target\n" + "".join(
        f"{index:03d},{index},{label}\n" for index, label in enumerate(labels, 1)))
    (directory / "test.csv").write_text("id,x\n008,8\n009,9\n")
    (directory / "sample_submission.csv").write_text("id,target\n008,A\n009,A\n" if classification
                                                       else "id,target\n008,0\n009,0\n")
    (directory / "data_dictionary.csv").write_text(
        "feature,role,dtype\nid,id,string\nx,feature,numeric\ntarget,target,"
        + ("categorical\n" if classification else "numeric\n"))
    return {name: directory / name for name in paths.INPUT_FILENAMES}


class PathFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="frankenml-path-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task_dir = self.root / "task"
        self.task_dir.mkdir()
        self.task = self.task_dir / "task.md"
        self.task.write_text("Primary metric: RMSE.\n")

    def test_default_inputs_and_output(self):
        expected = tiny_files(self.task_dir)
        self.assertEqual(paths.resolve_inputs(self.task_dir, ""), expected)
        self.assertEqual(paths.resolve_output_path(self.task), self.task_dir / "submission.csv")

    def test_explicit_absolute_inputs_override_local_duplicates(self):
        expected = tiny_files(self.root / "external")
        tiny_files(self.task_dir)
        description = "\n".join(f"- `{path}`" for path in expected.values())
        self.assertEqual(paths.resolve_inputs(self.task_dir, description), expected)

    def test_parent_relative_and_quoted_paths_with_spaces(self):
        expected = tiny_files(self.root / "external data")
        description = "\n".join(f'Input: "../external data/{name}"' for name in expected)
        self.assertEqual(paths.resolve_inputs(self.task_dir, description), expected)

    def test_bare_explicit_paths(self):
        expected = tiny_files(self.root / "external")
        description = "\n".join(f"Input file: ../external/{name}" for name in expected)
        self.assertEqual(paths.resolve_inputs(self.task_dir, description), expected)

    def test_direct_local_file_symlinks(self):
        expected = tiny_files(self.root / "external")
        for name, target in expected.items():
            (self.task_dir / name).symlink_to(target)
        self.assertEqual(paths.resolve_inputs(self.task_dir, ""), expected)

    def test_explicit_directory_symlink(self):
        expected = tiny_files(self.root / "external")
        (self.task_dir / "declared").symlink_to(self.root / "external", target_is_directory=True)
        description = "\n".join(f"`declared/{name}`" for name in expected)
        self.assertEqual(paths.resolve_inputs(self.task_dir, description), expected)

    def test_fallback_does_not_follow_directory_symlinks(self):
        tiny_files(self.root / "external")
        (self.task_dir / "not_declared").symlink_to(self.root / "external", target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            paths.resolve_input(self.task_dir, "", "train.csv")

    def test_fallback_does_not_search_parent_or_sibling(self):
        tiny_files(self.root)
        with self.assertRaises(FileNotFoundError):
            paths.resolve_input(self.task_dir, "", "train.csv")

    def test_fallback_accepts_file_symlink_entry_inside_task_tree(self):
        expected = tiny_files(self.root / "external")
        nested = self.task_dir / "nested"
        nested.mkdir()
        (nested / "train.csv").symlink_to(expected["train.csv"])
        self.assertEqual(paths.resolve_input(self.task_dir, "", "train.csv"), expected["train.csv"])

    def test_conflicting_explicit_inputs_fail(self):
        first, second = tiny_files(self.root / "one"), tiny_files(self.root / "two")
        with self.assertRaises(ValueError):
            paths.resolve_input(self.task_dir, f"`{first['train.csv']}` and `{second['train.csv']}`", "train.csv")

    def test_missing_declared_path_keeps_unique_task_tree_fallback(self):
        expected = tiny_files(self.task_dir / "nested")
        self.assertEqual(paths.resolve_input(self.task_dir, "`missing/train.csv`", "train.csv"), expected["train.csv"])

    def test_english_output_declarations(self):
        variants = [
            "Output file: ../out/answer.csv", "Output:../out/answer.csv", "output_path = `../out/answer.csv`",
            "Save predictions to `../out/answer.csv`.", "Write the results into file '../out/answer.csv'.",
            "Export the final predictions as ../out/answer.csv.",
            "Output file:\n`../out/answer.csv`", "Save `../out/answer.csv`.",
        ]
        for text in variants:
            with self.subTest(text=text):
                self.assertEqual(paths.resolve_output_path(self.task, text), self.root / "out/answer.csv")
        target = self.root / "absolute output/my answer.csv"
        self.assertEqual(paths.resolve_output_path(self.task, f'Save results to "{target}"'), target)

    def test_russian_output_declarations(self):
        variants = [
            "Сохраните предсказания в `../out/answer.csv`.",
            "Результат необходимо записать в файл `../out/answer.csv`.",
            "Выходной файл: ../out/answer.csv", "Файл с предсказаниями — `../out/answer.csv`",
            "Ответ: `../out/answer.csv`", "Выгрузите результат в ../out/answer.csv.",
        ]
        for text in variants:
            with self.subTest(text=text):
                self.assertEqual(paths.resolve_output_path(self.task, text), self.root / "out/answer.csv")

    def test_qualified_submission_and_bare_alias(self):
        text = "Output file: `submission.csv`.\nThe full path is `../out/submission.csv`."
        self.assertEqual(paths.resolve_output_path(self.task, text), self.root / "out/submission.csv")

    def test_output_section_file_and_ordinary_input_prose(self):
        text = "Файл `train.csv` содержит данные.\n## Формат результата\n\nФайл `../out/answer.csv`: CSV."
        self.assertEqual(paths.resolve_output_path(self.task, text), self.root / "out/answer.csv")
        self.assertEqual(paths.resolve_output_path(self.task, "Create a model using `train.csv`."), self.task_dir / "submission.csv")

    def test_conflicting_outputs_fail(self):
        with self.assertRaises(ValueError):
            paths.resolve_output_path(self.task, "Output: one.csv\nOutput: two.csv")

    def test_output_cannot_replace_any_input_or_sample(self):
        inputs = tiny_files(self.root / "external")
        for name, path in inputs.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                paths.resolve_output_path(self.task, f"Save predictions to `{path}`", inputs)

    def test_output_aliases_cannot_replace_inputs(self):
        inputs = tiny_files(self.task_dir)
        symlink = self.task_dir / "submission.csv"
        symlink.symlink_to(inputs["train.csv"])
        with self.assertRaises(ValueError):
            paths.resolve_output_path(self.task, "", inputs)
        hardlink = self.task_dir / "answer.csv"
        os.link(inputs["sample_submission.csv"], hardlink)
        with self.assertRaises(ValueError):
            paths.resolve_output_path(self.task, "Output: answer.csv", inputs)

    def test_nonlocal_uri_declarations_are_rejected(self):
        with self.assertRaises(ValueError):
            paths.resolve_input(self.task_dir, "`https://example.invalid/train.csv`", "train.csv")
        with self.assertRaises(ValueError):
            paths.resolve_output_path(self.task, "Output: `https://example.invalid/answer.csv`")

    def test_profile_retains_relative_paths_and_supports_external_inputs(self):
        inside = self.task_dir / "nested/train.csv"
        outside = self.root / "external/train.csv"
        self.assertEqual(paths.profile_input_path(inside, self.task_dir), "nested/train.csv")
        self.assertEqual(paths.profile_input_path(outside, self.task_dir), str(outside))

    def test_real_loader_and_serializer_on_external_tiny_regression_and_classification(self):
        import numpy as np
        data = importlib.import_module("compat_fixture.data")
        metrics = importlib.import_module("compat_fixture.metrics")
        for classification in (False, True):
            with self.subTest(classification=classification):
                directory = self.root / ("classification" if classification else "regression")
                inputs = tiny_files(directory, classification)
                text = "Primary metric: " + ("Macro F1." if classification else "RMSE.")
                text += "\n" + "\n".join(f"`{path}`" for path in inputs.values())
                text += f"\nSave predictions to `{directory / 'result.csv'}`.\n"
                self.task.write_text(text)
                task = data.load_task(self.task)
                self.assertEqual(task.output_path, directory / "result.csv")
                self.assertEqual(task.profile["input_files"], {name: str(path) for name, path in inputs.items()})
                self.assertEqual(task.X.columns.tolist(), ["x"])
                self.assertEqual(task.metric, "macro_f1" if classification else "rmse")
                predictions = np.array([[.8, .2], [.1, .9]]) if classification else np.array([15., 16.])
                before = {name: sha(path) for name, path in inputs.items()}
                metrics.write_submission(task, predictions)
                with task.output_path.open(newline="") as handle:
                    result = list(csv.reader(handle))
                self.assertEqual(result[0], ["id", "target"])
                self.assertEqual([row[0] for row in result[1:]], ["008", "009"])
                self.assertEqual([row[1] for row in result[1:]], ["A", "B"] if classification else ["15", "16"])
                self.assertEqual(before, {name: sha(path) for name, path in inputs.items()})

    def test_supervisor_checks_the_declared_output_without_starting_model_or_api(self):
        spec = importlib.util.spec_from_file_location("compat_solution", OVERLAY / "solution.py")
        solution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solution)
        output = self.root / "out/result.csv"
        self.task.write_text("Output file: ../out/result.csv\n")
        from types import SimpleNamespace
        fake_process = SimpleNamespace(returncode=0, poll=lambda: 0)
        def launch(command, **kwargs):
            self.assertIn("frankenml.engine", command)
            output.parent.mkdir()
            output.write_text("id,target\n008,15\n009,16\n")
            return fake_process
        old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        old_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        try:
            with patch.dict(sys.modules, {"frankenml.paths": paths}), patch.object(sys, "argv", ["solution.py", str(self.task)]), patch(
                    "frankenml.config.Config.from_env", return_value=SimpleNamespace(seconds=30, threads=1, memory_mb=1024)), patch.object(
                    solution.subprocess, "Popen", side_effect=launch), contextlib.redirect_stdout(io.StringIO()):
                exitcode = solution.main()
            runtime = json.loads((self.task_dir / "frankenml_runtime.json").read_text())
            self.assertEqual(exitcode, 0)
            self.assertEqual(runtime["status"], "completed")
            self.assertTrue(runtime["submission_exists"])
            self.assertFalse((self.task_dir / "submission.csv").exists())
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            if old_affinity is not None:
                os.sched_setaffinity(0, old_affinity)

    def test_both_public_task_contracts_are_unchanged(self):
        source = ast.parse((BASE / "frankenml/data.py").read_text())
        old_node = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_resolve_input")
        namespace = {"Path": Path, "re": re}
        exec(compile(ast.Module(body=[old_node], type_ignores=[]), "frozen_resolver", "exec"), namespace)
        for kind, target in (("regression", "site_eui"), ("classification", "attack_cat")):
            with self.subTest(kind=kind):
                task = ROOT / "data" / kind / "task.md"
                description = task.read_text(encoding="utf-8-sig")
                old = {name: namespace["_resolve_input"](task.parent, description, name) for name in paths.INPUT_FILENAMES}
                new = paths.resolve_inputs(task.parent, description)
                self.assertEqual(new, old)
                self.assertEqual(paths.resolve_output_path(task, description, new), task.parent / "submission.csv")
                headers = {}
                for name, file in new.items():
                    with file.open(encoding="utf-8-sig", newline="") as handle:
                        headers[name] = next(csv.reader(handle))
                self.assertEqual(headers["sample_submission.csv"], ["id", target])
                self.assertIn(target, headers["train.csv"])
                self.assertNotIn(target, headers["test.csv"])
                PUBLIC_CHECKS.append({"task": kind, "task_md_sha256": sha(task), "paths_unchanged": True,
                    "output_unchanged": True, "schema_unchanged": True,
                    "inputs": {name: str(file.relative_to(ROOT)) for name, file in new.items()},
                    "output": str((task.parent / "submission.csv").relative_to(ROOT)),
                    "header_counts": {name: len(value) for name, value in headers.items()},
                    "submission_columns": headers["sample_submission.csv"]})

    def test_all_other_data_definitions_and_frozen_core_are_unchanged(self):
        def definitions(path):
            return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(path.read_text()).body
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        before, after = definitions(BASE / "frankenml/data.py"), definitions(OVERLAY / "frankenml/data.py")
        self.assertEqual(set(before) - set(after), {"_resolve_input"})
        self.assertEqual(set(after) - set(before), set())
        self.assertEqual({name: value for name, value in before.items() if name not in {"_resolve_input", "load_task"}},
                         {name: value for name, value in after.items() if name != "load_task"})
        self.assertEqual(source_sha(BASE), BASE_SHA)
        self.assertEqual(source_sha(ROOT), BASE_SHA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PathFixtures))
    output = stream.getvalue()
    print(output, end="")
    report = {"schema_version": 1, "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "passed": result.wasSuccessful(), "elapsed_seconds": round(time.monotonic() - started, 6),
        "api_calls": 0, "model_training_runs": 0, "official_model_fits": 0,
        "outer_labels_loaded": False, "real_test_predictions_loaded": False,
        "public_data_access": "task descriptions and CSV headers only", "synthetic_rows": "six train/two test, two task types",
        "python_version": sys.version, "base_source_sha256": source_sha(BASE), "current_source_sha256": source_sha(ROOT),
        "test_source_sha256": sha(Path(__file__)), "public_contracts": PUBLIC_CHECKS,
        "overlay_sha256": {str(path.relative_to(OVERLAY)): sha(path) for path in sorted(OVERLAY.rglob("*.py"))}}
    if args.write_report:
        (HERE / "fixture_tests.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        (HERE / "fixture_tests.log").write_text(output)
    print(json.dumps({key: report[key] for key in ("tests_run", "failures", "errors", "passed", "elapsed_seconds")}, ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
