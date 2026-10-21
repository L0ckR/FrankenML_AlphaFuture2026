"""Small no-network/no-training regression tests for the separate v3 pipeline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import build_llm_release as build
import llm_release_full_public as runner
import package_llm_release as old
import package_llm_release_v3 as package

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fixture(root):
    """Metadata-only fixture: deliberately no executable model or numeric array."""
    root = Path(root)
    tag = "synthetic_full"
    task_name = runner.WORK_PREFIX + "/regression/" + tag
    run_name = task_name + "/frankenml_runs/synthetic_run"
    directory, run = root / task_name, root / run_name
    run.mkdir(parents=True)
    code = "benchmarks/release_source_v3/solution.py"
    original_code = Path("/historical/removed-machine") / code
    candidate = {"family": "lightgbm", "params": {"n_estimators": 20}}
    guard = {"kind": "final_only_builtin_pool_guard", "chosen_pool": "all_origin",
             "gain_vs_all_pool": 0.0, "all_pool_score": 1.0}
    usage = {"loop": "legacy", "features_enabled": True, "api_format": "anthropic_messages",
             "thinking_mode": "disabled", "proxy_enabled": True, "model_requested": "qwen3.8-max",
             "max_calls": 8, "calls_attempted": 1, "successful_calls": 1,
             "max_output_tokens": 18000, "output_budget_charged": 100}
    config = {"seconds": 10620, "max_trials": 36, "threads": 8, "memory_mb": 6500,
              "seed": 2026, "policy": "portfolio", "refit": True, "ensemble": True,
              "llm": True, "llm_loop": "legacy", "llm_features": True, "llm_api_format": "anthropic_messages"}
    runtime = {"status": "completed", "returncode": 0, "wall_seconds": 5.0, "budget_seconds": 10620,
               "threads": 8, "affinity_cpus": list(range(8)), "memory_limit_mb": 6500,
               "memory_monitor_available": True, "peak_process_tree_rss_mb": 512.0}
    selection = {"score": 1.0, "selection_guard": guard,
                 "members": [{"trial_id": "t000", "weight": 1.0, "candidate": candidate}]}
    report = {"metric": "rmse", "split_hash": "synthetic_split", "training_rows": 5,
              "test_rows": 1, "llm_usage": usage, "selection": selection, "llm_enabled": True,
              "trials_attempted": 1}
    trial = {"trial_id": "t000", "status": "ok", "candidate": candidate, "split_hash": "synthetic_split"}
    refit = {**trial, "trial_id": "refit_t000", "split_hash": "full_training"}
    for name, data in {
        "report.json": report, "config.json": config, "profile.json": {},
        "selection.json": selection, "trials.json": [trial], "refits.json": [refit],
    }.items():
        write_json(run / name, data)
    write_json(directory / "frankenml_report.json", report)
    write_json(directory / "frankenml_runtime.json", runtime)
    (directory / "task.md").write_text("Metadata-only synthetic regression fixture.\n")
    (directory / "data_dictionary.csv").write_text("column,role\nid,id\noutcome,target\n")
    (directory / "submission.csv").write_text("id,outcome\n0001,1.0\n")
    (run / "events.jsonl").write_text("")
    (run / "llm_events.jsonl").write_text(
        json.dumps({"event": "configuration"}) + "\n" +
        json.dumps({"event": "request", "call": 1}) + "\n" +
        json.dumps({"event": "response", "call": 1, "status": "ok"}) + "\n")
    # Bytes are never decoded: this fixture checks metadata and commitments only.
    for name in ("split.npz", "selected_predictions.npz", "final_test_predictions.npz"):
        (run / name).write_bytes(("synthetic-unparsed-evidence:" + name).encode())
    for record, folder in ((trial, "trials"), (refit, "refits")):
        path = run / folder / record["trial_id"]
        path.mkdir(parents=True)
        for name, data in {
            "candidate.json": candidate, "evidence.json": record, "result.json": {},
            "execution.json": {"status": "ok", "returncode": 0},
            "request.json": {"package_root": str(original_code.parent)},
        }.items():
            write_json(path / name, data)
        (path / "predictions.npz").write_bytes(b"metadata-fixture-only")
        (path / "trial_program.py").write_text("# This fixture is never executed.\n")
    (root / "benchmarks" / (tag + "_release_full_public_regression.log")).write_text("synthetic complete\n")
    prediction = run / "final_test_predictions.npz"
    submission_hash = old.digest(directory / "submission.csv")
    row = {
        "task": "regression", "tag": tag, "variant": "legacy", "status": "completed",
        "completion_passed": True, "returncode": 0, "harness_timeout": False,
        "gates": {name: True for name in runner.FULL_GATES},
        "code_sha256": "release-source", "code_sha256_after": "release-source", "code_sha256_at_launch": "release-source",
        "benchmark_source_sha256": "v2-source", "benchmark_source_sha256_after": "v2-source",
        "actual_code_path": code, "actual_code_path_resolved": str(original_code),
        "process_working_directory": "benchmarks/release_source_v3",
        "command_without_environment": ["python", "-B", "-u", code, task_name + "/task.md"],
        "behavioral_environment_overrides": {}, "research_infrastructure_overrides": build.INFRA_OVERRIDES,
        "runtime": runtime, "task_directory": task_name, "run_directory": run_name,
        "metric": "rmse", "split_hash": "synthetic_split", "training_rows": 5, "test_rows": 1,
        "internal_score": 1.0, "llm_usage": usage, "selection_guard": guard,
        "submission_validation": {"valid": True, "exact_identifier_order": True, "all_values_valid": True,
                                  "rows": 1, "sha256": submission_hash},
        "submission_sha256": submission_hash, "prediction_artifact": prediction.relative_to(root).as_posix(),
        "prediction_sha256": old.digest(prediction), "prediction_matches_submission": True,
        "official_test_metric": None, "independent_test": False,
        "refit_verification": {"successful_weight": 1.0},
        "evidence_sha256": {prediction.relative_to(root).as_posix(): old.digest(prediction)},
    }
    record = {"release_source_sha256": "release-source", "benchmark_source_sha256": "v2-source",
              "selected_variant": "legacy", "actual_code_path": code, "release_source": "benchmarks/release_source_v3"}
    common = {"seconds": 10620, "api_format": "anthropic_messages", "thinking_mode": "disabled",
              "use_env_proxy": True, "model_requested": "qwen3.8-max"}
    return row, record, common, run


class PipelineTests(unittest.TestCase):
    def test_guard_cannot_change_unrelated_method(self):
        old_source = "class Engine:\n    def run(self):\n        return 1\n\n    def select(self):\n        return 1\n"
        new_source = old_source.replace("def select(self):\n        return 1", "def select(self):\n        return 2")
        self.assertEqual(build.verify_engine_change(old_source, new_source, ["Engine.select"]), ["Engine.select"])
        with self.assertRaises(ValueError):
            build.verify_engine_change(old_source, new_source.replace("def run(self):\n        return 1",
                                       "def run(self):\n        return 3"), ["Engine.select"])

    def test_current_build_verified_without_rewriting_it(self):
        before = build.digest(ROOT / build.BUILD_NAME)
        record = build.verify_build()
        self.assertEqual(record["selected_variant"], "legacy")
        self.assertEqual(record["benchmark_source_sha256"], "1ea86c65244d141a32a20fd32e948fad655ba3d302722e2c973f7de01214d781")
        self.assertNotEqual(record["benchmark_source_sha256"], record["release_source_sha256"])
        self.assertEqual(len(record["source_assets"]), 20)
        self.assertEqual(before, build.digest(ROOT / build.BUILD_NAME))

    def test_baseline_no_franken_env_with_external_openai_contract(self):
        record = build.verify_build()
        result = build.interface_probe(ROOT / record["release_source"], record["selected_variant"])
        self.assertEqual(result["status"], "passed")
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["observed_planner"]["max_calls"], 8)
        self.assertEqual(result["observed_planner"]["max_output_tokens"], 18000)
        self.assertEqual(result["api_calls"], 0)

    def test_runner_strips_behavioral_overrides(self):
        record = build.verify_build()
        with patch.dict(os.environ, {"FRANKEN_LLM_LOOP": "adaptive", "FRANKEN_MAX_TRIALS": "999",
                                     "FRANKEN_LLM_MAX_CALLS": "999", "OPENAI_API_KEY": "inherited-not-authorized",
                                     "PYTHONPATH": "/wrong/project"}):
            env = runner.child_environment(record, "explicit-unused-synthetic")
        self.assertEqual({k: v for k, v in env.items() if k.startswith("FRANKEN_")}, build.INFRA_OVERRIDES)
        self.assertEqual(env["OPENAI_API_KEY"], "explicit-unused-synthetic")
        self.assertNotIn("PYTHONPATH", env)

    def test_runner_rejects_budget_different_from_baked_defaults(self):
        record = build.verify_build()
        good = SimpleNamespace(seconds=10620, max_trials=36, max_calls=8, max_output_tokens=18000)
        self.assertEqual(runner.common_settings(record, good)["max_trials"], 36)
        for key, value in (("seconds", 900), ("max_trials", 18), ("max_calls", 12), ("max_output_tokens", 20000)):
            bad = copy.copy(good)
            setattr(bad, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.common_settings(record, bad)

    def _full_inspect(self, mutation=None):
        with tempfile.TemporaryDirectory(prefix="release-metadata-fixture-") as temporary:
            root = Path(temporary)
            row, record, common, run = fixture(root)
            if mutation:
                mutation(row, record, common, run)
            with patch.object(package, "ROOT", root), patch.object(old, "ROOT", root):
                payload = old.Payload()
                result = package.inspect_full_run(row, common, record, payload)
                self.assertTrue(payload.entries)
                self.assertFalse(any(name.endswith(("input.pkl", "model.pkl")) for name in payload.entries))
                return result

    def test_portable_full_metadata_ignores_dead_absolute_locations(self):
        result = self._full_inspect()
        self.assertEqual(result["api_requests"], 1)
        self.assertEqual(result["refit_weight"], 1.0)

    def test_v2_source_cannot_masquerade_as_v3_execution(self):
        def mutate(row, *_):
            row["code_sha256"] = row["benchmark_source_sha256"]
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_root_entrypoint_cannot_masquerade_as_release_entrypoint(self):
        def mutate(row, *_):
            row["actual_code_path"] = "solution.py"
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_worker_import_root_is_verified(self):
        def mutate(row, record, common, run):
            write_json(run / "refits/refit_t000/request.json", {"package_root": "/historical/other-code"})
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_every_selected_member_must_refit_full_training(self):
        def mutate(row, record, common, run):
            records = json.loads((run / "refits.json").read_text())
            records[0]["split_hash"] = "old_validation_split"
            write_json(run / "refits.json", records)
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_actual_request_event_count_is_enforced(self):
        def mutate(row, record, common, run):
            events = [json.loads(line) for line in (run / "llm_events.jsonl").read_text().splitlines()]
            (run / "llm_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events if e["event"] != "request"))
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_wall_budget_cannot_be_claimed_only_by_boolean_gate(self):
        def mutate(row, *_):
            row["runtime"]["wall_seconds"] = 10621.0
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_outer_independence_cannot_be_claimed_for_full_public(self):
        def mutate(row, *_):
            row["independent_test"] = True
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def test_prediction_commitment_cannot_change_with_valid_csv_flag(self):
        def mutate(row, record, common, run):
            (run / "final_test_predictions.npz").write_bytes(b"changed")
        with self.assertRaises(old.ReleaseError):
            self._full_inspect(mutate)

    def _platform_zip(self, requirements=None, root_prefix=""):
        record = build.verify_build()
        source = ROOT / record["release_source"]
        with tempfile.TemporaryDirectory(prefix="platform-zip-fixture-") as temporary:
            path = Path(temporary) / "solution.zip"
            with zipfile.ZipFile(path, "w") as z:
                for source_file in old.source_files(source):
                    z.write(source_file, root_prefix + source_file.relative_to(source).as_posix())
                z.writestr(root_prefix + "requirements.txt", requirements if requirements is not None
                           else (source / "requirements.txt").read_bytes())
            return package.verify_platform_contents(path, source, record["release_source_sha256"],
                                                     ROOT / build.OFFICIAL_REQUIREMENTS)

    def test_actual_platform_zip_has_exact_full_official_requirements(self):
        result = self._platform_zip()
        self.assertEqual(result["requirements_bytes"], 748)
        self.assertEqual(result["requirements_sha256"], build.OFFICIAL_REQUIREMENTS_SHA256)

    def test_previous_subset_requirements_is_rejected_inside_zip(self):
        with self.assertRaises(old.ReleaseError):
            self._platform_zip((ROOT / "requirements.txt").read_bytes())

    def test_platform_solution_must_be_at_zip_root(self):
        with self.assertRaises(KeyError):
            self._platform_zip(root_prefix="wrong_wrapper_directory/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation/release_pipeline_v3_tests.json")
    args = parser.parse_args()
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTests))
    report = {"status": "passed" if result.wasSuccessful() else "failed", "tests_run": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "seconds": round(time.monotonic() - start, 4), "api_calls": 0, "training_runs": 0,
              "official_data_arrays_loaded": False, "metric_scores_computed": 0,
              "scope": "Configuration, source-diff, metadata gates and ZIP bytes; tiny synthetic records only",
              "test_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
