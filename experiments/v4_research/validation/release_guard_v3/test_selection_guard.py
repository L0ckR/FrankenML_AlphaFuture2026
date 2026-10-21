"""Small behavioral fixtures for the staged final-only guard; zero ML fits."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("guard_replay", ROOT / "benchmarks/replay_selection_guard.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
np = replay.np


def fixture(task_type, second_origin="builtin", extra=7):
    if task_type == "regression":
        y = np.zeros(100)
        first, second = np.ones(100), np.full(100, -1.2)
        metric, classes = "rmse", []
    else:
        y = np.r_[np.zeros(50, dtype=int), np.ones(50, dtype=int)]
        first = np.column_stack([1 - y, y]).astype(float) * .98 + .01
        second = first.copy()
        first[50:65] = [.55, .45]
        second[:25] = [.45, .55]
        metric, classes = "macro_f1", [0, 1]
    predictions = [first, second, *[first.copy() for _ in range(extra)]]
    origins = ["builtin", second_origin, *["llm"] * extra]
    records = []
    for number, (prediction, origin) in enumerate(zip(predictions, origins)):
        score = float(replay.score_predictions(y, prediction, metric))
        records.append({"trial_id": "fixture_" + str(number), "score": score,
                        "utility": -score if metric == "rmse" else score, "origin": origin,
                        "candidate": {"family": "fixture", "params": {"variant": number}},
                        "best_iteration": 1, "elapsed_seconds": 1.})
    return {"records": records, "predictions": predictions, "y": y,
            "task_type": task_type, "metric": metric, "classes": classes,
            "config": {"ensemble": True, "seed": 2026, "max_models": 3}}


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = replay.load_engine_methods(ROOT / "frankenml/engine.py")
        cls.new = replay.load_engine_methods(Path(__file__).with_name("engine.py"))

    def check_expansion(self, task_type):
        arguments = fixture(task_type)
        with tempfile.TemporaryDirectory() as directory:
            old = replay.make_engine(self.old, Path(directory) / "old", **arguments)
            new = replay.make_engine(self.new, Path(directory) / "new", **arguments)
            old_state, new_state = old.select(final=True), new.select(final=True)
            guard = new_state["selection_guard"]
            self.assertEqual(guard["chosen_pool"], "builtin_only")
            self.assertNotIn("fixture_1", guard["all_pool_trial_ids"])
            self.assertIn("fixture_1", guard["builtin_pool_trial_ids"])
            self.assertAlmostEqual(old_state["score"], guard["all_pool_score"], places=12)
            self.assertGreater(guard["gain_vs_all_pool"], .01)
            self.assertAlmostEqual(new_state["score"], guard["builtin_pool_score"], places=12)
            self.assertAlmostEqual(float(np.sum(new_state["weights"])), 1., places=12)

    def test_regression_preserves_available_builtin_ensemble(self):
        self.check_expansion("regression")

    def test_classification_preserves_available_builtin_ensemble(self):
        self.check_expansion("classification")

    def test_real_incumbent_maps_old_members_after_pool_expands(self):
        arguments = fixture("regression", second_origin="llm", extra=0)
        with tempfile.TemporaryDirectory() as directory:
            engine = replay.make_engine(self.new, directory, **arguments)
            prior = engine.select(final=True)
            expanded = fixture("regression", second_origin="llm", extra=7)
            engine = replay.make_engine(self.new, directory, incumbent=prior, **expanded)
            state = engine.select(final=True)
            self.assertEqual(state["selection_guard"]["chosen_pool"], "previous_incumbent")
            self.assertAlmostEqual(state["score"], prior["score"], places=12)
            np.testing.assert_allclose(state["weights"][:2], prior["weights"], rtol=0, atol=0)
            np.testing.assert_array_equal(state["weights"][2:], 0.)

    def test_intermediate_selection_never_evaluates_extra_ensembles(self):
        for task_type in ("regression", "classification"):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory() as directory:
                arguments = fixture(task_type)
                old = replay.make_engine(self.old, Path(directory) / "old", **arguments)
                new = replay.make_engine(self.new, Path(directory) / "new", **arguments)
                with patch.object(new, "_ensemble_selection", side_effect=AssertionError("Unexpected online ensemble")), \
                     patch.object(new, "_incumbent_selection", side_effect=AssertionError("Unexpected online incumbent")):
                    actual, expected = new.select(final=False), old.select(final=False)
                self.assertEqual(set(actual), set(expected))
                for key in actual:
                    if key == "weights":
                        np.testing.assert_array_equal(actual[key], expected[key])
                    else:
                        self.assertEqual(actual[key], expected[key])

    def test_builtin_only_run_reuses_original_final_selection(self):
        arguments = fixture("classification", extra=0)
        with tempfile.TemporaryDirectory() as directory:
            old = replay.make_engine(self.old, Path(directory) / "old", **arguments)
            new = replay.make_engine(self.new, Path(directory) / "new", **arguments)
            expected, actual = old.select(final=True), new.select(final=True)
            self.assertTrue(actual["selection_guard"]["builtin_pool_reused_all_pool"])
            self.assertEqual(actual["selection_guard"]["chosen_pool"], "all_origin")
            self.assertEqual(actual["score"], expected["score"])
            self.assertEqual(actual["postprocess"], expected["postprocess"])
            np.testing.assert_array_equal(actual["weights"], expected["weights"])

    def test_scope_changes_only_authorized_methods(self):
        checked = replay.method_scope_check(ROOT / "frankenml/engine.py", Path(__file__).with_name("engine.py"))
        self.assertTrue(checked["all_other_engine_methods_unchanged"])
        self.assertTrue(checked["all_other_module_ast_unchanged"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("fixture_tests.json"))
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GuardTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"tests_run": outcome.testsRun, "failures": len(outcome.failures), "errors": len(outcome.errors),
              "passed": outcome.wasSuccessful(), "model_training_runs": 0, "api_calls": 0,
              "outer_labels_loaded": False, "data_kind": "tiny_synthetic_predictions_only",
              "patched_engine_sha256": replay.sha(Path(__file__).with_name("engine.py")),
              "test_source_sha256": replay.sha(Path(__file__)),
              "replay_source_sha256": replay.sha(ROOT / "benchmarks/replay_selection_guard.py")}
    replay.atomic_json(args.report, report)
    print(json.dumps(report))
    sys.exit(0 if outcome.wasSuccessful() else 1)
