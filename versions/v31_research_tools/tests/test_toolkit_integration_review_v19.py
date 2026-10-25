"""Independent integration regressions; synthetic frames and mocked fits only."""
import copy
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_research_tools_v16 as fixtures
from frankenml_evidence_memory import research_memory_archive
from frankenml_worker import main as worker_main


class ToolkitIntegrationReviewTests(unittest.TestCase):
    def test_budget_stop_cannot_accept_only_the_completed_planned_fold(self):
        clock = [0.]
        with tempfile.TemporaryDirectory() as directory:
            engine = fixtures.EngineResearchTests().engine(directory)

            def fit(candidate, trial_id, allowance, **kwargs):
                # A successful worker plus serialization can use slightly more
                # than the 15-second allocation; the next pair must be skipped.
                clock[0] += 16.
                return {"status": "ok", "score": 1. if trial_id.endswith("candidate") else 2.}, None, None

            with patch("frankenml_engine.time.monotonic", side_effect=lambda: clock[0]), \
                    patch.object(engine, "run_trial", side_effect=fit):
                engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2",
                    "baseline_trial_id": "t1", "acceptance_criterion": {
                        "minimum_utility_gain": 0., "require_all_folds": True}})
            result = engine.research_results[-1]
            self.assertEqual(result["validation_plan"]["folds_created"], 2)
            self.assertEqual(result["actual_model_fits"], 2)
            self.assertIn("budget_stopped_before_fold", result)
            self.assertEqual(result["diagnostics"]["validation_audit"]["paired_folds"], 1)
            self.assertEqual(result["diagnostics"]["validation_audit"]["missing_or_failed_folds"], 1)
            acceptance = research_memory_archive(engine.records, [result])["secondary_comparisons"][0]["acceptance"]
            self.assertEqual(acceptance["evaluation"], "insufficient_evidence")
            self.assertFalse(acceptance["machine_evaluated"])

    def test_partial_saved_result_cannot_override_declared_plan(self):
        result = {"trial_id": "r", "tool": "validate_recipe_pair", "status": "ok",
            "validation_plan": {"folds_created": 2},
            "acceptance_criterion": {"minimum_utility_gain": 0., "require_all_folds": False},
            "diagnostics": {"validation_audit": {"available": True, "paired_folds": 1,
                "missing_or_failed_folds": 0, "mean_utility_gain": 1., "min_utility_gain": 1.,
                "folds": [{"fold_id": "one", "utility_gain": 1., "candidate_status": "ok", "parent_status": "ok"}]}}}
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                current = copy.deepcopy(result)
                if stopped:
                    current["budget_stopped_before_fold"] = "two"
                acceptance = research_memory_archive([], [current])["secondary_comparisons"][0]["acceptance"]
                self.assertEqual(acceptance["evaluation"], "insufficient_evidence")

    def test_cached_action_replay_does_not_claim_new_model_fits(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"}):
            engine = fixtures.EngineResearchTests().engine(directory)
            action = {"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t1"}
            with patch.object(engine, "run_trial", return_value=({"status": "ok", "score": 1.}, None, None)) as fit:
                engine._research_action(action)
                original = copy.deepcopy(engine.research_results[-1])
                engine._research_action({"tool": "inspect_trial", "trial_id": "t0"})
                engine._research_action({"tool": "inspect_trial", "trial_id": "t1"})
                engine._research_action(action)
            replay = engine.research_results[-1]
            self.assertEqual(fit.call_count, 4)
            self.assertEqual(replay["cached_from"], original["trial_id"])
            self.assertFalse(replay["new_training_performed"])
            self.assertEqual(replay["actual_model_fits"], 0)
            self.assertEqual(replay["reused_model_fits"], 4)
            self.assertEqual(engine.research_results[0], original)

    def test_worker_request_controls_toolkit_even_when_parent_environment_differs(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "0" if enabled else "1"}):
                path = Path(directory)
                frame = pd.DataFrame({"x": [1., 2., 3.]})
                payload = {"X_train": frame, "y_train": np.array([1., 2., 3.]), "X_test": frame.iloc[:1]}
                with (path / "input.pkl").open("wb") as handle:
                    pickle.dump(payload, handle)
                request = {"work_dir": directory, "package_root": str(path), "toolkit_enabled": enabled,
                    "threads": 1, "task_type": "regression", "metric": "rmse", "candidate": {},
                    "seed": 4, "max_seconds": 1., "save_model": False}
                request_path = path / "request.json"
                request_path.write_text(json.dumps(request))
                observed = []

                def fitted_stub(*args, **kwargs):
                    observed.append(os.environ.get("FRANKEN_LLM_TOOLKIT"))
                    return {"test_pred": np.array([0.]), "metadata": {}}

                with patch("frankenml_sandbox.install_worker_isolation", return_value={"synthetic_test": True}), \
                        patch("frankenml_models.fit_predict", side_effect=fitted_stub), patch("builtins.print"):
                    worker_main(request_path)
                self.assertEqual(observed, ["1" if enabled else "0"])
                self.assertIs(json.loads((path / "result.json").read_text())["toolkit_enabled"], enabled)

    def test_worker_rejects_truthy_string_flag_before_loading_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.write_text(json.dumps({"toolkit_enabled": "false"}))
            with self.assertRaisesRegex(ValueError, "Boolean"):
                worker_main(path)


if __name__ == "__main__":
    unittest.main()
