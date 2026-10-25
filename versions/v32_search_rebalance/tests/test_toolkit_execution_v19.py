"""Exercise actual toolkit dispatch, isolated secondary fits and visible facts."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_research_tools_v16 as fixtures
from frankenml_exploration import compact_inspection, inspect_distributions
from frankenml_research import make_observed_facts
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_skills import validate_research_action, research_skills


class ToolkitExecutionTests(unittest.TestCase):
    def engine(self, path):
        return fixtures.EngineResearchTests().engine(path)

    def test_distribution_dispatch_never_reads_y_or_trains_model(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            engine.task.y = None
            with patch.object(engine, "run_trial", side_effect=AssertionError("no fit")):
                engine._research_action({"tool": "inspect_data", "columns": ["x"]})
            row = engine.research_results[-1]
            self.assertEqual(row["status"], "ok", row)
            self.assertIs(row["new_training_performed"], False)
            feature = row["inspection"]["features"][0]
            self.assertEqual(feature["splits"]["train"]["finite"], 32)
            self.assertEqual(feature["splits"]["test"]["finite"], 2)
            self.assertEqual(feature["shift"]["test"]["outside_sampled_train_range_fraction"], 1.)

    def test_error_dispatch_uses_saved_prediction_alignment_not_test_labels(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            with patch.object(engine, "run_trial", side_effect=AssertionError("no fit")):
                engine._research_action({"tool": "inspect_errors", "trial_id": "t2", "columns": ["x"]})
            row = engine.research_results[-1]
            self.assertEqual(row["status"], "ok", row)
            self.assertEqual(row["inspection"]["baseline_loss"], float(np.mean(engine.y_valid ** 2)))
            self.assertEqual(row["inspection"]["labels_used"], "primary_inner_validation_only")
            self.assertIs(row["inspection"]["independent_confirmation"], False)

    def test_unknown_inspection_column_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            engine._research_action({"tool": "inspect_data", "columns": ["typo"]})
            self.assertEqual(engine.research_results[-1]["status"], "error")
            self.assertNotIn("inspection", engine.research_results[-1])

    def test_code_ablation_locks_every_noncode_setting_and_split(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            current = engine.records[-1]["candidate"]
            current["feature_code"] = "def transform(X):\n return X.assign(square=X['x']**2)\n"
            current["features"] = {"log_skew": True}
            current["target_transform"] = "signed_log1p"
            snapshot = copy.deepcopy(current)
            fits = []
            def fit(candidate, trial_id, allowance, **kwargs):
                fits.append((copy.deepcopy(candidate), kwargs["evaluation"]["split_hash"]))
                return {"status": "ok", "score": 2. if "feature_code" in candidate else 1.}, None, None
            with patch.object(engine, "run_trial", side_effect=fit):
                engine._research_action({"tool": "ablate_feature_code", "trial_id": "t2",
                    "acceptance_criterion": {"minimum_utility_gain": 0., "require_all_folds": True}})
            result = engine.research_results[-1]
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(len(fits), 4)
            for base, candidate in zip(fits[::2], fits[1::2]):
                expected = copy.deepcopy(snapshot); expected.pop("feature_code")
                self.assertEqual(base[0], expected)
                self.assertEqual(candidate[0], snapshot)
                self.assertEqual(base[1], candidate[1])
            self.assertEqual(current, snapshot)
            self.assertEqual(result["diagnostics"]["validation_audit"]["mean_utility_gain"], -1.)
            self.assertEqual(len(engine.successes), 3)

    def test_secondary_cache_reuses_exact_config_only_and_off_arm_does_not(self):
        for enabled, expected_fits in [("1", 6), ("0", 8)]:
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as path, patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": enabled}):
                engine = self.engine(path)
                with patch.object(engine, "run_trial", return_value=({"status": "ok", "score": 1.}, None, None)) as fit:
                    engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t1"})
                    engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t0"})
                self.assertEqual(fit.call_count, expected_fits)
                self.assertEqual(engine.research_results[-1]["reused_model_fits"], 2 if enabled == "1" else 0)
                for side in engine.research_results[-1]["evaluations"].values():
                    for row in side:
                        self.assertTrue(row["fit_trial_id"].startswith("research_"))

    def test_changed_fit_time_cap_cannot_reuse_cached_fit(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            with patch.object(engine, "run_trial", return_value=({"status": "ok", "score": 1.}, None, None)) as fit:
                engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t1"})
                engine.config.trial_seconds = 5
                engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": "t0"})
            self.assertEqual(fit.call_count, 8)

    def test_failed_fit_not_cached(self):
        with tempfile.TemporaryDirectory() as path:
            engine = self.engine(path)
            with patch.object(engine, "run_trial", return_value=({"status": "timeout", "score": None}, None, None)) as fit:
                for base in ("t1", "t0"):
                    engine._research_action({"tool": "validate_recipe_pair", "trial_id": "t2", "baseline_trial_id": base})
            self.assertEqual(fit.call_count, 4)
            self.assertFalse(getattr(engine, "research_fit_cache", {}))
            self.assertEqual(engine.research_results[-1]["status"], "unavailable")
            self.assertIn("no automatic retry", engine.research_results[-1]["reason"])

    def test_off_arm_tool_and_prompt_contract(self):
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "0"}):
            vocabulary = experiment_vocabulary()
            self.assertNotIn("inspect_data", vocabulary["research_tools"])
            self.assertNotIn("fitted_transforms", vocabulary["features"])
            self.assertNotIn("inspect_before_transform", [r["id"] for r in research_skills({"task_type": "regression"}, {})])
            with self.assertRaises(ValueError):
                validate_research_action({"tool": "inspect_data", "columns": ["x"]}, [])


class InspectionEvidenceTests(unittest.TestCase):
    def test_only_delivered_finite_observations_become_facts(self):
        frame = pd.DataFrame({"x": np.arange(100, dtype=float), "hidden": np.arange(100)})
        inspection = inspect_distributions(frame, frame, frame, ["x"])
        payload = {"research_results": [{"trial_id": "r", "inspection": inspection}]}
        facts = {r["fact_id"]: r["value"] for r in make_observed_facts(payload)}
        self.assertEqual(facts["r:inspection.0.train.median"], 49.5)
        self.assertEqual(facts["r:inspection.0.test.ks_statistic"], 0.)
        self.assertNotIn("hidden", str(facts))
        conflict = copy.deepcopy(payload["research_results"][0])
        conflict["inspection"]["features"][0]["splits"]["train"]["quantiles"][3] = 999
        payload["research_results"].append(conflict)
        self.assertNotIn("r:inspection.0.train.median", {r["fact_id"] for r in make_observed_facts(payload)})

    def test_error_slices_survive_bounded_delivery_without_label_scope_lie(self):
        report = {"kind": "error_inspection", "available": True, "labels_used": "primary_inner_validation_only",
            "baseline_loss": 3., "loss_name": "squared_residual", "rows": 100,
            "slices": [{"feature": "x", "slice": str(i), "count": 10, "mean_loss": 5., "loss_ratio": 5./3,
                        "unused_prose": "a"*500} for i in range(8)]}
        compact = compact_inspection(report, maximum=1400)
        self.assertLessEqual(len(json.dumps(compact, ensure_ascii=False, separators=(",", ":"))), 1400)
        self.assertEqual(compact["labels_used"], "primary_inner_validation_only")
        self.assertGreater(compact["omitted_slices"], 0)
        facts = make_observed_facts({"research_results": [{"trial_id": "r", "inspection": compact}]})
        ids = {row["fact_id"] for row in facts}
        self.assertIn("r:inspection.baseline_loss", ids)
        self.assertNotIn("r:inspection.slice.7.count", ids)


if __name__ == "__main__":
    unittest.main()
