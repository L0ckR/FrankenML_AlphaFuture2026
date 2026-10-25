"""Generated features cannot reach publication by beating a weaker model."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import test_confirmation_engine_v20 as fixtures

CODE = "def transform(X):\n    out = X.copy()\n    out['square'] = out['feature'] ** 2\n    return out\n"


class GeneratedCodeSelectionTests(unittest.TestCase):
    def test_better_model_without_code_ablation_never_reaches_sealed_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = fixtures.selection_engine(directory, confirmed=False)
            child, base = engine.records[1], engine.records[0]
            child["candidate"]["feature_code"] = CODE
            engine.research_results = [fixtures.paired(child, base)]
            with patch("frankenml_engine.supervised_confirmation_decision") as sealed:
                provisional = engine.select()
                final = engine.select(final=True)
            self.assertFalse(sealed.called)
            self.assertEqual([m["trial_id"] for m in provisional["members"]], ["base"])
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])
            excluded = final["selection_guard"]["excluded_llm_candidates"]
            self.assertEqual(excluded[0]["trial_id"], "child")
            self.assertIn("positive_exact_recipe_code_ablation", excluded[0]["missing_evidence"])

    def test_automatic_check_measures_exact_code_and_keeps_negative_result_out(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata, _ = fixtures.ConfirmationEngineTests.automatic_engine(directory)
            child = engine.records[1]
            child["candidate"]["feature_code"] = CODE
            before = copy.deepcopy(child["candidate"])
            measured = []

            def fit(candidate, trial_id, allowance, *, evaluation):
                measured.append(copy.deepcopy(candidate))
                # The generated version is worse than the same strong model
                # without code despite winning on the primary split.
                return {"trial_id": trial_id, "status": "ok", "candidate": candidate,
                        "score": 1.2 if candidate.get("feature_code") else 1.}, None, None

            with patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                    patch.object(engine, "run_trial", side_effect=fit):
                self.assertTrue(engine._automatic_recipe_checks())
            result = engine.research_results[-1]
            self.assertEqual(result["tool"], "ablate_feature_code")
            self.assertEqual(result["actual_model_fits"], 4)
            for candidate in measured:
                self.assertEqual(candidate["params"], before["params"])
                self.assertEqual(candidate["features"], before["features"])
            self.assertEqual(child["candidate"], before)
            with patch("frankenml_engine.supervised_confirmation_decision") as sealed:
                final = engine.select(final=True)
            self.assertFalse(sealed.called)
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])
            self.assertEqual(final["selection_guard"]["excluded_llm_candidates"][0]["state"], "rejected")

    def test_positive_matched_ablation_still_requires_sealed_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata, _ = fixtures.ConfirmationEngineTests.automatic_engine(directory)
            engine.records[1]["candidate"]["feature_code"] = CODE

            def fit(candidate, trial_id, allowance, *, evaluation):
                return {"trial_id": trial_id, "status": "ok", "candidate": candidate,
                        "score": 1. if candidate.get("feature_code") else 2.}, None, None

            with patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                    patch.object(engine, "run_trial", side_effect=fit):
                engine._automatic_recipe_checks()
            with patch("frankenml_engine.supervised_confirmation_decision",
                       return_value={"accepted": False, "reason": "unstable_gain"}) as sealed:
                final = engine.select(final=True)
            self.assertEqual(sealed.call_count, 1)
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])
            self.assertIn("child", final["selection_guard"]["eligible_trial_ids"])

    def test_parameter_change_without_code_still_gets_baseline_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _, _, _ = fixtures.ConfirmationEngineTests.automatic_engine(directory)
            with patch.object(engine, "_research_action", return_value=True) as action:
                engine._automatic_recipe_checks()
            self.assertEqual(action.call_args.args[0]["tool"], "validate_recipe_pair")
            self.assertEqual(action.call_args.args[0]["baseline_trial_id"], "base")


if __name__ == "__main__":
    unittest.main()
