"""Portable cards advertise real bounded controls; no model/API execution."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_classical import normalize_classical_params
from frankenml_cleaning import normalize_cleaning_config
from frankenml_skills import research_skills, validate_research_action


class ResearchSkillV21Tests(unittest.TestCase):
    def cards(self, task="classification", enabled=True):
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1" if enabled else "0"}):
            return {c["id"]: c for c in research_skills({"task_type": task}, {})}

    def test_new_cards_are_supervised_and_toolkit_scoped(self):
        wanted = {"training_row_cleaning", "model_family_comparison"}
        for task in ("classification", "regression"):
            self.assertTrue(wanted <= self.cards(task).keys())
            self.assertFalse(wanted & self.cards(task, False).keys())
        for task in ("ranking", "clustering", "anomaly_detection"):
            self.assertFalse(wanted & self.cards(task).keys())

    def test_critical_cleaning_contract_survives_first_two_procedure_compaction(self):
        card = self.cards()["training_row_cleaning"]
        retained = " ".join(card["procedure"][:2])
        for phrase in ("inspect_data", "inspect_errors", "not evidence of a bad row",
                       "training X", "Never remove validation/test", "max_fraction", "min_per_class"):
            self.assertIn(phrase, retained)
        text = " ".join(card["procedure"])
        for phrase in ("cleaning=none", "untouched validation", "fallback reason", "zero rows",
                       "all requested folds", "negative results", "detector time"):
            self.assertIn(phrase, text)

    def test_model_family_contract_distinguishes_probabilities_and_internal_fits(self):
        card = self.cards()["model_family_comparison"]
        self.assertIn("not calibrated probabilities", " ".join(card["procedure"][:2]))
        text = " ".join(card["procedure"])
        for phrase in ("conditional independence", "local distances", "linear margin", "training X only",
                       "K*(K-1)/2", "base_model_fits", "binary_problems", "native LinearSVC",
                       "partial decomposition cannot be published"):
            self.assertIn(phrase, text)
        regression = " ".join(self.cards("regression")["model_family_comparison"]["procedure"])
        self.assertIn("GaussianNB and multiclass decomposition are unavailable for regression", regression)
        self.assertIn("Only native regression", regression)
        self.assertIn("original-scale RMSE", regression)

    def test_card_recipe_controls_match_runtime_normalizers(self):
        for method in ("iqr", "mad", "isolation_forest"):
            for action in ("downweight", "drop"):
                normalized = normalize_cleaning_config({"method": method, "action": action, "max_fraction": .1})
                self.assertEqual(normalized["method"], method)
                self.assertEqual(normalized["action"], action)
        with self.assertRaises(ValueError):
            normalize_cleaning_config({"method": "mad", "max_fraction": .11})
        for family in ("gaussian_nb", "linear_svm"):
            for strategy in ("native", "ovr", "ovo"):
                actual, _ = normalize_classical_params(family, {"multiclass_strategy": strategy}, "classification")
                self.assertEqual(actual["multiclass_strategy"], strategy)
        for family in ("linear_svm", "knn"):
            normalize_classical_params(family, {}, "regression")
        with self.assertRaises(ValueError):
            normalize_classical_params("gaussian_nb", {}, "regression")
        with self.assertRaises(ValueError):
            normalize_classical_params("linear_svm", {"multiclass_strategy": "ovo"}, "regression")

    def test_cards_introduce_no_nonexistent_research_actions(self):
        history = [{"trial_id": k, "status": "ok", "candidate": {"family": "linear", "params": {}, "features": {}}}
                   for k in ("parent", "child")]
        actions = {
            "inspect_data": {"tool": "inspect_data", "columns": ["x"]},
            "inspect_errors": {"tool": "inspect_errors", "trial_id": "child", "columns": ["x"]},
            "inspect_trial": {"tool": "inspect_trial", "trial_id": "child"},
            "validate_recipe_pair": {"tool": "validate_recipe_pair", "trial_id": "child", "baseline_trial_id": "parent", "folds": 4},
        }
        recipe_fields = {"cleaning", "family", "params"}
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"}):
            for name in ("training_row_cleaning", "model_family_comparison"):
                for control in self.cards()[name]["tools"]:
                    if control not in recipe_fields:
                        self.assertIn(control, actions)
                        self.assertEqual(validate_research_action(actions[control], history)["tool"], control)

    def test_card_identity_is_deterministic_and_inputs_unchanged(self):
        task, profile = {"task_type": "classification"}, {"shape": [100, 3]}
        before = copy.deepcopy((task, profile))
        with patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"}):
            cards = research_skills(task, profile)
            self.assertEqual(cards, research_skills(task, profile))
        self.assertEqual((task, profile), before)
        for card in cards:
            content = {k: v for k, v in card.items() if k != "sha256"}
            self.assertEqual(card["sha256"], hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
