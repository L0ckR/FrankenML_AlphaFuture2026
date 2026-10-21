"""Executable contracts for the LLM vocabulary; no provider calls are made."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_models import _clean_parameters, fit_predict
from frankenml_search import PARAMS, sanitize


class VocabularyContractTests(unittest.TestCase):
    def test_every_allowlisted_parameter_has_documentation(self):
        vocabulary = experiment_vocabulary()
        parameters = vocabulary["model_parameters"]
        self.assertEqual(parameters["by_family"],
                         {family: sorted(names) for family, names in sorted(PARAMS.items())})
        self.assertFalse(set().union(*PARAMS.values()) - parameters["types_and_limits"].keys())
        json.dumps(vocabulary, allow_nan=False)
        vocabulary["model_parameters"]["by_family"]["lightgbm"].clear()
        self.assertTrue(experiment_vocabulary()["model_parameters"]["by_family"]["lightgbm"])

    def test_documented_extended_controls_survive_both_allowlists(self):
        examples = {
            "lightgbm": {"max_depth": -1, "num_leaves": 1024, "learning_rate": .003,
                         "cat_smooth": 1000., "cat_l2": 1000., "max_cat_to_onehot": 255,
                         "max_cat_threshold": 256, "min_data_in_bin": 1000,
                         "early_stopping_rounds": 500, "linear_tree": False},
            "catboost": {"depth": 10, "one_hot_max_size": 255,
                         "leaf_estimation_iterations": 20, "model_size_reg": 100.},
            "extra_trees": {"max_depth": 32, "n_estimators": 1200},
            "linear": {"max_iter": 6000, "solver": "saga", "penalty": "elasticnet",
                       "l1_ratio": .3, "tol": 1e-8},
        }
        for family, params in examples.items():
            with self.subTest(family=family):
                candidate = sanitize({"family": family, "params": params,
                                      "target_transform": "signed_log1p"})
                cleaned, ignored = _clean_parameters(family, candidate["params"])
                self.assertEqual(cleaned, params)
                self.assertFalse(ignored)
                self.assertEqual(candidate["target_transform"], "signed_log1p")

    def test_fair_example_is_executable_only_for_raw_rmse_history(self):
        candidate = experiment_vocabulary()["structured_examples"]["fair_historical_residual"]
        candidate = sanitize(candidate)
        self.assertEqual(_clean_parameters("lightgbm", candidate["params"])[0],
                         {"residual_loss": "fair"})
        # Invalid contexts must fail before feature fitting/model training.
        X = pd.DataFrame({"x": [0., 1., 2.]})
        variants = [("classification", "macro_f1", "none", True),
                    ("regression", "mae", "none", True),
                    ("regression", "rmse", "log1p", True),
                    ("regression", "rmse", "none", False)]
        for task, metric, transform, with_history in variants:
            invalid = copy.deepcopy(candidate)
            invalid["target_transform"] = transform
            if not with_history:
                invalid["features"] = {}
            with self.subTest(task=task, metric=metric, transform=transform, history=with_history):
                with self.assertRaisesRegex(ValueError, "Fair residual loss requires"):
                    fit_predict(X, np.arange(3), X, X, candidate=invalid,
                                task_type=task, metric=metric, n_classes=3,
                                seed=1, threads=1, max_seconds=1)

    def test_execution_budget_and_generated_code_restrictions_stay_explicit(self):
        vocabulary = experiment_vocabulary()
        rules = " ".join(vocabulary["model_parameters"]["rules"])
        self.assertIn("No metric/device/thread/path/callback settings", rules)
        self.assertIn("Objective is restricted to the two declared LightGBMRanker options", rules)
        self.assertEqual([family for family, names in PARAMS.items() if "objective" in names],
                         ["lightgbm_ranker"])
        objective = vocabulary["model_parameters"]["types_and_limits"]["objective"]
        self.assertIn("'lambdarank'", objective)
        self.assertIn("'rank_xendcg'", objective)
        self.assertIn("remaining budget", rules)
        self.assertIn("deadline", rules)
        code = vocabulary["feature_code_contract"]
        self.assertIn("no y", code["inputs"])
        self.assertIn("row and literal constants", code["inputs"])
        self.assertIn("16000", code["limits"])
        self.assertIn("45-second", code["limits"])
        self.assertIn("training_completed", code["confirmation"])


if __name__ == "__main__":
    unittest.main()
