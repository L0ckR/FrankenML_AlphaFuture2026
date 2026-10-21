"""Fast contract tests: no training, task files, network, or credentials."""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from frankenml.features import FeatureBuilder
from frankenml.llm_vocabulary import experiment_vocabulary
from frankenml.search import PARAMS, sanitize


class ExperimentVocabularyTests(unittest.TestCase):
    def test_end_to_end_parameter_names_and_types_are_complete(self):
        vocabulary = experiment_vocabulary()
        model = vocabulary["model_parameters"]
        self.assertEqual(set(model["by_family"]), set(PARAMS))
        for family, names in PARAMS.items():
            self.assertEqual(set(model["by_family"][family]), names)
            self.assertTrue(names <= set(model["types_and_limits"]))
        self.assertNotIn("cat_smooth", model["by_family"]["lightgbm"])
        self.assertNotIn("penalty", model["by_family"]["linear"])
        self.assertNotIn("early_stopping_rounds", model["by_family"]["catboost"])

    def test_compact_serializable_and_each_call_is_independent(self):
        vocabulary = experiment_vocabulary()
        encoded = json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self.assertLessEqual(len(encoded.encode("utf-8")), 12000)
        self.assertEqual(json.loads(encoded), vocabulary)
        vocabulary["model_parameters"]["by_family"]["lightgbm"].append("fake_parameter")
        vocabulary["structured_examples"]["pairwise_explicit"]["pairwise"][0]["op"] = "fake_operation"
        again = experiment_vocabulary()
        self.assertNotIn("fake_parameter", again["model_parameters"]["by_family"]["lightgbm"])
        self.assertEqual(again["structured_examples"]["pairwise_explicit"]["pairwise"][0]["op"], "ratio")

    def test_explicit_pairwise_example_selects_only_requested_pair(self):
        features = experiment_vocabulary()["structured_examples"]["pairwise_explicit"]
        builder = FeatureBuilder(features)
        # Deliberately include an unrequested, more-complete numerical column:
        # an accidental bare-dict example would select generic pairs instead.
        numerical = {
            "numeric_a": np.array([1.0, np.nan, 3.0]),
            "numeric_b": np.array([2.0, 2.0, 2.0]),
            "unrequested": np.array([7.0, 8.0, 9.0]),
        }
        self.assertEqual(builder._choose_numeric_pairs(numerical), [("numeric_a", "numeric_b", "ratio")])

    def test_category_example_and_search_preserve_feature_schema(self):
        examples = experiment_vocabulary()["structured_examples"]
        config = examples["category_cross"]
        builder = FeatureBuilder(config)
        categories = {
            "category_a": pd.Series(["x", "y", "x"]),
            "category_b": pd.Series(["p", "p", "q"]),
            "unrequested": pd.Series(["unused"] * 3),
        }
        self.assertEqual(builder._choose_category_pairs(categories), [("category_a", "category_b")])
        for name, features in examples.items():
            with self.subTest(example=name):
                candidate = sanitize({"family": "lightgbm", "params": {}, "features": features})
                self.assertEqual(candidate["features"], features)

    def test_toggles_are_documented_as_booleans_not_nested_settings(self):
        features = experiment_vocabulary()["features"]
        for name in ("frequency_encoding", "missing_count", "missing_indicators", "row_aggregates", "numeric_coercion", "parse_datetimes", "drop_constant"):
            with self.subTest(feature=name):
                self.assertTrue(features[name].startswith("boolean"))
        self.assertIn("LIST", " ".join(experiment_vocabulary()["feature_rules"]))

    def test_code_reuse_and_execution_proof_have_explicit_contracts(self):
        vocabulary = experiment_vocabulary()
        candidate = vocabulary["candidate_contract"]
        self.assertIn("feature_code_sha256", candidate["optional"])
        self.assertIn("parent_id", candidate["feature_code_sha256"])
        self.assertIn("rejected", candidate["feature_code_sha256"])
        self.assertIn("feature_code_sha256", candidate["feature_request"])
        self.assertIn("params/features explicitly", candidate["change"])
        coder = vocabulary["feature_code_contract"]
        self.assertIn('{"feature_code":', coder["output"])
        self.assertNotIn("candidate_contract", coder)
        self.assertNotIn("model_parameters", coder)
        for flag in ("feature_applied", "training_completed", "feature_executed", "feature_cached"):
            self.assertIn(flag, coder["confirmation"])
        self.assertNotIn("feature_module_checked", coder["confirmation"])


if __name__ == "__main__":
    unittest.main()
